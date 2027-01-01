from __future__ import annotations

"""
modules/model_router.py
Hệ thống định tuyến & quản lý mô hình đa nhà cung cấp (Gemini, Groq, OpenRouter, NVIDIA NIM).
- Quản lý danh sách model động (lưu trong data/model_registry.json)
- Phân loại nhiệm vụ trước khi chọn model
- Chấm điểm & chọn model theo năng lực, tốc độ, độ ổn định và trạng thái cooldown
- Theo dõi telemetry: số lượt gọi, độ trễ, TTFT, tỷ lệ thành công, token sử dụng, 429 rate-limit
"""

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from modules import config

REGISTRY_FILE = config.DATA_DIR / "model_registry.json"
METRICS_FILE = config.DATA_DIR / "router_metrics.json"

_LOCK = threading.RLock()

VALID_PROVIDERS = ("gemini", "groq", "nvidia", "openrouter")

PROVIDER_LIMIT_NOTES: Dict[str, str] = {
    "gemini": "Google AI Studio (Free tier có giới hạn RPM/RPD/TPM theo từng model).",
    "groq": "Groq Cloud (Free tier giới hạn RPM/RPD & TPM theo từng model).",
    "nvidia": "NVIDIA NIM (Giới hạn credit/RPM theo tài khoản NVIDIA API).",
    "openrouter": "OpenRouter (:free models có giới hạn RPM/RPD theo chính sách OpenRouter).",
}


@dataclass
class ModelSpec:
    id: str
    provider: str
    model: str
    label: str
    enabled: bool = True
    tier: str = "balanced"  # fast | balanced | reasoning
    capabilities: List[str] = field(default_factory=lambda: ["chat"])
    speed_score: int = 7
    quality_score: int = 7
    cost_tier: str = "free"
    context_window: int = 32768
    is_custom: bool = False
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TaskClassification:
    task_type: str
    complexity_score: float
    recommended_mode: str
    needs_web: bool
    requires_vision: bool
    requires_pdf: bool
    capabilities_required: List[str]
    summary: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _infer_extra_model_spec(provider: str, model: str, env_key: str = "") -> ModelSpec:
    prov = provider.strip().lower()
    mod = model.strip()
    low = mod.lower()
    short_name = mod.split("/", 1)[-1]
    prov_label = {"gemini": "Gemini", "groq": "Groq", "nvidia": "NV", "openrouter": "OR"}.get(
        prov, prov.capitalize()
    )
    caps = ["chat", "coding"]
    tier = "balanced"
    speed = 7
    quality = 8
    ctx = 65536

    if any(k in low for k in ("r1", "deepseek", "reason", "think", "120b", "235b", "70b", "pro")):
        tier = "reasoning"
        caps.append("reasoning")
        quality = 9
        speed = 6 if prov != "groq" else 8
        ctx = 131072
    elif any(k in low for k in ("flash", "bolt", "mini", "nano", "lite", "instant", "8b", "20b", "e4b")):
        tier = "fast"
        speed = 9 if prov != "groq" else 10
        quality = 7
    if any(k in low for k in ("vision", "vl", "gemma-3", "gemini", "pixtral", "llama-4")):
        caps.append("vision")
    if prov == "gemini":
        if "pdf" not in caps:
            caps.append("pdf")
        if "web_grounding" not in caps:
            caps.append("web_grounding")
        if "structured" not in caps:
            caps.append("structured")
        ctx = 1048576
    if prov == "groq" and "structured" not in caps:
        caps.append("structured")
        ctx = 131072

    cost_tier = "free" if (prov in ("gemini", "groq", "nvidia") or ":free" in low or low == "openrouter/free") else "paid_or_mixed"
    return ModelSpec(
        id=f"{prov}:{mod}",
        provider=prov,
        model=mod,
        label=f"{prov_label} {short_name}",
        tier=tier,
        capabilities=list(dict.fromkeys(caps)),
        speed_score=speed,
        quality_score=quality,
        cost_tier=cost_tier,
        context_window=ctx,
        notes=f"Tự động nạp từ biến cấu hình {env_key}." if env_key else "Tự động nạp từ cấu hình provider.",
    )


def _default_model_specs() -> List[ModelSpec]:
    nv1 = config._get_secret("NVIDIA_MODEL_1", config.NVIDIA_MODEL_1)
    nv2 = config._get_secret("NVIDIA_MODEL_2", config.NVIDIA_MODEL_2)
    nv3 = config._get_secret("NVIDIA_MODEL_3", config.NVIDIA_MODEL_3)
    specs = [
        ModelSpec(
            id=f"groq:{config.GROQ_MODEL_2}",
            provider="groq",
            model=config.GROQ_MODEL_2,
            label="Groq 20B (Nhanh)",
            tier="fast",
            capabilities=["chat", "coding", "structured"],
            speed_score=10,
            quality_score=7,
            cost_tier="free",
            context_window=131072,
            notes="Siêu nhanh cho hội thoại và tác vụ nhẹ.",
        ),
        ModelSpec(
            id=f"nvidia:{nv1}",
            provider="nvidia",
            model=nv1,
            label="NV Nemotron 3.5 Bolt E4B (Nhanh)",
            tier="fast",
            capabilities=["chat", "coding", "reasoning"],
            speed_score=9,
            quality_score=7,
            cost_tier="free",
            context_window=32768,
            notes="Phản hồi nhanh từ NVIDIA NIM.",
        ),
        ModelSpec(
            id=f"gemini:{config.GEMINI_MODEL_1}",
            provider="gemini",
            model=config.GEMINI_MODEL_1,
            label="Gemini 2.5 Flash (Search & Ảnh)",
            tier="balanced",
            capabilities=["chat", "reasoning", "coding", "vision", "pdf", "web_grounding", "structured"],
            speed_score=8,
            quality_score=9,
            cost_tier="free",
            context_window=1048576,
            notes="Hỗ trợ đa phương thức (ảnh/PDF), Google Search Grounding và ngữ cảnh dài.",
        ),
        ModelSpec(
            id=f"groq:{config.GROQ_MODEL_1}",
            provider="groq",
            model=config.GROQ_MODEL_1,
            label="Groq 120B (Suy luận mạnh)",
            tier="reasoning",
            capabilities=["chat", "reasoning", "coding", "structured"],
            speed_score=8,
            quality_score=9,
            cost_tier="free",
            context_window=131072,
            notes="Tốc độ cao và lập luận sâu cho lập trình/tài liệu phức tạp.",
        ),
        ModelSpec(
            id=f"nvidia:{nv2}",
            provider="nvidia",
            model=nv2,
            label="NV Llama 3.1 Nemotron 70B",
            tier="balanced",
            capabilities=["chat", "reasoning", "coding"],
            speed_score=7,
            quality_score=8,
            cost_tier="free",
            context_window=131072,
            notes="Cân bằng tốt cho tổng hợp, viết báo cáo và lập trình.",
        ),
        ModelSpec(
            id=f"nvidia:{nv3}",
            provider="nvidia",
            model=nv3,
            label="NV DeepSeek Distill 32B",
            tier="reasoning",
            capabilities=["chat", "reasoning", "coding"],
            speed_score=6,
            quality_score=9,
            cost_tier="free",
            context_window=65536,
            notes="Mạnh về suy luận từng bước, toán và thuật toán.",
        ),
        ModelSpec(
            id=f"openrouter:{config.OPENROUTER_FREE_AUTO}",
            provider="openrouter",
            model=config.OPENROUTER_FREE_AUTO,
            label="OR Auto Free",
            tier="balanced",
            capabilities=["chat", "reasoning", "coding"],
            speed_score=6,
            quality_score=7,
            cost_tier="free",
            context_window=65536,
            notes="Tự định tuyến các model miễn phí trên OpenRouter.",
        ),
        ModelSpec(
            id=f"openrouter:{config.OPENROUTER_GEMMA_FREE}",
            provider="openrouter",
            model=config.OPENROUTER_GEMMA_FREE,
            label="OR Gemma 27B Free",
            tier="balanced",
            capabilities=["chat", "vision", "reasoning"],
            speed_score=6,
            quality_score=8,
            cost_tier="free",
            context_window=131072,
            notes="Hỗ trợ đọc ảnh miễn phí qua OpenRouter.",
        ),
    ]
    seen_ids = {s.id for s in specs}
    for extra in config.discover_extra_models_from_secrets():
        spec = _infer_extra_model_spec(
            extra["provider"],
            extra["model"],
            extra.get("env_key", ""),
        )
        if spec.id not in seen_ids:
            seen_ids.add(spec.id)
            specs.append(spec)
    return specs


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


_LEGACY_DEPRECATED_MODELS: set[str] = {
    "nvidia:nvidia/nemotron-3-nano-30b-a3b",
    "nvidia:nvidia/nemotron-3.5-lightning-30b-a3b",
    "nvidia:meta/llama-3.3-70b-instruct",
    "nvidia:google/gemma-4-31b-it",
    "nvidia:deepseek-ai/deepseek-v4.1-flash",
}


def _load_registry_unlocked() -> List[ModelSpec]:
    defaults = {s.id: s for s in _default_model_specs()}
    raw = _read_json(REGISTRY_FILE, None)
    if not isinstance(raw, list) or not raw:
        specs = list(defaults.values())
        _atomic_write_json(REGISTRY_FILE, [s.to_dict() for s in specs])
        return specs

    specs: List[ModelSpec] = []
    seen: set[str] = set()
    dirty = False
    for item in raw:
        if not isinstance(item, dict):
            dirty = True
            continue
        prov = str(item.get("provider") or "").strip().lower()
        mod = str(item.get("model") or "").strip()
        if prov not in VALID_PROVIDERS or not mod:
            dirty = True
            continue
        mid = str(item.get("id") or f"{prov}:{mod}").strip()
        is_custom = bool(item.get("is_custom", False))
        # Xóa sạch MỌI model mặc định cũ không còn trong cấu hình hiện tại (không chỉ 1-2 ID cứng)
        if (mid in _LEGACY_DEPRECATED_MODELS or not is_custom) and mid not in defaults:
            dirty = True
            continue
        if mid in seen:
            dirty = True
            continue
        seen.add(mid)
        caps = item.get("capabilities")
        if not isinstance(caps, list) or not caps:
            caps = ["chat"]
        label = str(item.get("label") or f"{prov.capitalize()} {mod}").strip()
        # Đồng bộ lại nhãn hiển thị cho model mặc định (vd: bỏ nhãn cũ "NV Nemotron Bolt 8B" / "NV Nemotron 30B")
        if not is_custom and mid in defaults and label != defaults[mid].label:
            label = defaults[mid].label
            dirty = True
        specs.append(
            ModelSpec(
                id=mid,
                provider=prov,
                model=mod,
                label=label,
                enabled=bool(item.get("enabled", True)),
                tier=str(item.get("tier") or "balanced").strip().lower(),
                capabilities=[str(c).strip() for c in caps if str(c).strip()],
                speed_score=max(1, min(10, int(item.get("speed_score", 7)))),
                quality_score=max(1, min(10, int(item.get("quality_score", 7)))),
                cost_tier=str(item.get("cost_tier") or "free").strip().lower(),
                context_window=max(2048, int(item.get("context_window", 32768))),
                is_custom=is_custom,
                notes=str(item.get("notes") or "").strip(),
            )
        )
    # Bổ sung các model mặc định nếu chưa có trong registry cũ
    for mid, spec in defaults.items():
        if mid not in seen:
            specs.append(spec)
            dirty = True
    if dirty:
        _save_registry_unlocked(specs)
    return specs


def _save_registry_unlocked(specs: List[ModelSpec]) -> None:
    _atomic_write_json(REGISTRY_FILE, [s.to_dict() for s in specs])


def list_models(enabled_only: bool = False) -> List[Dict[str, Any]]:
    with _LOCK:
        specs = _load_registry_unlocked()
        if enabled_only:
            specs = [s for s in specs if s.enabled]
        return [s.to_dict() for s in specs]


def get_model_options() -> Dict[str, str]:
    options: Dict[str, str] = {"Auto (Thông minh)": config.AUTO_MODEL_ID}
    for m in list_models(enabled_only=True):
        label = m["label"]
        if label in options:
            label = f"{label} [{m['provider']}]"
        options[label] = m["id"]
    return options


def get_model_spec(model_id: str) -> Optional[Dict[str, Any]]:
    target = (model_id or "").strip()
    for m in list_models(enabled_only=False):
        if m["id"] == target:
            return m
    return None


def upsert_model(
    *,
    provider: str,
    model: str,
    label: str = "",
    tier: str = "balanced",
    capabilities: List[str] | None = None,
    speed_score: int = 7,
    quality_score: int = 7,
    context_window: int = 32768,
    enabled: bool = True,
    is_custom: bool = True,
    notes: str = "",
) -> Dict[str, Any]:
    prov = (provider or "").strip().lower()
    if prov not in VALID_PROVIDERS:
        raise ValueError(f"Nhà cung cấp không hợp lệ: {provider}")
    mod = (model or "").strip()
    if not mod:
        raise ValueError("Tên model không được để trống.")
    mid = f"{prov}:{mod}"
    clean_label = (label or f"{prov.upper()} · {mod}").strip()
    caps = [c.strip() for c in (capabilities or ["chat", "reasoning"]) if c.strip()] or ["chat"]
    spec = ModelSpec(
        id=mid,
        provider=prov,
        model=mod,
        label=clean_label,
        enabled=bool(enabled),
        tier=tier if tier in ("fast", "balanced", "reasoning") else "balanced",
        capabilities=caps,
        speed_score=max(1, min(10, int(speed_score))),
        quality_score=max(1, min(10, int(quality_score))),
        cost_tier="free" if (":free" in mod or prov in ("groq", "gemini", "nvidia")) else "standard",
        context_window=max(2048, int(context_window)),
        is_custom=is_custom,
        notes=notes.strip(),
    )
    with _LOCK:
        specs = _load_registry_unlocked()
        replaced = False
        for i, existing in enumerate(specs):
            if existing.id == mid:
                specs[i] = spec
                replaced = True
                break
        if not replaced:
            specs.append(spec)
        _save_registry_unlocked(specs)
    return spec.to_dict()


def set_model_enabled(model_id: str, enabled: bool) -> bool:
    with _LOCK:
        specs = _load_registry_unlocked()
        for spec in specs:
            if spec.id == model_id:
                spec.enabled = bool(enabled)
                _save_registry_unlocked(specs)
                return True
    return False


def remove_custom_model(model_id: str) -> bool:
    with _LOCK:
        specs = _load_registry_unlocked()
        new_specs = [s for s in specs if not (s.id == model_id and s.is_custom)]
        if len(new_specs) != len(specs):
            _save_registry_unlocked(new_specs)
            return True
    return False


# ----------------------------------------------------------------------
# Telemetry & Quota Tracking
# ----------------------------------------------------------------------
def _load_metrics_unlocked() -> Dict[str, Dict[str, Any]]:
    raw = _read_json(METRICS_FILE, {})
    return raw if isinstance(raw, dict) else {}


def _save_metrics_unlocked(data: Dict[str, Dict[str, Any]]) -> None:
    _atomic_write_json(METRICS_FILE, data)


def record_call_result(
    model_id: str,
    provider: str,
    *,
    ok: bool,
    latency_ms: float,
    ttft_ms: float | None = None,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    status_code: int | None = None,
    error: str = "",
) -> None:
    """Ghi nhận tốc độ, độ ổn định và mức tiêu thụ token của từng model."""
    if not model_id:
        return
    with _LOCK:
        metrics = _load_metrics_unlocked()
        entry = metrics.setdefault(
            model_id,
            {
                "model_id": model_id,
                "provider": provider,
                "requests": 0,
                "successes": 0,
                "failures": 0,
                "rate_limits_429": 0,
                "avg_latency_ms": 0.0,
                "avg_ttft_ms": 0.0,
                "total_prompt_tokens": 0,
                "total_completion_tokens": 0,
                "last_status": "ok",
                "last_error": "",
                "updated_at": 0.0,
            },
        )
        entry["requests"] = int(entry.get("requests", 0)) + 1
        if ok:
            prev_ok = int(entry.get("successes", 0))
            entry["successes"] = prev_ok + 1
            prev_lat = float(entry.get("avg_latency_ms", 0.0))
            entry["avg_latency_ms"] = round(
                ((prev_lat * prev_ok) + max(1.0, latency_ms)) / (prev_ok + 1), 1
            )
            if ttft_ms is not None and ttft_ms > 0:
                prev_ttft = float(entry.get("avg_ttft_ms", 0.0))
                if prev_ttft <= 0:
                    entry["avg_ttft_ms"] = round(ttft_ms, 1)
                else:
                    entry["avg_ttft_ms"] = round((prev_ttft * 0.75) + (ttft_ms * 0.25), 1)
            entry["last_status"] = "ok"
            entry["last_error"] = ""
        else:
            entry["failures"] = int(entry.get("failures", 0)) + 1
            if status_code == 429:
                entry["rate_limits_429"] = int(entry.get("rate_limits_429", 0)) + 1
            entry["last_status"] = f"http_{status_code}" if status_code else "error"
            entry["last_error"] = (error or "")[:180]

        entry["total_prompt_tokens"] = int(entry.get("total_prompt_tokens", 0)) + max(0, int(prompt_tokens))
        entry["total_completion_tokens"] = int(entry.get("total_completion_tokens", 0)) + max(
            0, int(completion_tokens)
        )
        entry["updated_at"] = time.time()
        _save_metrics_unlocked(metrics)


def reset_metrics() -> None:
    with _LOCK:
        _save_metrics_unlocked({})


def _stability_score(entry: Dict[str, Any] | None) -> float:
    if not entry:
        return 0.85
    reqs = int(entry.get("requests", 0))
    if reqs == 0:
        return 0.85
    succ = int(entry.get("successes", 0))
    # Làm mượt Laplace để 1 lỗi đầu không đánh sập hoàn toàn điểm ổn định
    base = (succ + 2.0) / (reqs + 2.5)
    if entry.get("last_status") != "ok":
        base *= 0.9
    return max(0.1, min(1.0, base))


def get_model_metrics(
    key_checkers: Dict[str, Callable[[], bool]] | None = None,
    cooldowns: Dict[str, float] | None = None,
) -> List[Dict[str, Any]]:
    now = time.monotonic()
    with _LOCK:
        specs = _load_registry_unlocked()
        metrics = _load_metrics_unlocked()

    rows: List[Dict[str, Any]] = []
    for s in specs:
        m = metrics.get(s.id, {})
        reqs = int(m.get("requests", 0))
        succ = int(m.get("successes", 0))
        rate = round((succ / reqs) * 100, 1) if reqs else 100.0
        cd_until = (cooldowns or {}).get(s.id, 0.0)
        configured = bool(key_checkers.get(s.provider, lambda: False)()) if key_checkers else True
        rows.append(
            {
                "id": s.id,
                "label": s.label,
                "provider": s.provider,
                "model": s.model,
                "tier": s.tier,
                "enabled": s.enabled,
                "configured": configured,
                "cooldown_s": max(0, int(cd_until - now)),
                "capabilities": list(s.capabilities),
                "requests": reqs,
                "successes": succ,
                "failures": int(m.get("failures", 0)),
                "rate_limits_429": int(m.get("rate_limits_429", 0)),
                "success_rate": rate,
                "stability": round(_stability_score(m) * 100, 1),
                "avg_latency_ms": float(m.get("avg_latency_ms", 0.0)),
                "avg_ttft_ms": float(m.get("avg_ttft_ms", 0.0)),
                "total_tokens": int(m.get("total_prompt_tokens", 0))
                + int(m.get("total_completion_tokens", 0)),
                "last_status": m.get("last_status", "idle"),
                "last_error": m.get("last_error", ""),
                "is_custom": s.is_custom,
            }
        )
    return rows


def get_provider_quota_summary(
    key_checkers: Dict[str, Callable[[], bool]] | None = None,
    cooldowns: Dict[str, float] | None = None,
) -> List[Dict[str, Any]]:
    rows = get_model_metrics(key_checkers=key_checkers, cooldowns=cooldowns)
    summary: List[Dict[str, Any]] = []
    for prov in VALID_PROVIDERS:
        p_rows = [r for r in rows if r["provider"] == prov]
        configured = bool(key_checkers.get(prov, lambda: False)()) if key_checkers else False
        summary.append(
            {
                "provider": prov,
                "configured": configured,
                "active_models": sum(1 for r in p_rows if r["enabled"]),
                "requests": sum(r["requests"] for r in p_rows),
                "rate_limits_429": sum(r["rate_limits_429"] for r in p_rows),
                "total_tokens": sum(r["total_tokens"] for r in p_rows),
                "max_cooldown_s": max((r["cooldown_s"] for r in p_rows), default=0),
                "limit_note": PROVIDER_LIMIT_NOTES.get(prov, ""),
            }
        )
    return summary


# ----------------------------------------------------------------------
# Phân loại nhiệm vụ & Chấm điểm chọn Model
# ----------------------------------------------------------------------
_CODING_RE = re.compile(
    r"```|\b(?:python|javascript|typescript|react|sql|html|css|docker|bash|git|fastapi|streamlit|pytest)\b"
    r"|def\s+\w+|class\s+\w+|SELECT\s+.+FROM|traceback|exception|debug|fix\s+bug|lập trình|viết code|tối ưu code|thuật toán",
    re.IGNORECASE,
)
_REASONING_RE = re.compile(
    r"chứng minh|suy luận|phân tích sâu|kiến trúc|so sánh|trade-?off|chiến lược|nguyên nhân gốc"
    r"|tại sao|lập luận|toán|xác suất|tối ưu hóa|đánh giá đa chiều|hệ thống",
    re.IGNORECASE,
)
_PRODUCT_RE = re.compile(
    r"tạo\s+(?:file|báo cáo|tài liệu|đề án|luận văn|kế hoạch|slide|excel|word|pdf|ứng dụng|website)"
    r"|soạn\s+(?:thảo|báo cáo|đơn|hợp đồng|email|công văn|kế hoạch)"
    r"|viết\s+(?:báo cáo|đề cương|kịch bản|bài viết hoàn chỉnh)|\.docx|\bword\b",
    re.IGNORECASE,
)
_WEB_RE = re.compile(
    r"hôm nay|hôm qua|tối qua|đêm qua|rạng sáng|hiện (?:nay|tại|giờ)|mới nhất|gần đây|tin tức|tin nóng"
    r"|thời sự|biến động|diễn biến|vừa xảy ra|mới xảy ra|chuyện gì|chiến sự|xung đột|bầu cử"
    r"|bão|lũ lụt|động đất|thiên tai|tỷ giá|tỉ giá|giá vàng|sjc|pnj|doji|giá xăng|lãi suất|ngân hàng"
    r"|bitcoin|btc|eth|crypto|cổ phiếu|chứng khoán|vn-?index|thời tiết|cập nhật|thông tư|nghị định|luật"
    r"|phiên bản mới|ra mắt|\b20\d{2}\b|bóng đá|lịch thi đấu|kết quả|tỷ số|tỉ số|bảng xếp hạng|\bbxh\b"
    r"|chuyển nhượng|trực tiếp|ngoại hạng anh|premier league|champions league|\bc1\b|la liga|serie a"
    r"|bundesliga|ligue 1|v-?league|aff cup|asean cup|sea games|đội tuyển việt nam|\bđt\s*việt\s*nam\b"
    r"|latest|today|yesterday|breaking|news|price|current|release|score|fixture|standings|https?://|tra cứu|tìm kiếm",
    re.IGNORECASE,
)
_ACTION_RE = re.compile(
    r"tính toán|chạy thử|thực thi|truy vấn dữ liệu|phân tích bảng|chuyển đổi|xuất file|tổng hợp số liệu",
    re.IGNORECASE,
)


def classify_task(
    query: str,
    *,
    has_media: bool = False,
    has_image: bool = False,
    has_pdf: bool = False,
    has_docs: bool = False,
    is_word_request: bool = False,
) -> TaskClassification:
    """Phân loại nhiệm vụ trước khi chọn model và lập kế hoạch xử lý."""
    q = (query or "").strip()
    q_len = len(q)
    needs_web = bool(not has_media and _WEB_RE.search(q) and q_len <= 700)
    caps_req: List[str] = ["chat"]

    if has_pdf:
        caps_req.append("pdf")
        return TaskClassification(
            task_type="multimodal_pdf",
            complexity_score=0.75,
            recommended_mode="balanced",
            needs_web=False,
            requires_vision=False,
            requires_pdf=True,
            capabilities_required=caps_req,
            summary="Phân tích PDF đa phương thức (chữ + trang scan)",
        )
    if has_image or has_media:
        caps_req.append("vision")
        return TaskClassification(
            task_type="multimodal_vision",
            complexity_score=0.65,
            recommended_mode="balanced",
            needs_web=False,
            requires_vision=True,
            requires_pdf=False,
            capabilities_required=caps_req,
            summary="Phân tích hình ảnh / OCR / biểu đồ",
        )
    if is_word_request or _PRODUCT_RE.search(q):
        caps_req.extend(["reasoning", "structured"])
        return TaskClassification(
            task_type="product_creation",
            complexity_score=0.8,
            recommended_mode="deep",
            needs_web=needs_web,
            requires_vision=False,
            requires_pdf=False,
            capabilities_required=caps_req,
            summary="Tạo sản phẩm hoàn chỉnh / tài liệu chuyên nghiệp",
        )
    if _CODING_RE.search(q):
        caps_req.extend(["coding", "reasoning"])
        comp = 0.85 if q_len >= 180 or "kiến trúc" in q.lower() or "debug" in q.lower() else 0.65
        return TaskClassification(
            task_type="coding",
            complexity_score=comp,
            recommended_mode="deep" if comp >= 0.8 else "balanced",
            needs_web=needs_web,
            requires_vision=False,
            requires_pdf=False,
            capabilities_required=caps_req,
            summary="Lập trình, thiết kế kỹ thuật hoặc debug",
        )
    if has_docs:
        caps_req.append("reasoning")
        return TaskClassification(
            task_type="doc_analysis",
            complexity_score=0.7,
            recommended_mode="balanced",
            needs_web=needs_web,
            requires_vision=False,
            requires_pdf=False,
            capabilities_required=caps_req,
            summary="Phân tích và tổng hợp từ tài liệu đính kèm",
        )
    if _ACTION_RE.search(q):
        caps_req.extend(["coding", "structured"])
        return TaskClassification(
            task_type="action_task",
            complexity_score=0.65,
            recommended_mode="balanced",
            needs_web=needs_web,
            requires_vision=False,
            requires_pdf=False,
            capabilities_required=caps_req,
            summary="Thực hiện tác vụ xử lý / tính toán / xuất dữ liệu",
        )
    if _REASONING_RE.search(q) or q_len >= 240:
        caps_req.append("reasoning")
        return TaskClassification(
            task_type="deep_reasoning",
            complexity_score=0.85,
            recommended_mode="deep",
            needs_web=needs_web,
            requires_vision=False,
            requires_pdf=False,
            capabilities_required=caps_req,
            summary="Suy luận logic chuyên sâu và phân tích đa chiều",
        )
    if needs_web:
        caps_req.append("web_grounding")
        return TaskClassification(
            task_type="web_research",
            complexity_score=0.55,
            recommended_mode="balanced",
            needs_web=True,
            requires_vision=False,
            requires_pdf=False,
            capabilities_required=caps_req,
            summary="Tra cứu và kiểm chứng thông tin Internet",
        )
    return TaskClassification(
        task_type="general_qa",
        complexity_score=0.25 if q_len < 80 else 0.45,
        recommended_mode="fast" if q_len < 80 else "balanced",
        needs_web=False,
        requires_vision=False,
        requires_pdf=False,
        capabilities_required=caps_req,
        summary="Hỏi đáp nhanh / giải thích thông thường",
    )


def select_candidates(
    *,
    primary: str,
    task: TaskClassification,
    reasoning_mode: str = "balanced",
    want_web: bool = False,
    has_preloaded_search: bool = False,
    media_parts: List[Dict[str, Any]] | None = None,
    key_checkers: Dict[str, Callable[[], bool]] | None = None,
    cooldowns: Dict[str, float] | None = None,
    allow_cross_provider: bool = True,
    prefer_gemini_grounding: bool = True,
    strict_manual: bool = False,
) -> List[str]:
    """
    Chọn danh sách model ứng viên theo thứ tự ưu tiên dựa trên:
    - Khả năng hỗ trợ thực tế (ảnh, PDF, web grounding, coding, reasoning)
    - Chế độ người dùng (Auto / Fast / Deep / Balanced)
    - Tốc độ, độ ổn định telemetry và trạng thái cooldown của từng nhà cung cấp.
    """
    with _LOCK:
        specs = _load_registry_unlocked()
        metrics = _load_metrics_unlocked()

    now = time.monotonic()
    only_images = bool(
        media_parts
        and all(
            str(p.get("mime_type", "")).startswith("image/")
            for p in media_parts
            if isinstance(p, dict)
        )
    )

    def _is_configured(prov: str) -> bool:
        if not key_checkers:
            return True
        return bool(key_checkers.get(prov, lambda: False)())

    def _supports_media(spec: ModelSpec) -> bool:
        if not media_parts:
            return True
        if only_images:
            return "vision" in spec.capabilities or spec.provider == "gemini"
        return "pdf" in spec.capabilities or spec.provider == "gemini"

    # Nếu không có model enabled nào khớp (do người dùng tắt hết), fallback về toàn bộ specs
    active_specs = [s for s in specs if s.enabled] or specs
    compatible_specs = [s for s in active_specs if _supports_media(s)]
    if not compatible_specs:
        compatible_specs = [s for s in specs if _supports_media(s)] or active_specs

    def _score_spec(spec: ModelSpec) -> float:
        score = 0.0
        # Ưu tiên tuyệt đối model đã có API key
        if _is_configured(spec.provider):
            score += 100.0
        # Tránh model đang cooldown
        cd_until = (cooldowns or {}).get(spec.id, 0.0)
        if cd_until > now:
            score -= 60.0

        # Chấm điểm theo chế độ & loại nhiệm vụ
        eff_mode = reasoning_mode
        if primary == config.AUTO_MODEL_ID and eff_mode == "balanced":
            if task.task_type in ("deep_reasoning", "coding", "product_creation") and task.complexity_score >= 0.7:
                eff_mode = "deep"
            elif task.task_type == "general_qa" and task.complexity_score <= 0.3:
                eff_mode = "fast"

        if eff_mode == "fast":
            score += spec.speed_score * 3.0 + spec.quality_score * 0.8
            if spec.tier == "fast":
                score += 6.0
        elif eff_mode in ("deep", "council"):
            score += spec.quality_score * 3.2 + spec.speed_score * 0.6
            if spec.tier == "reasoning":
                score += 6.0
        else:
            score += spec.quality_score * 2.0 + spec.speed_score * 1.8

        # Khớp năng lực nhiệm vụ
        for cap in task.capabilities_required:
            if cap in spec.capabilities:
                score += 3.5

        if want_web and not has_preloaded_search and prefer_gemini_grounding and "web_grounding" in spec.capabilities:
            score += 12.0

        # Thưởng điểm ổn định & độ trễ thực tế từ telemetry
        m_entry = metrics.get(spec.id)
        stab = _stability_score(m_entry)
        score += stab * 8.0
        if m_entry and float(m_entry.get("avg_latency_ms", 0.0)) > 0:
            lat_s = float(m_entry["avg_latency_ms"]) / 1000.0
            score -= min(5.0, lat_s * 0.25)

        return score

    ranked_specs = sorted(compatible_specs, key=_score_spec, reverse=True)
    ranked_ids = [s.id for s in ranked_specs]

    if primary != config.AUTO_MODEL_ID:
        # Chế độ chọn model thủ công nghiêm ngặt: buộc chờ đúng model người dùng chọn,
        # tuyệt đối KHÔNG tự ý đổi sang model/nhà cung cấp khác để trả lời nhanh hơn.
        if strict_manual:
            return [primary]

        # Người dùng chọn model thủ công (chế độ cũ cho caller yêu cầu fallback list)
        primary_prov = primary.split(":", 1)[0]
        primary_spec = next((s for s in specs if s.id == primary), None)
        primary_ok_for_media = True if primary_spec is None else _supports_media(primary_spec)

        if media_parts and not primary_ok_for_media:
            ordered = ranked_ids
        elif not allow_cross_provider:
            same_prov = [mid for mid in ranked_ids if mid.startswith(f"{primary_prov}:") and mid != primary]
            ordered = [primary, *same_prov]
        else:
            rest = [mid for mid in ranked_ids if mid != primary]
            ordered = [primary, *rest]
    else:
        ordered = ranked_ids

    # Đảm bảo không trùng lặp và đẩy các model đang cooldown xuống cuối
    deduped: List[str] = []
    for mid in ordered:
        if mid not in deduped:
            deduped.append(mid)

    ready = [m for m in deduped if (cooldowns or {}).get(m, 0.0) <= now]
    cooling = [m for m in deduped if (cooldowns or {}).get(m, 0.0) > now]
    return ready + cooling
