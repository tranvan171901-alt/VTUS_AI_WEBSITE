from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import re
from typing import Any, Dict, List

from modules import storage

PROFILE_FILE = Path(__file__).resolve().parent.parent / "data" / "profile.json"
PROFILES_DIR = Path(__file__).resolve().parent.parent / "data" / "profiles"


def _profile_path_for(user_key: str | None = None) -> Path:
    safe = storage._sanitize_user_key(user_key)
    if safe == "default":
        return PROFILE_FILE
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    target = (PROFILES_DIR / f"{safe}.json").resolve()
    if target.parent != PROFILES_DIR.resolve():
        return PROFILE_FILE
    return target

PERSONA_PRESETS: Dict[str, Dict[str, str]] = {
    "personal": {
        "label": "Trợ lý cá nhân (Mặc định)",
        "instruction": (
            "Đây là trợ lý AI cá nhân của riêng người dùng. Giao tiếp tự nhiên, gần gũi, "
            "thực tế, đi thẳng vào giải pháp; tránh giọng điệu doanh nghiệp/khách sáo."
        ),
    },
    "researcher": {
        "label": "Nghiên cứu & Phân tích",
        "instruction": (
            "Đóng vai chuyên gia nghiên cứu & tổng hợp thông tin: luôn phân tích đa chiều, "
            "phân biệt rõ dữ kiện có nguồn với nhận định suy luận, trích dẫn nguồn đầy đủ."
        ),
    },
    "coder": {
        "label": "Kỹ sư Phần mềm & Debug",
        "instruction": (
            "Đóng vai kỹ sư phần mềm cao cấp: ưu tiên code sạch, rõ edge cases, "
            "giải thích nguyên nhân gốc rễ, đưa giải pháp chạy được ngay và cách kiểm thử."
        ),
    },
    "tutor": {
        "label": "Gia sư Suy luận & Học tập",
        "instruction": (
            "Đóng vai gia sư tận tâm: giải thích từ bản chất cốt lõi, chia từng bước dễ hiểu, "
            "kèm ví dụ thực tế và gợi ý hướng tự kiểm tra kiến thức."
        ),
    },
    "custom": {
        "label": "Tùy chỉnh riêng",
        "instruction": "",
    },
}

DEFAULT_PROFILE: Dict[str, str] = {
    "user_name": "Tú",
    "persona": "personal",
    "response_style": "Cân bằng, rõ ràng",
    "custom_instruction": "",
}


def load_profile(user_key: str | None = None) -> Dict[str, str]:
    path = _profile_path_for(user_key)
    raw = storage._read_json_safe(path, {})
    profile = dict(DEFAULT_PROFILE)
    if storage._sanitize_user_key(user_key) != "default" and not path.exists():
        profile["user_name"] = ""
    if isinstance(raw, dict):
        for k in DEFAULT_PROFILE:
            if k in raw and isinstance(raw[k], str):
                profile[k] = raw[k]
    if profile["persona"] not in PERSONA_PRESETS:
        profile["persona"] = "personal"
    return profile


def save_profile(profile: Dict[str, str], user_key: str | None = None) -> Dict[str, str]:
    clean = dict(DEFAULT_PROFILE)
    if storage._sanitize_user_key(user_key) != "default":
        clean["user_name"] = ""
    for k in DEFAULT_PROFILE:
        if k in profile and isinstance(profile[k], str):
            clean[k] = profile[k].strip()
    if clean["persona"] not in PERSONA_PRESETS:
        clean["persona"] = "personal"
    storage._atomic_write_json(_profile_path_for(user_key), clean)
    return clean


DEFAULT_UI_SETTINGS: Dict[str, Any] = {
    "show_command_hero": True,
    "ui_mascot": "iron_core",
    "ui_effects_enabled": True,
    "ui_reduced_motion": False,
    "ui_wallpaper_enabled": True,
    "ui_wallpaper_preset": "all",
    "ui_wallpaper_interval": 14,
    "ui_wallpaper_opacity": 0.56,
    "reasoning_mode": "balanced",
    "search_mode": "auto",
    "temperature": 0.7,
    "council_model_1": "",
    "council_model_2": "",
}


def _ui_settings_path_for(user_key: str | None = None) -> Path:
    safe = storage._sanitize_user_key(user_key)
    base = PROFILE_FILE.parent
    if safe == "default":
        return base / "ui_settings.json"
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    target = (PROFILES_DIR / f"{safe}_ui.json").resolve()
    if target.parent != PROFILES_DIR.resolve():
        return base / "ui_settings.json"
    return target


def load_ui_settings(user_key: str | None = None) -> Dict[str, Any]:
    """Đọc tùy chỉnh giao diện đã lưu theo người dùng (luôn giữ nguyên cho tới khi người dùng đổi)."""
    raw = storage._read_json_safe(_ui_settings_path_for(user_key), {})
    out = dict(DEFAULT_UI_SETTINGS)
    if isinstance(raw, dict):
        for k, default_v in DEFAULT_UI_SETTINGS.items():
            if k in raw and raw[k] is not None:
                if isinstance(default_v, bool):
                    out[k] = bool(raw[k])
                elif isinstance(default_v, int):
                    try:
                        out[k] = int(raw[k])
                    except Exception:
                        pass
                elif isinstance(default_v, float):
                    try:
                        out[k] = float(raw[k])
                    except Exception:
                        pass
                elif isinstance(default_v, str):
                    out[k] = str(raw[k])
    return out


def save_ui_settings(settings: Dict[str, Any], user_key: str | None = None) -> Dict[str, Any]:
    clean = load_ui_settings(user_key)
    for k, default_v in DEFAULT_UI_SETTINGS.items():
        if k in settings and settings[k] is not None:
            if isinstance(default_v, bool):
                clean[k] = bool(settings[k])
            elif isinstance(default_v, int):
                try:
                    clean[k] = int(settings[k])
                except Exception:
                    pass
            elif isinstance(default_v, float):
                try:
                    clean[k] = float(settings[k])
                except Exception:
                    pass
            elif isinstance(default_v, str):
                clean[k] = str(settings[k])
    storage._atomic_write_json(_ui_settings_path_for(user_key), clean)
    return clean


def build_persona_instruction(profile: Dict[str, str]) -> str:
    parts: List[str] = []
    name = (profile.get("user_name") or "").strip()
    if name:
        parts.append(f"Tên người dùng: {name}.")
    style = (profile.get("response_style") or "").strip()
    if style:
        parts.append(f"Định dạng/độ dài ưu tiên: {style}.")
    preset_key = profile.get("persona", "personal")
    preset_inst = PERSONA_PRESETS.get(preset_key, {}).get("instruction", "").strip()
    if preset_inst:
        parts.append(preset_inst)
    custom = (profile.get("custom_instruction") or "").strip()
    if custom:
        parts.append(f"Chỉ dẫn riêng của người dùng:\n{custom}")
    return "\n".join(parts)


# ----------------------------------------------------------------------
# Nhớ tài liệu xuyên suốt phiên chat (Chunking + BM25-lite pure Python)
# ----------------------------------------------------------------------
_TOKEN_RE = re.compile(r"[\wà-ỹ]+", re.IGNORECASE)


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "") if len(t) >= 2]


def chunk_document_blocks(
    doc_prompt: str,
    chunk_size: int = 1400,
    overlap: int = 200,
    max_chunks: int = 120,
) -> tuple[List[str], List[Dict[str, str]]]:
    """Tách phần tài liệu trong enriched prompt thành các đoạn nhỏ kèm tên file."""
    header = "Dựa vào nội dung tệp dưới đây để trả lời:\n\n"
    sep = "\n\n=== CÂU HỎI ===\n"
    if not doc_prompt.startswith(header) or sep not in doc_prompt:
        return [], []
    body, _, _ = doc_prompt[len(header):].partition(sep)

    doc_names: List[str] = []
    chunks: List[Dict[str, str]] = []
    sections = re.split(r"(?m)^=== (.+?) ===\s*$", body.strip())
    # sections: [prefix, name1, content1, name2, content2, ...]
    pairs: List[tuple[str, str]] = []
    if len(sections) >= 3:
        for i in range(1, len(sections) - 1, 2):
            pairs.append((sections[i].strip(), sections[i + 1].strip()))
    else:
        pairs.append(("Tài liệu đính kèm", body.strip()))

    for name, content in pairs:
        if not content:
            continue
        if name not in doc_names:
            doc_names.append(name)
        pos = 0
        n = len(content)
        step = max(300, chunk_size - overlap)
        while pos < n and len(chunks) < max_chunks:
            piece = content[pos : pos + chunk_size].strip()
            if piece:
                chunks.append({"source": name, "text": piece})
            if pos + chunk_size >= n:
                break
            pos += step

    return doc_names, chunks


def retrieve_relevant_doc_chunks(
    doc_chunks: List[Dict[str, str]],
    query: str,
    top_k: int = 5,
    max_chars: int = 7000,
) -> str:
    """Truy xuất các đoạn tài liệu liên quan nhất bằng chấm điểm từ khóa + độ phủ."""
    if not doc_chunks:
        return ""

    q_tokens = _tokenize(query)
    if not q_tokens:
        selected = doc_chunks[:top_k]
    else:
        n_docs = len(doc_chunks)
        df: Counter[str] = Counter()
        doc_tfs: List[Counter[str]] = []
        for ch in doc_chunks:
            toks = _tokenize(ch.get("text", ""))
            tf = Counter(toks)
            doc_tfs.append(tf)
            for t in set(toks):
                df[t] += 1

        q_set = list(dict.fromkeys(q_tokens))
        scored: List[tuple[float, int]] = []
        for idx, tf in enumerate(doc_tfs):
            score = 0.0
            doc_len = max(1, sum(tf.values()))
            for qt in q_set:
                freq = tf.get(qt, 0)
                if freq <= 0:
                    continue
                idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
                score += idf * (freq * 2.2) / (freq + 1.2 * (0.35 + 0.65 * doc_len / 180.0))
            if score > 0:
                scored.append((score, idx))

        scored.sort(key=lambda x: x[0], reverse=True)
        chosen_indices = [idx for _, idx in scored[:top_k]]
        if not chosen_indices:
            chosen_indices = list(range(min(top_k, len(doc_chunks))))
        selected = [doc_chunks[i] for i in sorted(chosen_indices)]

    blocks: List[str] = []
    used_chars = 0
    for ch in selected:
        src = ch.get("source") or "Tài liệu"
        txt = (ch.get("text") or "").strip()
        if not txt:
            continue
        block = f"[{src}]\n{txt}"
        if used_chars + len(block) > max_chars and blocks:
            break
        blocks.append(block)
        used_chars += len(block)

    return "\n\n---\n\n".join(blocks)
