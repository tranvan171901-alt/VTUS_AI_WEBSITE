from __future__ import annotations

"""
modules/image_generator.py
Sinh hình ảnh bằng Cloudflare Workers AI REST API cho VTUS AI:
- Tự nhận diện ý định tạo ảnh từ chat ("tạo ảnh ...", "vẽ ...", "generate image ...")
- Hỗ trợ chuyển prompt tiếng Việt sang tiếng Anh súc tích để mô hình Flux/SDXL vẽ chính xác hơn
- Hỗ trợ cả response JSON base64 (Flux.1 Schnell) lẫn binary image/* (SDXL)
- Chuẩn hóa đầu ra sang định dạng PNG thực, lưu an toàn vào data/generated_images/<user_key>/
- Che giấu tuyệt đối API Token khỏi UI và log qua modules.security.redact_secrets.
"""

import base64
from datetime import datetime
import io
import json
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, Optional, Tuple
import uuid

import requests

try:
    from PIL import Image

    HAS_PIL = True
except Exception:
    Image = None  # type: ignore[assignment]
    HAS_PIL = False

from modules import brain, config, shared_store, storage
from modules.security import redact_secrets, validate_outbound_url

_CF_LOCK = threading.RLock()
_CACHED_ACCOUNT_ID: str = ""

_IMAGE_NO_TRIGGER_RE = re.compile(
    r"\b(?:code\s+python|matplotlib|seaborn|plotly|echarts|mermaid|biểu\s+đồ\s+dữ\s+liệu"
    r"|không\s+(?:tạo|vẽ)\s+ảnh"
    r"|(?:giải\s+thích|hướng\s+dẫn|cách|làm\s+sao\s+để|how\s+to)\b.{0,24}\b(?:tạo|vẽ|generate|create)\s+(?:ảnh|hình|image)"
    r"|viết\s+prompt\s+(?:tạo|vẽ))\b",
    re.IGNORECASE,
)

_IMAGE_CMD_RE = re.compile(
    r"^\s*(?:hãy\s+|giúp\s+(?:tôi|mình)\s+)?"
    r"(?:"
    r"(?:tạo|sinh|vẽ|làm|thiết\s*kế)\s+(?:cho\s+(?:tôi|mình)\s+)?(?:một\s+|1\s+)?(?:bức\s+)?(?:hình\s+ảnh|hình|ảnh|tranh(?:\s+minh\s+họa)?)"
    r"|vẽ\s+(?:cho\s+(?:tôi|mình)\s+)?(?:minh\s+họa\s+)?"
    r"|(?:generate|create|draw|render|make)\s+(?:an?\s+|me\s+(?:an?\s+)?)?(?:image|picture|photo|artwork|illustration)(?:\s+of)?"
    r")\s*[:\-–]?\s*(.+)$",
    re.IGNORECASE | re.DOTALL,
)

_IMAGE_INLINE_RE = re.compile(
    r"\b(?:tạo\s+ảnh|tạo\s+hình\s+ảnh|sinh\s+ảnh|generate\s+image|create\s+image|draw\s+an?\s+image)\b\s*[:\-–]?\s*(.+)",
    re.IGNORECASE | re.DOTALL,
)


def is_image_generation_request(query: str) -> bool:
    """Nhận diện yêu cầu tạo ảnh trong khung chat (loại trừ yêu cầu vẽ biểu đồ code/từ chối)."""
    q = (query or "").strip()
    if not q or len(q) > 1500:
        return False
    if _IMAGE_NO_TRIGGER_RE.search(q):
        return False
    return bool(_IMAGE_CMD_RE.match(q) or _IMAGE_INLINE_RE.search(q))


def extract_image_prompt(query: str) -> str:
    """Tách phần mô tả cảnh/hình ảnh từ câu lệnh người dùng."""
    q = " ".join((query or "").strip().split())
    if not q:
        return ""
    m = _IMAGE_CMD_RE.match(q)
    if m and m.group(1).strip():
        return m.group(1).strip()
    m2 = _IMAGE_INLINE_RE.search(q)
    if m2 and m2.group(1).strip():
        return m2.group(1).strip()
    return q


def _has_non_ascii(text: str) -> bool:
    return any(ord(ch) > 127 for ch in (text or ""))


def refine_image_prompt(raw_prompt: str) -> str:
    """
    Chuyển mô tả tiếng Việt sang prompt tiếng Anh súc tích, giàu chi tiết thị giác cho Flux/SDXL.
    Nếu mô tả đã bằng tiếng Anh hoặc không có LLM nhanh, giữ nguyên raw_prompt.
    """
    clean = " ".join((raw_prompt or "").strip().split())
    if not clean or not _has_non_ascii(clean):
        return clean
    try:
        sys_p = (
            "You are an expert prompt translator for Flux and Stable Diffusion text-to-image models. "
            "Translate the user's Vietnamese image description into one concise, vivid English prompt "
            "(subject, setting, lighting, style, composition). "
            "Output ONLY the final English prompt text, no quotes, no commentary, max 80 words."
        )
        translated = brain.call_fast_json_or_text(
            clean,
            system_instruction=sys_p,
            temperature=0.25,
            max_tokens=160,
        ).strip(" \"'`\n\r")
        if translated and len(translated) >= 4:
            return translated
    except Exception:
        pass
    return clean


def _to_png_bytes(raw_bytes: bytes) -> Tuple[bytes, int, int]:
    """Chuyển đổi dữ liệu ảnh nhận được sang PNG chuẩn kèm (width, height)."""
    if not raw_bytes:
        raise ValueError("Cloudflare trả về dữ liệu ảnh rỗng.")
    if HAS_PIL and Image is not None:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            rgb_im = im.convert("RGBA") if im.mode in ("P", "LA", "RGBA") else im.convert("RGB")
            width, height = rgb_im.size
            out_buf = io.BytesIO()
            rgb_im.save(out_buf, format="PNG", optimize=True)
            return out_buf.getvalue(), int(width), int(height)
    # Fallback nhẹ nếu chưa có Pillow: kiểm tra PNG IHDR (byte 16..24) hoặc giữ nguyên bytes
    width = 0
    height = 0
    if raw_bytes[:8] == b"\x89PNG\r\n\x1a\n" and len(raw_bytes) >= 24:
        width = int.from_bytes(raw_bytes[16:20], "big")
        height = int.from_bytes(raw_bytes[20:24], "big")
    return raw_bytes, width, height


def _discover_cloudflare_account_id(token: str, timeout: float = 10.0) -> str:
    global _CACHED_ACCOUNT_ID
    with _CF_LOCK:
        if _CACHED_ACCOUNT_ID:
            return _CACHED_ACCOUNT_ID
    if not token:
        return ""
    try:
        resp = requests.get(
            "https://api.cloudflare.com/client/v4/accounts",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
            params={"per_page": 5},
            timeout=timeout,
        )
        if resp.status_code != 200:
            return ""
        data = resp.json() or {}
        accounts = data.get("result") or []
        if isinstance(accounts, list) and accounts:
            acc_id = str((accounts[0] or {}).get("id") or "").strip()
            if acc_id:
                with _CF_LOCK:
                    _CACHED_ACCOUNT_ID = acc_id
                return acc_id
    except Exception:
        return ""
    return ""


def _parse_cloudflare_image_response(resp: requests.Response) -> bytes:
    ctype = (resp.headers.get("Content-Type") or "").lower()
    if ctype.startswith("image/") and resp.content:
        return bytes(resp.content)

    # Nếu không khai báo content-type image/ nhưng body là JSON {"result": {"image": "<b64>"}}
    try:
        payload = resp.json()
    except Exception:
        if resp.content and (
            resp.content[:8] == b"\x89PNG\r\n\x1a\n"
            or resp.content[:3] == b"\xff\xd8\xff"
            or resp.content[:4] == b"RIFF"
        ):
            return bytes(resp.content)
        raise RuntimeError(f"Phản hồi Cloudflare không hợp lệ (HTTP {resp.status_code}).")

    if isinstance(payload, dict):
        if payload.get("success") is False:
            errs = payload.get("errors") or []
            err_msg = "; ".join(str(e.get("message") if isinstance(e, dict) else e) for e in errs) or "Cloudflare API error"
            raise RuntimeError(err_msg)
        res = payload.get("result")
        b64_str = ""
        if isinstance(res, dict):
            b64_str = str(res.get("image") or res.get("b64_json") or "").strip()
        elif isinstance(res, str):
            b64_str = res.strip()
        if b64_str:
            if "," in b64_str and b64_str.startswith("data:image"):
                b64_str = b64_str.split(",", 1)[1]
            return base64.b64decode(b64_str)

    raise RuntimeError("Cloudflare không trả về trường dữ liệu hình ảnh.")


def _safe_err(msg: str) -> str:
    return redact_secrets(str(msg), config.all_configured_secrets())


def generate_image_cloudflare(
    prompt: str,
    *,
    user_key: str = "default",
    session_id: str = "",
    model: str = "",
    steps: int = 4,
    seed: Optional[int] = None,
    images_dir: Path | None = None,
    timeout: float = 45.0,
) -> Dict[str, Any]:
    """
    Gọi Cloudflare Workers AI tạo ảnh từ mô tả, lưu file PNG và trả về metadata + bytes.
    """
    raw_desc = extract_image_prompt(prompt)
    if not raw_desc:
        return {"ok": False, "error": "Bạn vui lòng mô tả chi tiết hình ảnh muốn tạo."}

    token, account_id, custom_url = config.get_cloudflare_image_credentials()
    if not token and not custom_url:
        return {
            "ok": False,
            "error": (
                "Chưa cấu hình key Cloudflare tạo ảnh (`CLOUDFLARE_API_TOKEN` hoặc `CLOUDFLARE_API_KEY`). "
                "Vui lòng kiểm tra Streamlit Secrets / biến môi trường."
            ),
        }

    if not custom_url and not account_id:
        account_id = _discover_cloudflare_account_id(token)
        if not account_id:
            return {
                "ok": False,
                "error": (
                    "Đã phát hiện key Cloudflare nhưng thiếu `CLOUDFLARE_ACCOUNT_ID` "
                    "(token không có quyền tự tra cứu `/accounts`). Vui lòng bổ sung `CLOUDFLARE_ACCOUNT_ID` vào Secrets."
                ),
            }

    if custom_url:
        ok_url, url_reason = validate_outbound_url(custom_url)
        if not ok_url:
            return {"ok": False, "error": f"URL Cloudflare tùy chỉnh không an toàn: {url_reason}"}

    refined = refine_image_prompt(raw_desc)
    primary_model = (model or config.CLOUDFLARE_IMAGE_MODEL or "@cf/black-forest-labs/flux-1-schnell").strip()
    candidate_models = [primary_model] if custom_url else [
        primary_model,
        *[m for m in config.CLOUDFLARE_IMAGE_FALLBACK_MODELS if m != primary_model],
    ]

    started = time.monotonic()
    last_error = ""
    raw_img_bytes = b""
    used_model = primary_model

    for cand_model in candidate_models:
        endpoint = custom_url or f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{cand_model}"
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"

        payload: Dict[str, Any] = {"prompt": refined}
        if "flux" in cand_model.lower():
            payload["steps"] = max(1, min(int(steps or 4), 8))
        else:
            payload["num_steps"] = max(1, min(int(steps or 4), 20))
        if seed is not None:
            payload["seed"] = int(seed)

        try:
            resp = requests.post(endpoint, headers=headers, json=payload, timeout=timeout)
            if resp.status_code >= 400:
                body_preview = _safe_err(resp.text[:260])
                last_error = f"HTTP {resp.status_code} ({cand_model}): {body_preview}"
                # Thử model dự phòng nếu endpoint model gặp lỗi cấu trúc/model
                if resp.status_code in (400, 404, 422, 500, 502, 503):
                    continue
                break
            raw_img_bytes = _parse_cloudflare_image_response(resp)
            used_model = cand_model
            break
        except Exception as exc:
            last_error = _safe_err(str(exc))
            continue

    latency_ms = round((time.monotonic() - started) * 1000.0, 1)
    if not raw_img_bytes:
        shared_store.log_event(
            level="ERROR",
            category="image_generation",
            provider="cloudflare",
            model=used_model,
            message=f"Tạo ảnh Cloudflare thất bại: {last_error}",
            user_key=user_key,
            session_id=session_id,
        )
        return {"ok": False, "error": f"Không thể tạo ảnh qua Cloudflare Workers AI: {last_error}"}

    try:
        png_bytes, width, height = _to_png_bytes(raw_img_bytes)
    except Exception as exc:
        err_conv = _safe_err(str(exc))
        return {"ok": False, "error": f"Lỗi xử lý định dạng ảnh PNG: {err_conv}"}

    u_key = storage._sanitize_user_key(user_key)
    base_dir = (images_dir or config.IMAGES_DIR).resolve()
    user_dir = (base_dir / u_key).resolve()
    if user_dir.parent != base_dir:
        return {"ok": False, "error": "Thư mục lưu ảnh không hợp lệ."}
    user_dir.mkdir(parents=True, exist_ok=True)

    img_id = uuid.uuid4().hex[:10]
    filename = f"vtus_ai_{img_id}.png"
    target_path = (user_dir / filename).resolve()
    target_path.write_bytes(png_bytes)
    rel_path = f"{u_key}/{filename}"

    created_at = datetime.now().isoformat(timespec="seconds")
    meta: Dict[str, Any] = {
        "image_id": img_id,
        "filename": filename,
        "rel_path": rel_path,
        "model_used": used_model,
        "provider": "cloudflare",
        "original_prompt": raw_desc,
        "refined_prompt": refined,
        "width": width,
        "height": height,
        "size_bytes": len(png_bytes),
        "latency_ms": latency_ms,
        "created_at": created_at,
    }
    shared_store.log_event(
        level="INFO",
        category="image_generation",
        provider="cloudflare",
        model=used_model,
        message=f"Đã tạo ảnh PNG ({width}x{height}, {len(png_bytes)} bytes, {latency_ms}ms)",
        user_key=u_key,
        session_id=session_id,
        meta={k: v for k, v in meta.items() if k != "refined_prompt"},
    )
    return {
        "ok": True,
        "image_bytes": png_bytes,
        "image_path": str(target_path),
        "meta": meta,
        **meta,
    }


def load_generated_image_bytes(image_meta: Dict[str, Any], *, images_dir: Path | None = None) -> Optional[bytes]:
    """Đọc lại file ảnh PNG đã lưu trên đĩa cho phần hiển thị lịch sử trò chuyện."""
    if not isinstance(image_meta, dict):
        return None
    rel_path = str(image_meta.get("rel_path") or "").strip()
    if not rel_path:
        return None
    base_dir = (images_dir or config.IMAGES_DIR).resolve()
    candidate = (base_dir / rel_path).resolve()
    try:
        candidate.relative_to(base_dir)
    except ValueError:
        return None
    if not candidate.is_file():
        return None
    try:
        return candidate.read_bytes()
    except OSError:
        return None
