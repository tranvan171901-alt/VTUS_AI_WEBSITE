from __future__ import annotations

"""
modules/voice_input.py
Chuyển giọng nói thành văn bản (STT) cho VTUS AI bằng chính API key hiện có:
1. Ưu tiên Groq Whisper (`whisper-large-v3-turbo`) — cực nhanh và miễn phí.
2. Dự phòng Gemini (`gemini-2.5-flash`) — hỗ trợ audio multimodal gốc.
Không cần cài thêm thư viện ngoài.
"""

import base64
from typing import Any, Dict

import requests

from modules import config
from modules.security import redact_secrets

_GROQ_STT_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
_GEMINI_STT_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def _safe_err(msg: str) -> str:
    return redact_secrets(str(msg or ""), config.all_configured_secrets())


def _transcribe_groq(
    audio_bytes: bytes,
    filename: str,
    mime_type: str,
    language: str,
    timeout: float,
) -> Dict[str, Any]:
    keys = config.get_provider_keys("groq")
    if not keys:
        return {"ok": False, "error": "Chưa cấu hình GROQ_API_KEY."}
    last_err = ""
    for key in keys:
        try:
            resp = requests.post(
                _GROQ_STT_URL,
                headers={"Authorization": f"Bearer {key}"},
                files={"file": (filename or "voice.wav", audio_bytes, mime_type or "audio/wav")},
                data={
                    "model": "whisper-large-v3-turbo",
                    "language": language or "vi",
                    "response_format": "json",
                },
                timeout=timeout,
            )
            if resp.status_code >= 400:
                last_err = _safe_err(f"Groq Whisper HTTP {resp.status_code}: {resp.text[:200]}")
                continue
            txt = str((resp.json() or {}).get("text") or "").strip()
            if txt:
                return {"ok": True, "text": txt, "provider": "Groq Whisper"}
            last_err = "Không nhận diện được lời nói từ đoạn ghi âm."
        except Exception as exc:
            last_err = _safe_err(f"Groq Whisper lỗi: {exc}")
    return {"ok": False, "error": last_err or "Groq Whisper không khả dụng."}


def _transcribe_gemini(
    audio_bytes: bytes,
    mime_type: str,
    timeout: float,
) -> Dict[str, Any]:
    keys = config.get_provider_keys("gemini")
    if not keys:
        return {"ok": False, "error": "Chưa cấu hình GEMINI_API_KEY."}
    model = config.GEMINI_MODEL_1 or "gemini-2.5-flash"
    url = _GEMINI_STT_URL.format(model=model)
    b64 = base64.b64encode(audio_bytes).decode("ascii")
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            "Chép lại nguyên văn chính xác lời nói trong đoạn âm thanh này "
                            "(ưu tiên tiếng Việt có dấu). Chỉ trả về nội dung đã chép, không thêm giải thích."
                        )
                    },
                    {"inlineData": {"mimeType": mime_type or "audio/wav", "data": b64}},
                ],
            }
        ],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 1024},
    }
    last_err = ""
    for key in keys:
        try:
            resp = requests.post(
                url,
                headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                json=payload,
                timeout=timeout,
            )
            if resp.status_code >= 400:
                last_err = _safe_err(f"Gemini STT HTTP {resp.status_code}: {resp.text[:200]}")
                continue
            data = resp.json() or {}
            cands = data.get("candidates") or []
            parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
            txt = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict)).strip()
            if txt:
                return {"ok": True, "text": txt, "provider": f"Gemini ({model})"}
            last_err = "Gemini không trả về văn bản."
        except Exception as exc:
            last_err = _safe_err(f"Gemini STT lỗi: {exc}")
    return {"ok": False, "error": last_err or "Gemini STT không khả dụng."}


def transcribe_audio_bytes(
    audio_bytes: bytes,
    *,
    filename: str = "voice.wav",
    mime_type: str = "audio/wav",
    language: str = "vi",
    timeout: float = 25.0,
) -> Dict[str, Any]:
    if not audio_bytes:
        return {"ok": False, "error": "Chưa có dữ liệu âm thanh để nhận diện."}
    if config.get_provider_keys("groq"):
        res = _transcribe_groq(audio_bytes, filename, mime_type, language, timeout)
        if res.get("ok"):
            return res
    if config.get_provider_keys("gemini"):
        res_g = _transcribe_gemini(audio_bytes, mime_type, timeout)
        if res_g.get("ok"):
            return res_g
        return res_g
    return {
        "ok": False,
        "error": "Chưa cấu hình GROQ_API_KEY hoặc GEMINI_API_KEY để nhận diện giọng nói.",
    }
