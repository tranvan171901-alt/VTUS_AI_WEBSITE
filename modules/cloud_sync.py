from __future__ import annotations

"""
modules/cloud_sync.py
Đồng bộ sao lưu đám mây miễn phí qua GitHub Private Gist (không cần thư viện ngoài).
- Đọc VTUS_BACKUP_GITHUB_TOKEN & VTUS_BACKUP_GIST_ID từ env / Streamlit Secrets.
- Tùy chọn VTUS_BACKUP_FILENAME (mặc định: vtus_backup.zip.b64).
- Hỗ trợ tự khôi phục 1 lần khi app cold-start mà SQLite local còn trống.
- KHÔNG lộ token trong log hay thông báo lỗi.
"""

import base64
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

import requests

from modules import config, shared_store
from modules.security import redact_secrets

_DEFAULT_FILENAME = "vtus_backup.zip.b64"
_GIST_API_BASE = "https://api.github.com/gists"


def _get_gist_config() -> Tuple[str, str, str]:
    token = (
        config._get_secret("VTUS_BACKUP_GITHUB_TOKEN", "").strip()
        or config._get_secret("GITHUB_BACKUP_TOKEN", "").strip()
    )
    gist_id = (
        config._get_secret("VTUS_BACKUP_GIST_ID", "").strip()
        or config._get_secret("GITHUB_BACKUP_GIST_ID", "").strip()
    )
    filename = config._get_secret("VTUS_BACKUP_FILENAME", _DEFAULT_FILENAME).strip() or _DEFAULT_FILENAME
    return token, gist_id, filename


def is_cloud_sync_enabled() -> bool:
    token, gist_id, _ = _get_gist_config()
    return bool(token and gist_id)


def get_cloud_sync_status() -> Dict[str, Any]:
    token, gist_id, filename = _get_gist_config()
    return {
        "enabled": bool(token and gist_id),
        "has_token": bool(token),
        "has_gist_id": bool(gist_id),
        "filename": filename,
        "provider": "GitHub Private Gist",
    }


def _headers(token: str) -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def _safe_err(msg: str, token: str = "") -> str:
    secrets = list(config.all_configured_secrets())
    if token:
        secrets.append(token)
    return redact_secrets(str(msg or ""), secrets)


def push_backup_to_gist(
    data_dir: Path | None = None,
    *,
    timeout: float = 20.0,
) -> Dict[str, Any]:
    token, gist_id, filename = _get_gist_config()
    if not token or not gist_id:
        return {
            "ok": False,
            "error": "Chưa cấu hình VTUS_BACKUP_GITHUB_TOKEN và VTUS_BACKUP_GIST_ID trong Secrets.",
        }
    target_dir = data_dir or config.DATA_DIR
    try:
        raw_zip = shared_store.export_backup_zip(target_dir)
        encoded = base64.b64encode(raw_zip).decode("ascii")
        meta = f"VTUS AI backup {datetime.now().isoformat(timespec='seconds')} ({len(raw_zip)} bytes)"
        resp = requests.patch(
            f"{_GIST_API_BASE}/{gist_id}",
            headers=_headers(token),
            json={
                "description": meta,
                "files": {filename: {"content": encoded}},
            },
            timeout=timeout,
        )
        if resp.status_code >= 400:
            return {
                "ok": False,
                "error": _safe_err(f"GitHub Gist HTTP {resp.status_code}: {resp.text[:200]}", token),
            }
        return {
            "ok": True,
            "bytes": len(raw_zip),
            "filename": filename,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
    except Exception as exc:
        return {"ok": False, "error": _safe_err(f"Lỗi đồng bộ lên Gist: {exc}", token)}


def pull_backup_from_gist(
    data_dir: Path | None = None,
    *,
    timeout: float = 20.0,
) -> Dict[str, Any]:
    token, gist_id, filename = _get_gist_config()
    if not token or not gist_id:
        return {
            "ok": False,
            "error": "Chưa cấu hình VTUS_BACKUP_GITHUB_TOKEN và VTUS_BACKUP_GIST_ID trong Secrets.",
        }
    target_dir = data_dir or config.DATA_DIR
    try:
        resp = requests.get(
            f"{_GIST_API_BASE}/{gist_id}",
            headers=_headers(token),
            timeout=timeout,
        )
        if resp.status_code >= 400:
            return {
                "ok": False,
                "error": _safe_err(f"GitHub Gist HTTP {resp.status_code}: {resp.text[:200]}", token),
            }
        data = resp.json()
        files = data.get("files") or {}
        entry = files.get(filename)
        if not isinstance(entry, dict):
            return {"ok": False, "error": f"Không tìm thấy tệp '{filename}' trong Gist."}
        content = entry.get("content") or ""
        if entry.get("truncated") and entry.get("raw_url"):
            raw_resp = requests.get(entry["raw_url"], headers=_headers(token), timeout=timeout)
            if raw_resp.status_code >= 400:
                return {"ok": False, "error": f"Không tải được bản raw từ Gist (HTTP {raw_resp.status_code})."}
            content = raw_resp.text
        if not content.strip():
            return {"ok": False, "error": "Bản sao lưu trên Gist đang rỗng."}
        raw_zip = base64.b64decode(content.strip())
        res = shared_store.restore_backup_zip(raw_zip, target_dir)
        res["bytes"] = len(raw_zip)
        return res
    except Exception as exc:
        return {"ok": False, "error": _safe_err(f"Lỗi khôi phục từ Gist: {exc}", token)}
