from __future__ import annotations

import ipaddress
import re
import socket
import urllib.parse
from typing import Iterable, Tuple

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"),
    re.compile(r"\bgsk_[0-9A-Za-z\-_]{20,}\b"),
    re.compile(r"\bnvapi-[0-9A-Za-z\-_]{20,}\b"),
    re.compile(r"\bsk-or-v1-[0-9A-Za-z\-_]{20,}\b"),
    re.compile(r"\bsk-[0-9A-Za-z\-_]{24,}\b"),
    re.compile(r"\btvly-[0-9A-Za-z\-_]{16,}\b"),
    re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9\-._~+/=]{12,}"),
    re.compile(r"(?i)(x-goog-api-key['\":=\s]+)[A-Za-z0-9\-_]{12,}"),
    re.compile(r"(?i)(api_key=)[^&\s'\"]+"),
)

_BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "ip6-localhost",
    "ip6-loopback",
    "metadata.google.internal",
    "metadata",
}


def redact_secrets(text: str, extra_secrets: Iterable[str] | None = None) -> str:
    """Ẩn API key hoặc token nhạy cảm khỏi thông báo lỗi và log."""
    out = str(text or "")
    if not out:
        return ""
    for secret in extra_secrets or ():
        s = (secret or "").strip()
        if len(s) >= 8 and s in out:
            masked = f"{s[:4]}***{s[-2:]}"
            out = out.replace(s, masked)
    for pat in _SECRET_PATTERNS:
        if pat.groups >= 1:
            out = pat.sub(r"\1***REDACTED***", out)
        else:
            out = pat.sub("***REDACTED***", out)
    return out


def _is_forbidden_ip(ip_str: str) -> bool:
    try:
        ip_obj = ipaddress.ip_address(ip_str.split("%", 1)[0])
    except ValueError:
        return True
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_outbound_url(url: str, resolve_dns: bool = True) -> Tuple[bool, str]:
    """
    Kiểm tra URL trước khi gọi HTTP ra ngoài để chống SSRF
    (chặn localhost, mạng nội bộ, link-local metadata 169.254.169.254, IPv6 ::1).
    """
    raw = (url or "").strip()
    if not raw:
        return False, "URL trống."
    try:
        parsed = urllib.parse.urlsplit(raw)
    except Exception:
        return False, "URL không hợp lệ."

    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        return False, f"Giao thức không được phép: {scheme or 'none'}"

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return False, "Thiếu tên miền đích."
    if host in _BLOCKED_HOSTNAMES or host.endswith((".local", ".internal", ".localhost")):
        return False, f"Tên miền nội bộ không được phép truy cập: {host}"

    # Chặn trực tiếp nếu host là địa chỉ IP
    try:
        ipaddress.ip_address(host.split("%", 1)[0])
        if _is_forbidden_ip(host):
            return False, f"Địa chỉ IP nội bộ/không công khai bị chặn: {host}"
        return True, ""
    except ValueError:
        pass

    if not resolve_dns:
        return True, ""

    try:
        port = parsed.port or (443 if scheme == "https" else 80)
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        if not infos:
            return False, f"Không phân giải được DNS cho {host}"
        for info in infos:
            addr = info[4][0]
            if _is_forbidden_ip(addr):
                return False, f"Tên miền {host} trỏ về IP nội bộ bị chặn ({addr})"
    except socket.gaierror:
        return False, f"Không phân giải được tên miền {host}"
    except Exception as exc:
        return False, f"Lỗi kiểm tra URL: {exc}"

    return True, ""
