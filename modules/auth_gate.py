from __future__ import annotations

"""
modules/auth_gate.py
Khóa truy cập cá nhân cho VTUS AI (chỉ kích hoạt khi cấu hình secret).
- Đọc VTUS_ACCESS_PASSWORD / VTUS_ACCESS_PIN / VTUS_PASSWORD_HASH từ env hoặc st.secrets.
- So sánh hằng thời gian (hmac.compare_digest) trên mã băm SHA-256.
- Giới hạn số lần nhập sai liên tiếp (cooldown 30s sau 5 lần sai).
"""

import hashlib
import hmac
import time

from modules import config

_MAX_FAILED_ATTEMPTS = 5
_LOCKOUT_SECONDS = 30.0


def _sha256_hex(value: str) -> str:
    return hashlib.sha256((value or "").encode("utf-8")).hexdigest()


def _configured_hash() -> str:
    direct_hash = config._get_secret("VTUS_PASSWORD_HASH", "").strip().lower()
    if direct_hash and len(direct_hash) == 64:
        return direct_hash
    raw_pw = (
        config._get_secret("VTUS_ACCESS_PASSWORD", "").strip()
        or config._get_secret("VTUS_ACCESS_PIN", "").strip()
    )
    if raw_pw:
        return _sha256_hex(raw_pw)
    return ""


def is_auth_enabled() -> bool:
    return bool(_configured_hash())


def verify_password(candidate: str) -> bool:
    expected = _configured_hash()
    if not expected:
        return True
    given = (candidate or "").strip()
    if not given:
        return False
    return hmac.compare_digest(_sha256_hex(given), expected)


def lock_session() -> None:
    import streamlit as st

    st.session_state["vtus_auth_ok"] = False
    st.session_state.pop("vtus_auth_pw_input", None)


def render_auth_gate_if_needed() -> bool:
    """
    Trả về True nếu người dùng đã được phép truy cập.
    Nếu bật khóa và chưa đăng nhập: hiển thị màn hình mở khóa và gọi st.stop().
    """
    if not is_auth_enabled():
        return True

    import streamlit as st

    if st.session_state.get("vtus_auth_ok") is True:
        return True

    now = time.monotonic()
    lock_until = float(st.session_state.get("vtus_auth_lock_until", 0.0) or 0.0)
    remaining = max(0, int(round(lock_until - now)))

    _, center, _ = st.columns([0.28, 0.44, 0.28])
    with center:
        st.space("large")
        with st.container(border=True):
            st.markdown("## VTUS AI")
            st.caption("Không gian AI cá nhân đang được bảo vệ bằng mật khẩu truy cập.")
            if remaining > 0:
                st.warning(
                    f"Bạn đã nhập sai nhiều lần. Vui lòng thử lại sau {remaining} giây.",
                    icon=":material/lock_clock:",
                )
            with st.form("vtus_auth_unlock_form", border=False):
                pw = st.text_input(
                    "Mật khẩu / PIN truy cập",
                    type="password",
                    placeholder="Nhập mật khẩu cá nhân...",
                    key="vtus_auth_pw_input",
                    disabled=remaining > 0,
                )
                submitted = st.form_submit_button(
                    "Mở khóa VTUS AI",
                    type="primary",
                    icon=":material/lock_open:",
                    width="stretch",
                    disabled=remaining > 0,
                )
            if submitted:
                if verify_password(pw):
                    st.session_state["vtus_auth_ok"] = True
                    st.session_state["vtus_auth_fails"] = 0
                    st.session_state["vtus_auth_lock_until"] = 0.0
                    st.rerun()
                else:
                    fails = int(st.session_state.get("vtus_auth_fails", 0) or 0) + 1
                    st.session_state["vtus_auth_fails"] = fails
                    if fails >= _MAX_FAILED_ATTEMPTS:
                        st.session_state["vtus_auth_lock_until"] = time.monotonic() + _LOCKOUT_SECONDS
                        st.session_state["vtus_auth_fails"] = 0
                        st.error("Đã khóa tạm 30 giây do nhập sai 5 lần liên tiếp.")
                    else:
                        left = _MAX_FAILED_ATTEMPTS - fails
                        st.error(f"Mật khẩu chưa đúng (còn {left} lần thử trước khi khóa tạm).")
            st.caption(
                ":material/shield_lock: Xác thực so sánh mã băm SHA-256 cục bộ — mật khẩu không được ghi vào log."
            )
    st.stop()
    return False
