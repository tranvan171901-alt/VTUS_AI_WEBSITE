from __future__ import annotations

"""
modules/assistants.py
Trợ lý con cá nhân (Personal Projects / Gems) của riêng người dùng VTUS AI.
- Mỗi trợ lý có prompt riêng, model mặc định, chế độ suy luận và chế độ tìm kiếm.
- Lưu trữ bền vững trong data/assistants/<user_key>.json.
"""

import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional
import uuid

from modules import config, storage

ASSISTANTS_DIR = config.DATA_DIR / "assistants"


def _builtin_assistants() -> List[Dict[str, Any]]:
    return [
        {
            "id": "default",
            "name": "VTUS Mặc định",
            "icon": ":material/smart_toy:",
            "description": "Trợ lý đa năng hàng ngày — cân bằng tốc độ và độ sâu.",
            "system_prompt": "",
            "default_model": "",
            "reasoning_mode": "",
            "search_mode": "",
            "is_custom": False,
        },
        {
            "id": "study_math",
            "name": "Học tập & Toán",
            "icon": ":material/functions:",
            "description": "Giải bài từng bước, kiểm chứng đáp án và diễn đạt dễ hiểu.",
            "system_prompt": (
                "Bạn là gia sư cá nhân tận tâm. Hãy giải thích từng bước rõ ràng, "
                "nêu công thức trước khi thay số, tự kiểm tra lại đáp án cuối cùng. "
                "Ưu tiên ký hiệu Unicode sạch khi không bắt buộc LaTeX."
            ),
            "default_model": "",
            "reasoning_mode": "balanced",
            "search_mode": "off",
            "is_custom": False,
        },
        {
            "id": "word_writer",
            "name": "Biên soạn Word",
            "icon": ":material/article:",
            "description": "Chuyên soạn báo cáo, đề án, kế hoạch chuẩn A4 để xuất .docx.",
            "system_prompt": (
                "Bạn là chuyên gia biên soạn văn bản và báo cáo chuyên nghiệp bằng tiếng Việt. "
                "Trình bày mạch lạc với tiêu đề rõ ràng (#, ##), bảng số liệu Markdown gọn gàng, "
                "danh sách đánh số 1. 2. 3. liền mạch, không viết văn mẫu sáo rỗng."
            ),
            "default_model": "",
            "reasoning_mode": "balanced",
            "search_mode": "auto",
            "is_custom": False,
        },
        {
            "id": "news_sports",
            "name": "Tin tức & Bóng đá",
            "icon": ":material/newspaper:",
            "description": "Ưu tiên cập nhật thời sự, biến động thị trường và lịch/tỷ số bóng đá.",
            "system_prompt": (
                "Ưu tiên thông tin mới nhất đã xác minh từ nguồn tìm kiếm. "
                "Luôn ghi rõ mốc thời gian sự kiện/ngày đăng (hoặc 'không rõ ngày phát hành'). "
                "Trình bày súc tích dạng gạch đầu dòng dễ quét nhanh."
            ),
            "default_model": "",
            "reasoning_mode": "balanced",
            "search_mode": "auto",
            "is_custom": False,
        },
        {
            "id": "coder",
            "name": "Lập trình viên",
            "icon": ":material/code:",
            "description": "Đưa code chạy ngay, giải thích ngắn gọn và nêu rõ cách kiểm thử.",
            "system_prompt": (
                "Bạn là kỹ sư phần mềm thực chiến. Ưu tiên đưa code hoàn chỉnh, sạch, "
                "có xử lý lỗi rõ ràng và hướng dẫn chạy ngắn gọn. Tránh lý thuyết dài dòng không cần thiết."
            ),
            "default_model": "",
            "reasoning_mode": "balanced",
            "search_mode": "off",
            "is_custom": False,
        },
    ]


def _file_for_user(user_key: str, base_dir: Path | None = None) -> Path:
    root = base_dir or ASSISTANTS_DIR
    root.mkdir(parents=True, exist_ok=True)
    u = storage._sanitize_user_key(user_key)
    return root / f"{u}.json"


def _load_custom(user_key: str, base_dir: Path | None = None) -> List[Dict[str, Any]]:
    path = _file_for_user(user_key, base_dir=base_dir)
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [r for r in raw if isinstance(r, dict) and r.get("id") and r.get("name")]
    except Exception:
        pass
    return []


def _save_custom(items: List[Dict[str, Any]], user_key: str, base_dir: Path | None = None) -> None:
    path = _file_for_user(user_key, base_dir=base_dir)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def list_assistants(user_key: str = "default", *, base_dir: Path | None = None) -> List[Dict[str, Any]]:
    customs = _load_custom(user_key, base_dir=base_dir)
    return [*_builtin_assistants(), *customs]


def get_assistant(
    assistant_id: str,
    user_key: str = "default",
    *,
    base_dir: Path | None = None,
) -> Dict[str, Any]:
    target = (assistant_id or "default").strip()
    all_items = list_assistants(user_key=user_key, base_dir=base_dir)
    for item in all_items:
        if item["id"] == target:
            return item
    return _builtin_assistants()[0]


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", (name or "").strip().lower()).strip("_")
    return s[:28] or f"ast_{uuid.uuid4().hex[:6]}"


def upsert_assistant(
    *,
    name: str,
    system_prompt: str,
    description: str = "",
    default_model: str = "",
    reasoning_mode: str = "",
    search_mode: str = "",
    icon: str = ":material/auto_awesome:",
    assistant_id: str = "",
    user_key: str = "default",
    base_dir: Path | None = None,
) -> Dict[str, Any]:
    clean_name = (name or "").strip()
    if not clean_name:
        raise ValueError("Tên trợ lý không được để trống.")
    builtin_ids = {a["id"] for a in _builtin_assistants()}
    aid = (assistant_id or "").strip()
    if not aid or aid in builtin_ids:
        aid = f"custom_{_slugify(clean_name)}_{uuid.uuid4().hex[:4]}"
    item = {
        "id": aid,
        "name": clean_name[:40],
        "icon": (icon or ":material/auto_awesome:").strip(),
        "description": (description or "").strip()[:160],
        "system_prompt": (system_prompt or "").strip()[:4000],
        "default_model": (default_model or "").strip(),
        "reasoning_mode": (reasoning_mode or "").strip(),
        "search_mode": (search_mode or "").strip(),
        "is_custom": True,
    }
    customs = _load_custom(user_key, base_dir=base_dir)
    replaced = False
    for idx, cur in enumerate(customs):
        if cur.get("id") == aid:
            customs[idx] = item
            replaced = True
            break
    if not replaced:
        customs.append(item)
    _save_custom(customs, user_key, base_dir=base_dir)
    return item


def delete_assistant(
    assistant_id: str,
    user_key: str = "default",
    *,
    base_dir: Path | None = None,
) -> bool:
    aid = (assistant_id or "").strip()
    customs = _load_custom(user_key, base_dir=base_dir)
    remaining = [c for c in customs if c.get("id") != aid]
    if len(remaining) == len(customs):
        return False
    _save_custom(remaining, user_key, base_dir=base_dir)
    return True
