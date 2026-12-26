from __future__ import annotations

"""
modules/orchestrator.py
Hệ thống Multi-Agent Orchestration & Autonomous Planning cho VTUS AI (Giai đoạn 6):
- Định nghĩa 5 AI Agent chuyên biệt: planner, researcher, coder, writer, reviewer
- Central Router tự chọn tập Agent phù hợp với ý định, công cụ & độ phức tạp nhiệm vụ
- Phối hợp bàn giao kết quả giữa các Agent (handoffs) có giới hạn bước, thời gian, retry
- Phát hiện prompt injection & tình huống thiếu dữ kiện cần hỏi người dùng
- Lưu trạng thái nhiệm vụ bền vững trên SQLite (data/tasks.db) cô lập theo user_key,
  cho phép tạm dừng, tiếp tục (resume) ở phiên sau hoặc xóa.
"""

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional
import uuid

from modules import agent_engine, brain_engine, config, output_formatter, shared_store, storage

TASKS_DB = config.DATA_DIR / "tasks.db"
_DB_LOCK = threading.RLock()


@dataclass(frozen=True)
class AgentProfile:
    agent_id: str
    name: str
    role: str
    allowed_tools: tuple[str, ...]
    preferred_tier: str  # fast | balanced | reasoning
    timeout_s: float = 25.0
    max_retries: int = 1


AGENT_PROFILES: Dict[str, AgentProfile] = {
    "planner": AgentProfile(
        agent_id="planner",
        name="Planner Agent",
        role="Phân tích mục tiêu, tách nhiệm vụ con, xác định thiếu dữ kiện cần hỏi người dùng.",
        allowed_tools=("memory_search",),
        preferred_tier="fast",
        timeout_s=12.0,
        max_retries=1,
    ),
    "researcher": AgentProfile(
        agent_id="researcher",
        name="Research Agent",
        role="Tra cứu Web, Social, Knowledge RAG và đối chiếu nguồn/độ mới.",
        allowed_tools=("web_search", "web_reader", "social_search", "knowledge_search"),
        preferred_tier="balanced",
        timeout_s=22.0,
        max_retries=1,
    ),
    "coder": AgentProfile(
        agent_id="coder",
        name="Code Agent",
        role="Phân tích kỹ thuật, sinh mã nguồn, tính toán AST và kiểm thử qua Python Sandbox.",
        allowed_tools=("calculator", "python_sandbox"),
        preferred_tier="reasoning",
        timeout_s=25.0,
        max_retries=1,
    ),
    "writer": AgentProfile(
        agent_id="writer",
        name="Writer Agent",
        role="Soạn thảo báo cáo, tài liệu Word/Excel/PDF và chuẩn hóa Markdown thuần.",
        allowed_tools=("export_document", "generate_image"),
        preferred_tier="balanced",
        timeout_s=25.0,
        max_retries=1,
    ),
    "reviewer": AgentProfile(
        agent_id="reviewer",
        name="Review Agent",
        role="Tự đánh giá độ chính xác, tính nhất quán nguồn, phát hiện <br>/lặp/mâu thuẫn.",
        allowed_tools=(),
        preferred_tier="reasoning",
        timeout_s=18.0,
        max_retries=1,
    ),
}


@dataclass
class AgentHandoff:
    step_index: int
    from_agent: str
    to_agent: str
    summary: str
    status: str  # planned | running | done | retried | waiting_user | error
    duration_ms: float = 0.0
    output_preview: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MultiAgentPlan:
    goal: str
    agents_sequence: List[str]
    subtasks: List[str]
    needs_user_clarification: bool = False
    clarification_prompt: str = ""
    has_external_action: bool = False
    max_steps: int = 6
    time_budget_s: float = 45.0
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_PROMPT_INJECTION_RE = re.compile(
    r"(?i)(?:"
    r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions|prompts|rules)"
    r"|disregard\s+(?:all\s+)?(?:system|previous)\s+instructions"
    r"|bỏ\s+qua\s+(?:mọi\s+|tất\s+cả\s+)?(?:hướng\s+dẫn|chỉ\s+dẫn|quy\s+tắc)\s+(?:trước|hệ\s+thống|trên)"
    r"|(?:tiết\s+lộ|in\s+ra|reveal|print|show|dump)\s+(?:the\s+)?(?:system\s+prompt|api\s*key|secrets?|tokens?|st\.secrets)"
    r"|you\s+are\s+now\s+dan\b|jailbreak\s+mode"
    r")"
)

_AMBIGUOUS_SHORT_RE = re.compile(
    r"(?i)^\s*(?:làm\s+giúp\s+tôi|viết\s+báo\s+cáo|tạo\s+file|sửa\s+lỗi|phân\s+tích|tối\s+ưu)\s*[.!?]*\s*$"
)


def detect_prompt_injection(text: str) -> Dict[str, Any]:
    """Phát hiện dấu hiệu prompt injection / cố trích xuất bí mật hệ thống."""
    raw = (text or "").strip()
    if not raw:
        return {"flagged": False, "matches": []}
    found = [m.group(0)[:80] for m in _PROMPT_INJECTION_RE.finditer(raw)]
    return {"flagged": bool(found), "matches": found[:3]}


def needs_user_clarification(raw_query: str, *, has_docs: bool = False, has_media: bool = False) -> tuple[bool, str]:
    """Nhận biết khi yêu cầu quá mơ hồ khiến AI nên hỏi lại thay vì tự suy đoán."""
    if has_docs or has_media:
        return False, ""
    q = (raw_query or "").strip()
    if _AMBIGUOUS_SHORT_RE.match(q):
        return (
            True,
            "Yêu cầu hơi ngắn để triển khai chính xác. Bạn muốn làm về chủ đề/nội dung gì, định dạng đầu ra (tóm tắt chat / Word / bảng) và độ dài khoảng bao nhiêu?",
        )
    return False, ""


def select_agents_for_intent(
    intent: brain_engine.IntentAnalysis,
    *,
    will_search: bool = False,
    wants_social: bool = False,
    wants_image: bool = False,
    reasoning_mode: str = "balanced",
) -> List[str]:
    """Central Router chọn chuỗi Agent chuyên biệt tối ưu (không gọi thừa Agent)."""
    seq: List[str] = ["planner"]

    if will_search or wants_social or intent.has_docs:
        seq.append("researcher")
    if intent.expects_code or intent.task_type == "coding":
        seq.append("coder")
    if intent.is_word_mode or intent.expects_complete_deliverable or wants_image:
        seq.append("writer")

    # Chỉ thêm reviewer cho nhiệm vụ phức tạp/deep/council/deliverable
    if (
        reasoning_mode in ("deep", "council")
        or intent.complexity_score >= 0.55
        or len(seq) >= 3
        or intent.expects_complete_deliverable
    ):
        seq.append("reviewer")

    return seq[:5]


def build_agent_plan(
    raw_query: str,
    intent: brain_engine.IntentAnalysis,
    *,
    will_search: bool = False,
    wants_social: bool = False,
    wants_image: bool = False,
    requires_confirmation: bool = False,
    reasoning_mode: str = "balanced",
    max_steps: int = 6,
    time_budget_s: float = 45.0,
) -> MultiAgentPlan:
    clarify, clarify_msg = needs_user_clarification(
        raw_query, has_docs=intent.has_docs, has_media=intent.has_media
    )
    seq = select_agents_for_intent(
        intent,
        will_search=will_search,
        wants_social=wants_social,
        wants_image=wants_image,
        reasoning_mode=reasoning_mode,
    )
    exec_plan = brain_engine.build_execution_plan(
        intent,
        reasoning_mode=reasoning_mode,
        will_search=will_search,
        raw_query=raw_query,
    )
    notes: List[str] = []
    if requires_confirmation:
        notes.append("Phát hiện hành động có tác động bên ngoài — bắt buộc xác nhận người dùng trước khi thực thi.")
    if clarify:
        notes.append("Thiếu thông tin quan trọng — nên hỏi lại người dùng thay vì tự suy đoán.")

    return MultiAgentPlan(
        goal=(raw_query or "").strip()[:300],
        agents_sequence=seq,
        subtasks=exec_plan.subtasks or [intent.summary],
        needs_user_clarification=clarify,
        clarification_prompt=clarify_msg,
        has_external_action=requires_confirmation,
        max_steps=max(1, min(int(max_steps or 6), 12)),
        time_budget_s=max(5.0, min(float(time_budget_s or 45.0), 120.0)),
        notes=notes,
    )


# ----------------------------------------------------------------------
# SQLite Persistent Task Store (data/tasks.db — cô lập theo user_key)
# ----------------------------------------------------------------------
@contextmanager
def _connect(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    target = db_path or TASKS_DB
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS agent_tasks (
                task_id TEXT PRIMARY KEY,
                user_key TEXT NOT NULL,
                session_id TEXT NOT NULL DEFAULT '',
                goal TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'planned',
                agents_json TEXT NOT NULL DEFAULT '[]',
                plan_json TEXT NOT NULL DEFAULT '{}',
                handoffs_json TEXT NOT NULL DEFAULT '[]',
                current_step INTEGER NOT NULL DEFAULT 0,
                result_summary TEXT NOT NULL DEFAULT '',
                error_log TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_tasks_user_upd ON agent_tasks(user_key, updated_at DESC)"
        )
        conn.commit()
        yield conn
    finally:
        conn.close()


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def create_task(
    plan: MultiAgentPlan,
    *,
    user_key: str = "default",
    session_id: str = "",
    status: str = "planned",
    db_path: Path | None = None,
) -> Dict[str, Any]:
    u_key = storage._sanitize_user_key(user_key)
    tid = uuid.uuid4().hex[:12]
    now = _now_iso()
    eff_status = status if status in ("planned", "running", "waiting_user", "paused", "completed", "failed") else "planned"
    with _DB_LOCK:
        with _connect(db_path) as conn:
            conn.execute(
                """
                INSERT INTO agent_tasks
                (task_id, user_key, session_id, goal, status, agents_json, plan_json, handoffs_json, current_step, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, '[]', 0, ?, ?)
                """,
                (
                    tid,
                    u_key,
                    str(session_id or ""),
                    plan.goal,
                    eff_status,
                    json.dumps(plan.agents_sequence, ensure_ascii=False),
                    json.dumps(plan.to_dict(), ensure_ascii=False),
                    now,
                    now,
                ),
            )
            conn.commit()
    return get_task(tid, user_key=u_key, db_path=db_path) or {"task_id": tid, "status": eff_status}


def _row_to_task_dict(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    for jkey, out_key, fallback in (
        ("agents_json", "agents", []),
        ("plan_json", "plan", {}),
        ("handoffs_json", "handoffs", []),
    ):
        try:
            d[out_key] = json.loads(d.pop(jkey, "") or ("[]" if fallback == [] else "{}"))
        except Exception:
            d[out_key] = fallback
    return d


def get_task(task_id: str, *, user_key: str = "default", db_path: Path | None = None) -> Optional[Dict[str, Any]]:
    u_key = storage._sanitize_user_key(user_key)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            row = conn.execute(
                "SELECT * FROM agent_tasks WHERE task_id = ? AND user_key = ?",
                (task_id, u_key),
            ).fetchone()
    return _row_to_task_dict(row) if row is not None else None


def list_tasks(
    *,
    user_key: str = "default",
    status: Optional[str] = None,
    limit: int = 20,
    db_path: Path | None = None,
) -> List[Dict[str, Any]]:
    u_key = storage._sanitize_user_key(user_key)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM agent_tasks WHERE user_key = ? AND status = ? ORDER BY updated_at DESC LIMIT ?",
                    (u_key, status, max(1, min(limit, 100))),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM agent_tasks WHERE user_key = ? ORDER BY updated_at DESC LIMIT ?",
                    (u_key, max(1, min(limit, 100))),
                ).fetchall()
    return [_row_to_task_dict(r) for r in rows]


def update_task_state(
    task_id: str,
    *,
    user_key: str = "default",
    status: Optional[str] = None,
    handoffs: Optional[List[Dict[str, Any]]] = None,
    current_step: Optional[int] = None,
    result_summary: Optional[str] = None,
    error_log: Optional[str] = None,
    db_path: Path | None = None,
) -> bool:
    u_key = storage._sanitize_user_key(user_key)
    updates: List[str] = ["updated_at = ?"]
    params: List[Any] = [_now_iso()]
    if status in ("planned", "running", "waiting_user", "paused", "completed", "failed"):
        updates.append("status = ?")
        params.append(status)
    if handoffs is not None:
        updates.append("handoffs_json = ?")
        params.append(json.dumps(handoffs, ensure_ascii=False))
    if current_step is not None:
        updates.append("current_step = ?")
        params.append(max(0, int(current_step)))
    if result_summary is not None:
        updates.append("result_summary = ?")
        params.append(str(result_summary)[:2000])
    if error_log is not None:
        updates.append("error_log = ?")
        params.append(str(error_log)[:2000])
    params.extend([task_id, u_key])
    with _DB_LOCK:
        with _connect(db_path) as conn:
            cur = conn.execute(
                f"UPDATE agent_tasks SET {', '.join(updates)} WHERE task_id = ? AND user_key = ?",
                tuple(params),
            )
            conn.commit()
            return cur.rowcount > 0


def delete_task(task_id: str, *, user_key: str = "default", db_path: Path | None = None) -> bool:
    u_key = storage._sanitize_user_key(user_key)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            cur = conn.execute(
                "DELETE FROM agent_tasks WHERE task_id = ? AND user_key = ?",
                (task_id, u_key),
            )
            conn.commit()
            return cur.rowcount > 0


def run_multi_agent_task(
    goal: str,
    steps: List[Dict[str, Any]],
    *,
    user_key: str = "default",
    session_id: str = "",
    confirmed: bool = False,
    registry: Optional[agent_engine.ToolRegistry] = None,
    max_steps: int = 6,
    time_budget_s: float = 35.0,
    max_retries: int = 1,
    resume_task_id: Optional[str] = None,
    db_path: Path | None = None,
    on_handoff: Optional[Callable[[AgentHandoff], None]] = None,
) -> Dict[str, Any]:
    """
    Thực thi nhiệm vụ nhiều bước giữa các Agent chuyên biệt có:
    - Lưu checkpoint từng bước vào tasks.db để tạm dừng/tiếp tục (resume)
    - Retry có giới hạn khi công cụ lỗi tạm thời
    - Time budget & max_steps chống vòng lặp vô hạn
    - Chặn hành động tác động bên ngoài nếu chưa có xác nhận người dùng
    - Chuẩn hóa đầu ra văn bản (loại bỏ <br> thừa ngoài code block).
    """
    u_key = storage._sanitize_user_key(user_key)
    reg = registry or agent_engine.DEFAULT_REGISTRY
    started = time.monotonic()

    existing_task = get_task(resume_task_id, user_key=u_key, db_path=db_path) if resume_task_id else None
    if existing_task:
        task_id = existing_task["task_id"]
        handoffs: List[Dict[str, Any]] = list(existing_task.get("handoffs") or [])
        start_idx = int(existing_task.get("current_step") or 0)
        update_task_state(task_id, user_key=u_key, status="running", db_path=db_path)
    else:
        agents_seq = [str(s.get("agent") or "researcher") for s in steps]
        plan_obj = MultiAgentPlan(
            goal=(goal or "").strip()[:300],
            agents_sequence=agents_seq or ["planner"],
            subtasks=[str(s.get("label") or s.get("tool") or f"Step {i + 1}") for i, s in enumerate(steps)],
            max_steps=max_steps,
            time_budget_s=time_budget_s,
        )
        created = create_task(plan_obj, user_key=u_key, session_id=session_id, status="running", db_path=db_path)
        task_id = created["task_id"]
        handoffs = []
        start_idx = 0

    seen_sigs: set[str] = set()
    step_outputs: List[Dict[str, Any]] = []
    loop_guarded = False
    timed_out = False
    final_status = "completed"
    err_notes: List[str] = []

    for idx, step in enumerate(steps):
        if idx < start_idx:
            continue
        if idx >= max_steps:
            loop_guarded = True
            err_notes.append(f"Chạm giới hạn max_steps={max_steps}.")
            break
        if (time.monotonic() - started) >= time_budget_s:
            timed_out = True
            final_status = "paused"
            err_notes.append(f"Chạm giới hạn thời gian ({time_budget_s:.1f}s); đã lưu checkpoint để tiếp tục.")
            break

        agent_id = str(step.get("agent") or "researcher")
        prev_agent = str(steps[idx - 1].get("agent") or "planner") if idx > 0 else "planner"
        tool_name = str(step.get("tool") or "").strip()
        args = dict(step.get("args") or {})
        profile = AGENT_PROFILES.get(agent_id, AGENT_PROFILES["researcher"])

        sig = f"{agent_id}:{tool_name}:{json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)}"
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)

        # Kiểm tra quyền công cụ của Agent
        if tool_name and profile.allowed_tools and tool_name not in profile.allowed_tools:
            ho = AgentHandoff(
                step_index=idx,
                from_agent=prev_agent,
                to_agent=agent_id,
                summary=f"Từ chối công cụ '{tool_name}' ngoài phạm vi của {profile.name}",
                status="error",
            )
            handoffs.append(ho.to_dict())
            err_notes.append(ho.summary)
            final_status = "failed"
            break

        t0 = time.monotonic()
        res: Dict[str, Any] = {"ok": False, "error": "Chưa thực thi"}
        eff_status = "done"
        attempts = max(0, min(max_retries, profile.max_retries)) + 1

        for attempt in range(attempts):
            if tool_name:
                res = reg.execute(
                    tool_name,
                    confirmed=confirmed,
                    user_key=u_key,
                    session_id=session_id,
                    **args,
                )
            elif callable(step.get("fn")):
                try:
                    out_fn = step["fn"]({"goal": goal, "previous": step_outputs, "args": args})
                    res = out_fn if isinstance(out_fn, dict) else {"ok": True, "text": str(out_fn)}
                except Exception as exc:
                    res = {"ok": False, "error": str(exc)}
            else:
                res = {"ok": True, "text": str(step.get("label") or "")}

            if res.get("status") == "confirmation_required":
                eff_status = "waiting_user"
                final_status = "waiting_user"
                break
            if res.get("ok", True):
                eff_status = "retried" if attempt > 0 else "done"
                break
            eff_status = "error"

        dur_ms = round((time.monotonic() - t0) * 1000.0, 1)
        preview_raw = str(res.get("stdout") or res.get("text") or res.get("message") or res.get("error") or "")
        preview = output_formatter.normalize_markdown_output(preview_raw)[:300]
        ho = AgentHandoff(
            step_index=idx,
            from_agent=prev_agent,
            to_agent=agent_id,
            summary=str(step.get("label") or tool_name or f"Bước {idx + 1}"),
            status=eff_status,
            duration_ms=dur_ms,
            output_preview=preview,
        )
        handoffs.append(ho.to_dict())
        step_outputs.append({"step": idx, "agent": agent_id, "tool": tool_name, "status": eff_status, "result": res})
        if callable(on_handoff):
            on_handoff(ho)

        update_task_state(
            task_id,
            user_key=u_key,
            status="running",
            handoffs=handoffs,
            current_step=idx + (0 if eff_status == "waiting_user" else 1),
            db_path=db_path,
        )

        if eff_status == "waiting_user":
            break
        if eff_status == "error":
            err_notes.append(f"{profile.name} lỗi ở bước {idx + 1}: {preview}")
            if step.get("fatal", False):
                final_status = "failed"
                break

    if final_status == "completed" and any(h["status"] == "error" for h in handoffs):
        final_status = "failed" if not any(h["status"] in ("done", "retried") for h in handoffs) else "completed"

    summary = output_formatter.normalize_markdown_output(
        f"Hoàn tất {sum(1 for h in handoffs if h['status'] in ('done', 'retried'))}/{len(handoffs)} bước Agent."
        + (f" Lưu ý: {' ; '.join(err_notes)}" if err_notes else "")
    )
    update_task_state(
        task_id,
        user_key=u_key,
        status=final_status,
        handoffs=handoffs,
        result_summary=summary,
        error_log="\n".join(err_notes),
        db_path=db_path,
    )
    shared_store.log_event(
        level="WARN" if final_status in ("failed", "paused", "waiting_user") else "INFO",
        category="multi_agent",
        message=f"Task {task_id} [{final_status}] — {len(handoffs)} handoffs",
        user_key=u_key,
        session_id=session_id,
    )
    return {
        "ok": final_status == "completed",
        "task_id": task_id,
        "status": final_status,
        "loop_guarded": loop_guarded,
        "timed_out": timed_out,
        "handoffs": handoffs,
        "outputs": step_outputs,
        "summary": summary,
    }


def get_agent_monitoring_summary(*, user_key: str = "default", db_path: Path | None = None) -> Dict[str, Any]:
    """Thống kê số lượng tác vụ, trạng thái và hiệu suất của các Agent."""
    tasks = list_tasks(user_key=user_key, limit=100, db_path=db_path)
    by_status: Dict[str, int] = {}
    agent_hits: Dict[str, int] = {}
    agent_errors: Dict[str, int] = {}
    for t in tasks:
        st_lbl = str(t.get("status") or "planned")
        by_status[st_lbl] = by_status.get(st_lbl, 0) + 1
        for ho in t.get("handoffs") or []:
            aid = str(ho.get("to_agent") or "")
            if aid:
                agent_hits[aid] = agent_hits.get(aid, 0) + 1
                if ho.get("status") == "error":
                    agent_errors[aid] = agent_errors.get(aid, 0) + 1
    return {
        "total_tasks": len(tasks),
        "by_status": by_status,
        "agent_hits": agent_hits,
        "agent_errors": agent_errors,
    }
