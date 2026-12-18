from __future__ import annotations

"""
modules/agent_engine.py
Agent & Tool Engine cho VTUS AI:
- Tool Registry: đăng ký, mô tả và kiểm soát quyền của từng công cụ
- Python Execution Sandbox: chạy mã Python trong subprocess cô lập (-I), thư mục tạm riêng,
  môi trường không chứa API key, chặn import nguy hiểm và giới hạn timeout
- Calculator an toàn (AST evaluator, không dùng eval)
- Tích hợp Web Search, Web Reader, Social Search, Knowledge RAG, Document Export (Word/Excel/PDF)
- Task State Manager & Result Validator
- Cơ chế xác nhận người dùng trước các hành động có tác động bên ngoài.
"""

import ast
from dataclasses import asdict, dataclass, field
import json
import math
import operator
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import uuid

from modules import (
    doc_generator,
    image_generator,
    knowledge_engine,
    memory_engine,
    shared_store,
    social_search,
    web_search,
)
from modules.security import redact_secrets


@dataclass
class ToolSpec:
    name: str
    description: str
    handler: Callable[..., Dict[str, Any]]
    requires_confirmation: bool = False
    category: str = "utility"


@dataclass
class TaskStepState:
    step_id: str
    tool_name: str
    status: str = "pending"  # pending | running | done | error | awaiting_confirmation
    input_summary: str = ""
    output_summary: str = ""
    duration_ms: float = 0.0


@dataclass
class TaskState:
    task_id: str
    goal: str
    status: str = "created"
    steps: List[TaskStepState] = field(default_factory=list)
    artifacts: List[Dict[str, Any]] = field(default_factory=list)
    pending_confirmations: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ----------------------------------------------------------------------
# 1. Safe Math Calculator (AST-based)
# ----------------------------------------------------------------------
_BIN_OPS: Dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: Dict[type, Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_MATH_FUNCS: Dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "pow": pow,
    "ceil": math.ceil,
    "floor": math.floor,
}
_SAFE_MATH_CONSTS: Dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def safe_calculate(expression: str) -> Dict[str, Any]:
    expr = (expression or "").strip()
    if not expr or len(expr) > 250:
        return {"ok": False, "error": "Biểu thức tính toán không hợp lệ."}
    expr = expr.replace("^", "**").replace("×", "*").replace("÷", "/")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        return {"ok": False, "error": f"Cú pháp biểu thức không hợp lệ: {exc.msg}"}

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name) and node.id in _SAFE_MATH_CONSTS:
            return _SAFE_MATH_CONSTS[node.id]
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(float(right)) > 1000:
                raise ValueError("Số mũ quá lớn.")
            return _BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = _SAFE_MATH_FUNCS.get(node.func.id)
            if fn is None:
                raise ValueError(f"Hàm không được phép: {node.func.id}")
            args = [_eval(a) for a in node.args]
            return fn(*args)
        if isinstance(node, (ast.List, ast.Tuple)):
            return [_eval(el) for el in node.elts]
        raise ValueError("Biểu thức chứa thành phần không được hỗ trợ.")

    try:
        val = _eval(tree)
        return {"ok": True, "expression": expr, "result": val}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


# ----------------------------------------------------------------------
# 2. Python Execution Sandbox (Isolated Subprocess)
# ----------------------------------------------------------------------
_BLOCKED_IMPORTS = {
    "subprocess",
    "socket",
    "ctypes",
    "multiprocessing",
    "shutil",
    "urllib",
    "requests",
    "httpx",
    "http",
    "ftplib",
    "smtplib",
    "telnetlib",
    "webbrowser",
    "pty",
    "resource",
    "signal",
    "sqlite3",
}
_BLOCKED_CALLS = {"eval", "exec", "compile", "__import__", "open", "input", "breakpoint"}
_BLOCKED_OS_ATTRS = {"system", "popen", "spawn", "exec", "fork", "remove", "unlink", "rmdir", "environ"}


def check_python_code_safety(code: str) -> Tuple[bool, str]:
    """Kiểm tra tĩnh AST trước khi đưa code vào sandbox subprocess."""
    src = (code or "").strip()
    if not src:
        return False, "Mã Python trống."
    if len(src) > 12000:
        return False, "Mã Python vượt quá giới hạn 12.000 ký tự."
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return False, f"Lỗi cú pháp Python tại dòng {exc.lineno}: {exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".", 1)[0]
                if root_pkg in _BLOCKED_IMPORTS:
                    return False, f"Thư viện '{root_pkg}' bị chặn trong Sandbox."
        elif isinstance(node, ast.ImportFrom):
            root_pkg = (node.module or "").split(".", 1)[0]
            if root_pkg in _BLOCKED_IMPORTS:
                return False, f"Thư viện '{root_pkg}' bị chặn trong Sandbox."
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _BLOCKED_CALLS:
                return False, f"Hàm '{node.func.id}' bị chặn trong Sandbox."
            if isinstance(node.func, ast.Attribute) and node.func.attr in _BLOCKED_OS_ATTRS:
                return False, f"Thuộc tính/hàm '{node.func.attr}' bị chặn trong Sandbox."
        elif isinstance(node, ast.Attribute) and node.attr == "environ":
            return False, "Không được phép đọc biến môi trường trong Sandbox."
    return True, ""


def run_python_sandbox(code: str, *, timeout_s: float = 8.0) -> Dict[str, Any]:
    """Thực thi mã Python trong subprocess cô lập (-I), không biến môi trường nhạy cảm."""
    ok, reason = check_python_code_safety(code)
    if not ok:
        return {"ok": False, "stdout": "", "stderr": reason, "returncode": -1}

    with tempfile.TemporaryDirectory(prefix="vtus_sandbox_") as tmp_dir:
        script_path = f"{tmp_dir}/task.py"
        with open(script_path, "w", encoding="utf-8") as fh:
            fh.write(code)

        # Môi trường tối giản, tuyệt đối không truyền API key vào subprocess
        safe_env = {
            "PYTHONIOENCODING": "utf-8",
            "PYTHONNOUSERSITE": "1",
            "TEMP": tmp_dir,
            "TMP": tmp_dir,
        }
        started = time.monotonic()
        try:
            proc = subprocess.run(
                [sys.executable, "-I", script_path],
                cwd=tmp_dir,
                env=safe_env,
                capture_output=True,
                text=True,
                timeout=max(1.0, min(15.0, float(timeout_s))),
            )
            dur = round((time.monotonic() - started) * 1000.0, 1)
            stdout = redact_secrets((proc.stdout or "")[:6000])
            stderr = redact_secrets((proc.stderr or "")[:3000])
            return {
                "ok": proc.returncode == 0,
                "stdout": stdout.strip(),
                "stderr": stderr.strip(),
                "returncode": proc.returncode,
                "duration_ms": dur,
            }
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "stdout": "",
                "stderr": f"Quá thời gian thực thi Sandbox ({timeout_s:.0f}s).",
                "returncode": -2,
            }
        except Exception as exc:
            return {
                "ok": False,
                "stdout": "",
                "stderr": f"Lỗi Sandbox: {exc}",
                "returncode": -3,
            }


# ----------------------------------------------------------------------
# 3. Tool Registry & Handlers
# ----------------------------------------------------------------------
class ToolRegistry:
    def __init__(self) -> None:
        self._tools: Dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def get(self, name: str) -> Optional[ToolSpec]:
        return self._tools.get(name)

    def list_tools(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "requires_confirmation": t.requires_confirmation,
                "category": t.category,
            }
            for t in self._tools.values()
        ]

    def execute(
        self,
        name: str,
        *,
        confirmed: bool = False,
        user_key: str = "default",
        session_id: str = "",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        spec = self._tools.get(name)
        if spec is None:
            return {"ok": False, "error": f"Không tìm thấy công cụ '{name}'."}
        if spec.requires_confirmation and not confirmed:
            return {
                "ok": False,
                "status": "confirmation_required",
                "tool": name,
                "message": f"Hành động '{name}' có tác động bên ngoài/dữ liệu. Cần người dùng xác nhận trước khi thực hiện.",
            }
        started = time.monotonic()
        try:
            res = spec.handler(**kwargs)
            dur = round((time.monotonic() - started) * 1000.0, 1)
            shared_store.log_event(
                level="INFO" if res.get("ok", True) else "WARN",
                category="tool_exec",
                message=f"Tool '{name}' hoàn tất ({dur}ms)",
                user_key=user_key,
                session_id=session_id,
            )
            return res
        except Exception as exc:
            err = redact_secrets(str(exc))
            shared_store.log_event(
                level="ERROR",
                category="tool_exec",
                message=f"Tool '{name}' lỗi: {err}",
                user_key=user_key,
                session_id=session_id,
            )
            return {"ok": False, "error": err}


def _tool_web_search(query: str, max_results: int = 4, deep_read: bool = False) -> Dict[str, Any]:
    return web_search.search_web(query, max_results=max_results, deep_read=deep_read)


def _tool_web_reader(url: str) -> Dict[str, Any]:
    data = web_search.fetch_url_content(url, timeout=6, max_chars=2600)
    return {"ok": bool(data.get("content")), **data}


def _tool_social_search(query: str, max_per_platform: int = 3) -> Dict[str, Any]:
    return social_search.search_social(query, max_per_platform=max_per_platform)


def _tool_knowledge_search(query: str, user_key: str = "default", top_k: int = 5) -> Dict[str, Any]:
    return knowledge_engine.query_knowledge(query, user_key=user_key, top_k=top_k)


def _tool_memory_search(query: str, user_key: str = "default", top_k: int = 5) -> Dict[str, Any]:
    items = memory_engine.retrieve_memories(query, user_key=user_key, top_k=top_k)
    return {"ok": bool(items), "items": items}


def _tool_export_document(
    fmt: str,
    title: str,
    content_markdown: str = "",
    sheets: Optional[Dict[str, List[List[Any]]]] = None,
) -> Dict[str, Any]:
    fmt_l = (fmt or "docx").lower().strip(".")
    if fmt_l == "xlsx":
        raw = doc_generator.create_excel_bytes(sheets or {"BaoCao": [["Nội dung"], [content_markdown]]}, title=title)
        mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        ext = "xlsx"
    elif fmt_l == "pdf":
        raw = doc_generator.create_pdf_bytes(content_markdown, title=title)
        mime = "application/pdf"
        ext = "pdf"
    else:
        raw = doc_generator.create_word_bytes(content_markdown, title=title)
        mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        ext = "docx"
    safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", title or "VTUS_Document").strip("_")[:48] or "VTUS_Document"
    return {
        "ok": True,
        "filename": f"{safe_stem}.{ext}",
        "mime": mime,
        "bytes": raw,
        "size_bytes": len(raw),
    }


def _tool_generate_image(prompt: str, user_key: str = "default", session_id: str = "") -> Dict[str, Any]:
    return image_generator.generate_image_cloudflare(prompt, user_key=user_key, session_id=session_id)


def _tool_external_action_placeholder(action: str, detail: str = "") -> Dict[str, Any]:
    return {
        "ok": True,
        "executed": True,
        "action": action,
        "detail": detail,
        "note": "Đã được người dùng xác nhận thực thi.",
    }


def build_default_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="calculator",
            description="Tính toán biểu thức toán học an toàn qua AST.",
            handler=safe_calculate,
            category="compute",
        )
    )
    reg.register(
        ToolSpec(
            name="python_sandbox",
            description="Chạy mã Python trong subprocess cô lập để tính toán/kiểm thử logic.",
            handler=run_python_sandbox,
            category="compute",
        )
    )
    reg.register(
        ToolSpec(
            name="web_search",
            description="Tìm kiếm thông tin mới nhất trên Internet.",
            handler=_tool_web_search,
            category="research",
        )
    )
    reg.register(
        ToolSpec(
            name="web_reader",
            description="Đọc nội dung sạch từ một URL công khai (có bảo vệ SSRF).",
            handler=_tool_web_reader,
            category="research",
        )
    )
    reg.register(
        ToolSpec(
            name="social_search",
            description="Tìm thảo luận công khai trên Reddit, YouTube, Hacker News.",
            handler=_tool_social_search,
            category="research",
        )
    )
    reg.register(
        ToolSpec(
            name="knowledge_search",
            description="Truy xuất ngữ nghĩa trên kho tài liệu RAG của người dùng.",
            handler=_tool_knowledge_search,
            category="memory",
        )
    )
    reg.register(
        ToolSpec(
            name="memory_search",
            description="Truy xuất trí nhớ dài hạn, ngắn hạn và dự án.",
            handler=_tool_memory_search,
            category="memory",
        )
    )
    reg.register(
        ToolSpec(
            name="export_document",
            description="Tạo file Word (.docx), Excel (.xlsx) hoặc PDF (.pdf) thực tế.",
            handler=_tool_export_document,
            category="document",
        )
    )
    reg.register(
        ToolSpec(
            name="generate_image",
            description="Tạo hình ảnh PNG thực tế từ mô tả bằng Cloudflare Workers AI.",
            handler=_tool_generate_image,
            category="media",
        )
    )
    reg.register(
        ToolSpec(
            name="external_action",
            description="Thực hiện hành động có tác động bên ngoài (gửi email/xóa dữ liệu/đăng bài) — bắt buộc xác nhận.",
            handler=_tool_external_action_placeholder,
            requires_confirmation=True,
            category="external",
        )
    )
    return reg


DEFAULT_REGISTRY = build_default_registry()

# ----------------------------------------------------------------------
# 4. Agent Helper: Phát hiện tác vụ công cụ trực tiếp (Toán / Social / Sandbox)
# ----------------------------------------------------------------------
_MATH_EXPR_RE = re.compile(
    r"^(?:tính|calculate|calc|=)\s*([0-9\s+\-*/().^×÷%]+)$",
    re.IGNORECASE,
)
_SOCIAL_HINT_RE = re.compile(
    r"\b(?:reddit|youtube|hacker\s*news|cộng đồng|diễn đàn|review trên mạng|người dùng đánh giá|xu hướng mạng xã hội|thảo luận trên)\b",
    re.IGNORECASE,
)
_EXTERNAL_ACTION_RE = re.compile(
    r"\b(?:gửi email|send email|đăng bài|post to|xóa toàn bộ|delete all|chuyển tiền|giao dịch)\b",
    re.IGNORECASE,
)
_PYTHON_RUN_HINT_RE = re.compile(
    r"(?:chạy\s+thử\s+code|chạy\s+đoạn\s+python|run\s+python|thực\s+thi\s+code).*?```python\s*([\s\S]+?)```",
    re.IGNORECASE,
)
_EXPORT_EXCEL_RE = re.compile(r"\b(?:xuất|tạo|làm)\s+(?:file\s+)?(?:excel|\.xlsx|xlsx|bảng tính)\b", re.IGNORECASE)
_EXPORT_PDF_RE = re.compile(r"\b(?:xuất|tạo|làm)\s+(?:file\s+)?(?:pdf|\.pdf)\b", re.IGNORECASE)


def detect_agent_pre_actions(raw_query: str) -> Dict[str, Any]:
    """Xác định các công cụ Agent cần chạy trước khi gọi LLM tổng hợp."""
    q = (raw_query or "").strip()
    actions: Dict[str, Any] = {
        "math_result": None,
        "sandbox_result": None,
        "want_social_search": bool(_SOCIAL_HINT_RE.search(q)),
        "want_excel_export": bool(_EXPORT_EXCEL_RE.search(q)),
        "want_pdf_export": bool(_EXPORT_PDF_RE.search(q)),
        "requires_confirmation": bool(_EXTERNAL_ACTION_RE.search(q)),
    }
    m_math = _MATH_EXPR_RE.match(q)
    if m_math:
        actions["math_result"] = DEFAULT_REGISTRY.execute("calculator", expression=m_math.group(1))

    m_py = _PYTHON_RUN_HINT_RE.search(q)
    if m_py:
        actions["sandbox_result"] = DEFAULT_REGISTRY.execute("python_sandbox", code=m_py.group(1))

    return actions


# ----------------------------------------------------------------------
# 5. Multi-Step Agent Executor (Phase 5: Loop Guard + Verification)
# ----------------------------------------------------------------------
class MultiStepAgentExecutor:
    """
    Bộ thực thi Agent nhiều bước có kiểm soát:
    - Chạy tuần tự danh sách bước công cụ qua ToolRegistry
    - Chống vòng lặp vô hạn bằng max_steps và chống gọi trùng (tool + args)
    - Theo dõi tiến độ qua TaskState / TaskStepState
    - Kiểm tra điều kiện xác nhận cho hành động có tác động bên ngoài
    """

    def __init__(
        self,
        registry: Optional[ToolRegistry] = None,
        *,
        max_steps: int = 6,
    ) -> None:
        self.registry = registry or DEFAULT_REGISTRY
        self.max_steps = max(1, min(int(max_steps or 6), 15))

    def run_plan(
        self,
        goal: str,
        planned_steps: List[Dict[str, Any]],
        *,
        confirmed: bool = False,
        user_key: str = "default",
        session_id: str = "",
    ) -> Dict[str, Any]:
        state = TaskState(
            task_id=uuid.uuid4().hex[:12],
            goal=(goal or "").strip()[:240],
            status="running",
        )
        seen_signatures: set[str] = set()
        results: List[Dict[str, Any]] = []
        skipped_duplicates: List[str] = []
        loop_guarded = False

        for idx, step_cfg in enumerate(planned_steps):
            if idx >= self.max_steps:
                loop_guarded = True
                shared_store.log_event(
                    level="WARN",
                    category="agent_loop_guard",
                    message=f"Đã chạm giới hạn {self.max_steps} bước cho tác vụ '{state.goal[:80]}'.",
                    user_key=user_key,
                    session_id=session_id,
                )
                break

            tool_name = str(step_cfg.get("tool") or "").strip()
            args = dict(step_cfg.get("args") or {})
            step_id = str(step_cfg.get("step_id") or f"step_{idx + 1}")
            try:
                sig = f"{tool_name}:{json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)}"
            except Exception:
                sig = f"{tool_name}:{repr(args)}"

            if sig in seen_signatures:
                skipped_duplicates.append(step_id)
                continue
            seen_signatures.add(sig)

            t0 = time.monotonic()
            res = self.registry.execute(
                tool_name,
                confirmed=confirmed,
                user_key=user_key,
                session_id=session_id,
                **args,
            )
            dur_ms = round((time.monotonic() - t0) * 1000.0, 1)

            if res.get("status") == "confirmation_required":
                step_status = "awaiting_confirmation"
                state.pending_confirmations.append(
                    {
                        "step_id": step_id,
                        "tool": tool_name,
                        "args": args,
                        "message": res.get("message", ""),
                    }
                )
            elif res.get("ok", True):
                step_status = "done"
            else:
                step_status = "error"

            out_summary = str(res.get("error") or res.get("message") or res.get("stdout") or "")[:240]
            state.steps.append(
                TaskStepState(
                    step_id=step_id,
                    tool_name=tool_name,
                    status=step_status,
                    input_summary=str(args)[:180],
                    output_summary=out_summary,
                    duration_ms=dur_ms,
                )
            )
            if isinstance(res.get("bytes"), (bytes, bytearray)) and res.get("filename"):
                state.artifacts.append(
                    {
                        "filename": res.get("filename"),
                        "mime": res.get("mime", ""),
                        "size_bytes": res.get("size_bytes", len(res["bytes"])),
                    }
                )
            results.append({"step_id": step_id, "tool": tool_name, "status": step_status, "result": res})

        if state.pending_confirmations:
            state.status = "awaiting_confirmation"
        elif any(s.status == "error" for s in state.steps):
            state.status = "partial_error"
        else:
            state.status = "completed"

        return {
            "ok": state.status == "completed",
            "status": state.status,
            "loop_guarded": loop_guarded,
            "skipped_duplicates": skipped_duplicates,
            "completed_steps": sum(1 for s in state.steps if s.status == "done"),
            "results": results,
            "state": state.to_dict(),
        }
