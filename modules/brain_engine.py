from __future__ import annotations

"""
modules/brain_engine.py
Brain Engine — Bộ não điều phối trung tâm của VTUS AI.
Thực hiện chu trình 10 bước có kiểm soát:
1. Hiểu yêu cầu & phân loại ý định
2. Phân tích ngữ cảnh (hội thoại, tài liệu, bản thảo Word, media)
3. Lập kế hoạch thực hiện theo từng bước
4. Chọn mô hình tối ưu qua Model Router (không gọi thừa model cho tác vụ đơn giản)
5. Điều phối thực thi (Tra cứu web / Suy luận / Hội đồng AI / Tạo sản phẩm)
6. Kiểm tra chất lượng kết quả (Result Validator)
7. Phát hiện thiếu sót & phục hồi bằng phương án/model thay thế khi cần
"""

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Dict, List, Optional, Tuple

from modules import (
    agent_engine,
    brain,
    model_router,
    shared_store,
    unified_context,
    web_search,
)


@dataclass
class IntentAnalysis:
    task_type: str
    summary: str
    complexity_score: float
    recommended_mode: str
    needs_web: bool
    has_docs: bool
    has_media: bool
    is_word_mode: bool
    expects_complete_deliverable: bool
    expects_code: bool
    direct_urls: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PlanStep:
    step_id: str
    label: str
    detail: str = ""
    optional: bool = False


@dataclass
class ExecutionPlan:
    intent: IntentAnalysis
    steps: List[PlanStep]
    execution_strategy: str  # "fast_direct" | "standard" | "structured_deliverable" | "deep_verify" | "council"
    guidance_block: str = ""


@dataclass
class ValidationResult:
    ok: bool
    issues: List[str] = field(default_factory=list)
    repair_instruction: str = ""


_CODE_DELIVERABLE_RE = re.compile(
    r"(?:viết|tạo|xây dựng|code|lập trình|implement|fix|sửa lỗi).{0,40}"
    r"\b(?:hàm|function|class|script|module|api|endpoint|app|web|bot|sql|python|js|ts|html|css|component|test)\b",
    re.IGNORECASE,
)

_STUB_PHRASES = (
    "tôi không thể tạo file",
    "tôi không thể xuất file",
    "không thể trực tiếp tạo file word",
    "bạn có thể tự hoàn thiện phần còn lại",
    "tương tự như trên cho các phần còn lại",
)


def analyze_intent(
    raw_query: str,
    *,
    history: List[Dict[str, Any]] | None = None,
    has_docs: bool = False,
    media_parts: List[Dict[str, Any]] | None = None,
    is_word_mode: bool = False,
    will_search: bool = False,
) -> IntentAnalysis:
    q = (raw_query or "").strip()
    has_img = bool(
        media_parts and any(str(p.get("mime_type", "")).startswith("image/") for p in media_parts if isinstance(p, dict))
    )
    has_pdf = bool(
        media_parts and any(str(p.get("mime_type", "")) == "application/pdf" for p in media_parts if isinstance(p, dict))
    )
    cls = model_router.classify_task(
        q,
        has_media=bool(media_parts),
        has_image=has_img,
        has_pdf=has_pdf,
        has_docs=has_docs,
        is_word_request=is_word_mode,
    )
    direct_urls = web_search.extract_urls(q)
    expects_code = cls.task_type == "coding" or bool(_CODE_DELIVERABLE_RE.search(q))
    expects_deliverable = bool(
        is_word_mode
        or cls.task_type == "product_creation"
        or (expects_code and any(w in q.lower() for w in ("tạo", "viết", "xây dựng", "hoàn chỉnh", "đầy đủ")))
    )
    return IntentAnalysis(
        task_type=cls.task_type,
        summary=cls.summary,
        complexity_score=cls.complexity_score,
        recommended_mode=cls.recommended_mode,
        needs_web=bool(will_search or cls.needs_web or direct_urls),
        has_docs=has_docs,
        has_media=bool(media_parts),
        is_word_mode=is_word_mode,
        expects_complete_deliverable=expects_deliverable,
        expects_code=expects_code,
        direct_urls=direct_urls,
    )


def build_execution_plan(
    intent: IntentAnalysis,
    *,
    reasoning_mode: str,
    cross_verify: bool = False,
    will_search: bool = False,
) -> ExecutionPlan:
    steps: List[PlanStep] = [
        PlanStep(
            step_id="plan",
            label="Phân tích ý định & lập kế hoạch",
            detail=f"Nhiệm vụ: **{intent.summary}** (`{intent.task_type}` · độ phức tạp {intent.complexity_score:.2f})",
        )
    ]
    if will_search:
        steps.append(PlanStep(step_id="search", label="Tra cứu & kiểm chứng Internet"))
    if intent.has_docs:
        steps.append(PlanStep(step_id="docs", label="Đối chiếu ngữ cảnh tài liệu"))

    if reasoning_mode == "council" and not intent.has_media:
        strategy = "council"
        steps.append(PlanStep(step_id="council", label="Hội đồng AI giải độc lập"))
        steps.append(PlanStep(step_id="synth", label="Tổng hợp phương án tối ưu"))
    elif reasoning_mode == "deep" and cross_verify and not intent.has_media:
        strategy = "deep_verify"
        steps.append(PlanStep(step_id="draft", label="Phân tích & lập luận nháp"))
        steps.append(PlanStep(step_id="verify", label="Kiểm chứng chéo & hoàn thiện"))
    elif intent.expects_complete_deliverable:
        strategy = "structured_deliverable"
        steps.append(PlanStep(step_id="deliver", label="Xây dựng sản phẩm hoàn chỉnh"))
    elif reasoning_mode == "fast" and intent.complexity_score < 0.5:
        strategy = "fast_direct"
    else:
        strategy = "standard"

    guidance_parts: List[str] = []
    if intent.expects_complete_deliverable:
        guidance_parts.append(
            "Yêu cầu sản phẩm hoàn chỉnh: Trình bày đầy đủ nội dung thực tế, có cấu trúc rõ ràng, số liệu/ví dụ cụ thể hoặc mã nguồn chạy được; KHÔNG trả lời chung chung, KHÔNG bỏ dở bằng '...' hay nói người dùng tự viết tiếp."
        )
    if intent.expects_code and not intent.is_word_mode:
        guidance_parts.append(
            "Yêu cầu lập trình: Cung cấp code đầy đủ, rõ import, xử lý lỗi, giải thích ngắn gọn và hướng dẫn chạy/kiểm thử."
        )
    if intent.task_type == "deep_reasoning":
        guidance_parts.append(
            "Yêu cầu suy luận sâu: Tách rõ giả định, lập luận từng bước, kiểm tra trường hợp biên trước khi kết luận."
        )

    return ExecutionPlan(
        intent=intent,
        steps=steps,
        execution_strategy=strategy,
        guidance_block="\n".join(guidance_parts),
    )


def validate_response(
    response_text: str,
    intent: IntentAnalysis,
    *,
    has_search_sources: bool = False,
) -> ValidationResult:
    """Kiểm tra chất lượng câu trả lời trước khi trả cho người dùng."""
    txt = (response_text or "").strip()
    issues: List[str] = []

    if not txt:
        return ValidationResult(
            ok=False,
            issues=["Mô hình trả về nội dung rỗng."],
            repair_instruction="Hãy tạo câu trả lời đầy đủ, đi thẳng vào yêu cầu của người dùng.",
        )

    lower = txt.lower()
    if intent.is_word_mode:
        for phrase in _STUB_PHRASES:
            if phrase in lower:
                issues.append(f"Nội dung có dấu hiệu từ chối/viết dở dang ('{phrase}').")
                break
        if len(txt) < 180:
            issues.append("Nội dung tài liệu Word quá ngắn so với yêu cầu.")

    elif intent.expects_complete_deliverable and len(txt) < 160:
        issues.append("Sản phẩm đầu ra quá ngắn, chưa hoàn chỉnh.")

    if intent.expects_code and not intent.is_word_mode and "```" not in txt and len(txt) < 400:
        # Cho phép câu trả lời hỏi đáp ngắn về lý thuyết, chỉ bắt nếu có vẻ bị thiếu code
        if any(k in lower for k in ("code", "script", "hàm", "chương trình")):
            issues.append("Thiếu khối mã nguồn (code block) hoàn chỉnh.")

    if has_search_sources and len(txt) < 60:
        issues.append("Chưa tổng hợp đủ thông tin từ các nguồn đã tra cứu.")

    if not issues:
        return ValidationResult(ok=True)

    repair = (
        "Bản trả lời trước chưa đạt yêu cầu (" + "; ".join(issues) + "). "
        "Hãy viết lại HOÀN CHỈNH, chi tiết, đúng cấu trúc thực tế và tuyệt đối không viết tắt/bỏ dở."
    )
    return ValidationResult(ok=False, issues=issues, repair_instruction=repair)


def pick_recovery_model(failed_model: str, *, has_media: bool = False) -> Optional[str]:
    """Chọn model thay thế từ nhà cung cấp khác để phục hồi khi validation hoặc model chính thất bại."""
    failed_prov = (failed_model or "").split(":", 1)[0]
    candidates = [
        f"groq:{brain.GROQ_MODEL_1}",
        f"gemini:{brain.GEMINI_MODEL_1}",
        f"nvidia:{brain.NVIDIA_MODEL_2}",
        f"nvidia:{brain.NVIDIA_MODEL_3}",
        f"openrouter:{brain.OPENROUTER_FREE_AUTO}",
    ]
    if has_media:
        candidates = [f"gemini:{brain.GEMINI_MODEL_1}", f"openrouter:{brain.OPENROUTER_GEMMA_FREE}"]

    for cand in candidates:
        prov = cand.split(":", 1)[0]
        if cand != failed_model and prov != failed_prov and brain._KEYS.get(prov, lambda: False)():
            return cand
    for cand in candidates:
        prov = cand.split(":", 1)[0]
        if cand != failed_model and brain._KEYS.get(prov, lambda: False)():
            return cand
    return None


class UnifiedBrainEngine:
    """
    Bộ não trung tâm VTUS AI (Unified AI Brain):
    - Tập trung Unified Context từ Shared SQLite Store cho mọi model (Gemini, Groq, NVIDIA, OpenRouter)
    - Điều phối suy luận + công cụ Agent + kiểm tra kết quả + lưu lịch sử thống nhất.
    """

    def prepare_turn(
        self,
        *,
        raw_query: str,
        session_id: str = "",
        user_key: str = "default",
        fallback_history: Optional[List[Dict[str, Any]]] = None,
        legacy_memory_text: str = "",
        profile: Optional[Dict[str, str]] = None,
        doc_context: str = "",
        active_word_title: str = "",
        session_title: str = "",
        media_parts: Optional[List[Dict[str, Any]]] = None,
        is_word_mode: bool = False,
        will_search: bool = False,
        shared_db_path: Any = None,
        memory_db_path: Any = None,
        knowledge_db_path: Any = None,
    ) -> Tuple[unified_context.UnifiedContextPacket, IntentAnalysis, Dict[str, Any]]:
        ctx_packet = unified_context.assemble_unified_context(
            query=raw_query,
            session_id=session_id,
            user_key=user_key,
            fallback_history=fallback_history,
            legacy_memory_text=legacy_memory_text,
            profile=profile,
            doc_context=doc_context,
            active_word_title=active_word_title,
            session_title=session_title,
            shared_db_path=shared_db_path,
            memory_db_path=memory_db_path,
            knowledge_db_path=knowledge_db_path,
        )
        intent = analyze_intent(
            raw_query,
            history=ctx_packet.history_messages,
            has_docs=bool(ctx_packet.doc_context),
            media_parts=media_parts,
            is_word_mode=is_word_mode,
            will_search=will_search,
        )
        pre_actions = agent_engine.detect_agent_pre_actions(raw_query)
        return ctx_packet, intent, pre_actions


CENTRAL_BRAIN = UnifiedBrainEngine()
