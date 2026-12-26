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

from collections import Counter
from dataclasses import asdict, dataclass, field
import re
from typing import Any, Dict, List, Optional, Tuple

from modules import (
    agent_engine,
    brain,
    learning_engine,
    model_router,
    output_formatter,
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
    subtasks: List[str] = field(default_factory=list)


@dataclass
class ValidationResult:
    ok: bool
    issues: List[str] = field(default_factory=list)
    repair_instruction: str = ""


@dataclass
class SelfEvalResult:
    """Kết quả tự đánh giá câu trả lời ở Giai đoạn 5."""

    ok: bool
    score: int
    issues: List[str] = field(default_factory=list)
    contradictions: List[str] = field(default_factory=list)
    missing_info_noted: bool = False
    repair_instruction: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)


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


_UNVERIFIED_URL_RE = re.compile(r"https?://[^\s)\]>]+", re.IGNORECASE)
_FAKE_SOURCE_SECTION_RE = re.compile(
    r"(?:^|\n)\s*\*{0,2}\s*nguồn\s+tham\s+khảo\b[:\s*]*",
    re.IGNORECASE,
)


def _decompose_subtasks(raw_query: str, intent: IntentAnalysis) -> List[str]:
    """Chia yêu cầu phức tạp thành danh sách nhiệm vụ con ngắn gọn."""
    q = (raw_query or "").strip()
    if not q:
        return []
    parts = [
        p.strip(" -•*\t\r\n")
        for p in re.split(r"(?:\n+|;\s*|\b(?:đồng thời|sau đó|và hãy)\b)", q, flags=re.IGNORECASE)
        if len(p.strip()) >= 8
    ]
    if len(parts) > 1:
        return parts[:5]
    subtasks: List[str] = []
    if intent.needs_web:
        subtasks.append("Thu thập và đối chiếu dữ liệu cập nhật từ nguồn đáng tin cậy")
    if intent.has_docs:
        subtasks.append("Trích xuất bằng chứng từ tài liệu/kho kiến thức đã tải lên")
    if intent.expects_code:
        subtasks.append("Thiết kế cấu trúc mã nguồn đầy đủ, xử lý lỗi và ví dụ kiểm thử")
    elif intent.expects_complete_deliverable:
        subtasks.append("Lập dàn ý và hoàn thiện sản phẩm đầu ra đầy đủ")
    if not subtasks:
        subtasks.append(f"Xử lý trực tiếp nhiệm vụ: {intent.summary}")
    return subtasks[:5]


def build_execution_plan(
    intent: IntentAnalysis,
    *,
    reasoning_mode: str,
    cross_verify: bool = False,
    will_search: bool = False,
    raw_query: str = "",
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
            "Yêu cầu suy luận sâu: Tách rõ giả định, lập luận từng bước, kiểm tra trường hợp biên và nêu rõ nếu thiếu dữ kiện trước khi kết luận."
        )

    subtasks = _decompose_subtasks(raw_query, intent)
    return ExecutionPlan(
        intent=intent,
        steps=steps,
        execution_strategy=strategy,
        guidance_block="\n".join(guidance_parts),
        subtasks=subtasks,
    )


def self_evaluate_response(
    response_text: str,
    intent: IntentAnalysis,
    *,
    raw_query: str = "",
    has_search_sources: bool = False,
    forbids_links: bool = False,
    memory_context: str = "",
) -> SelfEvalResult:
    """
    Tự đánh giá câu trả lời ở Giai đoạn 5:
    - Độ đầy đủ & tính hoàn chỉnh của sản phẩm
    - Chống lặp vô tận / loop nội dung
    - Phát hiện chèn nguồn/URL khi chưa chạy tìm kiếm hoặc khi người dùng cấm
    - Phát hiện mâu thuẫn đơn giản với ràng buộc/trí nhớ
    """
    txt = (response_text or "").strip()
    issues: List[str] = []
    contradictions: List[str] = []
    penalty = 0

    if not txt:
        return SelfEvalResult(
            ok=False,
            score=0,
            issues=["Mô hình trả về nội dung rỗng."],
            repair_instruction="Hãy tạo câu trả lời đầy đủ, đi thẳng vào yêu cầu của người dùng.",
            metrics={"length": 0},
        )

    lower = txt.lower()

    # 1. Tính đầy đủ theo loại nhiệm vụ
    if intent.is_word_mode:
        for phrase in _STUB_PHRASES:
            if phrase in lower:
                issues.append(f"Nội dung có dấu hiệu từ chối/viết dở dang ('{phrase}').")
                penalty += 35
                break
        if len(txt) < 180:
            issues.append("Nội dung tài liệu Word quá ngắn so với yêu cầu.")
            penalty += 30
    elif intent.expects_complete_deliverable and len(txt) < 160:
        issues.append("Sản phẩm đầu ra quá ngắn, chưa hoàn chỉnh.")
        penalty += 30

    if intent.expects_code and not intent.is_word_mode and "```" not in txt and len(txt) < 400:
        if any(k in lower for k in ("code", "script", "hàm", "chương trình")):
            issues.append("Thiếu khối mã nguồn (code block) hoàn chỉnh.")
            penalty += 30

    if has_search_sources and len(txt) < 60:
        issues.append("Chưa tổng hợp đủ thông tin từ các nguồn đã tra cứu.")
        penalty += 30

    # 2. Kiểm tra lặp câu / vòng lặp suy luận
    non_empty_lines = [ln.strip() for ln in txt.splitlines() if len(ln.strip()) >= 32]
    if non_empty_lines:
        most_common_line, repeat_count = Counter(non_empty_lines).most_common(1)[0]
        if repeat_count >= 4:
            issues.append(f"Phát hiện nội dung bị lặp lại {repeat_count} lần ('{most_common_line[:45]}...').")
            penalty += 35

    # 3. Kiểm tra tự bịa URL / mục Nguồn tham khảo khi không tra cứu hoặc người dùng không muốn link
    found_urls = _UNVERIFIED_URL_RE.findall(txt)
    if forbids_links and (found_urls or _FAKE_SOURCE_SECTION_RE.search(txt)):
        contradictions.append("Người dùng yêu cầu không chèn nguồn/link nhưng câu trả lời vẫn chứa liên kết.")
        penalty += 35
    elif not has_search_sources and not intent.direct_urls:
        if _FAKE_SOURCE_SECTION_RE.search(txt) or (not intent.expects_code and len(found_urls) >= 2):
            contradictions.append(
                "Chèn mục 'Nguồn tham khảo' hoặc URL ngoài dù chưa thực hiện tra cứu Internet cho lượt này."
            )
            penalty += 30

    # 4. Kiểm tra mâu thuẫn tên/thông tin với trí nhớ nếu có khai báo rõ
    mem_name = re.search(r"Tên người dùng\s*:\s*([^\n,;]+)", memory_context or "", re.IGNORECASE)
    if mem_name and "tên bạn là" in lower:
        expected_name = mem_name.group(1).strip().lower()
        if expected_name and expected_name not in lower:
            contradictions.append("Nhắc tên người dùng không khớp với trí nhớ đã lưu.")
            penalty += 25

    # 5. Phát hiện thẻ HTML <br> trần lọt ra ngoài code block
    if output_formatter.contains_raw_html_br(txt):
        issues.append("Phát hiện thẻ HTML `<br>` trần ngoài code block.")
        penalty += 20

    missing_info_noted = any(
        cue in lower
        for cue in (
            "chưa có thông tin",
            "chưa thể xác minh",
            "không chắc chắn",
            "thiếu dữ liệu",
            "bạn vui lòng cung cấp thêm",
        )
    )

    all_issues = issues + contradictions
    score = max(0, min(100, 100 - penalty))
    if not all_issues:
        return SelfEvalResult(
            ok=True,
            score=score,
            missing_info_noted=missing_info_noted,
            metrics={"length": len(txt), "url_count": len(found_urls)},
        )

    repair_parts = [
        "Bản trả lời trước chưa đạt kiểm tra chất lượng (" + "; ".join(all_issues) + ")."
    ]
    if forbids_links:
        repair_parts.append("Tuyệt đối KHÔNG chèn URL hay mục Nguồn tham khảo.")
    elif not has_search_sources and contradictions:
        repair_parts.append("Không chèn URL tự suy diễn hoặc mục Nguồn tham khảo khi chưa có tra cứu web.")
    repair_parts.append("Hãy sửa lại ngắn gọn, trung thực, mạch lạc và đầy đủ theo đúng yêu cầu.")
    return SelfEvalResult(
        ok=False,
        score=score,
        issues=issues,
        contradictions=contradictions,
        missing_info_noted=missing_info_noted,
        repair_instruction=" ".join(repair_parts),
        metrics={"length": len(txt), "url_count": len(found_urls)},
    )


def validate_response(
    response_text: str,
    intent: IntentAnalysis,
    *,
    has_search_sources: bool = False,
) -> ValidationResult:
    """Wrapper tương thích ngược cho self_evaluate_response."""
    ev = self_evaluate_response(
        response_text,
        intent,
        has_search_sources=has_search_sources,
    )
    return ValidationResult(
        ok=ev.ok,
        issues=ev.issues + ev.contradictions,
        repair_instruction=ev.repair_instruction,
    )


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
        try:
            learned_hints = learning_engine.get_approved_behavioral_hints(user_key=user_key)
        except Exception:
            learned_hints = ""
        if learned_hints:
            ctx_packet.working_notes = (
                (ctx_packet.working_notes + "\n\n" if ctx_packet.working_notes else "")
                + "[KINH NGHIỆM ĐÃ DUYỆT]\n"
                + learned_hints
            )
            pre_actions["learned_hints"] = learned_hints
        return ctx_packet, intent, pre_actions


CENTRAL_BRAIN = UnifiedBrainEngine()
