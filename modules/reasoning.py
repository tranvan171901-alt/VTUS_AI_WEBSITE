from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import re
import threading
from typing import Any, Dict, Iterator, List, Tuple

from modules import agent_engine, brain, brain_engine, shared_store, social_search, web_search

REASONING_MODES: Dict[str, Dict[str, str]] = {
    "fast": {
        "label": "Nhanh",
        "effort": "low",
        "desc": "Trả lời tức thì, tối ưu tốc độ cho câu hỏi đơn giản.",
    },
    "balanced": {
        "label": "Cân bằng",
        "effort": "medium",
        "desc": "Suy luận vừa đủ kết hợp tìm kiếm tự động.",
    },
    "deep": {
        "label": "Suy luận sâu",
        "effort": "high",
        "desc": "Bật tư duy sâu tối đa và kiểm chứng logic chặt chẽ.",
    },
    "council": {
        "label": "Hội đồng AI",
        "effort": "high",
        "desc": "2 model miễn phí từ 2 nhà khác nhau giải độc lập rồi tổng hợp.",
    },
}

SEARCH_MODES: Dict[str, str] = {
    "auto": "Tự động",
    "always": "Luôn tìm",
    "deep_research": "Nghiên cứu sâu",
    "off": "Tắt",
}

_EXTENDED_WEB_RE = re.compile(
    r"so sánh|khác nhau|đánh giá|review|top \d+|tốt nhất|nên mua|cấu hình|thông số"
    r"|chứng khoán|cổ phiếu|vn-?index|crypto|bitcoin|eth|vàng|bất động sản"
    r"|ai là|là ai|ở đâu|khi nào|bao nhiêu|lịch sử|tiểu sử|luật|thông tư|nghị định"
    r"|lỗi|fix|docs|documentation|phiên bản|release|changelog|benchmark|bảng giá"
    r"|tra cứu|tìm kiếm trên mạng|search web|trên internet",
    re.IGNORECASE,
)

_FOLLOWUP_RE = re.compile(
    r"^(?:còn|thế còn|vậy|chi tiết hơn|nói rõ hơn|nguồn|link|dẫn chứng|tại sao lại|cập nhật|so với)\b",
    re.IGNORECASE,
)

_CASUAL_SHORT = {
    "ê", "hi", "hello", "chào", "xin chào", "alo", "ok", "oke", "ừ", "uh",
    "ờ", "hmm", "test", "cảm ơn", "thanks", "thank you", "tạm biệt", "bye",
}


def decide_search(
    raw_query: str,
    history: List[Dict[str, Any]] | None = None,
    search_mode: str = "auto",
    has_docs: bool = False,
) -> Tuple[bool, str]:
    """Quyết định có tra cứu Internet hay không và lý do ngắn."""
    mode = (search_mode or "auto").lower()
    if mode == "off":
        return False, ""
    cleaned = (raw_query or "").strip()
    if not cleaned:
        return False, ""
    if web_search.extract_urls(cleaned):
        return True, "Phát hiện URL trong câu hỏi"
    if mode in ("always", "deep_research"):
        return True, "Chế độ tìm kiếm chủ động"
    lower = cleaned.lower()
    if lower in _CASUAL_SHORT or len(cleaned) <= 3:
        return False, ""
    if has_docs and len(cleaned) < 80 and not brain.needs_web(cleaned):
        return False, ""
    if brain.needs_web(cleaned) or (len(cleaned) <= 500 and _EXTENDED_WEB_RE.search(cleaned)):
        return True, "Câu hỏi cần thông tin cập nhật/thực tế"
    # Kiểm tra câu hỏi nối tiếp từ lượt vừa có tìm kiếm web
    if history and len(cleaned) <= 140 and _FOLLOWUP_RE.search(cleaned):
        for prev in reversed(history[-3:]):
            if prev.get("role") == "assistant" and (prev.get("web_note") or prev.get("sources")):
                return True, "Câu hỏi nối tiếp từ kết quả tra cứu trước"
    return False, ""


def _parse_query_list(raw_text: str, fallback: str, max_queries: int) -> List[str]:
    if not raw_text:
        return [fallback]
    txt = raw_text.strip()
    # Thử parse JSON array
    m = re.search(r"\[[\s\S]*?\]", txt)
    if m:
        try:
            arr = json.loads(m.group(0))
            if isinstance(arr, list):
                cleaned = [str(x).strip(" \"'-•") for x in arr if str(x).strip()]
                if cleaned:
                    return cleaned[:max_queries]
        except Exception:
            pass
    # Fallback theo dòng
    lines = []
    for line in txt.splitlines():
        item = re.sub(r"^\s*(?:\d+[\.\)]|[-•*])\s*", "", line).strip(" \"'`")
        if item and len(item) >= 3:
            lines.append(item)
    return lines[:max_queries] if lines else [fallback]


def rewrite_search_queries(
    raw_query: str,
    history: List[Dict[str, Any]] | None = None,
    deep_research: bool = False,
) -> List[str]:
    """Tạo 1-3 truy vấn tìm kiếm tối ưu từ câu hỏi và ngữ cảnh gần nhất."""
    q = (raw_query or "").strip()
    if not q:
        return []
    urls = web_search.extract_urls(q)
    # Nếu chỉ là 1 URL thuần, giữ nguyên để web_search đọc trực tiếp
    if urls and not re.sub(r"https?://\S+", "", q).strip():
        return [q]

    need_llm_rewrite = (
        deep_research
        or len(q) > 110
        or bool(_FOLLOWUP_RE.search(q))
        or "so sánh" in q.lower()
        or " vs " in q.lower()
    )
    if not need_llm_rewrite:
        return [q]

    hist_snippets: List[str] = []
    for m in (history or [])[-4:]:
        role = "Người dùng" if m.get("role") == "user" else "AI"
        content = str(m.get("content") or "").strip()[:300]
        if content:
            hist_snippets.append(f"{role}: {content}")
    hist_ctx = "\n".join(hist_snippets)

    target_count = 3 if deep_research else 2
    sys_prompt = (
        "Bạn là bộ tối ưu từ khóa tìm kiếm web. "
        "Hãy chuyển câu hỏi của người dùng thành danh sách ngắn các truy vấn tìm kiếm súc tích, "
        "chính xác để tra Google/Tavily. "
        f"Trả về DUY NHẤT một JSON array gồm tối đa {target_count} chuỗi ngắn (không giải thích thêm)."
    )
    user_p = (
        (f"Ngữ cảnh hội thoại gần đây:\n{hist_ctx}\n\n" if hist_ctx else "")
        + f"Câu hỏi hiện tại: {q}\n\n"
        "Lưu ý: Nếu câu hỏi về kỹ thuật/lập trình/AI quốc tế, có thể kèm 1 truy vấn tiếng Anh và 1 truy vấn tiếng Việt."
    )
    raw = brain.call_fast_json_or_text(user_p, system_instruction=sys_prompt, temperature=0.1, max_tokens=220)
    return _parse_query_list(raw, fallback=q, max_queries=target_count)


def _pick_distinct_council_models(primary_target: str) -> List[str]:
    """Chọn 2 model mạnh từ 2 nhà cung cấp khác nhau (ưu tiên Groq 120B + Gemini + NVIDIA + OpenRouter)."""
    pool: List[str] = []
    norm = brain._normalize_model_target(primary_target)
    candidates = [
        norm if norm != brain.AUTO_MODEL_ID else f"groq:{brain.GROQ_MODEL_1}",
        f"gemini:{brain.GEMINI_MODEL_1}",
        f"groq:{brain.GROQ_MODEL_1}",
        f"nvidia:{brain.NVIDIA_MODEL_2}",
        f"nvidia:{brain.NVIDIA_MODEL_3}",
        f"openrouter:{brain.OPENROUTER_FREE_AUTO}",
        f"groq:{brain.GROQ_MODEL_2}",
    ]
    seen_providers: set[str] = set()
    for c in candidates:
        prov = c.split(":", 1)[0]
        if prov in seen_providers:
            continue
        if brain._KEYS.get(prov, lambda: False)():
            seen_providers.add(prov)
            pool.append(c)
        if len(pool) >= 2:
            break
    return pool


def _pick_verifier_model(draft_model: str) -> str | None:
    """Chọn model ở nhà cung cấp KHÁC để kiểm chứng chéo bản nháp."""
    draft_prov = draft_model.split(":", 1)[0]
    preferred = [
        f"gemini:{brain.GEMINI_MODEL_1}",
        f"groq:{brain.GROQ_MODEL_1}",
        f"nvidia:{brain.NVIDIA_MODEL_2}",
        f"openrouter:{brain.OPENROUTER_FREE_AUTO}",
    ]
    for c in preferred:
        prov = c.split(":", 1)[0]
        if prov != draft_prov and brain._KEYS.get(prov, lambda: False)():
            return c
    return None


def run_reasoning_pipeline(
    effective_prompt: str,
    raw_user_query: str,
    selected_model: str,
    history_slice: List[Dict[str, Any]],
    long_term_memory: str = "",
    persona_instruction: str = "",
    doc_context: str = "",
    media_parts: List[Dict[str, Any]] | None = None,
    temperature: float = 0.7,
    reasoning_mode: str = "balanced",
    search_mode: str = "auto",
    cross_verify: bool = False,
    stop_event: threading.Event | None = None,
    is_word_mode: bool = False,
    active_word_context: str = "",
    session_id: str = "",
    user_key: str = "default",
    active_word_title: str = "",
    session_title: str = "",
    shared_db_path: Any = None,
    memory_db_path: Any = None,
    knowledge_db_path: Any = None,
) -> Iterator[Tuple[str, Any]]:
    """
    Điều phối pipeline Tìm kiếm + Suy luận của VTUS AI.
    Yield các sự kiện:
    - ("step_start", step_id, label)
    - ("step_done", step_id, label, detail)
    - ("note", web_note)
    - ("sources", sources)
    - ("thought", chunk)
    - ("chunk", chunk)
    - ("meta", dict)
    """
    mode = reasoning_mode if reasoning_mode in REASONING_MODES else "balanced"
    s_mode = search_mode if search_mode in SEARCH_MODES else "auto"
    effort = REASONING_MODES[mode]["effort"]
    deep_research = s_mode == "deep_research"
    has_media = bool(media_parts)

    def _stopped() -> bool:
        return bool(stop_event is not None and stop_event.is_set())

    # 1) Tìm kiếm thông tin (nếu cần)
    search_context = ""
    search_sources: List[Dict[str, str]] = []
    queries_used: List[str] = []
    web_note = ""

    # 0) Hợp nhất ngữ cảnh thống nhất (Shared SQLite History + Memory + RAG)
    eff_history = list(history_slice or [])
    eff_memory = long_term_memory
    eff_persona = persona_instruction
    eff_doc_ctx = doc_context
    continuity_note = ""

    will_search, search_reason = decide_search(
        raw_user_query,
        history=eff_history,
        search_mode=s_mode,
        has_docs=bool(eff_doc_ctx or "=== " in effective_prompt),
    )

    if session_id:
        ctx_packet, intent, pre_actions = brain_engine.CENTRAL_BRAIN.prepare_turn(
            raw_query=raw_user_query,
            session_id=session_id,
            user_key=user_key,
            fallback_history=eff_history,
            legacy_memory_text=long_term_memory,
            doc_context=doc_context,
            active_word_title=active_word_title,
            session_title=session_title,
            media_parts=media_parts,
            is_word_mode=is_word_mode,
            will_search=will_search,
            shared_db_path=shared_db_path,
            memory_db_path=memory_db_path,
            knowledge_db_path=knowledge_db_path,
        )
        if ctx_packet.history_messages:
            eff_history = ctx_packet.history_messages
        if ctx_packet.memory_context:
            eff_memory = ctx_packet.memory_context
        if ctx_packet.persona_instruction and not eff_persona:
            eff_persona = ctx_packet.persona_instruction
        if ctx_packet.doc_context and not eff_doc_ctx:
            eff_doc_ctx = ctx_packet.doc_context
        continuity_note = ctx_packet.continuity_note
    else:
        has_docs_attached = bool(eff_doc_ctx or "=== " in effective_prompt)
        intent = brain_engine.analyze_intent(
            raw_user_query,
            history=eff_history,
            has_docs=has_docs_attached,
            media_parts=media_parts,
            is_word_mode=is_word_mode,
            will_search=will_search,
        )
        pre_actions = agent_engine.detect_agent_pre_actions(raw_user_query)

    # Cập nhật lại quyết định tìm kiếm nếu lịch sử SQLite vừa nạp thêm có web_note/sources
    if not will_search and eff_history:
        will_search, search_reason = decide_search(
            raw_user_query,
            history=eff_history,
            search_mode=s_mode,
            has_docs=bool(eff_doc_ctx or "=== " in effective_prompt),
        )

    plan = brain_engine.build_execution_plan(
        intent,
        reasoning_mode=mode,
        cross_verify=cross_verify,
        will_search=will_search,
    )

    if mode in ("deep", "council") or intent.complexity_score >= 0.5 or will_search or pre_actions.get("want_social_search"):
        plan_step = plan.steps[0]
        yield ("step_done", "plan", plan_step.label, plan_step.detail)

    if eff_doc_ctx and eff_doc_ctx.strip():
        citations = [
            ln.strip()
            for ln in eff_doc_ctx.splitlines()
            if ln.strip().startswith("[Tài liệu:") or ln.strip().startswith("[")
        ][:5]
        doc_detail = "\n".join(f"- {c}" for c in citations) if citations else "Đã nạp ngữ cảnh từ kho tài liệu."
        yield ("step_done", "docs", "Đã truy xuất ngữ cảnh tài liệu (RAG)", doc_detail)

    # 1.5) Thực thi công cụ Agent tiền xử lý (Calculator / Python Sandbox / Social Search)
    tool_context_parts: List[str] = []
    if pre_actions.get("math_result"):
        m_res = pre_actions["math_result"]
        if m_res.get("ok"):
            tool_context_parts.append(f"[Calculator] {m_res['expression']} = {m_res['result']}")
            yield ("step_done", "calc", "Đã tính toán chính xác bằng Calculator", f"`{m_res['expression']} = {m_res['result']}`")

    if pre_actions.get("sandbox_result"):
        sb = pre_actions["sandbox_result"]
        if sb.get("ok"):
            tool_context_parts.append(f"[Python Sandbox Output]\n{sb.get('stdout') or '(không có output)'}")
            yield ("step_done", "sandbox", "Đã chạy thử mã trong Python Sandbox", f"```text\n{sb.get('stdout') or '(trống)'}\n```")
        else:
            tool_context_parts.append(f"[Python Sandbox Error]\n{sb.get('stderr')}")
            yield ("step_done", "sandbox", "Python Sandbox báo lỗi/chặn an toàn", str(sb.get("stderr") or ""))

    if pre_actions.get("requires_confirmation"):
        tool_context_parts.append(
            "[Cảnh báo an toàn hành động] Người dùng đang nhắc tới hành động có tác động bên ngoài "
            "(gửi email/đăng bài/xóa dữ liệu/giao dịch). KHÔNG tự ý khẳng định đã thực hiện; "
            "hãy yêu cầu người dùng xác nhận rõ ràng trước khi tiến hành."
        )

    direct_urls = web_search.extract_urls(raw_user_query)
    has_search_api = bool(
        brain._get_secret("TAVILY_API_KEY")
        or brain._get_secret("LANGSEARCH_API_KEY")
        or brain._get_secret("SERPAPI_KEY")
    )
    norm_selected = brain._normalize_model_target(selected_model)
    prefer_native_gemini_grounding = (
        will_search
        and not direct_urls
        and not deep_research
        and mode not in ("council",)
        and not has_search_api
        and brain._KEYS["gemini"]()
        and (norm_selected.startswith("gemini:") or (norm_selected == brain.AUTO_MODEL_ID and brain.PREFER_GEMINI_GOOGLE_SEARCH))
    )

    if will_search and prefer_native_gemini_grounding:
        web_note = "Dùng Google Search Grounding trực tiếp từ Gemini"
        yield ("note", web_note)
    elif will_search:
        step_label = "Nghiên cứu & đọc sâu nguồn Internet" if deep_research else "Tìm kiếm dữ liệu Internet"
        yield ("step_start", "search", step_label)

        queries_used = rewrite_search_queries(
            raw_user_query,
            history=eff_history,
            deep_research=deep_research,
        )
        if _stopped():
            return

        res = web_search.search_web(
            raw_user_query,
            max_results=6 if deep_research else 4,
            deep_read=deep_research or mode == "deep",
            queries=queries_used,
        )
        if res.get("ok"):
            search_context = str(res.get("context_text") or "").strip()
            search_sources = [s for s in (res.get("results") or []) if isinstance(s, dict)]
            web_note = (
                f"Đã tổng hợp {len(search_sources)} nguồn Internet"
                + (f" ({len(queries_used)} truy vấn)" if len(queries_used) > 1 else "")
            )
            detail_lines = [f"**Lý do:** {search_reason}"]
            if queries_used:
                detail_lines.append("**Truy vấn:** " + " · ".join(f"`{q}`" for q in queries_used))
            for idx, src in enumerate(search_sources[:5], start=1):
                title = src.get("title") or "Nguồn"
                url = src.get("url") or ""
                detail_lines.append(f"{idx}. [{title}]({url})" if url else f"{idx}. {title}")
            yield ("step_done", "search", f"Đã tra cứu {len(search_sources)} nguồn web", "\n\n".join(detail_lines))
        else:
            err = str(res.get("error") or "Không có kết quả").strip()
            web_note = f"Tra cứu web chưa có kết quả ({err})"
            yield ("step_done", "search", "Tra cứu web không có kết quả", err)

        if web_note:
            yield ("note", web_note)
        if search_sources:
            yield ("sources", search_sources)
        if _stopped():
            return

    if pre_actions.get("want_social_search") and not _stopped():
        yield ("step_start", "social", "Tìm thảo luận công khai (Reddit / YouTube / HN)")
        soc_res = social_search.search_social(raw_user_query, max_per_platform=2)
        if soc_res.get("ok"):
            tool_context_parts.append(str(soc_res.get("context_text") or ""))
            soc_items = soc_res.get("results") or []
            soc_detail = "\n".join(
                f"- [{it.get('platform')}] [{it.get('title')}]({it.get('url')})"
                for it in soc_items[:5]
                if it.get("url")
            )
            yield ("step_done", "social", f"Đã tổng hợp {len(soc_items)} thảo luận cộng đồng", soc_detail)
            for it in soc_items[:4]:
                if it.get("url") and not any(s.get("url") == it["url"] for s in search_sources):
                    search_sources.append({"title": f"[{it.get('platform')}] {it.get('title')}", "url": it["url"]})
            if search_sources:
                yield ("sources", search_sources)
        else:
            yield ("step_done", "social", "Không có thêm kết quả cộng đồng", str(soc_res.get("error") or ""))

    base_parts: List[str] = []
    if continuity_note:
        base_parts.append(continuity_note)
    if plan.guidance_block:
        base_parts.append(plan.guidance_block)
    if tool_context_parts:
        base_parts.append("Kết quả thực thi từ các công cụ Agent:\n" + "\n\n".join(tool_context_parts))
    if active_word_context and active_word_context.strip():
        base_parts.append(
            "Người dùng đang mở một bản thảo tài liệu Word ở khung bên phải:\n"
            f"```markdown\n{active_word_context.strip()[:12000]}\n```\n"
            "Nếu người dùng yêu cầu sửa, bổ sung, viết lại hoặc định dạng tài liệu này, "
            "hãy trả về TOÀN BỘ nội dung tài liệu Word hoàn chỉnh sau khi chỉnh sửa bằng Markdown chuẩn."
        )
    base_inst = "\n\n".join(base_parts)

    system_prompt = brain.build_system_instruction(
        base_instruction=base_inst,
        long_term_memory=eff_memory,
        search_context=search_context,
        persona_instruction=eff_persona,
        reasoning_mode=mode,
        doc_context=eff_doc_ctx,
    )

    # Dùng history_slice thống nhất từ Shared Store cho mọi nhánh bên dưới
    history_slice = eff_history

    # 2) Điều phối suy luận theo chế độ
    # Nếu có ảnh/PDF scan -> chỉ Gemini xử lý multimodal nên chạy đường chuẩn với reasoning_effort=high
    if mode == "council" and not has_media:
        council_models = _pick_distinct_council_models(selected_model)
        if len(council_models) >= 2:
            yield ("step_start", "council", f"Hội đồng AI ({len(council_models)} model đang giải độc lập)")
            drafts: Dict[str, str] = {}

            def _run_member(target: str) -> Tuple[str, str]:
                ans, used = brain.generate_reply_with_meta(
                    prompt=effective_prompt,
                    history=history_slice,
                    model_name=target,
                    system_instruction=system_prompt,
                    temperature=min(temperature, 0.5),
                    reasoning_effort="high",
                    max_tokens=4096,
                )
                return used, ans

            with ThreadPoolExecutor(max_workers=len(council_models)) as pool:
                futs = [pool.submit(_run_member, m) for m in council_models]
                for fut in as_completed(futs):
                    if _stopped():
                        return
                    try:
                        used_m, ans_txt = fut.result()
                        if ans_txt.strip():
                            drafts[used_m] = ans_txt.strip()
                    except Exception:
                        continue

            if len(drafts) >= 2:
                summary_md = "\n\n".join(
                    f"### {brain.format_target_label(m)}\n{txt[:1200]}{'...' if len(txt) > 1200 else ''}"
                    for m, txt in drafts.items()
                )
                yield ("step_done", "council", f"Đã nhận {len(drafts)} góc nhìn độc lập", summary_md)
                yield ("step_start", "synth", "Tổng hợp & đối chiếu câu trả lời tốt nhất")

                drafts_block = "\n\n====================\n\n".join(
                    f"[Phương án từ {brain.format_target_label(m)}]\n{txt}"
                    for m, txt in drafts.items()
                )
                word_extra = (
                    "\n4. Vì đây là tài liệu Word, hãy giữ cấu trúc Markdown chuẩn (# Tiêu đề, ## Mục lớn, bảng biểu, gạch đầu dòng) hoàn chỉnh để xuất thẳng sang .docx, không thêm lời chào thừa."
                    if is_word_mode
                    else ""
                )
                synth_prompt = (
                    f"Câu hỏi gốc của người dùng:\n{effective_prompt}\n\n"
                    f"Dưới đây là {len(drafts)} phân tích độc lập từ các mô hình AI khác nhau:\n\n"
                    f"{drafts_block}\n\n"
                    "Nhiệm vụ của bạn:\n"
                    "1. Đối chiếu các phương án trên, loại bỏ sai sót/ảo giác (nếu có).\n"
                    "2. Tổng hợp thành MỘT câu trả lời hoàn chỉnh, chính xác nhất, mạch lạc nhất.\n"
                    "3. Nếu có điểm nào các mô hình khác nhau đáng chú ý, nêu ngắn gọn ở cuối để người dùng lưu ý."
                    f"{word_extra}"
                )
                used_synth = selected_model
                for kind, payload in brain.stream_reply_events(
                    prompt=synth_prompt,
                    history=None,
                    model_name=council_models[0],
                    system_instruction=system_prompt,
                    temperature=min(temperature, 0.4),
                    reasoning_effort="high",
                ):
                    if _stopped():
                        return
                    if kind == "model":
                        used_synth = str(payload)
                        yield ("model", brain.format_target_label(used_synth))
                    elif kind == "thought":
                        yield ("thought", payload)
                    elif kind == "text":
                        yield ("chunk", payload)

                labels = " + ".join(brain.format_target_label(m) for m in drafts)
                yield ("step_done", "synth", "Đã tổng hợp kết quả Hội đồng AI", f"Tổng hợp bởi {brain.format_target_label(used_synth)}")
                yield ("meta", {"model_used": f"Hội đồng AI ({labels})", "mode": mode, "queries": queries_used})
                return
            elif len(drafts) == 1:
                only_m, only_txt = next(iter(drafts.items()))
                yield ("step_done", "council", "1 thành viên hội đồng phản hồi", brain.format_target_label(only_m))
                yield ("chunk", only_txt)
                yield ("meta", {"model_used": brain.format_target_label(only_m), "mode": mode, "queries": queries_used})
                return
            else:
                yield ("step_done", "council", "Chuyển về chế độ đơn model dự phòng", "Không đủ model phản hồi song song.")

    # Chế độ Suy luận sâu + Tự kiểm chứng chéo (2 bước qua 2 nhà)
    if mode == "deep" and cross_verify and not has_media:
        yield ("step_start", "draft", "Phân tích & lập luận nháp")
        try:
            draft_text, draft_model = brain.generate_reply_with_meta(
                prompt=effective_prompt,
                history=history_slice,
                model_name=selected_model,
                system_instruction=system_prompt,
                temperature=min(temperature, 0.5),
                reasoning_effort="high",
                max_tokens=6144,
            )
        except Exception:
            draft_text, draft_model = "", selected_model

        if _stopped():
            return

        verifier = _pick_verifier_model(draft_model) if draft_text.strip() else None
        if draft_text.strip() and verifier:
            yield (
                "step_done",
                "draft",
                f"Đã lập luận nháp ({brain.format_target_label(draft_model)})",
                draft_text[:1200] + ("..." if len(draft_text) > 1200 else ""),
            )
            yield ("step_start", "verify", f"Kiểm chứng chéo ({brain.format_target_label(verifier)})")
            verify_prompt = (
                f"Câu hỏi của người dùng:\n{effective_prompt}\n\n"
                f"Bản nháp trả lời:\n{draft_text}\n\n"
                "Hãy kiểm tra kỹ bản nháp trên về: tính logic, phép tính/mã nguồn, độ bám sát dữ liệu nguồn (nếu có), và phần bị thiếu/mơ hồ. "
                "Sau đó viết lại câu trả lời CUỐI CÙNG hoàn chỉnh, chuẩn xác và tự nhiên nhất cho người dùng (không cần nhắc lại quy trình kiểm tra)."
                + (
                    " Giữ nguyên cấu trúc Markdown tài liệu Word chuẩn (# tiêu đề, ## mục, bảng, danh sách) để xuất file .docx."
                    if is_word_mode
                    else ""
                )
            )
            used_verifier = verifier
            for kind, payload in brain.stream_reply_events(
                prompt=verify_prompt,
                history=None,
                model_name=verifier,
                system_instruction=system_prompt,
                temperature=min(temperature, 0.35),
                reasoning_effort="high",
            ):
                if _stopped():
                    return
                if kind == "model":
                    used_verifier = str(payload)
                    yield ("model", brain.format_target_label(used_verifier))
                elif kind == "thought":
                    yield ("thought", payload)
                elif kind == "text":
                    yield ("chunk", payload)

            yield ("step_done", "verify", "Đã kiểm chứng & hoàn thiện", f"Kiểm chứng bởi {brain.format_target_label(used_verifier)}")
            yield (
                "meta",
                {
                    "model_used": f"{brain.format_target_label(draft_model)} → {brain.format_target_label(used_verifier)}",
                    "mode": mode,
                    "queries": queries_used,
                },
            )
            return
        elif draft_text.strip():
            yield ("step_done", "draft", f"Hoàn tất phân tích ({brain.format_target_label(draft_model)})", "Trả kết quả trực tiếp.")
            yield ("chunk", draft_text)
            yield ("meta", {"model_used": brain.format_target_label(draft_model), "mode": mode, "queries": queries_used})
            return

    # Luồng chuẩn (Fast / Balanced / Deep single-pass): stream thought + text trực tiếp
    used_model = selected_model
    collected_chunks: List[str] = []
    for kind, payload in brain.stream_reply_events(
        prompt=effective_prompt,
        history=history_slice,
        model_name=selected_model,
        system_instruction=system_prompt,
        temperature=temperature,
        media_parts=media_parts,
        use_grounding=will_search and not search_context,
        reasoning_effort=effort,
    ):
        if _stopped():
            return
        if kind == "model":
            used_model = str(payload)
            yield ("model", brain.format_target_label(used_model))
        elif kind == "thought":
            yield ("thought", payload)
        elif kind == "text":
            txt_chunk = str(payload)
            collected_chunks.append(txt_chunk)
            yield ("chunk", txt_chunk)

    full_text = "".join(collected_chunks).strip()
    val = brain_engine.validate_response(
        full_text,
        intent,
        has_search_sources=bool(search_sources),
    )
    if not val.ok and not _stopped():
        recovery_model = brain_engine.pick_recovery_model(used_model, has_media=has_media)
        if recovery_model:
            yield (
                "step_start",
                "recover",
                f"Kiểm tra & bổ sung kết quả ({brain.format_target_label(recovery_model)})",
            )
            repair_prompt = (
                f"{effective_prompt}\n\n"
                f"[Kiểm tra nội bộ: {val.repair_instruction}]\n"
                f"Bản nháp trước (chưa đạt):\n{full_text[:1500]}"
            )
            recovered_chunks: List[str] = []
            try:
                if full_text:
                    yield ("chunk", "\n\n---\n\n### Bản hoàn chỉnh bổ sung\n\n")
                for kind, payload in brain.stream_reply_events(
                    prompt=repair_prompt,
                    history=history_slice,
                    model_name=recovery_model,
                    system_instruction=system_prompt,
                    temperature=min(temperature, 0.5),
                    media_parts=media_parts,
                    use_grounding=will_search and not search_context,
                    reasoning_effort="high",
                ):
                    if _stopped():
                        return
                    if kind == "model":
                        used_model = str(payload)
                        yield ("model", brain.format_target_label(used_model))
                    elif kind == "thought":
                        yield ("thought", payload)
                    elif kind == "text":
                        recovered_chunks.append(str(payload))
                        yield ("chunk", payload)
                yield (
                    "step_done",
                    "recover",
                    "Đã tự động kiểm tra và hoàn thiện kết quả",
                    f"Phát hiện: {'; '.join(val.issues)}. Đã bổ sung qua {brain.format_target_label(used_model)}.",
                )
            except Exception as exc:
                yield (
                    "step_done",
                    "recover",
                    "Không thể bổ sung thêm từ model dự phòng",
                    str(exc),
                )

    yield (
        "meta",
        {
            "model_used": brain.format_target_label(used_model),
            "mode": mode,
            "task_type": intent.task_type,
            "queries": queries_used,
        },
    )

