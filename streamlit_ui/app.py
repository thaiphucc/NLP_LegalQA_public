"""Streamlit chat UI for the Legal QA API.

Provides a premium dark-themed chat interface that communicates with
the FastAPI backend at ``http://localhost:8000``.

Usage::

    cd streamlit_ui
    pip install -r requirements.txt
    streamlit run app.py
"""

import html
import os
import re
import time
import uuid

import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Hỏi đáp và tư vấn pháp luật về giao thông",
    layout="wide",
    initial_sidebar_state="collapsed",
)

API_BASE = os.getenv("API_BASE", "http://localhost:8000")
CHAT_TIMEOUT_SECONDS = float(os.getenv("CHAT_TIMEOUT_SECONDS", "300"))
SUGGESTED_QUESTIONS = (
    "Vượt đèn đỏ phạt bao nhiêu?",
    "Xe máy đi vào làn BRT bị phạt bao nhiêu?",
)
FINE_AMOUNT = re.compile(r"\b\d+(?:[.,]\d+)*\s*(?:triệu(?:\s+đồng)?|đồng|VND)\b", re.I)
ANSWER_SECTION = re.compile(r"(?m)(?=^#{1,6}[ \t]+|^[ \t]*\*\*\d+[.)][ \t]+)")
RECOVERY_POLL_SECONDS = 2
RECOVERY_SLOW_POLL_SECONDS = 15
RECOVERY_SLOW_AFTER_SECONDS = 30
AGENT_TIMEOUT_MESSAGE = (
    "The research agent timed out. The conversation is saved and the chat input "
    "will reopen automatically."
)
AGENT_TEMPORARY_MESSAGE = (
    "The research agent is temporarily unavailable. The conversation is saved "
    "and the chat input will reopen automatically."
)
AGENT_RATE_LIMIT_MESSAGE = (
    "The research agent rate limit was exceeded. Please try again later."
)
AGENT_INVALID_RESPONSE_MESSAGE = "The research agent returned an invalid response."
AGENT_UNAVAILABLE_MESSAGE = "The research agent is unavailable."
AGENT_BAD_REQUEST_MESSAGE = (
    "The request was rejected. Check the question and conversation history."
)
PIPELINE_TIMEOUT_MESSAGE = "The request timed out. Please try again."
PIPELINE_UNAVAILABLE_MESSAGE = (
    "The chat API is currently unavailable. Please try again."
)
PIPELINE_RATE_LIMIT_MESSAGE = "The API rate limit was exceeded. Please try again later."
PIPELINE_INVALID_RESPONSE_MESSAGE = "The API returned an invalid response."
PIPELINE_BAD_REQUEST_MESSAGE = (
    "The request was rejected. Check the question and conversation history."
)
EMPTY_ANSWER_MESSAGE = "The API returned an empty answer."
GENERIC_ERROR_MESSAGE = "Unable to complete the request."


class _ChatTurnError(Exception):
    def __init__(self, message: str, *, recover: bool = False) -> None:
        super().__init__(message)
        self.message = message
        self.recover = recover


def _safe_http_error(status_code: int, *, agent_runtime: bool) -> _ChatTurnError:
    if status_code == 504:
        if agent_runtime:
            return _ChatTurnError(AGENT_TIMEOUT_MESSAGE, recover=True)
        return _ChatTurnError(PIPELINE_TIMEOUT_MESSAGE, recover=False)
    if status_code == 503:
        if agent_runtime:
            return _ChatTurnError(AGENT_TEMPORARY_MESSAGE, recover=True)
        return _ChatTurnError(PIPELINE_UNAVAILABLE_MESSAGE, recover=False)
    if status_code == 429:
        return _ChatTurnError(
            AGENT_RATE_LIMIT_MESSAGE if agent_runtime else PIPELINE_RATE_LIMIT_MESSAGE,
            recover=False,
        )
    if status_code == 502:
        return _ChatTurnError(
            AGENT_INVALID_RESPONSE_MESSAGE
            if agent_runtime
            else PIPELINE_INVALID_RESPONSE_MESSAGE,
            recover=False,
        )
    if status_code == 422:
        return _ChatTurnError(
            AGENT_BAD_REQUEST_MESSAGE
            if agent_runtime
            else PIPELINE_BAD_REQUEST_MESSAGE,
            recover=False,
        )
    if status_code >= 500:
        return _ChatTurnError(
            AGENT_UNAVAILABLE_MESSAGE
            if agent_runtime
            else PIPELINE_UNAVAILABLE_MESSAGE,
            recover=False,
        )
    return _ChatTurnError(GENERIC_ERROR_MESSAGE, recover=False)


def _reset_chat_session() -> None:
    st.session_state.messages = []
    st.session_state.chat_history = []
    st.session_state.conversation_id = uuid.uuid4().hex
    st.session_state.agent_recovery = False
    st.session_state.agent_recovery_started_at = None
    st.session_state.agent_recovery_slow_poll = False
    st.session_state.agent_error = None
    st.session_state.suggestions_dismissed = False


def _record_failed_turn(
    prompt: str, error: _ChatTurnError, *, agent_runtime: bool
) -> None:
    if not agent_runtime:
        st.error(error.message)
        st.session_state.messages.append(
            {"role": "assistant", "content": error.message}
        )
        return
    if st.session_state.messages and st.session_state.messages[-1] == {
        "role": "user",
        "content": prompt,
    }:
        st.session_state.messages.pop()
    st.session_state.agent_error = error.message
    if error.recover:
        st.session_state.agent_recovery = True
        st.session_state.agent_recovery_started_at = time.monotonic()
        st.session_state.agent_recovery_slow_poll = False
    st.rerun()


# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------

st.markdown(
    """
<style>
/* ---- Import Google Font ---- */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

/* ---- Global ---- */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ---- Header ---- */
.header-container {
    background: linear-gradient(135deg, #1a1f3a 0%, #0d1117 50%, #162447 100%);
    border: 1px solid rgba(79, 139, 249, 0.2);
    border-radius: 16px;
    padding: 1.5rem 2rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
}
.header-container::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #4F8BF9, #7C3AED, #4F8BF9);
    background-size: 200% auto;
    animation: shimmer 3s linear infinite;
}
@keyframes shimmer {
    0% { background-position: 200% center; }
    100% { background-position: -200% center; }
}
.header-title {
    font-size: 1.6rem;
    font-weight: 700;
    color: #FAFAFA;
    margin: 0;
    letter-spacing: -0.02em;
}

/* ---- Suggested questions ---- */
[class*="st-key-suggested_question_"] button {
    justify-content: flex-start;
    min-height: 4.25rem;
    padding: 0.75rem 1rem;
    text-align: left;
    border-color: rgba(122, 175, 255, 0.32);
    border-radius: 12px;
}
[class*="st-key-suggested_question_"] button:hover,
[class*="st-key-suggested_question_"] button:focus-visible {
    border-color: #7AAFFF;
}
@media (prefers-reduced-motion: reduce) {
    .header-container::before { animation: none; }
}

/* ---- Chat messages ---- */
.stChatMessage {
    border-radius: 12px !important;
    border: 1px solid rgba(255,255,255,0.06) !important;
    margin-bottom: 0.75rem !important;
}

/* ---- Source cards ---- */
.source-card {
    background: rgba(79, 139, 249, 0.08);
    border: 1px solid rgba(79, 139, 249, 0.2);
    border-radius: 8px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.5rem;
    transition: border-color 0.2s ease;
}
.source-card:hover {
    border-color: rgba(79, 139, 249, 0.5);
}
.source-uid {
    font-weight: 600;
    color: #4F8BF9;
    font-size: 0.85rem;
}
.source-label {
    display: inline-block;
    background: rgba(79, 139, 249, 0.15);
    color: #7AAFFF;
    padding: 0.15rem 0.5rem;
    border-radius: 6px;
    font-size: 0.72rem;
    font-weight: 500;
    margin-left: 0.5rem;
}
.source-score {
    color: rgba(250,250,250,0.5);
    font-size: 0.78rem;
}
.source-snippet {
    color: rgba(250,250,250,0.7);
    font-size: 0.8rem;
    margin-top: 0.4rem;
    line-height: 1.5;
}
.source-amount { color: #dceaff; font-weight: 700; }
.source-title {
    color: rgba(250,250,250,0.92);
    font-size: 0.88rem;
    font-weight: 600;
    margin-top: 0.35rem;
}
.source-meta, .source-amendment {
    color: rgba(250,250,250,0.62);
    font-size: 0.76rem;
    margin-top: 0.3rem;
}
.source-link {
    color: #7AAFFF !important;
    text-decoration: none;
}

/* ---- Timing bar ---- */
.timing-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 0.5rem;
}
.timing-chip {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 8px;
    padding: 0.25rem 0.6rem;
    font-size: 0.72rem;
    color: rgba(250,250,250,0.6);
}

/* ---- Sidebar ---- */
.sidebar-section-title {
    font-size: 0.78rem;
    font-weight: 600;
    color: rgba(250,250,250,0.5);
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 0.5rem;
    margin-top: 1rem;
}

/* ---- Status indicator ---- */
.status-dot {
    display: inline-block;
    width: 8px; height: 8px;
    border-radius: 50%;
    margin-right: 0.4rem;
    vertical-align: middle;
}
.status-ok { background: #22C55E; box-shadow: 0 0 6px rgba(34,197,94,0.5); }
.status-err { background: #EF4444; box-shadow: 0 0 6px rgba(239,68,68,0.5); }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = uuid.uuid4().hex

if "agent_recovery" not in st.session_state:
    st.session_state.agent_recovery = False

if "agent_recovery_started_at" not in st.session_state:
    st.session_state.agent_recovery_started_at = None

if "agent_recovery_slow_poll" not in st.session_state:
    st.session_state.agent_recovery_slow_poll = False

if "agent_error" not in st.session_state:
    st.session_state.agent_error = None

if "suggestions_dismissed" not in st.session_state:
    st.session_state.suggestions_dismissed = False


# ---------------------------------------------------------------------------
# Sidebar — pipeline controls + status
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### Hỏi đáp Pháp luật")
    st.caption("Hỏi đáp và tư vấn luật Giao thông")

    st.markdown(
        '<div class="sidebar-section-title">API Status</div>', unsafe_allow_html=True
    )
    status = "disconnected"
    demo_mode = False
    readiness_detail = ""
    chat_runtime = st.session_state.get("api_runtime", "pipeline")
    try:
        health_response = requests.get(f"{API_BASE}/health", timeout=3)
        health_response.raise_for_status()
        health = health_response.json()
        provider = health.get("provider", "N/A")
        model = health.get("model", "N/A")
        reranker_device = health.get("reranker_device")
        demo_mode = health.get("demo_mode", False)
        runtime_value = health.get("runtime")
        if runtime_value in {"demo", "pipeline", "agent"}:
            chat_runtime = runtime_value
        else:
            chat_runtime = "demo" if demo_mode else "pipeline"
        previous_runtime = st.session_state.get("api_runtime")
        if previous_runtime is not None and previous_runtime != chat_runtime:
            _reset_chat_session()
        st.session_state.api_runtime = chat_runtime
        st.caption(f"Runtime: {chat_runtime}")
        ready_text = "Ready (Demo)" if demo_mode else "Ready"

        ready_response = requests.get(
            f"{API_BASE}/ready",
            params={"check_llm": not demo_mode},
            timeout=10,
        )
        if ready_response.ok:
            status = "ok"
            st.markdown(
                f'<span class="status-dot status-ok"></span> {ready_text}',
                unsafe_allow_html=True,
            )
            st.caption(f"Provider: {provider} | Model: {model}")
            if reranker_device:
                st.caption(f"Reranker: {reranker_device}")
        else:
            status = "not_ready"
            try:
                readiness_detail = str(ready_response.json().get("detail", "Not ready"))
            except ValueError:
                readiness_detail = "Readiness check failed"
            st.markdown(
                '<span class="status-dot status-err"></span> Not ready',
                unsafe_allow_html=True,
            )
            st.caption(readiness_detail)
    except Exception as exc:
        readiness_detail = str(exc)
        st.markdown(
            '<span class="status-dot status-err"></span> Disconnected',
            unsafe_allow_html=True,
        )
        st.caption(f"Cannot reach {API_BASE}")
    with st.expander("Cài đặt nâng cao"):
        decompose = st.toggle(
            "Query Decomposition",
            value=True,
            help="Split the question into multiple sub-queries",
        )
        hybrid = st.toggle(
            "Hybrid Search", value=True, help="Vector + BM25 keyword search"
        )
        expand = st.toggle(
            "Context Expansion",
            value=True,
            help="Expand child content (Clause/Point) for Articles",
        )
        aggregate = st.selectbox(
            "Aggregation",
            ["rrf", "mean_score", "max"],
            index=0,
            help="Result aggregation strategy",
        )
        labels = st.multiselect(
            "Node Labels",
            ["Article", "Clause", "Point"],
            default=["Article", "Clause", "Point"],
            help="Node types to search",
        )
        fetch_k = st.slider("Fetch K (candidates per search)", 5, 100, 30, step=5)
        rerank_top = st.slider(
            "Rerank Pool",
            5,
            50,
            30,
            step=5,
            help="Number of candidates to rerank via cross-encoder",
        )
        top_k = st.slider(
            "Top K (final results)",
            1,
            20,
            5,
            help="Number of final results used for answer generation",
        )
        max_history = st.slider(
            "Max History (turns)", 1, 30, 10, help="Maximum conversation turns to keep"
        )

    st.markdown("---")
    if st.button("✕  Xóa cuộc trò chuyện", use_container_width=True, type="secondary"):
        _reset_chat_session()
        st.rerun()


def render_source_card(source: dict) -> None:
    """Render one escaped legal citation card."""

    def esc(value) -> str:
        return html.escape(str(value or ""))

    title = source.get("document_title") or source.get("document_number") or "Văn bản"
    number = source.get("document_number") or "Không rõ số hiệu"
    source_url = source.get("source_url")
    source_link = (
        f'<a class="source-link" href="{esc(source_url)}" target="_blank" '
        'rel="noopener noreferrer">Mở nguồn</a>'
        if source_url
        else "Không có URL nguồn"
    )
    effective = esc(source.get("effective_date") or "Không rõ")
    status_text = esc(source.get("status") or "Không rõ")
    excerpt = source.get("evidence_excerpt") or source.get("context_snippet")
    snippet_html = FINE_AMOUNT.sub(
        r'<mark class="source-amount">\g<0></mark>', esc(excerpt)
    ).replace("\n", "<br>")
    amendments = source.get("amended_by") or []
    amendment_html = ""
    if amendments:
        entries = []
        for amendment in amendments[:3]:
            amend_number = esc(amendment.get("document_number") or "Văn bản khác")
            relation = esc(amendment.get("relation_type") or "sửa đổi")
            provision = esc(amendment.get("provision") or "")
            entries.append(f"{amend_number} · {relation} · {provision}")
        amendment_html = (
            '<div class="source-amendment"><strong>Sửa đổi/thay thế bởi:</strong> '
            + "<br>".join(entries)
            + "</div>"
        )

    score = source.get("score")
    score_html = (
        f'<span class="source-score"> · score: {esc(score)}</span>'
        if score is not None
        else ""
    )
    card_html = (
        '<div class="source-card">'
        f'<span class="source-uid">{esc(source.get("uid_formatted"))}</span>'
        f'<span class="source-label">{esc(source.get("label"))}</span>'
        f"{score_html}"
        f'<div class="source-title">{esc(number)} · {esc(title)}</div>'
        f'<div class="source-meta">Hiệu lực: {effective} · '
        f"Trạng thái tại thời điểm thu thập: {status_text} · {source_link}</div>"
        f"{amendment_html}"
        f'<p class="source-snippet">{snippet_html}</p>'
        "</div>"
    )
    st.markdown(card_html, unsafe_allow_html=True)


def render_timings(timings: dict[str, float]) -> None:
    total = timings.get("total")
    stage_timings = {key: value for key, value in timings.items() if key != "total"}
    chips = "".join(
        f'<span class="timing-chip">{html.escape(key)}: {value:.2f}s</span>'
        for key, value in stage_timings.items()
    )
    if total is None:
        total = sum(stage_timings.values())
    chips += (
        '<span class="timing-chip" '
        'style="border-color:rgba(79,139,249,0.3);color:#7AAFFF;">'
        f"total: {total:.2f}s</span>"
    )
    st.markdown(f'<div class="timing-bar">{chips}</div>', unsafe_allow_html=True)


def cites_source(section: str, source: dict) -> bool:
    """Match a complete citation before placing its source beside an answer section."""
    document = source.get("document_number") or source["uid"].split("::", 1)[0]
    reference = (
        source.get("uid_formatted", "").removesuffix(document).strip().casefold()
    )
    reference = re.sub(r" (?:nghị định|luật|thông tư)(?: số)?$", "", reference)
    if not reference or not document:
        return False

    section = " ".join(section.replace("*", "").replace(",", " ").casefold().split())
    references = re.findall(
        r"(?<!\w)((?:điểm \w+ )?(?:khoản \w+ )?điều \w+) "
        rf"(?:(?:nghị định|luật|thông tư) )?(?:số )?"
        rf"{re.escape(document.casefold())}(?![\w/-])",
        section,
    )
    return reference in references


def render_assistant_message(message: dict) -> None:
    sources = {source["uid"]: source for source in message.get("sources", [])}
    answer = message["content"]
    for section in ANSWER_SECTION.split(answer) if sources else [answer]:
        if not section.strip():
            continue
        st.markdown(section)
        if FINE_AMOUNT.search(section):
            for uid, source in list(sources.items()):
                if cites_source(section, source):
                    with st.expander(f"Xem căn cứ · {source['uid_formatted']}"):
                        render_source_card(source)
                    del sources[uid]

    if sources:
        with st.expander(f"Nguồn tham khảo ({len(sources)})"):
            for source in sources.values():
                render_source_card(source)

    rewritten = message.get("rewritten_query")
    sub_queries = message.get("sub_queries") or []
    cypher = message.get("cypher_query")
    timings = message.get("timings")
    if rewritten or len(sub_queries) > 1 or cypher or timings:
        with st.expander("Chi tiết pipeline"):
            if rewritten:
                st.caption("Truy vấn đã chuẩn hóa")
                st.text(rewritten)
            if len(sub_queries) > 1:
                st.caption("Truy vấn con")
                for index, query in enumerate(sub_queries, 1):
                    st.text(f"{index}. {query}")
            if cypher:
                st.code(cypher, language="cypher")
            if timings:
                render_timings(timings)


def render_agent_message(message: dict) -> None:
    content = message["content"]
    st.markdown(content)
    status = message.get("status")
    if status:
        st.caption(f"Trạng thái: {status}")

    sources_by_id: dict[str, dict] = {}
    for source in message.get("sources") or []:
        evidence_id = source.get("evidence_id")
        if evidence_id and evidence_id not in sources_by_id:
            sources_by_id[evidence_id] = source

    for claim in message.get("claims") or []:
        if not isinstance(claim, dict):
            continue
        for evidence_id in claim.get("evidence_ids") or []:
            source = sources_by_id.get(evidence_id)
            if source is None:
                continue
            label = source.get("uid_formatted") or source.get("uid") or evidence_id
            with st.expander(f"Xem căn cứ · {label}"):
                render_source_card(source)

    missing = message.get("missing") or []
    content_folded = " ".join(str(message["content"]).casefold().split())
    undisclosed_missing = [
        str(item)
        for item in missing
        if str(item).strip()
        and " ".join(str(item).casefold().split()) not in content_folded
    ]
    if undisclosed_missing:
        st.warning("Phần chưa đủ căn cứ: " + "; ".join(undisclosed_missing))

    trace = message.get("trace") or []
    stop_reason = message.get("stop_reason")
    timings = message.get("timings") or {}
    if trace or stop_reason or timings:
        with st.expander("Chi tiết agent"):
            if stop_reason:
                st.caption(f"Lý do dừng: {stop_reason}")
            for entry in trace:
                if not isinstance(entry, dict):
                    continue
                parts = []
                if entry.get("step") is not None:
                    parts.append(f"step {entry.get('step')}")
                for key in ("event", "purpose_code", "result_code"):
                    value = entry.get(key)
                    if value:
                        parts.append(str(value))
                if entry.get("tool"):
                    parts.append(f"tool={entry['tool']}")
                if entry.get("uid"):
                    parts.append(f"uid={entry['uid']}")
                if entry.get("candidate_count") is not None:
                    parts.append(f"candidates={entry['candidate_count']}")
                if entry.get("amendment_step") is not None:
                    parts.append(f"amendments={entry['amendment_step']}")
                if entry.get("elapsed_ms") is not None:
                    parts.append(f"elapsed_ms={entry['elapsed_ms']}")
                if (
                    entry.get("input_tokens") is not None
                    or entry.get("output_tokens") is not None
                ):
                    parts.append(
                        f"tokens={entry.get('input_tokens') or 0}/"
                        f"{entry.get('output_tokens') or 0}"
                    )
                if entry.get("stop_reason"):
                    parts.append(f"stop_reason={entry['stop_reason']}")
                st.text(" | ".join(parts))
            if timings:
                render_timings(timings)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown(
    """
<div class="header-container">
    <p class="header-title">Hỏi đáp và tư vấn về luật Giao thông</p>
</div>
""",
    unsafe_allow_html=True,
)

if os.getenv("LEGALQA_DEMO", "").strip().lower() in {"1", "true", "yes", "on"}:
    st.info("Chế độ mẫu: câu trả lời, nguồn và thời gian đều là dữ liệu minh họa.")
else:
    st.info("Hỏi đáp qua API riêng. Xem chế độ và trạng thái kết nối ở thanh bên.")

recovery_active = bool(st.session_state.get("agent_recovery"))

if status != "ok" and not recovery_active:
    st.warning(
        "API chưa sẵn sàng. Mở thanh bên để kiểm tra kết nối.",
        icon="⚠️",
    )

suggested_prompt = None
suggestions = None
if (
    not st.session_state.messages
    and not st.session_state.get("suggestions_dismissed")
    and not recovery_active
):
    suggestions = st.empty()
    with suggestions.container():
        st.markdown("#### Bạn muốn tra cứu gì?")
        columns = st.columns(len(SUGGESTED_QUESTIONS))
        for index, (column, question) in enumerate(zip(columns, SUGGESTED_QUESTIONS)):
            if column.button(
                question,
                key=f"suggested_question_{index}",
                use_container_width=True,
                disabled=status != "ok" or recovery_active,
            ):
                suggested_prompt = question


# ---------------------------------------------------------------------------
# Display chat history
# ---------------------------------------------------------------------------

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            if msg.get("strategy") == "agent":
                render_agent_message(msg)
            else:
                render_assistant_message(msg)
        else:
            st.markdown(msg["content"])


# ---------------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------------

typed_prompt = st.chat_input(
    "Đặt câu hỏi...", disabled=status != "ok" or recovery_active
)
prompt = None if recovery_active else (typed_prompt or suggested_prompt)
if prompt:
    st.session_state.agent_error = None
    st.session_state.suggestions_dismissed = True
    if suggestions is not None:
        suggestions.empty()
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    agent_runtime = chat_runtime == "agent"

    # Call API
    try:
        with st.chat_message("assistant"):
            with st.spinner("Analyzing and searching…"):
                recent_history = st.session_state.chat_history[-40:]
                if chat_runtime == "agent":
                    payload = {
                        "query": prompt,
                        "chat_history": recent_history,
                        "conversation_id": st.session_state.conversation_id,
                    }
                else:
                    payload = {
                        "query": prompt,
                        "chat_history": recent_history,
                        "decompose": decompose,
                        "hybrid": hybrid,
                        "aggregate": aggregate,
                        "fetch_k": fetch_k,
                        "rerank_top": rerank_top,
                        "top_k": top_k,
                        "max_history": max_history,
                        "labels": labels,
                        "expand": expand,
                    }
                resp = requests.post(
                    f"{API_BASE}/chat",
                    json=payload,
                    timeout=CHAT_TIMEOUT_SECONDS,
                )
                if not resp.ok:
                    raise _safe_http_error(
                        resp.status_code, agent_runtime=agent_runtime
                    )
                try:
                    data = resp.json()
                except ValueError:
                    raise _ChatTurnError(
                        AGENT_INVALID_RESPONSE_MESSAGE
                        if chat_runtime == "agent"
                        else GENERIC_ERROR_MESSAGE
                    ) from None
                if not isinstance(data, dict):
                    raise _ChatTurnError(
                        AGENT_INVALID_RESPONSE_MESSAGE
                        if chat_runtime == "agent"
                        else GENERIC_ERROR_MESSAGE
                    )
                answer = str(data.get("answer") or "").strip()
                if not answer:
                    raise _ChatTurnError(EMPTY_ANSWER_MESSAGE)
                message = {
                    "role": "assistant",
                    "content": answer,
                    "sources": data.get("sources", []),
                    "timings": data.get("timings", {}),
                    "cypher_query": data.get("cypher_query"),
                    "rewritten_query": data.get("rewritten_query"),
                    "sub_queries": data.get("sub_queries", []),
                }
                is_agent_response = (
                    data.get("strategy") == "agent" or chat_runtime == "agent"
                )
                if is_agent_response:
                    message.update(
                        {
                            "strategy": data.get("strategy") or "agent",
                            "status": data.get("status"),
                            "claims": data.get("claims") or [],
                            "trace": data.get("trace") or [],
                            "stop_reason": data.get("stop_reason"),
                            "missing": data.get("missing") or [],
                        }
                    )
                    render_agent_message(message)
                else:
                    render_assistant_message(message)
                st.session_state.messages.append(message)

                # Update chat_history for next request
                st.session_state.chat_history.append(
                    {"role": "user", "content": prompt}
                )
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": answer}
                )

    except requests.exceptions.ConnectionError:
        _record_failed_turn(
            prompt,
            _ChatTurnError(
                f"Cannot connect to the API server at `{API_BASE}`. "
                "Please make sure the server is running.",
                recover=agent_runtime,
            ),
            agent_runtime=agent_runtime,
        )
    except requests.exceptions.Timeout:
        _record_failed_turn(
            prompt,
            _ChatTurnError(
                "Request timeout — the server took too long to respond.",
                recover=agent_runtime,
            ),
            agent_runtime=agent_runtime,
        )
    except _ChatTurnError as exc:
        _record_failed_turn(prompt, exc, agent_runtime=agent_runtime)
    except Exception:
        _record_failed_turn(
            prompt,
            _ChatTurnError(GENERIC_ERROR_MESSAGE),
            agent_runtime=agent_runtime,
        )

if st.session_state.get("agent_error"):
    st.error(st.session_state.agent_error)

if st.session_state.get("agent_recovery"):
    recovery_started_at = st.session_state.get("agent_recovery_started_at")
    if not isinstance(recovery_started_at, (int, float)):
        recovery_started_at = time.monotonic()
        st.session_state.agent_recovery_started_at = recovery_started_at
    recovery_elapsed = time.monotonic() - float(recovery_started_at)
    if recovery_elapsed >= RECOVERY_SLOW_AFTER_SECONDS:
        st.session_state.agent_recovery_slow_poll = True
    poll_interval = (
        RECOVERY_SLOW_POLL_SECONDS
        if recovery_elapsed >= RECOVERY_SLOW_AFTER_SECONDS
        or st.session_state.get("agent_recovery_slow_poll")
        else RECOVERY_POLL_SECONDS
    )

    @st.fragment(run_every=poll_interval)
    def _poll_agent_readiness() -> None:
        try:
            ready_response = requests.get(f"{API_BASE}/ready", timeout=5)
        except requests.RequestException:
            ready_response = None
        if ready_response is not None and ready_response.ok:
            st.session_state.agent_recovery = False
            st.session_state.agent_recovery_started_at = None
            st.session_state.agent_recovery_slow_poll = False
            st.rerun()
            return
        current_started_at = st.session_state.get("agent_recovery_started_at")
        elapsed_now = (
            time.monotonic() - float(current_started_at)
            if isinstance(current_started_at, (int, float))
            else 0.0
        )
        if elapsed_now >= RECOVERY_SLOW_AFTER_SECONDS and not st.session_state.get(
            "agent_recovery_slow_poll"
        ):
            st.session_state.agent_recovery_slow_poll = True
            st.rerun()

    _poll_agent_readiness()
