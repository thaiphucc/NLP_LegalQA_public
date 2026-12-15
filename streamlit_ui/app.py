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
import uuid
import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Hỏi đáp và tư vấn pháp luật về giao thông",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE = os.getenv("API_BASE", "http://localhost:8000")
CHAT_TIMEOUT_SECONDS = float(os.getenv("CHAT_TIMEOUT_SECONDS", "300"))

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
.header-subtitle {
    font-size: 0.9rem;
    color: rgba(250, 250, 250, 0.55);
    margin-top: 0.25rem;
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
            st.session_state.messages.clear()
            st.session_state.chat_history.clear()
            st.session_state.conversation_id = uuid.uuid4().hex
        st.session_state.api_runtime = chat_runtime
        st.caption(f"Runtime: {chat_runtime}")
        mode_text = "Demo" if demo_mode else "Full RAG"

        ready_response = requests.get(
            f"{API_BASE}/ready",
            params={"check_llm": not demo_mode},
            timeout=10,
        )
        if ready_response.ok:
            status = "ok"
            st.markdown(
                f'<span class="status-dot status-ok"></span> Ready (Mode: {mode_text})',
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
    st.markdown("---")
    st.markdown(
        '<div class="sidebar-section-title">Pipeline Configuration</div>',
        unsafe_allow_html=True,
    )

    decompose = st.toggle(
        "Query Decomposition",
        value=True,
        help="Split the question into multiple sub-queries",
    )
    hybrid = st.toggle("Hybrid Search", value=True, help="Vector + BM25 keyword search")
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

    st.markdown(
        '<div class="sidebar-section-title">Retrieval Tuning</div>',
        unsafe_allow_html=True,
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
        st.session_state.messages.clear()
        st.session_state.chat_history.clear()
        st.session_state.conversation_id = uuid.uuid4().hex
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
    snippet = str(source.get("context_snippet") or "")
    snippet = snippet[:300] + ("…" if len(snippet) > 300 else "")
    snippet_html = esc(snippet).replace("\n", "<br>")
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


def render_agent_message(message: dict) -> None:
    st.markdown(message["content"])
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
    <p class="header-subtitle">Nhập môn ngôn ngữ học thống kê và ứng dụng</p>
</div>
""",
    unsafe_allow_html=True,
)

if os.getenv("LEGALQA_DEMO", "").strip().lower() in {"1", "true", "yes", "on"}:
    st.info("Chế độ mẫu: câu trả lời, nguồn và thời gian đều là dữ liệu minh họa.")
else:
    st.info("Hỏi đáp qua API riêng. Xem chế độ và trạng thái kết nối ở thanh bên.")

if status != "ok":
    st.warning(
        "⚠️ Lỗi kết nối hoặc API chưa sẵn sàng. Bạn vẫn có thể nhập câu hỏi nhưng hệ thống có thể không phản hồi.",
        icon="⚠️",
    )


# ---------------------------------------------------------------------------
# Display chat history
# ---------------------------------------------------------------------------

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant" and msg.get("rewritten_query"):
            st.caption(f"Rewritten query: _{msg['rewritten_query']}_")

        if msg["role"] == "assistant" and len(msg.get("sub_queries", [])) > 1:
            with st.expander("Sub-queries", expanded=False):
                for i, sub_query in enumerate(msg["sub_queries"], 1):
                    st.text(f"  {i}. {sub_query}")

        # Show sources if available
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander(
                f"Sources ({len(msg['sources'])} results)", expanded=False
            ):
                for src in msg["sources"]:
                    render_source_card(src)

        # Show cypher query if available
        if msg["role"] == "assistant" and msg.get("cypher_query"):
            with st.expander("Cypher Query", expanded=False):
                st.code(msg["cypher_query"], language="cypher")

        # Show timings if available
        if msg["role"] == "assistant" and msg.get("timings"):
            render_timings(msg["timings"])


# ---------------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------------

if prompt := st.chat_input("Đặt câu hỏi...", disabled=status != "ok"):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Call API
    with st.chat_message("assistant"):
        with st.spinner("Analyzing and searching…"):
            try:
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
                    try:
                        detail = resp.json().get("detail", resp.text)
                    except ValueError:
                        detail = resp.text
                    raise RuntimeError(f"API returned {resp.status_code}: {detail}")
                data = resp.json()
                answer = str(data.get("answer") or "").strip()
                if not answer:
                    raise RuntimeError("API returned an empty answer")
                sources = data.get("sources", [])
                timings = data.get("timings", {})
                rewritten = data.get("rewritten_query")
                sub_queries = data.get("sub_queries", [])
                cypher_query = data.get("cypher_query")

                # Show rewritten query if different
                if rewritten:
                    st.caption(f"Rewritten query: _{rewritten}_")

                # Show sub-queries
                if sub_queries and len(sub_queries) > 1:
                    with st.expander("Sub-queries", expanded=False):
                        for i, sq in enumerate(sub_queries, 1):
                            st.text(f"  {i}. {sq}")

                # Show cypher query
                if cypher_query:
                    with st.expander("Cypher Query", expanded=False):
                        st.code(cypher_query, language="cypher")

                # Show answer
                st.markdown(answer)

                # Show sources
                if sources:
                    with st.expander(
                        f"Nguồn tham khảo ({len(sources)} kết quả)", expanded=False
                    ):
                        for src in sources:
                            render_source_card(src)

                # Show timings
                if timings:
                    render_timings(timings)

                # Save to session state
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                        "timings": timings,
                        "cypher_query": cypher_query,
                        "rewritten_query": rewritten,
                        "sub_queries": sub_queries,
                    }
                )

                # Update chat_history for next request
                st.session_state.chat_history.append(
                    {"role": "user", "content": prompt}
                )
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": answer}
                )

            except requests.exceptions.ConnectionError:
                error_msg = f"Cannot connect to the API server at `{API_BASE}`. Please make sure the server is running."
                st.error(error_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_msg}
                )
            except requests.exceptions.Timeout:
                error_msg = "Request timeout — the server took too long to respond."
                st.error(error_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_msg}
                )
            except Exception as e:
                error_msg = f"Error: {e}"
                st.error(error_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_msg}
                )
