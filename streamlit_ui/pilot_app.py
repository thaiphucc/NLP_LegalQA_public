"""Standalone Streamlit UI for the reviewed LegalQA pilot.

The UI talks only to the pilot API. It never imports the legacy app, stores
case details outside ``st.session_state``, or treats a model suggestion as a
confirmed offense.
"""

from __future__ import annotations

import os
from datetime import date
from typing import Any
from urllib.parse import urlsplit

import requests
import streamlit as st


API_BASE = os.getenv("PILOT_API_BASE", "http://127.0.0.1:8001").rstrip("/")
INFO_TIMEOUT_SECONDS = 5
ANSWER_TIMEOUT_SECONDS = 30

OFFENSE_OPTIONS: dict[str, str | None] = {
    "Chưa xác nhận": None,
    "Vượt đèn tín hiệu": "red_light",
    "Người lái không đội mũ bảo hiểm": "rider_helmet",
    "Đi sai làn/phần đường": "wrong_lane",
}
OFFENSE_LABELS = {
    "red_light": "Vượt đèn tín hiệu",
    "rider_helmet": "Người lái không đội mũ bảo hiểm",
    "wrong_lane": "Đi sai làn/phần đường",
}

PROFILE_FIELDS: tuple[tuple[str, str], ...] = (
    ("adult_driver", "Người điều khiển xe đã đủ tuổi thành niên chưa?"),
    (
        "ordinary_motorcycle",
        "Phương tiện có phải xe mô tô, xe gắn máy thông thường không?",
    ),
    (
        "public_road_vn",
        "Hành vi có xảy ra trên đường công cộng ở Việt Nam, "
        "không phải đường nội bộ hoặc khu vực hạn chế không?",
    ),
    ("completed", "Hành vi vi phạm đã xảy ra và kết thúc chưa?"),
    ("no_collision", "Vụ việc có không xảy ra tai nạn hoặc va chạm không?"),
    ("one_offense", "Vụ việc có chỉ liên quan đến một hành vi vi phạm không?"),
    (
        "no_special_instructions",
        "Vụ việc có không có hướng dẫn hoặc tình tiết đặc biệt nào khác không?",
    ),
    (
        "ordinary_conduct",
        "Hành vi có đúng trường hợp thông thường đã nêu không: vượt đèn đỏ "
        "là đi thẳng qua khi không có giấy phép riêng; không đội mũ là "
        "chính người lái không đội mũ bảo hiểm của mình; đi sai làn là đi "
        "sai làn cùng chiều trên phần đường xe chạy, không phải đi trên hè "
        "phố, đi vào làn ngược chiều hoặc đi qua dải phân cách cố định? "
        "Nếu chưa chắc chắn, hãy hỏi thay vì suy đoán.",
    ),
)
TRISTATE_OPTIONS = ("Chưa xác nhận", "Có", "Không")
TRISTATE_VALUES = {"Chưa xác nhận": None, "Có": True, "Không": False}
PROFILE_LABELS = dict(PROFILE_FIELDS)
TRACE_CHANGE_FIELDS = frozenset({"offense", "profile.ordinary_conduct"})

MISSING_FIELD_LABELS = {
    "incident_date": "ngày xảy ra hành vi",
    "offense": "xác nhận hành vi",
    **{field: label for field, label in PROFILE_FIELDS},
}


def api_url(path: str) -> str:
    return f"{API_BASE}{path}"


def build_payload(
    *,
    query: str,
    date_known: bool,
    incident_date: date | None,
    offense_label: str,
    profile_labels: dict[str, str],
    agent_mode: bool,
) -> dict[str, Any]:
    """Translate the nullable controls into the exact pilot request contract."""
    return {
        "query": query,
        "incident_date": incident_date.isoformat()
        if date_known and incident_date
        else None,
        "offense": OFFENSE_OPTIONS[offense_label],
        "profile": {
            field: TRISTATE_VALUES[profile_labels[field]]
            for field, _label in PROFILE_FIELDS
        },
        "mode": "agent" if agent_mode else "fixed",
    }


def group_sources(sources: list[dict[str, Any]]) -> tuple[list[dict], list[dict]]:
    """Keep transitional evidence separate from conduct/amount evidence."""
    evidence = [source for source in sources if source.get("kind") != "transition"]
    transition = [source for source in sources if source.get("kind") == "transition"]
    return evidence, transition


def _changed_payload_fields(
    current: dict[str, Any], submitted: dict[str, Any]
) -> set[str]:
    """Return flattened request paths whose values differ between payloads."""
    changed: set[str] = set()
    for field in ("query", "incident_date", "offense", "mode"):
        if current.get(field) != submitted.get(field):
            changed.add(field)
    current_profile = current.get("profile") or {}
    submitted_profile = submitted.get("profile") or {}
    for field in set(current_profile) | set(submitted_profile):
        if current_profile.get(field) != submitted_profile.get(field):
            changed.add(f"profile.{field}")
    return changed


def missing_field_label(field: str | None) -> str:
    return MISSING_FIELD_LABELS.get(field or "", field or "")


def _set_fixed_mode() -> None:
    st.session_state["agent_mode"] = False
    st.session_state["agent_unavailable"] = False
    st.rerun()


def _render_source(source: dict[str, Any]) -> None:
    st.write(source["quote"])
    source_url = source["source_url"]
    parsed = urlsplit(source_url)
    details = f"{source['document_number']} · {source['locator']}"
    if parsed.hostname:
        details += f" · {parsed.hostname}"
    st.caption(details)
    if parsed.scheme == "https":
        st.link_button("Mở nguồn chính thức", source_url)


def _render_result(result: dict[str, Any]) -> None:
    st.write(result["answer"])
    st.caption(f"Trạng thái: {result['status']} · Lý do: {result['reason']}")

    missing_field = result.get("missing_field")
    if result["status"] == "needs_clarification" and missing_field:
        st.warning(f"Vui lòng bổ sung: {missing_field_label(missing_field)}")

    suggested = result.get("suggested_offense")
    if suggested:
        st.info(
            "Gợi ý hành vi: "
            f"{OFFENSE_LABELS.get(suggested, suggested)}. "
            "Bạn cần tự chọn hành vi này ở ô bên trên rồi gửi lại; "
            "gợi ý chưa phải là xác nhận."
        )

    if result["status"] == "answered":
        evidence, transition = group_sources(result.get("sources", []))
        st.subheader("Căn cứ hành vi và mức phạt")
        for source in evidence:
            _render_source(source)
        if transition:
            st.subheader("Căn cứ chuyển tiếp")
            for source in transition:
                _render_source(source)

        trace = st.session_state.get("discovery_trace") or {}
        submitted = st.session_state.get("submitted_payload") or {}
        with st.expander("Dấu vết thao tác"):
            suggested = trace.get("suggested_offense")
            if suggested:
                st.write(f"Gợi ý ban đầu: {OFFENSE_LABELS.get(suggested, suggested)}")
            confirmed = submitted.get("offense")
            if confirmed:
                st.write(f"Bạn đã xác nhận: {OFFENSE_LABELS.get(confirmed, confirmed)}")
            confirmed_date = submitted.get("incident_date")
            if confirmed_date:
                st.write(f"Ngày xảy ra: {confirmed_date}")
            if result.get("version_id"):
                st.write(f"Phiên bản áp dụng: {result['version_id']}")
            observed = trace.get("observed_version_ids") or []
            if observed:
                st.write("Phiên bản đã quan sát:", ", ".join(observed))
            for call in trace.get("tool_calls") or []:
                st.write(f"{call['action']}: {call['outcome']}")
        return

    tool_calls = result.get("tool_calls", [])
    observed = result.get("observed_version_ids", [])
    if tool_calls or observed:
        with st.expander("Dấu vết thao tác"):
            if observed:
                st.write("Phiên bản đã quan sát:", ", ".join(observed))
            for call in tool_calls:
                st.write(f"{call['action']}: {call['outcome']}")


def _load_info() -> dict[str, Any] | None:
    try:
        response = requests.get(api_url("/pilot/info"), timeout=INFO_TIMEOUT_SECONDS)
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _submit(payload: dict[str, Any]) -> None:
    st.session_state["agent_unavailable"] = False
    try:
        response = requests.post(
            api_url("/pilot/answers"),
            json=payload,
            timeout=ANSWER_TIMEOUT_SECONDS,
        )
    except requests.RequestException:
        st.session_state["result"] = None
        st.session_state["request_error"] = True
        st.session_state["discovery_trace"] = None
        return

    if response.status_code == 503:
        st.session_state["result"] = None
        st.session_state["agent_unavailable"] = True
        st.session_state["discovery_trace"] = None
        return

    try:
        body = response.json()
    except ValueError:
        body = None
    if response.status_code != 200 or not isinstance(body, dict):
        st.session_state["result"] = None
        st.session_state["request_error"] = True
        st.session_state["discovery_trace"] = None
        return

    st.session_state["request_error"] = False
    st.session_state["result"] = body
    status = body.get("status")
    missing_field = body.get("missing_field")
    if (
        status == "needs_clarification"
        and missing_field == "offense"
        and payload.get("offense") is None
    ):
        st.session_state["discovery_trace"] = {
            "suggested_offense": body.get("suggested_offense"),
            "tool_calls": body.get("tool_calls", []),
            "observed_version_ids": body.get("observed_version_ids", []),
        }
    elif status == "answered" or (
        status == "needs_clarification" and missing_field == "ordinary_conduct"
    ):
        pass
    else:
        st.session_state["discovery_trace"] = None


st.set_page_config(page_title="Tra cứu mức phạt xe máy theo ngày", page_icon="⚖️")
st.title("Tra cứu mức phạt xe máy theo ngày")
st.warning("Bản thử nghiệm, không tư vấn pháp lý")
st.caption(
    "Chỉ nhập tình huống giả định, không nhập thông tin cá nhân hoặc vụ việc thật."
)

if "result" not in st.session_state:
    st.session_state["result"] = None
if "agent_mode" not in st.session_state:
    st.session_state["agent_mode"] = False
if "agent_unavailable" not in st.session_state:
    st.session_state["agent_unavailable"] = False
if "request_error" not in st.session_state:
    st.session_state["request_error"] = False
if "submitted_payload" not in st.session_state:
    st.session_state["submitted_payload"] = None
if "stale_result" not in st.session_state:
    st.session_state["stale_result"] = False
if "discovery_trace" not in st.session_state:
    st.session_state["discovery_trace"] = None
if "snapshot_id" not in st.session_state:
    st.session_state["snapshot_id"] = None

info = _load_info()
if info is None:
    st.session_state["result"] = None
    st.session_state["discovery_trace"] = None
    st.session_state["stale_result"] = False
    st.session_state["agent_unavailable"] = False
    st.session_state["request_error"] = False
    st.error("Không thể kết nối LegalQA Pilot API. Vui lòng kiểm tra dịch vụ cục bộ.")
    st.stop()

current_snapshot = info["snapshot_id"]
if st.session_state["snapshot_id"] != current_snapshot:
    if st.session_state["snapshot_id"] is not None:
        st.session_state["result"] = None
        st.session_state["discovery_trace"] = None
        st.session_state["submitted_payload"] = None
        st.session_state["stale_result"] = False
        st.session_state["agent_unavailable"] = False
        st.session_state["request_error"] = False
    st.session_state["snapshot_id"] = current_snapshot

coverage_from = date.fromisoformat(info["coverage_from"])
coverage_through = date.fromisoformat(info["coverage_through"])
alias_status = "bật" if info.get("aliases_enabled") else "tắt"
st.info(
    "Phạm vi ngày xảy ra hành vi: "
    f"{coverage_from:%d/%m/%Y} đến {coverage_through:%d/%m/%Y} "
    f"(snapshot {info['snapshot_id']}, rà soát {info['reviewed_on']}). "
    f"Trạng thái alias: {alias_status}."
)

st.subheader("Mô tả và ngày xảy ra")
query = st.text_area(
    "Mô tả ngắn hành vi giả định",
    max_chars=500,
    placeholder="Ví dụ: Một người lái xe máy đi thẳng qua khi đèn đỏ.",
)

date_known = st.checkbox("Đã biết ngày xảy ra", value=False)
incident_date = (
    st.date_input(
        "Ngày xảy ra hành vi",
        value=None,
        min_value=date(2020, 1, 1),
        max_value=date(2030, 12, 31),
        format="YYYY-MM-DD",
    )
    if date_known
    else None
)

st.subheader("Điều kiện áp dụng")
profile_labels: dict[str, str] = {}
for field, label in PROFILE_FIELDS:
    if field == "ordinary_conduct":
        continue
    profile_labels[field] = st.selectbox(
        label,
        TRISTATE_OPTIONS,
        index=0,
        key=f"profile_{field}",
    )
    if (
        st.session_state.get("result")
        and st.session_state["result"].get("missing_field") == field
    ):
        st.caption("← Vui lòng xác nhận nội dung này.")

st.subheader("Xác nhận hành vi")
offense_label = st.selectbox(
    "Xác nhận hành vi",
    tuple(OFFENSE_OPTIONS),
    index=0,
    key="offense_confirmation",
)
if (
    st.session_state.get("result")
    and st.session_state["result"].get("missing_field") == "offense"
):
    st.caption("← Vui lòng tự chọn một hành vi nếu bạn xác nhận.")

profile_labels["ordinary_conduct"] = st.selectbox(
    PROFILE_LABELS["ordinary_conduct"],
    TRISTATE_OPTIONS,
    index=0,
    key="profile_ordinary_conduct",
)
if (
    st.session_state.get("result")
    and st.session_state["result"].get("missing_field") == "ordinary_conduct"
):
    st.caption("← Vui lòng xác nhận nội dung này.")

agent_mode = st.checkbox(
    "Thử nghiệm tác tử đọc bằng chứng",
    key="agent_mode",
    help="Tác tử chỉ hỗ trợ gợi ý hành vi; câu trả lời vẫn qua cổng bằng chứng cố định.",
)

current_payload = build_payload(
    query=query,
    date_known=date_known,
    incident_date=incident_date,
    offense_label=offense_label,
    profile_labels=profile_labels,
    agent_mode=agent_mode,
)
if st.session_state["submitted_payload"] is not None:
    if current_payload != st.session_state["submitted_payload"]:
        changed_fields = _changed_payload_fields(
            current_payload, st.session_state["submitted_payload"]
        )
        keep_trace = (
            bool(changed_fields)
            and changed_fields <= TRACE_CHANGE_FIELDS
            and current_payload["profile"]["ordinary_conduct"] is not False
        )
        if not keep_trace:
            st.session_state["discovery_trace"] = None
        st.session_state["result"] = None
        st.session_state["agent_unavailable"] = False
        st.session_state["request_error"] = False
        st.session_state["stale_result"] = True

if st.button("Kiểm tra mức phạt", type="primary"):
    st.session_state["submitted_payload"] = current_payload
    st.session_state["stale_result"] = False
    st.session_state["snapshot_id"] = current_snapshot
    _submit(current_payload)

if st.session_state["stale_result"]:
    st.info("Thông tin đã thay đổi. Vui lòng gửi lại để xem kết quả mới.")

if st.session_state["agent_unavailable"]:
    st.error(
        "Tác tử không khả dụng (HTTP 503). Không có câu trả lời nào được thay thế ngầm."
    )
    st.button(
        "Chuyển sang chế độ cố định",
        on_click=_set_fixed_mode,
        key="switch_fixed",
    )

if st.session_state["request_error"]:
    st.error(
        "Yêu cầu không hợp lệ hoặc không thể gửi đến LegalQA Pilot API. "
        "Vui lòng kiểm tra mô tả và các trường bắt buộc."
    )

if st.session_state["result"] is not None:
    _render_result(st.session_state["result"])
