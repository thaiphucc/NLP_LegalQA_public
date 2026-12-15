"""AppTest checks for the unified two-stream Streamlit workspace.

All HTTP calls are mocked at the ``requests`` boundary; navigation runs the
selected page script only.
"""

from __future__ import annotations

import copy
import json
from datetime import date
from pathlib import Path

import pytest
import requests


WORKSPACE = Path(__file__).resolve().parents[2] / "streamlit_ui" / "workspace.py"
INFO = {
    "snapshot_id": "vn-motorcycle-pilot-test",
    "reviewed_on": "2026-12-10",
    "coverage_from": "2024-12-01",
    "coverage_through": "2025-01-31",
    "default_mode": "fixed",
    "aliases_enabled": False,
}
PILOT_ANSWERED = {
    "status": "answered",
    "reason": "verified",
    "answer": (
        "Mức phạt tiền cơ bản theo dữ liệu đã kiểm chứng cho hành vi "
        "không chấp hành hiệu lệnh của đèn tín hiệu giao thông, "
        "ngày 01/01/2025: từ 4.000.000 đồng đến 6.000.000 đồng."
    ),
    "missing_field": None,
    "suggested_offense": None,
    "version_id": "red_light@2025-01-01",
    "fine_min_vnd": 4000000,
    "fine_max_vnd": 6000000,
    "sources": [
        {
            "kind": "amount",
            "document_number": "168/2024/NĐ-CP",
            "locator": "Điều 7 khoản 7; signed PDF, trang in 19",
            "source_url": (
                "https://datafiles.chinhphu.vn/cpp/files/vbpq/2025/01/"
                "168-nd-cp.signed.pdf"
            ),
            "attachment_sha256": "7" * 64,
            "quote": "7. Phạt tiền từ 4.000.000 đồng đến 6.000.000 đồng.",
        }
    ],
    "observed_version_ids": ["red_light@2025-01-01"],
    "tool_calls": [],
}
CHAT_RESPONSE = {
    "answer": "Demo mode: câu trả lời mẫu cho hành vi không đội mũ bảo hiểm.",
    "intent": "retrieve",
    "sources": [],
    "timings": {},
    "rewritten_query": "không đội mũ bảo hiểm phạt bao nhiêu",
    "sub_queries": [],
    "cypher_query": None,
}


def _response(payload, status_code=200):
    response = requests.Response()
    response.status_code = status_code
    response._content = json.dumps(payload, ensure_ascii=False).encode()
    response.headers["Content-Type"] = "application/json"
    return response


def _all_text(app) -> str:
    parts = []
    for collection in (
        app.markdown,
        app.text,
        app.caption,
        app.info,
        app.warning,
        app.error,
        app.subheader,
        app.title,
    ):
        parts.extend(getattr(item, "value", "") for item in collection)
    for panel in app.expander:
        parts.append(panel.label)
        for name in ("markdown", "text", "caption"):
            try:
                elements = getattr(panel, name)
            except AttributeError:
                continue
            parts.extend(getattr(item, "value", "") for item in elements)
    for message in app.chat_message:
        for name in ("markdown", "text", "caption", "code"):
            try:
                elements = getattr(message, name)
            except AttributeError:
                continue
            parts.extend(getattr(item, "value", "") for item in elements)
    return "\n".join(parts)


def _submit_pilot_answer(app) -> None:
    app.checkbox[0].check().run()
    app.date_input[0].set_value(date(2025, 1, 1)).run()
    app.selectbox(key="offense_confirmation").select("Vượt đèn tín hiệu").run()
    next(
        button for button in app.button if button.label == "Kiểm tra mức phạt"
    ).click().run()


@pytest.fixture
def workspace(monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.delenv("LEGALQA_DEMO", raising=False)
    monkeypatch.delenv("API_BASE", raising=False)
    monkeypatch.delenv("PILOT_API_BASE", raising=False)
    calls = []
    state = {
        "pilot_info": INFO,
        "health": {
            "status": "ok",
            "ready": True,
            "demo_mode": True,
            "provider": "demo",
            "model": "offline-demo",
        },
        "ready_status": 200,
        "pilot_answer": PILOT_ANSWERED,
        "chat_answer": CHAT_RESPONSE,
    }

    def get(url, **kwargs):
        calls.append(("GET", url, copy.deepcopy(kwargs)))
        if url.endswith("/pilot/info"):
            if state["pilot_info"] is None:
                raise requests.ConnectionError("pilot info unavailable")
            return _response(state["pilot_info"])
        if url.endswith("/health"):
            return _response(state["health"])
        if url.endswith("/ready"):
            if state["ready_status"] != 200:
                return _response(
                    {"detail": "Components are initializing"},
                    state["ready_status"],
                )
            return _response({"status": "ready", "mode": "demo"})
        raise AssertionError(f"unexpected GET {url}")

    def post(url, **kwargs):
        calls.append(("POST", url, copy.deepcopy(kwargs)))
        if url.endswith("/pilot/answers"):
            return _response(state["pilot_answer"])
        if url.endswith("/chat"):
            return _response(state["chat_answer"])
        raise AssertionError(f"unexpected POST {url}")

    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(requests, "post", post)

    def start():
        return testing.AppTest.from_file(str(WORKSPACE)).run()

    return start, calls, state


def test_first_page_calls_only_pilot_info_and_navigation_never_posts(workspace) -> None:
    start, calls, _state = workspace

    app = start()

    assert not app.exception
    assert calls == [
        (
            "GET",
            "http://127.0.0.1:8001/pilot/info",
            {"timeout": 5},
        )
    ]
    text = _all_text(app)
    assert "Tra cứu mức phạt xe máy theo ngày" in text
    assert "Hỏi đáp và tư vấn về luật Giao thông" not in text
    assert not app.chat_input

    app.switch_page("app.py").run()

    assert not app.exception
    assert not [call for call in calls if call[0] == "POST"]
    urls = [call[1] for call in calls]
    assert any(url.endswith("/health") for url in urls)
    assert any(url.endswith("/ready") for url in urls)
    assert not any(url.endswith("/chat") for url in urls)
    chat_text = _all_text(app)
    assert "Hỏi đáp và tư vấn về luật Giao thông" in chat_text
    assert "Tra cứu mức phạt xe máy theo ngày" not in chat_text
    assert (
        "Hỏi đáp qua API riêng. Xem chế độ và trạng thái kết nối ở thanh bên."
        in chat_text
    )
    assert "profile_ordinary_conduct" not in app.session_state.filtered_state
    assert "result" not in app.session_state.filtered_state


def test_switching_clears_previous_page_state_but_rerun_keeps_chat(workspace) -> None:
    start, _calls, _state = workspace
    app = start()

    app.text_area[0].set_value("tình huống chỉ thuộc pilot").run()
    app.selectbox(key="profile_ordinary_conduct").select("Có").run()
    assert "profile_ordinary_conduct" in app.session_state.filtered_state

    app.switch_page("app.py").run()
    assert "profile_ordinary_conduct" not in app.session_state.filtered_state
    assert "tình huống chỉ thuộc pilot" not in _all_text(app)

    app.chat_input[0].set_value("không đội mũ bảo hiểm phạt bao nhiêu").run()
    assert "Demo mode: câu trả lời mẫu cho hành vi không đội mũ bảo hiểm." in (
        _all_text(app)
    )
    assert len(app.session_state["messages"]) == 2

    app.run()
    assert len(app.session_state["messages"]) == 2

    app.switch_page("pilot_app.py").run()
    assert "messages" not in app.session_state.filtered_state
    assert "chat_history" not in app.session_state.filtered_state
    assert "Demo mode: câu trả lời mẫu" not in _all_text(app)
    assert "Tra cứu mức phạt xe máy theo ngày" in _all_text(app)
    assert "profile_ordinary_conduct" in app.session_state.filtered_state

    app.switch_page("app.py").run()
    assert "profile_ordinary_conduct" not in app.session_state.filtered_state
    assert app.session_state["messages"] == []


def test_demo_mode_notice_follows_ui_environment(workspace, monkeypatch) -> None:
    start, _calls, _state = workspace
    monkeypatch.setenv("LEGALQA_DEMO", "1")

    app = start().switch_page("app.py").run()

    text = _all_text(app)
    assert (
        "Chế độ mẫu: câu trả lời, nguồn và thời gian đều là dữ liệu minh họa." in text
    )
    assert "Hỏi đáp qua API riêng" not in text


def test_chat_ready_503_disables_chat_then_pilot_still_answers(workspace) -> None:
    start, calls, state = workspace
    state["ready_status"] = 503

    app = start().switch_page("app.py").run()

    assert app.chat_input[0].disabled
    assert any("API chưa sẵn sàng" in item.value for item in app.warning)
    assert not [call for call in calls if call[0] == "POST"]

    app.switch_page("pilot_app.py").run()
    assert not app.exception
    _submit_pilot_answer(app)

    assert "4.000.000 đồng" in _all_text(app)
    assert [call for call in calls if call[0] == "POST"][-1][1].endswith(
        "/pilot/answers"
    )


def test_missing_pilot_info_still_allows_switching_to_chat(workspace) -> None:
    start, calls, state = workspace
    state["pilot_info"] = None

    app = start()

    assert not app.exception
    assert "Không thể kết nối LegalQA Pilot API" in _all_text(app)
    assert "Tra cứu mức phạt xe máy theo ngày" in _all_text(app)

    app.switch_page("app.py").run()

    assert not app.exception
    assert not [call for call in calls if call[0] == "POST"]
    text = _all_text(app)
    assert "Hỏi đáp và tư vấn về luật Giao thông" in text
    assert (
        "Hỏi đáp qua API riêng. Xem chế độ và trạng thái kết nối ở thanh bên." in text
    )
