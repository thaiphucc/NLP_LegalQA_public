from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import requests

APP = Path(__file__).resolve().parents[2] / "streamlit_ui" / "app.py"
WORKSPACE = Path(__file__).resolve().parents[2] / "streamlit_ui" / "workspace.py"
PILOT_INFO = {
    "snapshot_id": "vn-motorcycle-pilot-test",
    "reviewed_on": "2026-12-10",
    "coverage_from": "2024-12-01",
    "coverage_through": "2025-01-31",
    "default_mode": "fixed",
    "aliases_enabled": False,
}
EV1 = "ev_0123abcd_1"
EV2 = "ev_0123abcd_2"
EV3 = "ev_0123abcd_3"
SOURCE_A = {
    "uid": "168/2024/NĐ-CP::article::6::clause::1::point::a",
    "label": "Point",
    "score": None,
    "evidence_id": EV1,
    "uid_formatted": "Điểm a Khoản 1 Điều 6 168/2024/NĐ-CP",
    "context_snippet": "Ngữ cảnh A",
    "evidence_excerpt": "Trích đoạn A",
    "document_number": "168/2024/NĐ-CP",
    "document_title": "Nghị định 168",
    "source_url": "https://example.test/a",
    "effective_date": "2025-01-01",
    "status": "Còn hiệu lực",
    "amended_by": [],
}
SOURCE_B = {
    **SOURCE_A,
    "uid": "168/2024/NĐ-CP::article::7::clause::2::point::b",
    "evidence_id": EV2,
    "uid_formatted": "Điểm b Khoản 2 Điều 7 168/2024/NĐ-CP",
    "context_snippet": "Ngữ cảnh B",
    "evidence_excerpt": "Trích đoạn B",
}
SOURCE_C = {
    **SOURCE_A,
    "uid": "168/2024/NĐ-CP::article::8::clause::3::point::c",
    "evidence_id": EV3,
    "uid_formatted": "Điểm c Khoản 3 Điều 8 168/2024/NĐ-CP",
    "context_snippet": "Ngữ cảnh C",
    "evidence_excerpt": "Trích đoạn C",
}
AGENT_RESPONSE = {
    "answer": "Nhận định A.\nNhận định B.",
    "intent": "retrieve",
    "mode": "real",
    "strategy": "agent",
    "status": "answered",
    "stop_reason": "verified",
    "claims": [
        {"text": "Nhận định A.", "evidence_ids": [EV2]},
        {"text": "Nhận định B.", "evidence_ids": [EV1]},
    ],
    "sources": [SOURCE_A, SOURCE_B, SOURCE_C],
    "trace": [
        {
            "step": 0,
            "event": "model",
            "purpose_code": "research",
            "result_code": "read_provision",
            "elapsed_ms": 12,
            "input_tokens": 10,
            "output_tokens": 4,
            "content": "SECRET_PROMPT_CONTENT",
        },
        {
            "step": 1,
            "event": "tool",
            "purpose_code": "read_provision",
            "result_code": "ok",
            "tool": "read_provision",
            "uid": "168/2024/NĐ-CP::article::6",
            "candidate_count": 1,
            "elapsed_ms": 8,
        },
    ],
    "missing": ["Loại xe"],
    "timings": {"total": 1.2},
}


def _response(payload, status_code=200):
    response = requests.Response()
    response.status_code = status_code
    response._content = json.dumps(payload, ensure_ascii=False).encode()
    response.headers["Content-Type"] = "application/json"
    return response


def _expander_text(panel) -> str:
    parts = [panel.label]
    for name in ("markdown", "text", "caption"):
        try:
            elements = getattr(panel, name)
        except AttributeError:
            continue
        parts.extend(getattr(item, "value", "") for item in elements)
    return "\n".join(parts)


def _all_visible_text(app) -> str:
    parts = []
    for collection in (
        app.markdown,
        app.text,
        app.caption,
        app.info,
        app.warning,
        app.error,
    ):
        parts.extend(getattr(item, "value", "") for item in collection)
    for panel in app.expander:
        parts.append(_expander_text(panel))
    return "\n".join(parts)


@pytest.fixture
def agent_chat(monkeypatch):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    state = {
        "runtime": "agent",
        "chat_response": copy.deepcopy(AGENT_RESPONSE),
        "post_error": None,
        "requests": [],
        "posts": [],
    }

    def get(url, **kwargs):
        state["requests"].append(("GET", url, kwargs))
        if url.endswith("/health"):
            return _response(
                {
                    "status": "ok",
                    "ready": True,
                    "demo_mode": False,
                    "runtime": state["runtime"],
                    "provider": "opencode-go",
                    "model": "glm-test-model",
                    "reranker_device": "cpu",
                }
            )
        if url.endswith("/ready"):
            return _response(
                {
                    "status": "ready",
                    "mode": "real",
                    "runtime": state["runtime"],
                }
            )
        if url.endswith("/pilot/info"):
            return _response(PILOT_INFO)
        raise AssertionError(f"unexpected GET {url}")

    def post(url, *, json, timeout):
        state["posts"].append(copy.deepcopy(json))
        if state["post_error"] is not None:
            raise state["post_error"]
        return _response(state["chat_response"])

    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(requests, "post", post)

    def start():
        return app_test.from_file(str(APP)).run()

    return start, state


def test_agent_payload_is_minimal_and_keeps_conversation_id(agent_chat):
    start, state = agent_chat
    app = start()
    conversation_id = app.session_state["conversation_id"]

    app.chat_input[0].set_value("Câu hỏi một").run()

    assert not app.exception
    first_payload = state["posts"][0]
    assert set(first_payload) == {"query", "chat_history", "conversation_id"}
    assert first_payload["query"] == "Câu hỏi một"
    assert first_payload["chat_history"] == []
    assert first_payload["conversation_id"] == conversation_id

    messages = app.session_state["messages"]
    assert len(messages) == 2
    assistant = messages[1]
    assert assistant["strategy"] == "agent"
    assert assistant["status"] == "answered"
    assert assistant["stop_reason"] == "verified"
    assert assistant["missing"] == ["Loại xe"]
    assert assistant["claims"] == AGENT_RESPONSE["claims"]
    assert assistant["trace"] == AGENT_RESPONSE["trace"]
    assert assistant["sources"] == AGENT_RESPONSE["sources"]

    app.chat_input[0].set_value("Câu hỏi hai").run()

    assert not app.exception
    second_payload = state["posts"][1]
    assert set(second_payload) == {"query", "chat_history", "conversation_id"}
    assert second_payload["conversation_id"] == conversation_id
    assert second_payload["chat_history"] == [
        {"role": "user", "content": "Câu hỏi một"},
        {"role": "assistant", "content": AGENT_RESPONSE["answer"]},
    ]


def test_agent_renders_sources_by_evidence_id_without_fake_score(agent_chat):
    start, _state = agent_chat
    app = start()

    app.chat_input[0].set_value("Câu hỏi").run()

    assert not app.exception
    source_expanders = [
        panel for panel in app.expander if panel.label.startswith("Xem căn cứ")
    ]
    assert [panel.label for panel in source_expanders] == [
        "Xem căn cứ · Điểm b Khoản 2 Điều 7 168/2024/NĐ-CP",
        "Xem căn cứ · Điểm a Khoản 1 Điều 6 168/2024/NĐ-CP",
    ]
    first_card = source_expanders[0].markdown[0].value
    second_card = source_expanders[1].markdown[0].value
    assert "Trích đoạn B" in first_card
    assert "Trích đoạn A" not in first_card
    assert "Trích đoạn A" in second_card
    assert "Trích đoạn C" not in _all_visible_text(app)
    assert "score:" not in _all_visible_text(app)
    assert "score: None" not in _all_visible_text(app)

    visible = _all_visible_text(app)
    assert visible.count("Nhận định A.") == 1
    assert visible.count("Nhận định B.") == 1
    assert "Loại xe" in visible
    assert "Trạng thái: answered" in visible
    trace_panels = [panel for panel in app.expander if panel.label == "Chi tiết agent"]
    assert len(trace_panels) == 1
    trace_text = _expander_text(trace_panels[0])
    assert "read_provision" in trace_text
    assert "candidates=1" in trace_text
    assert "tokens=10/4" in trace_text
    assert "Lý do dừng: verified" in trace_text
    assert "SECRET_PROMPT_CONTENT" not in trace_text


def test_agent_partial_answer_does_not_duplicate_missing_disclosure(agent_chat):
    start, state = agent_chat
    missing_item = "Phần 2 chưa đủ căn cứ kiểm chứng: temporal_basis_missing."
    state["chat_response"] = {
        "answer": (
            "Nhận định A.\n\n"
            "Chưa đủ căn cứ để kết luận đầy đủ các phần sau:\n"
            f"- {missing_item}"
        ),
        "intent": "retrieve",
        "mode": "real",
        "strategy": "agent",
        "status": "answered",
        "stop_reason": "partial_verification",
        "claims": [{"text": "Nhận định A.", "evidence_ids": [EV1]}],
        "sources": [SOURCE_A],
        "trace": [],
        "missing": [missing_item],
        "timings": {"total": 0.3},
    }
    app = start()

    app.chat_input[0].set_value("Câu hỏi nhiều vế").run()

    assert not app.exception
    visible = _all_visible_text(app)
    assert visible.count("Nhận định A.") == 1
    assert visible.count(missing_item) == 1
    assert not any("Phần chưa đủ căn cứ" in item.value for item in app.warning)
    assert any(panel.label.startswith("Xem căn cứ") for panel in app.expander)


def test_agent_clarification_status_is_visible_and_history_preserved(agent_chat):
    start, state = agent_chat
    state["chat_response"] = {
        "answer": "Bạn cho biết loại xe được không?",
        "intent": "retrieve",
        "mode": "real",
        "strategy": "agent",
        "status": "clarification",
        "stop_reason": "clarification_requested",
        "claims": [],
        "sources": [],
        "trace": [],
        "missing": [],
        "timings": {"total": 0.2},
    }
    app = start()
    conversation_id = app.session_state["conversation_id"]

    app.chat_input[0].set_value("Câu hỏi thiếu loại xe").run()
    visible = _all_visible_text(app)
    assert "Trạng thái: clarification" in visible
    assert "Bạn cho biết loại xe được không?" in visible

    app.chat_input[0].set_value("Xe máy").run()
    assert state["posts"][1]["conversation_id"] == conversation_id
    assert state["posts"][1]["chat_history"] == [
        {"role": "user", "content": "Câu hỏi thiếu loại xe"},
        {
            "role": "assistant",
            "content": "Bạn cho biết loại xe được không?",
        },
    ]


def test_clear_chat_rotates_conversation_id(agent_chat):
    start, _state = agent_chat
    app = start()
    app.chat_input[0].set_value("Câu hỏi").run()
    old_id = app.session_state["conversation_id"]
    assert app.session_state["messages"]

    next(
        button for button in app.button if "Xóa cuộc trò chuyện" in button.label
    ).click().run()

    assert not app.exception
    assert app.session_state["messages"] == []
    assert app.session_state["chat_history"] == []
    assert app.session_state["conversation_id"] != old_id


def test_runtime_switch_clears_chat_and_rerun_keeps_it(agent_chat):
    start, state = agent_chat
    state["runtime"] = "pipeline"
    state["chat_response"] = {
        "answer": "Câu trả lời pipeline.",
        "intent": "retrieve",
        "mode": "real",
        "sources": [],
        "timings": {},
    }
    app = start()
    app.chat_input[0].set_value("Câu hỏi pipeline").run()
    old_id = app.session_state["conversation_id"]
    assert len(app.session_state["messages"]) == 2
    assert set(state["posts"][0]) != {"query", "chat_history", "conversation_id"}

    app.run()
    assert len(app.session_state["messages"]) == 2
    assert app.session_state["conversation_id"] == old_id

    state["runtime"] = "agent"
    app.run()

    assert not app.exception
    assert app.session_state["messages"] == []
    assert app.session_state["chat_history"] == []
    assert app.session_state["conversation_id"] != old_id


def test_connection_and_timeout_errors_keep_conversation_id(agent_chat):
    start, state = agent_chat
    app = start()
    conversation_id = app.session_state["conversation_id"]

    state["post_error"] = requests.exceptions.ConnectionError("offline")
    app.chat_input[0].set_value("Câu hỏi khi mất kết nối").run()
    assert "Cannot connect to the API server" in "\n".join(
        item.value for item in app.error
    )
    assert app.session_state["conversation_id"] == conversation_id
    assert "Nhận định A." not in _all_visible_text(app)

    state["post_error"] = requests.exceptions.Timeout("slow")
    app.chat_input[0].set_value("Câu hỏi quá hạn").run()
    assert any("timeout" in item.value.lower() for item in app.error)
    assert app.session_state["conversation_id"] == conversation_id


def test_agent_payload_trims_history_to_last_forty_messages(agent_chat):
    start, state = agent_chat
    app = start()
    app.session_state["chat_history"] = [
        {
            "role": "user" if index % 2 == 0 else "assistant",
            "content": f"msg-{index}",
        }
        for index in range(60)
    ]
    app.run()

    app.chat_input[0].set_value("Câu hỏi mới").run()

    assert not app.exception
    payload = state["posts"][0]
    assert len(payload["chat_history"]) == 40
    assert payload["chat_history"][0] == {"role": "user", "content": "msg-20"}
    assert payload["chat_history"][-1] == {
        "role": "assistant",
        "content": "msg-59",
    }


def test_page_switch_clears_conversation_id(agent_chat):
    start, state = agent_chat
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    app = app_test.from_file(str(WORKSPACE)).run()
    app.switch_page("app.py").run()
    conversation_id = app.session_state["conversation_id"]

    app.chat_input[0].set_value("Câu hỏi").run()
    assert len(app.session_state["messages"]) == 2
    assert state["posts"][0]["conversation_id"] == conversation_id

    app.switch_page("pilot_app.py").run()
    app.switch_page("app.py").run()

    assert not app.exception
    assert app.session_state["messages"] == []
    assert app.session_state["conversation_id"] != conversation_id
