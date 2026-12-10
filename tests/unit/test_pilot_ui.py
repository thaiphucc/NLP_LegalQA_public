"""Focused AppTest checks for the standalone pilot UI.

All HTTP calls are mocked; browser-level verification remains a separate step.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import requests


APP = Path(__file__).resolve().parents[2] / "streamlit_ui" / "pilot_app.py"
INFO = {
    "snapshot_id": "vn-motorcycle-pilot-test",
    "reviewed_on": "2026-12-10",
    "coverage_from": "2024-12-01",
    "coverage_through": "2025-01-31",
    "default_mode": "fixed",
    "aliases_enabled": False,
}
ANSWERED = {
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
            "source_url": "https://datafiles.chinhphu.vn/cpp/files/vbpq/2025/01/168-nd-cp.signed.pdf",
            "attachment_sha256": "7" * 64,
            "quote": "7. Phạt tiền từ 4.000.000 đồng đến 6.000.000 đồng.",
        },
        {
            "kind": "conduct",
            "document_number": "168/2024/NĐ-CP",
            "locator": "Điều 7 khoản 7 điểm c; signed PDF, trang in 20",
            "source_url": "https://datafiles.chinhphu.vn/cpp/files/vbpq/2025/01/168-nd-cp.signed.pdf",
            "attachment_sha256": "7" * 64,
            "quote": "c) Không chấp hành hiệu lệnh của đèn tín hiệu giao thông;",
        },
        {
            "kind": "transition",
            "document_number": "168/2024/NĐ-CP",
            "locator": "Điều 52 khoản 8 điểm d; signed PDF, trang in 109",
            "source_url": "https://datafiles.chinhphu.vn/cpp/files/vbpq/2025/01/168-nd-cp.signed.pdf",
            "attachment_sha256": "7" * 64,
            "quote": "d) Bãi bỏ Điều 6 Nghị định số 100/2019/NĐ-CP;",
        },
    ],
    "observed_version_ids": ["red_light@2025-01-01"],
    "tool_calls": [],
}
MISSING_DATE = {
    "status": "needs_clarification",
    "reason": "missing_date",
    "answer": "Vui lòng cho biết ngày xảy ra hành vi.",
    "missing_field": "incident_date",
    "suggested_offense": None,
    "version_id": None,
    "fine_min_vnd": None,
    "fine_max_vnd": None,
    "sources": [],
    "observed_version_ids": [],
    "tool_calls": [],
}
SUGGESTION = {
    "status": "needs_clarification",
    "reason": "missing_offense",
    "answer": "Vui lòng xác nhận một trong ba hành vi.",
    "missing_field": "offense",
    "suggested_offense": "red_light",
    "version_id": None,
    "fine_min_vnd": None,
    "fine_max_vnd": None,
    "sources": [],
    "observed_version_ids": ["red_light@2025-01-01"],
    "tool_calls": [{"action": "search", "outcome": "candidates:1"}],
}


def _response(payload, status_code=200):
    response = requests.Response()
    response.status_code = status_code
    response._content = json.dumps(payload, ensure_ascii=False).encode()
    response.headers["Content-Type"] = "application/json"
    return response


@pytest.fixture
def app_test(monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    calls = []

    def start(*, answer=MISSING_DATE, status_code=200, info=INFO):
        def get(url, **kwargs):
            assert url == "http://127.0.0.1:8001/pilot/info"
            assert kwargs["timeout"] == 5
            return _response(info)

        def post(url, *, json, timeout):
            calls.append({"url": url, "json": json, "timeout": timeout})
            return _response(answer, status_code=status_code)

        monkeypatch.setattr(requests, "get", get)
        monkeypatch.setattr(requests, "post", post)
        return testing.AppTest.from_file(str(APP)).run(), calls

    return start


def test_ordinary_conduct_copy_defines_narrow_scope(app_test) -> None:
    app, _calls = app_test()

    label = app.selectbox(key="profile_ordinary_conduct").label

    assert "đi thẳng qua khi không có giấy phép riêng" in label
    assert "chính người lái không đội mũ bảo hiểm của mình" in label
    assert "sai làn cùng chiều trên phần đường xe chạy" in label
    assert "không phải đi trên hè phố" in label
    assert "làn ngược chiều" in label
    assert "dải phân cách cố định" in label
    assert "hãy hỏi thay vì suy đoán" in label


def test_public_road_question_excludes_private_and_restricted_roads(app_test) -> None:
    app, _calls = app_test()

    label = app.selectbox(key="profile_public_road_vn").label

    assert "đường công cộng" in label
    assert "đường nội bộ" in label
    assert "khu vực hạn chế" in label


def test_date_is_not_prefilled_or_submitted_until_explicitly_selected(app_test) -> None:
    app, calls = app_test()

    app.checkbox[0].check().run()

    assert app.date_input[0].value is None

    next(
        button for button in app.button if button.label == "Kiểm tra mức phạt"
    ).click().run()

    assert calls[-1]["json"]["incident_date"] is None


def test_changed_inputs_remove_stale_answer(app_test) -> None:
    app, _calls = app_test(answer=ANSWERED)

    next(
        button for button in app.button if button.label == "Kiểm tra mức phạt"
    ).click().run()
    assert any("4.000.000 đồng" in item.value for item in app.markdown)

    app.checkbox(key="agent_mode").check().run()

    assert not any("4.000.000 đồng" in item.value for item in app.markdown)
    assert any("Thông tin đã thay đổi" in item.value for item in app.info)


def test_pilot_api_base_default_and_actual_coverage_are_visible(app_test) -> None:
    app, _calls = app_test()

    assert not app.exception
    assert any(
        "Bản thử nghiệm, không tư vấn pháp lý" in item.value for item in app.warning
    )
    info_text = " ".join(item.value for item in app.info)
    assert "01/12/2024" in info_text
    assert "31/01/2025" in info_text
    assert "vn-motorcycle-pilot-test" in info_text


def test_missing_date_response_names_exact_field(app_test) -> None:
    app, calls = app_test()

    next(
        button for button in app.button if button.label == "Kiểm tra mức phạt"
    ).click().run()

    assert calls[0]["url"] == "http://127.0.0.1:8001/pilot/answers"
    assert calls[0]["json"]["incident_date"] is None
    assert any("ngày xảy ra hành vi" in item.value for item in app.warning)


def test_suggestion_does_not_change_offense_selector(app_test) -> None:
    app, calls = app_test(answer=SUGGESTION)

    next(
        button for button in app.button if button.label == "Kiểm tra mức phạt"
    ).click().run()

    assert app.selectbox(key="offense_confirmation").value == "Chưa xác nhận"
    assert any("Gợi ý hành vi" in item.value for item in app.info)
    assert not app.exception

    app.selectbox(key="offense_confirmation").select("Vượt đèn tín hiệu").run()
    next(
        button for button in app.button if button.label == "Kiểm tra mức phạt"
    ).click().run()

    assert calls[-1]["json"]["offense"] == "red_light"


def test_agent_503_is_explicit_and_switch_clears_agent_mode(app_test) -> None:
    app, calls = app_test(answer={"detail": "Pilot agent unavailable"}, status_code=503)

    app.checkbox(key="agent_mode").check().run()
    next(
        button for button in app.button if button.label == "Kiểm tra mức phạt"
    ).click().run()

    assert calls[-1]["json"]["mode"] == "agent"
    assert any("HTTP 503" in item.value for item in app.error)
    assert app.session_state["agent_unavailable"] is True

    app.button(key="switch_fixed").click().run()

    assert app.session_state["agent_mode"] is False
    assert app.session_state["agent_unavailable"] is False
    assert len(calls) == 1


def test_answered_renders_quotes_and_groups_transition(app_test) -> None:
    app, _calls = app_test(answer=ANSWERED)

    next(
        button for button in app.button if button.label == "Kiểm tra mức phạt"
    ).click().run()

    rendered = "\n".join(
        [item.value for item in app.markdown]
        + [item.value for item in app.caption]
        + [item.value for item in app.text]
        + [item.value for item in app.subheader]
        + [item.label for item in app.button]
    )
    assert not app.exception
    assert "4.000.000 đồng đến 6.000.000 đồng" in rendered
    assert "Điều 7 khoản 7 điểm c; signed PDF, trang in 20" in rendered
    assert "c) Không chấp hành hiệu lệnh của đèn tín hiệu giao thông;" in rendered
    assert "Căn cứ hành vi và mức phạt" in rendered
    assert "Căn cứ chuyển tiếp" in rendered
    assert "Điều 52 khoản 8 điểm d; signed PDF, trang in 109" in rendered
    links = app.get("link_button")
    assert any(
        "Mở nguồn chính thức" in link.proto.label
        and link.proto.url.startswith("https://datafiles.chinhphu.vn/")
        for link in links
    )
