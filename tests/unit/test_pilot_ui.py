"""Focused AppTest checks for the standalone pilot UI.

All HTTP calls are mocked; browser-level verification remains a separate step.
"""

from __future__ import annotations

import json
from datetime import date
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
HELMET_SUGGESTION = {
    **SUGGESTION,
    "suggested_offense": "rider_helmet",
    "observed_version_ids": ["rider_helmet@2025-01-01"],
}
NO_SUGGESTION_TRACE = {
    **SUGGESTION,
    "suggested_offense": None,
    "observed_version_ids": [],
    "tool_calls": [{"action": "search", "outcome": "candidates:0"}],
}
ORDINARY_CONDUCT_MISSING = {
    "status": "needs_clarification",
    "reason": "missing_profile",
    "answer": "Hành vi có đúng trường hợp thông thường trong phạm vi bản thử nghiệm không?",
    "missing_field": "ordinary_conduct",
    "suggested_offense": None,
    "version_id": None,
    "fine_min_vnd": None,
    "fine_max_vnd": None,
    "sources": [],
    "observed_version_ids": [],
    "tool_calls": [],
}
OUT_OF_WINDOW = {
    "status": "insufficient_evidence",
    "reason": "out_of_window",
    "answer": "Bản thử nghiệm chỉ áp dụng cho ngày từ 01/12/2024 đến 31/01/2025.",
    "missing_field": None,
    "suggested_offense": None,
    "version_id": None,
    "fine_min_vnd": None,
    "fine_max_vnd": None,
    "sources": [],
    "observed_version_ids": [],
    "tool_calls": [],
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

    def start(
        *,
        answer=MISSING_DATE,
        status_code=200,
        info=INFO,
        responses=None,
        info_provider=None,
    ):
        def get(url, **kwargs):
            assert url == "http://127.0.0.1:8001/pilot/info"
            assert kwargs["timeout"] == 5
            current_info = info_provider() if info_provider else info
            if current_info is None:
                raise requests.ConnectionError("info unavailable")
            return _response(current_info)

        def post(url, *, json, timeout):
            calls.append({"url": url, "json": json, "timeout": timeout})
            if responses is not None:
                item = responses[min(len(calls) - 1, len(responses) - 1)]
                if isinstance(item, Exception):
                    raise item
                payload, code = item
                return _response(payload, status_code=code)
            return _response(answer, status_code=status_code)

        monkeypatch.setattr(requests, "get", get)
        monkeypatch.setattr(requests, "post", post)
        return testing.AppTest.from_file(str(APP)).run(), calls

    return start


def _button(app, label):
    return next(button for button in app.button if button.label == label)


def _submit(app):
    _button(app, "Kiểm tra mức phạt").click().run()


def _set_date(app, value):
    if not app.checkbox[0].value:
        app.checkbox[0].check().run()
    app.date_input[0].set_value(value).run()


def _set_confirmed_inputs(
    app, *, incident_date=date(2025, 1, 1), offense="Vượt đèn tín hiệu"
):
    _set_date(app, incident_date)
    app.selectbox(key="offense_confirmation").select(offense).run()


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
        parts.extend(item.value for item in collection)
    for panel in app.expander:
        parts.append(panel.label)
        for name in ("markdown", "text", "caption"):
            try:
                elements = getattr(panel, name)
            except AttributeError:
                continue
            parts.extend(getattr(item, "value", "") for item in elements)
    return "\n".join(parts)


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

    _set_confirmed_inputs(app)
    _submit(app)
    assert "4.000.000 đồng" in _all_text(app)

    app.checkbox(key="agent_mode").check().run()

    assert "4.000.000 đồng" not in _all_text(app)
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
    assert "Trạng thái alias: tắt" in info_text


def test_title_section_order_and_ordinary_conduct_after_offense(app_test) -> None:
    app, _calls = app_test()

    assert app.title[0].value == "Tra cứu mức phạt xe máy theo ngày"
    subheaders = [item.value for item in app.subheader]
    assert subheaders[:3] == [
        "Mô tả và ngày xảy ra",
        "Điều kiện áp dụng",
        "Xác nhận hành vi",
    ]
    keys = [selectbox.key for selectbox in app.selectbox]
    assert keys.index("offense_confirmation") < keys.index("profile_ordinary_conduct")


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

    _set_confirmed_inputs(app)
    _submit(app)

    rendered = _all_text(app) + "\n" + "\n".join(item.label for item in app.button)
    assert not app.exception
    assert "4.000.000 đồng đến 6.000.000 đồng" in rendered
    assert "Điều 7 khoản 7 điểm c; signed PDF, trang in 20" in rendered
    assert "c) Không chấp hành hiệu lệnh của đèn tín hiệu giao thông;" in rendered
    assert "Căn cứ hành vi và mức phạt" in rendered
    assert "Căn cứ chuyển tiếp" in rendered
    assert "Điều 52 khoản 8 điểm d; signed PDF, trang in 109" in rendered
    assert "datafiles.chinhphu.vn" in rendered
    links = app.get("link_button")
    assert any(
        "Mở nguồn chính thức" in link.proto.label
        and link.proto.url.startswith("https://datafiles.chinhphu.vn/")
        for link in links
    )


def test_suggestion_to_confirmed_choice_keeps_discovery_trace(app_test) -> None:
    app, calls = app_test(responses=[(HELMET_SUGGESTION, 200), (ANSWERED, 200)])

    _set_date(app, date(2025, 1, 1))
    _submit(app)

    assert calls[0]["json"]["offense"] is None
    assert app.selectbox(key="offense_confirmation").value == "Chưa xác nhận"
    assert "Người lái không đội mũ bảo hiểm" in _all_text(app)
    assert app.session_state["discovery_trace"] is not None

    app.selectbox(key="offense_confirmation").select("Vượt đèn tín hiệu").run()
    _submit(app)

    assert calls[1]["json"]["offense"] == "red_light"
    rendered = _all_text(app)
    assert "Gợi ý ban đầu: Người lái không đội mũ bảo hiểm" in rendered
    assert "Bạn đã xác nhận: Vượt đèn tín hiệu" in rendered
    assert "Ngày xảy ra: 2025-01-01" in rendered
    assert "Phiên bản áp dụng: red_light@2025-01-01" in rendered
    assert "4.000.000 đồng đến 6.000.000 đồng" in rendered
    assert "Điều 7 khoản 7 điểm c; signed PDF, trang in 20" in rendered


def test_trace_survives_ordinary_conduct_clarification_before_answer(app_test) -> None:
    app, calls = app_test(
        responses=[
            (HELMET_SUGGESTION, 200),
            (ORDINARY_CONDUCT_MISSING, 200),
            (ANSWERED, 200),
        ]
    )

    _set_date(app, date(2025, 1, 1))
    _submit(app)
    assert app.session_state["discovery_trace"]["suggested_offense"] == "rider_helmet"

    app.selectbox(key="offense_confirmation").select("Vượt đèn tín hiệu").run()
    _submit(app)

    assert calls[-1]["json"]["profile"]["ordinary_conduct"] is None
    assert app.session_state["result"]["missing_field"] == "ordinary_conduct"
    assert app.session_state["discovery_trace"]["suggested_offense"] == "rider_helmet"
    assert "Vui lòng bổ sung: Hành vi có đúng trường hợp thông thường" in _all_text(app)

    app.selectbox(key="profile_ordinary_conduct").select("Có").run()
    assert app.session_state["discovery_trace"]["suggested_offense"] == "rider_helmet"

    _submit(app)

    assert calls[-1]["json"]["profile"]["ordinary_conduct"] is True
    rendered = _all_text(app)
    assert "Gợi ý ban đầu: Người lái không đội mũ bảo hiểm" in rendered
    assert "Bạn đã xác nhận: Vượt đèn tín hiệu" in rendered
    assert "Phiên bản áp dụng: red_light@2025-01-01" in rendered


def test_trace_without_suggestion_keeps_tool_steps_and_skips_initial_step(
    app_test,
) -> None:
    app, _calls = app_test(responses=[(NO_SUGGESTION_TRACE, 200), (ANSWERED, 200)])

    _set_date(app, date(2025, 1, 1))
    _submit(app)
    assert app.session_state["discovery_trace"] == {
        "suggested_offense": None,
        "tool_calls": [{"action": "search", "outcome": "candidates:0"}],
        "observed_version_ids": [],
    }

    app.selectbox(key="offense_confirmation").select("Vượt đèn tín hiệu").run()
    _submit(app)

    rendered = _all_text(app)
    assert "Gợi ý ban đầu" not in rendered
    assert "search: candidates:0" in rendered
    assert "Phiên bản áp dụng: red_light@2025-01-01" in rendered


def test_ordinary_conduct_change_keeps_trace_until_false(app_test) -> None:
    app, _calls = app_test(responses=[(SUGGESTION, 200)])

    _set_date(app, date(2025, 1, 1))
    _submit(app)
    assert app.session_state["discovery_trace"] is not None

    app.selectbox(key="profile_ordinary_conduct").select("Có").run()
    assert app.session_state["discovery_trace"] is not None

    app.selectbox(key="profile_ordinary_conduct").select("Không").run()
    assert app.session_state["discovery_trace"] is None
    assert app.session_state["result"] is None


def test_direct_answer_has_no_fake_suggestion_step(app_test) -> None:
    app, _calls = app_test(responses=[(ANSWERED, 200)])

    _set_confirmed_inputs(app)
    _submit(app)

    rendered = _all_text(app)
    assert app.session_state["discovery_trace"] is None
    assert "Bạn đã xác nhận: Vượt đèn tín hiệu" in rendered
    assert "Phiên bản áp dụng: red_light@2025-01-01" in rendered
    assert "Gợi ý ban đầu" not in rendered
    assert "4.000.000 đồng đến 6.000.000 đồng" in rendered


@pytest.mark.parametrize(
    "mutate",
    [
        lambda app: app.text_area[0].set_value("mô tả đã sửa").run(),
        lambda app: app.date_input[0].set_value(date(2024, 12, 31)).run(),
    ],
    ids=["description", "date"],
)
def test_editing_description_or_date_drops_discovery_trace(app_test, mutate) -> None:
    app, _calls = app_test(responses=[(SUGGESTION, 200)])

    _set_date(app, date(2025, 1, 1))
    _submit(app)
    assert app.session_state["discovery_trace"] is not None

    mutate(app)

    assert app.session_state["discovery_trace"] is None
    assert app.session_state["result"] is None
    assert "Thông tin đã thay đổi" in _all_text(app)


def test_snapshot_change_and_missing_info_drop_result_and_trace(app_test) -> None:
    current = {"info": dict(INFO)}
    app, _calls = app_test(
        responses=[(SUGGESTION, 200), (SUGGESTION, 200)],
        info_provider=lambda: current["info"],
    )

    _set_date(app, date(2025, 1, 1))
    _submit(app)
    assert app.session_state["discovery_trace"] is not None
    assert app.session_state["result"] is not None

    current["info"] = {**INFO, "snapshot_id": "vn-motorcycle-pilot-test-v2"}
    app.run()

    assert app.session_state["discovery_trace"] is None
    assert app.session_state["result"] is None
    assert "vn-motorcycle-pilot-test-v2" in _all_text(app)

    _submit(app)
    assert app.session_state["discovery_trace"] is not None
    current["info"] = None
    app.run()

    assert app.session_state["discovery_trace"] is None
    assert app.session_state["result"] is None
    assert "Không thể kết nối LegalQA Pilot API" in _all_text(app)


@pytest.mark.parametrize(
    ("second_response", "status_code", "expected_text", "result_is_none"),
    [
        ({"detail": "Pilot agent unavailable"}, 503, "HTTP 503", True),
        (OUT_OF_WINDOW, 200, "out_of_window", False),
        (MISSING_DATE, 200, "ngày xảy ra hành vi", False),
    ],
    ids=["503", "rejection", "other-missing-field"],
)
def test_failed_or_rejected_resubmission_clears_discovery_trace(
    app_test, second_response, status_code, expected_text, result_is_none
) -> None:
    app, _calls = app_test(
        responses=[(SUGGESTION, 200), (second_response, status_code)]
    )

    _set_date(app, date(2025, 1, 1))
    _submit(app)
    assert app.session_state["discovery_trace"] is not None

    app.selectbox(key="offense_confirmation").select("Vượt đèn tín hiệu").run()
    _submit(app)

    assert app.session_state["discovery_trace"] is None
    if result_is_none:
        assert app.session_state["result"] is None
    else:
        assert app.session_state["result"] == second_response
    assert expected_text in _all_text(app)
    assert "Gợi ý ban đầu" not in _all_text(app)
