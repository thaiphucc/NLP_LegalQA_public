import json
from pathlib import Path

import pytest
import requests


APP = Path(__file__).resolve().parents[2] / "streamlit_ui" / "app.py"
RED_LIGHT = "Vượt đèn đỏ phạt bao nhiêu?"
BRT_LANE = "Xe máy đi vào làn BRT bị phạt bao nhiêu?"


@pytest.fixture
def open_chat(monkeypatch):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest

    def response(payload):
        result = requests.Response()
        result.status_code = 200
        result._content = json.dumps(payload).encode()
        return result

    def start(answer, *, sources=(), ready=True):
        queries = []

        def get(url, **kwargs):
            result = response({"demo_mode": False})
            if url.endswith("/ready") and not ready:
                result.status_code = 503
            return result

        def post(url, *, json, timeout):
            queries.append(json["query"])
            return response({"answer": answer, "sources": sources})

        monkeypatch.setattr(requests, "get", get)
        monkeypatch.setattr(requests, "post", post)
        return app_test.from_file(str(APP)).run(), queries

    return start


@pytest.mark.parametrize("question", [RED_LIGHT, BRT_LANE])
def test_suggestion_sends_once_and_hides_after_the_first_message(open_chat, question):
    app, queries = open_chat("An answer from the API.")

    suggestion = next(button for button in app.button if button.label == question)
    suggestion.click().run()
    app.run()

    assert not app.exception
    assert queries == [question]
    assert app.session_state["messages"][0]["content"] == question
    assert {RED_LIGHT, BRT_LANE}.isdisjoint(button.label for button in app.button)


def test_unavailable_api_disables_suggestions(open_chat):
    app, _ = open_chat("", ready=False)

    assert app.button(key="suggested_question_0").disabled
    assert app.button(key="suggested_question_1").disabled


def test_exact_source_appears_beside_the_fine_with_full_excerpt(open_chat):
    source = {
        "uid": "168/2024/NĐ-CP::article::6::clause::9::point::b",
        "uid_formatted": "Điểm b Khoản 9 Điều 6 168/2024/NĐ-CP",
        "label": "Point",
        "document_number": "168/2024/NĐ-CP",
        "context_snippet": "Short preview.",
        "evidence_excerpt": "Phạt tiền từ 18.000.000 đồng đến 20.000.000 đồng.",
    }
    parent = {
        **source,
        "uid": "168/2024/NĐ-CP::article::6",
        "uid_formatted": "Điều 6 168/2024/NĐ-CP",
        "label": "Article",
    }
    answer = (
        "### Ô tô\n"
        "Mức phạt 18.000.000 đồng. "
        "Điểm b, Khoản 9, Điều 6 Nghị định 168/2024/NĐ-CP."
    )
    app, _ = open_chat(answer, sources=[source, parent])

    app.chat_input[0].set_value(RED_LIGHT).run()
    evidence = next(
        panel for panel in app.expander if panel.label.startswith("Xem căn cứ")
    )

    assert evidence.label == "Xem căn cứ · Điểm b Khoản 9 Điều 6 168/2024/NĐ-CP"
    assert (
        '<mark class="source-amount">18.000.000 đồng</mark>'
        in evidence.markdown[0].value
    )
    assert "Nguồn tham khảo (1)" in [panel.label for panel in app.expander]
