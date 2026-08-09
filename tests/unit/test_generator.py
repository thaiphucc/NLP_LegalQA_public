import pytest

from legal_scraper.generator import AnswerGenerationError, _require_nonempty_answer


def test_require_nonempty_answer_strips_surrounding_whitespace():
    assert _require_nonempty_answer("  Cau tra loi.\n") == "Cau tra loi."


@pytest.mark.parametrize("answer", ["", "   ", "\n\t"])
def test_require_nonempty_answer_rejects_blank_content(answer):
    with pytest.raises(AnswerGenerationError, match="empty response"):
        _require_nonempty_answer(answer)
