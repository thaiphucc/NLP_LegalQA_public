from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "eval_research_agent.py"
_SPEC = importlib.util.spec_from_file_location("eval_research_agent", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
eval_research_agent = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = eval_research_agent
_SPEC.loader.exec_module(eval_research_agent)


def test_coverage_requires_exact_uid_not_parent_child_or_substring() -> None:
    required = (
        "36/2024/QH15::article::11::clause::2",
        "168/2024/NĐ-CP::article::6::clause::3::point::đ",
    )
    observed = [
        "36/2024/QH15::article::11",
        "36/2024/QH15::article::11::clause::2::point::a",
        "36/2024/QH15::article::110::clause::2",
        "168/2024/NĐ-CP::article::6::clause::3::point::đ",
    ]

    covered, total = eval_research_agent._coverage(required, observed)

    assert (covered, total) == (1, 2)


def test_coverage_handles_empty_and_duplicate_required() -> None:
    required = (
        "36/2024/QH15::article::11::clause::2",
        "36/2024/QH15::article::11::clause::2",
    )

    covered, total = eval_research_agent._coverage(
        required, ["36/2024/QH15::article::11::clause::2"]
    )

    assert (covered, total) == (2, 2)
    assert eval_research_agent._coverage((), []) == (0, 0)
