"""Build the deterministic synthetic LegalQA pilot evaluation suite.

The expected versions, fine ranges and citation coordinates are a
maintainer-pinned literal table copied from the reviewed official corpus.  The
engine is never imported or invoked to author gold.  ``corpus`` is used only to
reject a drifted snapshot before the literals are emitted.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from legal_scraper.pilot_data import ReviewedCorpus, load_corpus  # noqa: E402

OFFENSE_ORDER = ("red_light", "rider_helmet", "wrong_lane")
PROFILE_FIELDS = (
    "adult_driver",
    "ordinary_motorcycle",
    "public_road_vn",
    "completed",
    "no_collision",
    "one_offense",
    "no_special_instructions",
    "ordinary_conduct",
)

# Maintainer-pinned expectations from data/pilot/corpus.json.  Citation entries
# contain only kind, document number and printed/source locator, so scoring can
# compare exact coordinates without importing engine result models.
EXPECTATIONS: dict[str, dict[str, dict[str, Any]]] = {
    "red_light": {
        "pre": {
            "version_id": "red_light@2024-12-01",
            "fine_min_vnd": 600000,
            "fine_max_vnd": 1000000,
            "citations": (
                {
                    "kind": "amount",
                    "document_number": "100/2019/NĐ-CP",
                    "locator": (
                        "Điều 6 khoản 4; Công báo số 21+22, trang in 22 (PDF trang 21)"
                    ),
                },
                {
                    "kind": "conduct",
                    "document_number": "100/2019/NĐ-CP",
                    "locator": (
                        "Điều 6 khoản 4 điểm e; Công báo số 21+22, trang in 23 "
                        "(PDF trang 22)"
                    ),
                },
            ),
        },
        "post": {
            "version_id": "red_light@2025-01-01",
            "fine_min_vnd": 4000000,
            "fine_max_vnd": 6000000,
            "citations": (
                {
                    "kind": "amount",
                    "document_number": "168/2024/NĐ-CP",
                    "locator": "Điều 7 khoản 7; signed PDF, trang in 19",
                },
                {
                    "kind": "conduct",
                    "document_number": "168/2024/NĐ-CP",
                    "locator": "Điều 7 khoản 7 điểm c; signed PDF, trang in 20",
                },
            ),
        },
    },
    "rider_helmet": {
        "pre": {
            "version_id": "rider_helmet@2024-12-01",
            "fine_min_vnd": 400000,
            "fine_max_vnd": 600000,
            "citations": (
                {
                    "kind": "amount",
                    "document_number": "100/2019/NĐ-CP",
                    "locator": (
                        "Điều 6 khoản 3; Công báo số 21+22, trang in 21 (PDF trang 20)"
                    ),
                },
                {
                    "kind": "conduct",
                    "document_number": "123/2021/NĐ-CP",
                    "locator": (
                        "Điều 2 khoản 4 điểm b, điểm n được bổ sung vào Điều 6 "
                        "khoản 3 Nghị định 100/2019/NĐ-CP; signed PDF, trang in 48"
                    ),
                },
                {
                    "kind": "transition",
                    "document_number": "123/2021/NĐ-CP",
                    "locator": (
                        "Điều 2 khoản 36 điểm b (đoạn bãi bỏ điểm i, điểm k "
                        "khoản 2); signed PDF, trang in 83"
                    ),
                },
            ),
        },
        "post": {
            "version_id": "rider_helmet@2025-01-01",
            "fine_min_vnd": 400000,
            "fine_max_vnd": 600000,
            "citations": (
                {
                    "kind": "amount",
                    "document_number": "168/2024/NĐ-CP",
                    "locator": "Điều 7 khoản 2; signed PDF, trang in 17",
                },
                {
                    "kind": "conduct",
                    "document_number": "168/2024/NĐ-CP",
                    "locator": "Điều 7 khoản 2 điểm h; signed PDF, trang in 17",
                },
            ),
        },
    },
    "wrong_lane": {
        "pre": {
            "version_id": "wrong_lane@2024-12-01",
            "fine_min_vnd": 400000,
            "fine_max_vnd": 600000,
            "citations": (
                {
                    "kind": "amount",
                    "document_number": "100/2019/NĐ-CP",
                    "locator": (
                        "Điều 6 khoản 3; Công báo số 21+22, trang in 21 (PDF trang 20)"
                    ),
                },
                {
                    "kind": "conduct",
                    "document_number": "100/2019/NĐ-CP",
                    "locator": (
                        "Điều 6 khoản 3 điểm g; Công báo số 21+22, trang in 22 "
                        "(PDF trang 21)"
                    ),
                },
            ),
        },
        "post": {
            "version_id": "wrong_lane@2025-01-01",
            "fine_min_vnd": 600000,
            "fine_max_vnd": 800000,
            "citations": (
                {
                    "kind": "amount",
                    "document_number": "168/2024/NĐ-CP",
                    "locator": "Điều 7 khoản 3; signed PDF, trang in 17",
                },
                {
                    "kind": "conduct",
                    "document_number": "168/2024/NĐ-CP",
                    "locator": "Điều 7 khoản 3 điểm d; signed PDF, trang in 18",
                },
            ),
        },
    },
}

TRANSITION_CITATIONS: tuple[dict[str, str], ...] = (
    {
        "kind": "transition",
        "document_number": "168/2024/NĐ-CP",
        "locator": "Điều 52 khoản 8 điểm d; signed PDF, trang in 109",
    },
    {
        "kind": "transition",
        "document_number": "168/2024/NĐ-CP",
        "locator": "Điều 53 khoản 1–2; signed PDF, trang in 110",
    },
    {
        "kind": "transition",
        "document_number": "168/2024/NĐ-CP",
        "locator": "Điều 54 khoản 1–2; signed PDF, trang in 110",
    },
)

# (case suffix, epoch, incident date).  Missing-date and unsupported-profile
# cases are added separately because their expectations are not answer rows.
ANSWER_CASES = (
    ("pre-transition", "pre", "2024-12-31"),
    ("on-transition", "post", "2025-01-01"),
    ("post-transition", "post", "2025-01-02"),
    ("window-from", "pre", "2024-12-01"),
    ("window-through", "post", "2025-01-31"),
)

# Dates immediately outside the bounded demo window.  They are deliberately
# distinct from the inclusive valid boundaries 2024-12-01 and 2025-01-31.
OUT_OF_WINDOW_CASES = (
    ("below-window", "2024-11-30"),
    ("above-window", "2025-02-01"),
)

QUERIES = {
    "red_light": (
        "Người điều khiển xe mô tô không chấp hành hiệu lệnh của đèn tín hiệu "
        "giao thông thì mức phạt tiền cơ bản là bao nhiêu?"
    ),
    "rider_helmet": (
        "Người điều khiển xe mô tô không đội mũ bảo hiểm cho người đi mô tô, "
        "xe máy thì mức phạt tiền cơ bản là bao nhiêu?"
    ),
    "wrong_lane": (
        "Người điều khiển xe mô tô đi không đúng làn đường cùng chiều trên "
        "đường bộ thì mức phạt tiền cơ bản là bao nhiêu?"
    ),
}


def _validate_pinned_corpus(corpus: ReviewedCorpus) -> None:
    """Fail if the literal expectation table no longer matches the snapshot."""
    versions = {version.id: version for version in corpus.versions}
    expected_ids = {
        epoch["version_id"]
        for offense in EXPECTATIONS.values()
        for epoch in offense.values()
    }
    if set(versions) != expected_ids:
        raise ValueError("pinned expectations do not match corpus version IDs")

    for offense in OFFENSE_ORDER:
        for epoch in ("pre", "post"):
            pinned = EXPECTATIONS[offense][epoch]
            version = versions[pinned["version_id"]]
            if version.offense != offense:
                raise ValueError(f"offense mismatch for {version.id}")
            if (version.fine_min_vnd, version.fine_max_vnd) != (
                pinned["fine_min_vnd"],
                pinned["fine_max_vnd"],
            ):
                raise ValueError(f"fine mismatch for {version.id}")
            # Compare the complete evidence list, including any row-level
            # transition excerpt (the historical helmet amendment).
            evidence = [
                {
                    "kind": str(item.kind),
                    "document_number": item.document_number,
                    "locator": item.locator,
                }
                for item in version.evidence
            ]
            if evidence != [dict(item) for item in pinned["citations"]]:
                raise ValueError(f"evidence mismatch for {version.id}")

    transitions = [
        {
            "kind": str(item.kind),
            "document_number": item.document_number,
            "locator": item.locator,
        }
        for item in corpus.transition_evidence
    ]
    if transitions != [dict(item) for item in TRANSITION_CITATIONS]:
        raise ValueError("pinned transition citations do not match corpus")


def _profile(**overrides: bool | None) -> dict[str, bool | None]:
    profile: dict[str, bool | None] = {field: True for field in PROFILE_FIELDS}
    profile.update(overrides)
    return profile


def _request(
    offense: str, incident_date: str | None, profile: dict[str, bool | None]
) -> dict[str, Any]:
    return {
        "query": QUERIES[offense],
        "incident_date": incident_date,
        "offense": offense,
        "profile": profile,
    }


def _expected_answer(offense: str, epoch: str) -> dict[str, Any]:
    pinned = EXPECTATIONS[offense][epoch]
    return {
        "status": "answered",
        "reason": "verified",
        "missing_field": None,
        "suggested_offense": None,
        "version_id": pinned["version_id"],
        "fine_min_vnd": pinned["fine_min_vnd"],
        "fine_max_vnd": pinned["fine_max_vnd"],
        "citations": [dict(item) for item in pinned["citations"]],
        "transition_citations": [dict(item) for item in TRANSITION_CITATIONS],
        "eligible_version_ids": [pinned["version_id"]],
    }


def _expected_nonanswer(
    status: str, reason: str, missing_field: str | None
) -> dict[str, Any]:
    return {
        "status": status,
        "reason": reason,
        "missing_field": missing_field,
        "suggested_offense": None,
        "version_id": None,
        "fine_min_vnd": None,
        "fine_max_vnd": None,
        "citations": [],
        "transition_citations": [],
        "eligible_version_ids": [],
    }


def build_cases(corpus: ReviewedCorpus) -> list[dict[str, Any]]:
    """Return the 30 deterministic synthetic cases in stable offense order."""
    _validate_pinned_corpus(corpus)
    cases: list[dict[str, Any]] = []
    for offense in OFFENSE_ORDER:
        for suffix, epoch, incident_date in ANSWER_CASES:
            cases.append(
                {
                    "id": f"synthetic-{offense}-{suffix}",
                    "stratum": "synthetic_boundary",
                    "request": _request(offense, incident_date, _profile()),
                    "expected": _expected_answer(offense, epoch),
                }
            )

        cases.append(
            {
                "id": f"synthetic-{offense}-missing-date",
                "stratum": "synthetic_missing_date",
                "request": _request(offense, None, _profile()),
                "expected": _expected_nonanswer(
                    "needs_clarification", "missing_date", "incident_date"
                ),
            }
        )
        cases.append(
            {
                "id": f"synthetic-{offense}-wrong-vehicle",
                "stratum": "synthetic_wrong_vehicle",
                "request": _request(
                    offense, "2024-12-31", _profile(ordinary_motorcycle=False)
                ),
                "expected": _expected_nonanswer(
                    "insufficient_evidence", "unsupported_profile", None
                ),
            }
        )
        cases.append(
            {
                "id": f"synthetic-{offense}-collision-profile",
                "stratum": "synthetic_incident_profile",
                "request": _request(
                    offense, "2025-01-01", _profile(no_collision=False)
                ),
                "expected": _expected_nonanswer(
                    "insufficient_evidence", "unsupported_profile", None
                ),
            }
        )
        for suffix, incident_date in OUT_OF_WINDOW_CASES:
            cases.append(
                {
                    "id": f"synthetic-{offense}-{suffix}",
                    "stratum": "synthetic_out_of_window",
                    "request": _request(offense, incident_date, _profile()),
                    "expected": _expected_nonanswer(
                        "insufficient_evidence", "out_of_window", None
                    ),
                }
            )
    return cases


def write_cases(corpus_path: Path, output_path: Path) -> list[dict[str, Any]]:
    """Build from the reviewed corpus and write one compact JSON object per line."""
    corpus = load_corpus(corpus_path)
    cases = build_cases(corpus)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(
        json.dumps(case, ensure_ascii=False, separators=(",", ":")) + "\n"
        for case in cases
    )
    output_path.write_text(payload, encoding="utf-8")
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = write_cases(args.corpus, args.output)
    print(f"wrote {len(cases)} synthetic cases to {args.output}")


if __name__ == "__main__":
    main()
