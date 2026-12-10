#!/usr/bin/env python3
"""Generate offline synthetic search aliases from the reviewed pilot corpus.

Usage:
    uv run --frozen --env-file .env python scripts/build_pilot_aliases.py \
        --corpus data/pilot/corpus.json --output data/pilot/aliases.json

Only official conduct excerpts and offense labels are sent to the model. No
incident questions, synthetic cases, eval labels, amounts, or credentials are
included in prompts. This command is optional: an unconfigured alias path
means the fixed pilot searches raw conduct quotes only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from legal_scraper.pilot_aliases import generate_aliases  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate synthetic Vietnamese search aliases from official "
            "pilot conduct excerpts only."
        )
    )
    parser.add_argument(
        "--corpus", required=True, type=Path, help="Reviewed corpus JSON"
    )
    parser.add_argument("--output", required=True, type=Path, help="Alias output JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    load_dotenv()
    try:
        payload = generate_aliases(args.corpus, args.output)
    except Exception as exc:
        # Never echo provider/request details: the exception text may contain
        # response bodies, prompts, or credentials. Report class and stage only.
        print(
            f"build_pilot_aliases: error_class={type(exc).__name__} stage=generation",
            file=sys.stderr,
        )
        return 1
    counts = {
        offense: len(phrases) for offense, phrases in sorted(payload["aliases"].items())
    }
    print(
        "build_pilot_aliases: wrote "
        + ", ".join(f"{offense}={count}" for offense, count in counts.items())
        + f" -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
