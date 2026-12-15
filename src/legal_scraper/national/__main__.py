"""Command-line entry point for the national corpus pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Sequence

from legal_scraper.national.catalog import inventory
from legal_scraper.national.coverage import build_coverage, write_coverage
from legal_scraper.national.source import (
    LiveAuthorization,
    OfflineModeError,
    OfflineTransport,
    Portal,
    SourceConfig,
    SourceRequestError,
)
from legal_scraper.national.store import NationalStore


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m legal_scraper.national",
        description="National Vietnamese legal-document corpus tools",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inventory_parser = subparsers.add_parser(
        "inventory",
        help="Inventory source IDs for a closed date range",
    )
    inventory_parser.add_argument("--from", dest="start", required=True, type=date.fromisoformat)
    inventory_parser.add_argument("--to", dest="end", required=True, type=date.fromisoformat)
    inventory_parser.add_argument("--resume", action="store_true")
    inventory_parser.add_argument("--live", action="store_true")
    inventory_parser.add_argument("--live-policy", type=Path)
    inventory_parser.add_argument("--offline-export", type=Path)
    inventory_parser.add_argument("--data-dir", type=Path)

    coverage_parser = subparsers.add_parser(
        "coverage",
        help="Write a coverage report from the catalog ledger",
    )
    coverage_parser.add_argument("--run-id", required=True)
    coverage_parser.add_argument("--data-dir", type=Path)
    coverage_parser.add_argument("--output", type=Path)
    return parser


def _load_live_authorization(path: Path) -> LiveAuthorization:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("live policy file must contain a JSON object")
    return LiveAuthorization.from_mapping(payload)


def _print_json(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False))


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "coverage":
        try:
            store = NationalStore(args.data_dir)
            coverage = build_coverage(args.run_id, store)
            output_path = write_coverage(
                args.run_id,
                store=store,
                output_path=args.output,
            )
        except (KeyError, LookupError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
        _print_json(
            {
                "run_id": coverage.run_id,
                "status": coverage.status,
                "coverage_path": str(output_path),
            }
        )
        return 0

    if args.command == "inventory":
        if args.live and args.offline_export:
            print("inventory accepts either --live or --offline-export, not both", file=sys.stderr)
            return 2
        if args.live:
            if args.live_policy is None:
                print("inventory --live requires --live-policy", file=sys.stderr)
                return 2
            try:
                authorization = _load_live_authorization(args.live_policy)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                print(f"invalid live policy: {exc}", file=sys.stderr)
                return 2
            portal = Portal(
                SourceConfig(),
                live=True,
                authorization=authorization,
            )
        else:
            if args.offline_export is None:
                print(
                    "inventory requires --offline-export or --live with --live-policy",
                    file=sys.stderr,
                )
                return 2
            try:
                transport = OfflineTransport.from_file(args.offline_export)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                print(f"invalid offline export: {exc}", file=sys.stderr)
                return 2
            portal = Portal(SourceConfig(), transport=transport)

        store = NationalStore(args.data_dir)
        try:
            coverage = inventory(
                args.start,
                args.end,
                resume=args.resume,
                portal=portal,
                store=store,
            )
        except (SourceRequestError, OfflineModeError) as exc:
            latest = store.latest_run()
            run_id = latest["run_id"] if latest is not None else None
            status = latest["status"] if latest is not None else "interrupted"
            _print_json({"run_id": run_id, "status": status, "reason": str(exc)})
            return 1
        _print_json(
            {
                "run_id": coverage.run_id,
                "status": coverage.status,
                "reason": coverage.reason,
            }
        )
        return 0 if coverage.status == "completed" else 1

    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
