"""Command-line entry point for the national corpus pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Sequence

from legal_scraper.national.acceptance import (
    run_acceptance,
    write_acceptance_report,
)
from legal_scraper.national.catalog import inventory
from legal_scraper.national.coverage import build_coverage, write_coverage
from legal_scraper.national.graph import initialize_store, load_national_config
from legal_scraper.national.release import (
    create_backup,
    publish,
    restore_backup,
    verify_backup,
)
from legal_scraper.national.source import (
    LiveAuthorization,
    OfflineModeError,
    OfflineTransport,
    Portal,
    SourceConfig,
    SourceRequestError,
)
from legal_scraper.national.store import NationalStore
from legal_scraper.national.vectors import (
    EmbeddingSpec,
    build_vector_index,
    embedding_spec_from_env,
)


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

    init_parser = subparsers.add_parser(
        "init-store",
        help="Deliberately initialize the isolated national Neo4j store identity",
    )
    init_parser.add_argument("--store-id")

    publish_parser = subparsers.add_parser(
        "publish",
        help="Publish a local snapshot into the isolated national graph",
    )
    publish_parser.add_argument("--snapshot-id", required=True)
    publish_parser.add_argument("--profile", default="fulltext")
    publish_parser.add_argument("--data-dir", type=Path)

    index_parser = subparsers.add_parser(
        "index",
        help="Build the explicitly selected fulltext or hybrid vector index",
    )
    index_parser.add_argument("--snapshot-id", required=True)
    index_parser.add_argument("--mode", required=True, choices=["fulltext", "hybrid"])
    index_parser.add_argument("--model-path", type=Path)
    index_parser.add_argument("--model-name")
    index_parser.add_argument("--model-version")
    index_parser.add_argument("--preprocessing")
    index_parser.add_argument("--dimensions", type=int)
    index_parser.add_argument("--max-chunk-chars", type=int)
    index_parser.add_argument("--index-name")
    index_parser.add_argument("--data-dir", type=Path)

    acceptance_parser = subparsers.add_parser(
        "acceptance",
        help="Run the synthetic 60-case national acceptance suite",
    )
    acceptance_parser.add_argument("--corpus", required=True, type=Path)
    acceptance_parser.add_argument("--cases", required=True, type=Path)
    acceptance_parser.add_argument("--output", required=True, type=Path)
    acceptance_parser.add_argument("--repeat", type=int, default=2)

    backup_parser = subparsers.add_parser(
        "backup",
        help="Back up catalog, objects, manifests, and run reports",
    )
    backup_parser.add_argument("--backup-dir", type=Path, required=True)
    backup_parser.add_argument("--data-dir", type=Path)

    verify_parser = subparsers.add_parser(
        "verify-backup",
        help="Verify checksums of a logical backup",
    )
    verify_parser.add_argument("--backup-dir", type=Path, required=True)

    restore_parser = subparsers.add_parser(
        "restore-backup",
        help="Restore a logical backup into an empty directory",
    )
    restore_parser.add_argument("--backup-dir", type=Path, required=True)
    restore_parser.add_argument("--target-dir", type=Path, required=True)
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

    if args.command == "init-store":
        try:
            config = load_national_config()
            store_id = args.store_id or config.store_id
            driver = config.create_driver()
            try:
                initialize_store(driver, store_id)
            finally:
                driver.close()
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return 1
        _print_json({"status": "initialized", "store_id": store_id})
        return 0

    if args.command == "acceptance":
        try:
            report = run_acceptance(
                corpus_path=args.corpus,
                cases_path=args.cases,
                repeat=args.repeat,
            )
            output_path = write_acceptance_report(report, args.output)
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return 1
        _print_json(
            {
                "output": str(output_path),
                "case_count": report["case_count"],
                "deterministic_repeat_equal": report["deterministic_repeat_equal"],
                "runs": [
                    {
                        "run": run["run"],
                        "fulltext": {
                            "overall_pass_rate": run["fulltext"]["overall_pass_rate"],
                            "answer_accuracy": run["fulltext"]["answer_accuracy"],
                            "fact_accuracy": run["fulltext"]["fact_accuracy"],
                            "citation_accuracy": run["fulltext"]["citation_accuracy"],
                            "miss_summary": run["fulltext"]["miss_summary"],
                        },
                        "hybrid": {
                            "overall_pass_rate": run["hybrid"]["overall_pass_rate"],
                            "answer_accuracy": run["hybrid"]["answer_accuracy"],
                            "fact_accuracy": run["hybrid"]["fact_accuracy"],
                            "citation_accuracy": run["hybrid"]["citation_accuracy"],
                            "miss_summary": run["hybrid"]["miss_summary"],
                        },
                        "discrepancy_count": len(run["discrepancies"]),
                    }
                    for run in report["runs"]
                ],
            }
        )
        return 0 if report["deterministic_repeat_equal"] else 1

    if args.command == "index":
        try:
            base_spec = embedding_spec_from_env()
            spec = EmbeddingSpec(
                model_name=args.model_name or base_spec.model_name,
                model_version=args.model_version or base_spec.model_version,
                preprocessing=args.preprocessing or base_spec.preprocessing,
                dimensions=(
                    args.dimensions
                    if args.dimensions is not None
                    else base_spec.dimensions
                ),
                index_name=args.index_name or base_spec.index_name,
                max_chunk_chars=(
                    args.max_chunk_chars
                    if args.max_chunk_chars is not None
                    else base_spec.max_chunk_chars
                ),
                chunking_version=base_spec.chunking_version,
            )
            report = build_vector_index(
                NationalStore(args.data_dir),
                args.snapshot_id,
                mode=args.mode,
                spec=spec,
                model_path=args.model_path,
            )
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return 1
        _print_json(report.to_dict())
        return 0

    if args.command == "publish":
        try:
            report = publish(
                args.snapshot_id,
                store=NationalStore(args.data_dir),
                profile=args.profile,
            )
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return 1
        _print_json(
            {
                "snapshot_id": report.snapshot_id,
                "publish_run_id": report.publish_run_id,
                "status": report.status,
                "resumed": report.resumed,
                "manifest_hash": report.manifest_hash,
                "counts_actual": report.counts_actual,
                "unresolved_references": report.unresolved_references,
                "indexes": report.indexes,
            }
        )
        return 0

    if args.command == "backup":
        try:
            report = create_backup(NationalStore(args.data_dir), args.backup_dir)
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return 1
        _print_json(
            {
                "backup_path": report.path,
                "file_count": report.file_count,
                "total_bytes": report.total_bytes,
                "checksums_hash": report.checksums_hash,
            }
        )
        return 0

    if args.command == "verify-backup":
        try:
            summary = verify_backup(args.backup_dir)
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return 1
        _print_json(summary)
        return 0

    if args.command == "restore-backup":
        try:
            restored = restore_backup(args.backup_dir, args.target_dir)
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return 1
        _print_json(
            {
                "target_dir": str(restored.data_dir),
                "status": "restored",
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
