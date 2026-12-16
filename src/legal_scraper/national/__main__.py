"""Command-line entry point for the national corpus pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from legal_scraper.national.acceptance import (
    run_acceptance,
    write_acceptance_report,
)
from legal_scraper.national.acceptance_real import (
    run_acceptance_real,
    summarize_acceptance_real,
    write_acceptance_real_report,
)
from legal_scraper.national.catalog import ingest_supplemental_ids, inventory
from legal_scraper.national.central_seeds import load_central_seeds
from legal_scraper.national.coverage import build_coverage, write_coverage
from legal_scraper.national.enrich import enrich_documents
from legal_scraper.national.graph import initialize_store, load_national_config
from legal_scraper.national.release import (
    activate_snapshot,
    create_backup,
    migrate_snapshots,
    migrate_snapshots_check,
    publish,
    restore_backup,
    verify_backup,
)
from legal_scraper.national.reconciliation import (
    ReconciliationError,
    load_reference_inventory,
)
from legal_scraper.national.review import (
    ReviewError,
    ReviewNotFoundError,
    decide_review,
    list_reviews,
    show_review,
)
from legal_scraper.national.source import (
    LiveAuthorization,
    OfflineModeError,
    OfflineTransport,
    Portal,
    SourceConfig,
    SourceRequestError,
    TaxonomyCatalog,
)
from legal_scraper.national.store import NationalStore, default_data_dir
from legal_scraper.national.sync import (
    create_snapshot_from_store,
    fetch_documents,
    parse_pending_documents,
    plan_sync_round,
    reparse_stored_documents,
    run_sync_daemon,
    run_sync_pipeline,
)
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

    fetch_parser = subparsers.add_parser(
        "fetch",
        help="Fetch/parse detail documents for an inventory run or explicit IDs file",
    )
    fetch_parser.add_argument("--run-id")
    fetch_parser.add_argument("--ids-file", type=Path)
    fetch_parser.add_argument("--limit", type=int)
    fetch_parser.add_argument("--live", action="store_true")
    fetch_parser.add_argument("--live-policy", type=Path)
    fetch_parser.add_argument("--offline-export", type=Path)
    fetch_parser.add_argument("--data-dir", type=Path)

    parse_parser = subparsers.add_parser(
        "parse",
        help="Parse fetched documents lacking a valid parsed revision",
    )
    parse_parser.add_argument("--run-id")
    parse_parser.add_argument("--data-dir", type=Path)

    reparse_parser = subparsers.add_parser(
        "reparse",
        help="Reparse stored current revisions with the active parser version",
    )
    reparse_parser.add_argument("--source")
    reparse_parser.add_argument("--force", action="store_true")
    reparse_parser.add_argument("--data-dir", type=Path)

    snapshot_parser = subparsers.add_parser(
        "snapshot",
        help="Create an immutable snapshot from current parsed revisions",
    )
    snapshot_parser.add_argument("--coverage-run-id")
    snapshot_parser.add_argument("--reference-inventory", type=Path)
    snapshot_parser.add_argument("--data-dir", type=Path)

    migrate_parser = subparsers.add_parser(
        "migrate-snapshots",
        help="Backfill frozen snapshot metadata from manifest v1 artifacts",
    )
    migrate_parser.add_argument("--data-dir", type=Path)
    migrate_parser.add_argument("--check", action="store_true")

    activate_parser = subparsers.add_parser(
        "activate",
        help="Verify and atomically switch the serving snapshot pointer",
    )
    activate_parser.add_argument("--snapshot-id", required=True)
    activate_parser.add_argument("--data-dir", type=Path)

    sync_parser = subparsers.add_parser(
        "sync",
        help="Run the end-to-end discover/fetch/parse/snapshot/publish update",
    )
    sync_parser.add_argument("--from", dest="history_start", type=date.fromisoformat)
    sync_parser.add_argument("--to", dest="history_end", type=date.fromisoformat)
    sync_parser.add_argument("--recent-days", type=int, default=7)
    sync_parser.add_argument("--overlap-days", type=int, default=3)
    sync_parser.add_argument("--recheck-window-days", type=int, default=180)
    sync_parser.add_argument(
        "--profile",
        choices=["fulltext", "hybrid"],
        default="fulltext",
    )
    sync_parser.add_argument("--no-publish", action="store_true")
    sync_parser.add_argument("--max-fetch", type=int)
    sync_parser.add_argument("--central-seeds-file", type=Path)
    sync_parser.add_argument("--daemon", action="store_true")
    sync_parser.add_argument("--interval-seconds", type=float, default=3600.0)
    sync_parser.add_argument("--max-runs", type=int)
    sync_parser.add_argument("--writer-id", default="sync")
    sync_parser.add_argument("--live", action="store_true")
    sync_parser.add_argument("--live-policy", type=Path)
    sync_parser.add_argument("--offline-export", type=Path)
    sync_parser.add_argument("--data-dir", type=Path)

    coverage_parser = subparsers.add_parser(
        "coverage",
        help="Write a coverage report from the catalog ledger",
    )
    coverage_parser.add_argument("--run-id", required=True)
    coverage_parser.add_argument("--reference-inventory", type=Path)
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

    acceptance_real_parser = subparsers.add_parser(
        "acceptance-real",
        help="Run real-case QA acceptance against a ready snapshot",
    )
    acceptance_real_parser.add_argument("--data-dir", type=Path)
    acceptance_real_parser.add_argument("--snapshot-id", required=True)
    acceptance_real_parser.add_argument("--cases", required=True, type=Path)
    acceptance_real_parser.add_argument("--repeat", type=int, default=2)
    acceptance_real_parser.add_argument("--output", required=True, type=Path)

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

    review_parser = subparsers.add_parser(
        "review",
        help="List, inspect, and decide change-candidate reviews",
    )
    review_subparsers = review_parser.add_subparsers(
        dest="review_command",
        required=True,
    )
    review_list_parser = review_subparsers.add_parser(
        "list",
        help="List current change candidates with review state",
    )
    review_list_parser.add_argument("--state")
    review_list_parser.add_argument("--limit", type=int, default=50)
    review_list_parser.add_argument("--offset", type=int, default=0)
    review_list_parser.add_argument("--data-dir", type=Path)

    review_show_parser = review_subparsers.add_parser(
        "show",
        help="Show one change candidate and its normalized proposal template",
    )
    review_show_parser.add_argument("--candidate-id", required=True)
    review_show_parser.add_argument("--data-dir", type=Path)

    review_decide_parser = review_subparsers.add_parser(
        "decide",
        help="Record one source-maintainer or legal-reviewer decision",
    )
    review_decide_parser.add_argument("--candidate-id", required=True)
    review_decide_parser.add_argument("--role", required=True)
    review_decide_parser.add_argument("--decision", required=True)
    review_decide_parser.add_argument("--approved-by", required=True)
    review_decide_parser.add_argument("--basis", required=True)
    review_decide_parser.add_argument("--proposal", type=Path)
    review_decide_parser.add_argument("--data-dir", type=Path)

    enrich_parser = subparsers.add_parser(
        "enrich",
        help="Replay stored or offline/live responses to resolve missing metadata",
    )
    enrich_parser.add_argument("--ids-file", required=True, type=Path)
    enrich_parser.add_argument("--from-store", action="store_true")
    enrich_parser.add_argument("--taxonomy", type=Path)
    enrich_parser.add_argument("--live", action="store_true")
    enrich_parser.add_argument("--live-policy", type=Path)
    enrich_parser.add_argument("--save-export", type=Path)
    enrich_parser.add_argument("--offline-export", type=Path)
    enrich_parser.add_argument("--data-dir", type=Path)
    return parser


def _load_live_authorization(path: Path) -> LiveAuthorization:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("live policy file must contain a JSON object")
    return LiveAuthorization.from_mapping(payload)


def _print_json(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False))


def _portal_from_args(args: argparse.Namespace) -> Portal:
    live = bool(getattr(args, "live", False))
    offline_export = getattr(args, "offline_export", None)
    if live and offline_export:
        raise ValueError("accepts either --live or --offline-export, not both")
    if live:
        policy_path = getattr(args, "live_policy", None)
        if policy_path is None:
            raise ValueError("--live requires --live-policy")
        try:
            authorization = _load_live_authorization(policy_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid live policy: {exc}") from exc
        return Portal(SourceConfig(), live=True, authorization=authorization)
    if offline_export is not None:
        try:
            transport = OfflineTransport.from_file(offline_export)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid offline export: {exc}") from exc
        return Portal(SourceConfig(), transport=transport)
    raise ValueError("requires --offline-export or --live with --live-policy")


def _read_ids_file(path: Path) -> list[str]:
    ids: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        ids.append(line)
    return ids


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "enrich":
        mode_flags = [
            bool(args.from_store),
            bool(args.live),
            args.offline_export is not None,
        ]
        if sum(mode_flags) != 1:
            print(
                "enrich requires exactly one of --from-store, --live, or --offline-export",
                file=sys.stderr,
            )
            return 2
        if args.live and (args.live_policy is None or args.save_export is None):
            print("enrich --live requires --live-policy and --save-export", file=sys.stderr)
            return 2
        try:
            source_ids = _read_ids_file(args.ids_file)
        except OSError as exc:
            print(f"cannot read ids file: {exc}", file=sys.stderr)
            return 2
        taxonomy = None
        if args.taxonomy is not None:
            try:
                taxonomy = TaxonomyCatalog.from_file(
                    args.taxonomy,
                    expected_source=SourceConfig().name,
                )
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                print(f"invalid taxonomy: {exc}", file=sys.stderr)
                return 2
        try:
            store = NationalStore(args.data_dir)
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return 1
        portal = None
        portal_mode = "from_store"
        if args.live:
            try:
                authorization = _load_live_authorization(args.live_policy)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                print(f"invalid live policy: {exc}", file=sys.stderr)
                return 2
            portal = Portal(
                SourceConfig(),
                live=True,
                authorization=authorization,
                taxonomy=taxonomy,
            )
            portal_mode = "portal"
        elif args.offline_export is not None:
            try:
                transport = OfflineTransport.from_file(args.offline_export)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                print(f"invalid offline export: {exc}", file=sys.stderr)
                return 2
            portal = Portal(
                SourceConfig(),
                transport=transport,
                taxonomy=taxonomy,
            )
            portal_mode = "portal"
        try:
            payload = enrich_documents(
                store,
                source_ids,
                mode=portal_mode,
                portal=portal,
                taxonomy=taxonomy,
                save_export=args.save_export,
            )
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return 1
        _print_json(payload)
        return 0

    if args.command == "review":
        try:
            store = NationalStore(args.data_dir)
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return 1
        try:
            if args.review_command == "list":
                payload = list_reviews(
                    store,
                    state=args.state,
                    limit=args.limit,
                    offset=args.offset,
                )
            elif args.review_command == "show":
                payload = show_review(store, args.candidate_id)
            elif args.review_command == "decide":
                proposal = None
                if args.proposal is not None:
                    try:
                        proposal = json.loads(args.proposal.read_text(encoding="utf-8"))
                    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise ReviewError(f"invalid proposal file: {exc}") from exc
                payload = decide_review(
                    store,
                    args.candidate_id,
                    role=args.role,
                    decision=args.decision,
                    approved_by=args.approved_by,
                    basis=args.basis,
                    proposal=proposal,
                )
            else:
                print("unknown review command", file=sys.stderr)
                return 2
        except (ReviewError, ReviewNotFoundError, ValueError, LookupError, KeyError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return 1
        _print_json(payload)
        return 0

    if args.command == "coverage":
        try:
            reference_inventory_data = (
                load_reference_inventory(args.reference_inventory)
                if args.reference_inventory
                else None
            )
            store = NationalStore(args.data_dir)
            coverage = build_coverage(
                args.run_id,
                store,
                reference_inventory=reference_inventory_data,
            )
            output_path = write_coverage(
                args.run_id,
                store=store,
                output_path=args.output,
                reference_inventory=reference_inventory_data,
            )
        except (KeyError, LookupError, ReconciliationError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return 1
        _print_json(
            {
                "run_id": coverage.run_id,
                "status": coverage.status,
                "national_completeness": coverage.national_completeness,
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
        runs = report["runs"]
        success = (
            report["deterministic_repeat_equal"] is True
            and len(runs) == args.repeat
            and all(
                run[mode]["overall_passed"] == run[mode]["cases"]
                and run[mode]["citation_precision"] == 1.0
                and run[mode]["citation_recall"] == 1.0
                for run in runs
                for mode in ("fulltext", "hybrid")
            )
        )
        _print_json(
            {
                "output": str(output_path),
                "case_count": report["case_count"],
                "deterministic_repeat_equal": report["deterministic_repeat_equal"],
                "passed": success,
                "runs": [
                    {
                        "run": run["run"],
                        "fulltext": {
                            "overall_pass_rate": run["fulltext"]["overall_pass_rate"],
                            "answer_accuracy": run["fulltext"]["answer_accuracy"],
                            "fact_accuracy": run["fulltext"]["fact_accuracy"],
                            "citation_accuracy": run["fulltext"]["citation_accuracy"],
                            "citation_precision": run["fulltext"]["citation_precision"],
                            "citation_recall": run["fulltext"]["citation_recall"],
                            "miss_summary": run["fulltext"]["miss_summary"],
                        },
                        "hybrid": {
                            "overall_pass_rate": run["hybrid"]["overall_pass_rate"],
                            "answer_accuracy": run["hybrid"]["answer_accuracy"],
                            "fact_accuracy": run["hybrid"]["fact_accuracy"],
                            "citation_accuracy": run["hybrid"]["citation_accuracy"],
                            "citation_precision": run["hybrid"]["citation_precision"],
                            "citation_recall": run["hybrid"]["citation_recall"],
                            "miss_summary": run["hybrid"]["miss_summary"],
                        },
                        "discrepancy_count": len(run["discrepancies"]),
                    }
                    for run in runs
                ],
            }
        )
        return 0 if success else 1

    if args.command == "acceptance-real":
        try:
            report = run_acceptance_real(
                data_dir=args.data_dir or default_data_dir(),
                snapshot_id=args.snapshot_id,
                cases_path=args.cases,
                repeat=args.repeat,
            )
            output_path = write_acceptance_real_report(report, args.output)
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return 1
        summary = report.get("summary") or summarize_acceptance_real(report)
        _print_json({"output": str(output_path), **summary})
        return 0 if report.get("passed") is True else 1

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

    if args.command == "fetch":
        if args.run_id is None and args.ids_file is None:
            print("fetch requires --run-id or --ids-file", file=sys.stderr)
            return 2
        try:
            portal = _portal_from_args(args)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        store = NationalStore(args.data_dir)
        source_ids: list[str] = []
        if args.run_id:
            source_ids.extend(store.run_source_ids(args.run_id))
        if args.ids_file is not None:
            try:
                ids = _read_ids_file(args.ids_file)
            except OSError as exc:
                print(f"cannot read ids file: {exc}", file=sys.stderr)
                return 2
            ingest_supplemental_ids(
                store,
                source=portal.config.name,
                ids=ids,
                discovery_kind="ids_file",
                run_id=args.run_id,
                now=None,
            )
            source_ids.extend(ids)
        source_ids = list(dict.fromkeys(source_ids))
        try:
            batch = fetch_documents(
                store,
                portal,
                source_ids,
                only_pending=False,
                limit=args.limit,
            )
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return 1
        _print_json(
            {
                "checked": batch.checked,
                "changed": batch.changed,
                "unchanged": batch.unchanged,
                "parsed": batch.parsed,
                "errors": len(batch.errors),
                "error_details": list(batch.errors),
                "requests_used": batch.requests_used,
            }
        )
        return 0 if not batch.errors else 1

    if args.command == "parse":
        store = NationalStore(args.data_dir)
        try:
            result = parse_pending_documents(store, run_id=args.run_id)
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return 1
        _print_json(result)
        return 0 if not result["errors"] else 1

    if args.command == "reparse":
        store = NationalStore(args.data_dir)
        try:
            result = reparse_stored_documents(
                store,
                source=args.source,
                force=args.force,
            )
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return 1
        _print_json(result)
        return 0 if not result["errors"] else 1

    if args.command == "snapshot":
        if args.reference_inventory is not None and not args.coverage_run_id:
            print(
                "snapshot --reference-inventory requires --coverage-run-id",
                file=sys.stderr,
            )
            return 2
        try:
            reference_inventory_data = (
                load_reference_inventory(args.reference_inventory)
                if args.reference_inventory
                else None
            )
        except (ReconciliationError, ValueError, OSError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
        store = NationalStore(args.data_dir)
        coverage_path: str | None = None
        coverage_national: str | None = None
        try:
            if args.coverage_run_id and store.get_run(args.coverage_run_id) is None:
                print(
                    f"unknown run_id: {args.coverage_run_id}",
                    file=sys.stderr,
                )
                return 2
            snapshot_id, revision_ids = create_snapshot_from_store(store)
            if args.coverage_run_id:
                release_coverage = (
                    store.releases_dir / snapshot_id / "coverage.json"
                )
                coverage_file = write_coverage(
                    args.coverage_run_id,
                    store=store,
                    output_path=release_coverage,
                    reference_inventory=reference_inventory_data,
                    snapshot_id=snapshot_id,
                    snapshot_revision_ids=revision_ids,
                )
                coverage_record = store.set_snapshot_coverage(
                    snapshot_id,
                    coverage_file,
                )
                coverage_path = str(coverage_record["coverage_path"])
                coverage_payload = json.loads(
                    coverage_file.read_text(encoding="utf-8")
                )
                coverage_national = coverage_payload["national_completeness"]
        except (ReconciliationError, ValueError, KeyError, LookupError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return 1
        payload: dict[str, Any] = {
            "snapshot_id": snapshot_id,
            "status": "pending",
            "revision_count": len(revision_ids),
            "coverage_path": coverage_path,
        }
        if coverage_national is not None:
            payload["national_completeness"] = coverage_national
        _print_json(payload)
        return 0

    if args.command == "migrate-snapshots":
        try:
            if args.check:
                report = migrate_snapshots_check(args.data_dir)
                _print_json(report)
                return 0 if not report.get("errors") else 1
            config = load_national_config()
            store = NationalStore(args.data_dir)
            driver = config.create_driver()
            try:
                report = migrate_snapshots(
                    store,
                    driver=driver,
                    store_id=config.store_id,
                )
            finally:
                driver.close()
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return 1
        _print_json(report)
        return 0

    if args.command == "activate":
        try:
            result = activate_snapshot(
                NationalStore(args.data_dir),
                args.snapshot_id,
            )
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return 1
        _print_json(result)
        return 0

    if args.command == "sync":
        try:
            portal = _portal_from_args(args)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        try:
            central_seeds = load_central_seeds(
                portal.config.name,
                args.central_seeds_file,
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"invalid central seeds: {exc}", file=sys.stderr)
            return 2
        if args.history_start is None and args.history_end is None:
            history_start = datetime.now(timezone.utc).date()
            history_end = history_start
        elif args.history_start is None:
            history_start = args.history_end
        elif args.history_end is None:
            history_end = args.history_start
        else:
            history_start = args.history_start
            history_end = args.history_end
        store = NationalStore(args.data_dir)
        publish_enabled = not args.no_publish
        try:
            if args.daemon:
                def _on_report(report: Any) -> None:
                    _print_json(report.to_dict())

                try:
                    reports = run_sync_daemon(
                        store,
                        portal=portal,
                        interval_seconds=args.interval_seconds,
                        history_start=history_start,
                        history_end=history_end,
                        recent_days=args.recent_days,
                        overlap_days=args.overlap_days,
                        recheck_window_days=args.recheck_window_days,
                        max_runs=args.max_runs,
                        profile=args.profile,
                        publish_enabled=publish_enabled,
                        max_fetch=args.max_fetch,
                        writer_id=args.writer_id,
                        on_report=_on_report,
                        portal_factory=lambda: _portal_from_args(args),
                        central_seeds=central_seeds,
                    )
                except KeyboardInterrupt:
                    return 0
                if not reports:
                    return 0
                return 0 if all(report.status == "completed" for report in reports) else 1
            plan = plan_sync_round(
                store,
                now=None,
                history_start=history_start,
                history_end=history_end,
                recent_days=args.recent_days,
                overlap_days=args.overlap_days,
                recheck_window_days=args.recheck_window_days,
            )
            report = run_sync_pipeline(
                store,
                plan,
                portal=portal,
                profile=args.profile,
                publish_enabled=publish_enabled,
                max_fetch=args.max_fetch,
                central_seeds=central_seeds,
                writer_id=args.writer_id,
            )
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return 1
        _print_json(report.to_dict())
        return 0 if report.status == "completed" else 1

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
