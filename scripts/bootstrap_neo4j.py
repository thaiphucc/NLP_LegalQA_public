"""Idempotently prepare Neo4j for the full LegalQA retrieval pipeline."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase
from neo4j.exceptions import Neo4jError

from legal_scraper.config import Neo4jConfig, env_flag
from legal_scraper.embedder import Neo4jEmbedder
from legal_scraper.neo4j_importer import Neo4jImporter


LABELS = ("Article", "Clause", "Point")
REQUIRED_INDEXES = {
    *(f"{label}_fulltext_index" for label in LABELS),
    *(f"{label}_embedding_index" for label in LABELS),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bootstrap the LegalQA Neo4j database")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--wait-timeout", type=int, default=180)
    parser.add_argument(
        "--force-embeddings",
        action="store_true",
        default=env_flag("LEGALQA_FORCE_REEMBED"),
        help="Clear and regenerate Article/Clause/Point embeddings",
    )
    return parser.parse_args()


def wait_for_database(config: Neo4jConfig, timeout: int) -> None:
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    driver = GraphDatabase.driver(config.uri, auth=(config.user, config.password))
    try:
        while time.monotonic() < deadline:
            try:
                driver.verify_connectivity()
                with driver.session(database=config.database) as session:
                    session.run("RETURN 1").consume()
                return
            except (Neo4jError, OSError) as exc:
                last_error = exc
                time.sleep(2)
    finally:
        driver.close()
    raise RuntimeError(f"Neo4j did not become ready within {timeout}s") from last_error


def import_data(config: Neo4jConfig, data_dir: Path) -> None:
    parsed_dir = data_dir / "parsed"
    amendments_dir = data_dir / "amendments"
    if not parsed_dir.is_dir() or not any(parsed_dir.glob("*.json")):
        raise RuntimeError(f"No parsed legal JSON files found in {parsed_dir}")

    importer = Neo4jImporter(config.uri, config.user, config.password, config.database)
    try:
        importer.ensure_constraints()
        parsed = importer.import_parsed_directory(parsed_dir, fail_fast=True)
        if parsed["failed"]:
            raise RuntimeError(f"Parsed data import failed: {parsed['errors']}")
        print(
            f"[bootstrap] Imported {parsed['succeeded']} documents "
            f"({parsed['node_count']} nodes, {parsed['rel_count']} relationships)."
        )

        if amendments_dir.is_dir() and any(amendments_dir.glob("*.json")):
            amendments = importer.import_amends_directory(
                amendments_dir, fail_fast=True
            )
            if amendments["failed"]:
                raise RuntimeError(f"Amendment import failed: {amendments['errors']}")
            print(f"[bootstrap] Processed {amendments['rel_count']} amendment records.")
    finally:
        importer.close()


def prepare_indexes_and_embeddings(
    config: Neo4jConfig, *, force_embeddings: bool
) -> None:
    embedder = Neo4jEmbedder(config.uri, config.user, config.password, config.database)
    try:
        embedder.create_fulltext_indexes()
        with embedder._get_driver().session(database=config.database) as session:
            for label in LABELS:
                if force_embeddings:
                    session.run(f"MATCH (n:{label}) REMOVE n.embedding").consume()
                row = session.run(
                    f"MATCH (n:{label}) RETURN count(n) AS total, "
                    "count(n.embedding) AS embedded"
                ).single()
                total = row["total"]
                embedded = row["embedded"]
                if total == 0:
                    raise RuntimeError(f"No {label} nodes were imported")
                if embedded < total:
                    print(
                        f"[bootstrap] Embedding {label}: {embedded}/{total} already ready."
                    )
                    embedder.embed_label(label)
                else:
                    print(f"[bootstrap] {label} embeddings already complete ({total}).")

            session.run("CALL db.awaitIndexes($timeout)", timeout=300).consume()
            states = {
                row["name"]: row["state"]
                for row in session.run(
                    "SHOW INDEXES YIELD name, state RETURN name, state"
                )
            }
            missing = sorted(REQUIRED_INDEXES - states.keys())
            offline = sorted(
                name
                for name in REQUIRED_INDEXES
                if name in states and states[name] != "ONLINE"
            )
            if missing or offline:
                raise RuntimeError(
                    f"Indexes not ready. Missing={missing}, offline={offline}"
                )
    finally:
        embedder.close()


def main() -> None:
    load_dotenv()
    if env_flag("LEGALQA_DEMO"):
        print("[bootstrap] Demo mode enabled; database bootstrap skipped.")
        return

    args = parse_args()
    config = Neo4jConfig.from_env()
    print(f"[bootstrap] Waiting for Neo4j database '{config.database}'...")
    wait_for_database(config, args.wait_timeout)
    import_data(config, args.data_dir)
    prepare_indexes_and_embeddings(config, force_embeddings=args.force_embeddings)
    print("[bootstrap] Neo4j data, embeddings, and indexes are ready.")


if __name__ == "__main__":
    main()
