"""Verify that Neo4j is usable by the LegalQA retrieval pipeline."""

import argparse
import os

from dotenv import load_dotenv

from legal_scraper.embedder import Neo4jEmbedder, RETRIEVAL_LABELS


def parse_args() -> argparse.Namespace:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Verify Neo4j database")
    parser.add_argument(
        "--uri", default=os.getenv("NEO4J_URI", "neo4j://localhost:7687")
    )
    parser.add_argument("--user", default=os.getenv("NEO4J_USER", "neo4j"))
    parser.add_argument(
        "--password", default=os.getenv("NEO4J_PASSWORD", "change_me_for_local_demo")
    )
    parser.add_argument("--database", default=os.getenv("NEO4J_DATABASE", "neo4j"))
    return parser.parse_args()


def validation_errors(status: dict) -> list[str]:
    """Return reasons the database cannot serve the retrieval pipeline."""
    errors: list[str] = []
    if status["documents"] == 0:
        errors.append("database contains no Document nodes")
    if status["retrieval_nodes"] == 0:
        errors.append("database contains no Article, Clause, or Point nodes")
    for label in RETRIEVAL_LABELS:
        counts = status["embedding_counts"][label]
        if counts["total"] == 0:
            errors.append(f"database contains no {label} nodes")
        elif counts["embedded"] < counts["total"]:
            errors.append(
                f"{label} embeddings are incomplete "
                f"({counts['embedded']}/{counts['total']})"
            )
    if status["missing_indexes"]:
        errors.append(f"missing indexes: {', '.join(status['missing_indexes'])}")
    if status["offline_indexes"]:
        errors.append(f"offline indexes: {', '.join(status['offline_indexes'])}")
    return errors


def print_status(status: dict) -> None:
    print("=== Node Counts ===")
    for label, count in status["node_counts"].items():
        print(f"{label}: {count}")

    print("\n=== Relationship Counts ===")
    for relationship, count in status["relationship_counts"].items():
        print(f"{relationship}: {count}")

    print("\n=== Retrieval Indexes ===")
    for name, state in sorted(status["index_states"].items()):
        if name.endswith(("_embedding_index", "_fulltext_index")):
            print(f"{name}: {state}")

    print("\n=== Embeddings Check ===")
    for label, counts in status["embedding_counts"].items():
        print(f"{label}: {counts['embedded']} / {counts['total']}")


def main() -> None:
    args = parse_args()
    embedder = Neo4jEmbedder(args.uri, args.user, args.password, args.database)
    try:
        status = embedder.get_database_status()
        print_status(status)
        errors = validation_errors(status)
        if errors:
            print("\nDatabase verification failed:")
            for error in errors:
                print(f"- {error}")
            raise SystemExit(1)
        print("\nDatabase verification passed.")
    except SystemExit:
        raise
    except Exception as exc:
        print(f"Database verification failed: {exc}")
        raise SystemExit(1) from exc
    finally:
        embedder.close()


if __name__ == "__main__":
    main()
