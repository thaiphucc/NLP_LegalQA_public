"""Verify Neo4j database counts, indexes, and embeddings."""

import argparse
import os

from dotenv import load_dotenv
from neo4j import GraphDatabase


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


def main() -> None:
    args = parse_args()
    driver = GraphDatabase.driver(args.uri, auth=(args.user, args.password))

    try:
        with driver.session(database=args.database) as session:
            print("=== Node Counts ===")
            for label in [
                "Document",
                "Part",
                "Chapter",
                "Section",
                "Article",
                "Clause",
                "Point",
            ]:
                result = session.run(f"MATCH (n:{label}) RETURN count(n) AS c")
                count = result.single()["c"]
                print(f"{label}: {count}")

            print("\n=== Relationship Counts ===")
            for rel in [
                "HAS_PART",
                "HAS_CHAPTER",
                "HAS_SECTION",
                "HAS_ARTICLE",
                "HAS_CLAUSE",
                "HAS_POINT",
                "AMENDS",
            ]:
                result = session.run(f"MATCH ()-[r:{rel}]->() RETURN count(r) AS c")
                count = result.single()["c"]
                print(f"{rel}: {count}")

            print("\n=== Vector Indexes ===")
            result = session.run("SHOW VECTOR INDEXES")
            for record in result:
                name = record["name"]
                state = record["state"]
                print(f"{name}: {state}")

            print("\n=== Fulltext Indexes ===")
            result = session.run("SHOW FULLTEXT INDEXES")
            for record in result:
                name = record["name"]
                state = record["state"]
                print(f"{name}: {state}")

            print("\n=== Embeddings Check ===")
            for label in ["Article", "Clause", "Point"]:
                result = session.run(
                    f"MATCH (n:{label}) WHERE n.embedding IS NOT NULL RETURN count(n) AS c"
                )
                with_emb = result.single()["c"]
                result = session.run(f"MATCH (n:{label}) RETURN count(n) AS c")
                total = result.single()["c"]
                print(f"{label} nodes with embeddings: {with_emb} / {total}")

    finally:
        driver.close()


if __name__ == "__main__":
    main()
