"""Import parsed legal data and generate embeddings in Neo4j."""

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from legal_scraper.embedder import Neo4jEmbedder
from legal_scraper.neo4j_importer import Neo4jImporter


def parse_args() -> argparse.Namespace:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Import data to Neo4j")
    parser.add_argument(
        "--data-dir", type=str, default="data", help="Path to data directory"
    )
    parser.add_argument(
        "--uri", default=os.getenv("NEO4J_URI", "neo4j://localhost:7687")
    )
    parser.add_argument("--user", default=os.getenv("NEO4J_USER", "neo4j"))
    parser.add_argument(
        "--password", default=os.getenv("NEO4J_PASSWORD", "change_me_for_local_demo")
    )
    parser.add_argument("--database", default=os.getenv("NEO4J_DATABASE", "neo4j"))
    parser.add_argument(
        "--skip-embeddings", action="store_true", help="Skip generating embeddings"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)

    parsed_dir = data_dir / "parsed"
    amends_dir = data_dir / "amendments"

    if not parsed_dir.exists():
        print(f"Error: Parsed directory {parsed_dir} does not exist.")
        sys.exit(1)

    print("=== Step 1: Importing Parsed Documents ===")
    importer = Neo4jImporter(args.uri, args.user, args.password, args.database)
    try:
        importer.ensure_constraints()
        parsed_summary = importer.import_parsed_directory(parsed_dir)
        print(
            f"Imported {parsed_summary['succeeded']} of {parsed_summary['total']} documents."
        )
        print(
            f"Created {parsed_summary['node_count']} nodes and {parsed_summary['rel_count']} relationships."
        )
        if parsed_summary["errors"]:
            print(f"Encountered {parsed_summary['failed']} errors.")
    finally:
        importer.close()

    if amends_dir.exists() and any(amends_dir.iterdir()):
        print("\n=== Step 2: Importing Amendments ===")
        importer = Neo4jImporter(args.uri, args.user, args.password, args.database)
        try:
            amends_summary = importer.import_amends_directory(amends_dir)
            print(
                f"Imported amendments from {amends_summary['succeeded']} of {amends_summary['total']} files."
            )
            print(f"Created {amends_summary['rel_count']} AMENDS relationships.")
        finally:
            importer.close()
    else:
        print("\n=== Step 2: No amendments found to import ===")

    if not args.skip_embeddings:
        print("\n=== Step 3: Generating Embeddings ===")
        embedder = Neo4jEmbedder(args.uri, args.user, args.password, args.database)
        try:
            print("Embedding Article nodes...")
            embedder.embed_label("Article")
            print("Embedding Clause nodes...")
            embedder.embed_label("Clause")
            print("Embedding Point nodes...")
            embedder.embed_label("Point")
            print("Embeddings generated successfully. Vector indexes are ready.")
        finally:
            embedder.close()
    else:
        print("\n=== Step 3: Skipping Embeddings ===")

    print("\nData import process completed successfully.")


if __name__ == "__main__":
    main()
