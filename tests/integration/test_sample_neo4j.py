import os

import pytest


pytestmark = pytest.mark.integration


def _missing_neo4j_env() -> list[str]:
    return [
        name
        for name in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD")
        if not os.getenv(name)
    ]


def test_sample_data_and_fulltext_indexes_work_in_configured_neo4j():
    missing = _missing_neo4j_env()
    if missing:
        pytest.skip(f"Missing Neo4j env vars: {', '.join(missing)}")

    from pathlib import Path

    from legal_scraper.embedder import Neo4jEmbedder
    from legal_scraper.neo4j_importer import Neo4jImporter

    repo_root = Path(__file__).resolve().parents[2]
    sample_path = repo_root / "data" / "samples" / "sample_traffic_law.json"
    database = os.getenv("NEO4J_DATABASE", "neo4j")

    importer = Neo4jImporter(
        os.environ["NEO4J_URI"],
        os.environ["NEO4J_USER"],
        os.environ["NEO4J_PASSWORD"],
        database,
    )
    try:
        importer.ensure_constraints()
        result = importer.import_parsed_file(sample_path)
    finally:
        importer.close()

    assert result["nodes"] >= 1

    embedder = Neo4jEmbedder(
        os.environ["NEO4J_URI"],
        os.environ["NEO4J_USER"],
        os.environ["NEO4J_PASSWORD"],
        database,
    )
    try:
        embedder.create_fulltext_indexes()
        with embedder._get_driver().session(database=database) as session:
            session.run("CALL db.awaitIndexes($timeout)", timeout=60).consume()
            states = {
                row["name"]: row["state"]
                for row in session.run(
                    "SHOW FULLTEXT INDEXES YIELD name, state RETURN name, state"
                )
            }
    finally:
        embedder.close()

    for label in ("Article", "Clause", "Point"):
        assert states[f"{label}_fulltext_index"] == "ONLINE"
