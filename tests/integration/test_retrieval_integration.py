import os
import pytest
from legal_scraper.embedder import Neo4jEmbedder
from legal_scraper.reranker import VietnameseReranker
from legal_scraper.retrieval import retrieve_and_build_context

pytestmark = pytest.mark.integration

def _missing_neo4j_env() -> list[str]:
    return [
        name
        for name in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD")
        if not os.getenv(name)
    ]

def test_real_retrieval_pipeline_against_sample_data():
    missing = _missing_neo4j_env()
    if missing:
        pytest.skip(f"Missing Neo4j env vars: {', '.join(missing)}")

    embedder = Neo4jEmbedder(
        os.environ["NEO4J_URI"],
        os.environ["NEO4J_USER"],
        os.environ["NEO4J_PASSWORD"],
        os.getenv("NEO4J_DATABASE", "neo4j"),
    )
    
    # Check if database has any nodes
    try:
        with embedder._get_driver().session(database=embedder.database) as session:
            result = session.run("MATCH (n:Article) RETURN count(n) AS c")
            count = result.single()["c"]
            if count == 0:
                pytest.skip("Neo4j database is empty, cannot run retrieval test")
    finally:
        # Don't close embedder yet
        pass

    try:
        reranker = VietnameseReranker()
        
        # Run retrieval
        query = "quy định về tốc độ"
        result = retrieve_and_build_context(
            embedder=embedder,
            reranker=reranker,
            query=query,
            decompose=False,
            hybrid=True,
            top_k=2,
            expand=False,
            heuristic=False
        )
        
        # We don't assert strict equality since data might change, just check types/sizes
        assert len(result.final_results) <= 2
        assert isinstance(result.context_str, str)
        if result.final_results:
            assert len(result.final_scores) > 0
    finally:
        embedder.close()
