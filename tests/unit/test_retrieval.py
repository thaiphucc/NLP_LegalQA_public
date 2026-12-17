import pytest

from legal_scraper import retrieval
from legal_scraper.embedder import SearchResult


class FakeEmbedder:
    def fetch_node_hierarchy(self, uids):
        return {uid: f"Hierarchy for {uid}" for uid in uids}

    def fetch_nodes(self, uids, labels):
        return {
            (uid, label): {"title": f"{label} title", "content": f"Content for {uid}"}
            for uid in uids
            for label in labels
            if label in uid or uid.startswith("doc")
        }


def test_aggregate_search_results_rrf_deduplicates_and_sorts():
    raw = {
        0: [
            SearchResult(uid="doc1::Article", label="Article", score=0.9),
            SearchResult(uid="doc2::Article", label="Article", score=0.8),
        ],
        1: [
            SearchResult(uid="doc1::Article", label="Article", score=0.85),
            SearchResult(uid="doc3::Clause", label="Clause", score=0.7),
        ],
    }

    agg = retrieval.aggregate_search_results(raw, strategy="rrf")

    assert [r.uid for r in agg] == [
        "doc1::Article",
        "doc2::Article",
        "doc3::Clause",
    ]
    assert agg[0].score > agg[1].score


def test_aggregate_search_results_max_uses_highest_score():
    raw = {
        0: [SearchResult(uid="doc1", label="Article", score=0.5)],
        1: [SearchResult(uid="doc1", label="Article", score=0.9)],
    }

    agg = retrieval.aggregate_search_results(raw, strategy="max")

    assert len(agg) == 1
    assert agg[0].score == 0.9


def test_aggregate_search_results_mean_score_averages_scores():
    raw = {
        0: [SearchResult(uid="doc1", label="Article", score=0.5)],
        1: [SearchResult(uid="doc1", label="Article", score=0.9)],
    }

    agg = retrieval.aggregate_search_results(raw, strategy="mean_score")

    assert len(agg) == 1
    assert agg[0].score == pytest.approx(0.7)


def test_aggregate_search_results_rejects_unknown_strategy():
    raw = {0: [SearchResult(uid="doc1", label="Article", score=0.5)]}

    with pytest.raises(ValueError):
        retrieval.aggregate_search_results(raw, strategy="unknown")


def test_fetch_context_for_results_uses_hierarchy_when_requested():
    results = [SearchResult(uid="doc1::Article", label="Article", score=0.9)]

    ctx = retrieval.fetch_context_for_results(
        FakeEmbedder(), results, include_hierarchy=True
    )

    assert ctx[("doc1::Article", "Article")] == "Hierarchy for doc1::Article"


def test_fetch_context_for_results_can_fetch_node_content_only():
    results = [SearchResult(uid="doc1::Article", label="Article", score=0.9)]

    ctx = retrieval.fetch_context_for_results(
        FakeEmbedder(), results, include_hierarchy=False
    )

    assert "Article title" in ctx[("doc1::Article", "Article")]
    assert "Content for doc1::Article" in ctx[("doc1::Article", "Article")]


def test_build_context_str_adds_amendment_sibling_and_child_context():
    result = SearchResult(
        uid="doc1::article::1::clause::1::point::a", label="Point", score=0.9
    )
    context_map = {(result.uid, result.label): "Original provision"}
    amends_map = {
        result.uid: [
            {
                "amending_uid": "doc2::article::3::clause::2",
                "amending_content": "Updated penalty range",
            }
        ]
    }
    siblings_map = {result.uid: "Sibling point b"}
    children_map = {result.uid: "Child detail"}

    context = retrieval.build_context_str(
        [result],
        context_map,
        amends_map=amends_map,
        siblings_map=siblings_map,
        children_map=children_map,
    )

    assert "Original provision" in context
    assert "Updated penalty range" in context
    assert "Sibling point b" in context
    assert "Child detail" in context


def test_colloquial_red_light_query_uses_the_indexed_legal_term():
    class SearchRecorder:
        def hybrid_search(self, labels, query, k):
            self.query = query
            return []

    embedder = SearchRecorder()
    retrieval.retrieve_and_build_context(
        embedder=embedder,
        reranker=None,
        query="Vượt đèn đỏ phạt bao nhiêu?",
        decompose=False,
    )

    assert embedder.query == (
        "không chấp hành hiệu lệnh của đèn tín hiệu giao thông phạt bao nhiêu?"
    )


def test_decomposed_pipeline_records_each_retrieval_stage(monkeypatch):
    class FakeDecomposer:
        def decompose(self, query):
            return [{"query": f"formal {query}"}]

    class PipelineEmbedder:
        def multi_search(self, sub_queries, k, hybrid):
            return {
                0: [SearchResult("doc::article::1", "Article", 0.9)],
                1: [SearchResult("doc::article::1", "Article", 0.8)],
            }

        def fetch_node_hierarchy(self, uids):
            return {uid: f"Context for {uid}" for uid in uids}

        def fetch_abolished_uids(self, uids):
            return {uid: [] for uid in uids}

        def fetch_doc_effect_dates(self, doc_ids):
            return {doc_id: "2025-01-01" for doc_id in doc_ids}

        def fetch_amends(self, uids):
            return {uid: [] for uid in uids}

        def fetch_source_metadata(self, uids):
            return {uid: {"document_number": "doc"} for uid in uids}

    class FakeReranker:
        def rerank(self, query, documents, top_k):
            return [(0, 1.0)]

    monkeypatch.setattr("legal_scraper.query_parser.QueryDecomposer", FakeDecomposer)

    result = retrieval.retrieve_and_build_context(
        embedder=PipelineEmbedder(),
        reranker=FakeReranker(),
        query="question",
        decompose=True,
        top_k=1,
    )

    assert result.final_results
    assert result.source_metadata_map["doc::article::1"]["document_number"] == "doc"
    assert {
        "decompose",
        "search",
        "aggregation",
        "context_fetch",
        "rerank",
        "heuristic_rerank",
        "context_build",
    }.issubset(result.timings)
