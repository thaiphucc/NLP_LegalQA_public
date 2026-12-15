"""Real-case acceptance fixture shape, blocked handling, and deterministic repeats."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path

import pytest

from _search_helpers import LocalSearchBackend, make_source_document, persist_document
from legal_scraper.national.acceptance_real import (
    RealCaseFixtureError,
    _evaluate_case,
    run_acceptance_real,
    validate_real_cases,
    write_acceptance_real_report,
)
from legal_scraper.national.answers import Answer
from legal_scraper.national.evidence import citation_for
from legal_scraper.national.store import NationalStore
from legal_scraper.national.vectors import EmbeddingSpec


FIXTURE_PATH = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "national"
    / "acceptance_real_cases.json"
)


def _load_fixture() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _write_cases(path: Path, cases: list[dict]) -> Path:
    payload = {
        "fixture_version": 1,
        "synthetic_fixture": False,
        "origin": "unit-test synthetic store fixture",
        "snapshot_notice": "unit-test only",
        "verified_at": "2026-12-16",
        "cases": cases,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _case(
    case_id: str,
    *,
    query: str,
    expected_status: str = "quoted",
    expected_reason: str | None = None,
    expected_facts: list[str] | None = None,
    expected_citations: list[dict] | None = None,
    availability: dict | None = None,
    **extra: object,
) -> dict:
    payload = {
        "case_id": case_id,
        "query": query,
        "mode": "lookup",
        "as_of": None,
        "jurisdiction": None,
        "expected_status": expected_status,
        "expected_reason": expected_reason,
        "expected_facts": expected_facts or [],
        "expected_citations": expected_citations or [],
        "availability": availability or {},
    }
    payload.update(extra)
    return payload


def _create_store(
    tmp_path: Path,
    *,
    source_id: str = "169991",
    document_number: str = "37/2024/QH15",
    content_html: str | None = None,
) -> tuple[NationalStore, str, str]:
    store = NationalStore(tmp_path / "data")
    html = content_html or (
        "<p>Điều 2. Hiệu lực thi hành</p>"
        "<p>Luật này có hiệu lực thi hành từ ngày 01 tháng 01 năm 2025, "
        "trừ trường hợp quy định tại Điều 3 của Luật này.</p>"
    )
    document = make_source_document(
        html,
        source_id=source_id,
        document_number=document_number,
        title="Văn bản thử nghiệm",
    )
    _, revision_id, _ = persist_document(store, document)
    snapshot_id = "snap-real-unit"
    store.create_snapshot(snapshot_id, [revision_id])
    return store, snapshot_id, revision_id


def _article_span(
    store: NationalStore,
    revision_id: str,
    *,
    article: str = "2",
) -> tuple[dict, dict]:
    parsed = store.get_parsed_revision(revision_id)
    spans = store.list_spans(revision_id)
    span = next(
        item
        for item in spans
        if item["structural_path"] == f"main/article:{article}"
    )
    assert parsed is not None
    return parsed, span


def _expected_citation(parsed: dict, span: dict, *, source_id: str, number: str) -> dict:
    return {
        "source_id": source_id,
        "document_number": number,
        "structural_path": span["structural_path"],
        "quote": span["text"],
        "legal_content_hash": parsed["legal_content_hash"],
        "revision_id": span["revision_id"],
        "span_id": span["span_id"],
    }


class _FakeEmbeddingProvider:
    def __init__(self, spec: EmbeddingSpec) -> None:
        self.spec = spec

    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str):
        return [1.0, 0.0]


class _HybridLocalBackend(LocalSearchBackend):
    def assert_hybrid_ready(self, snapshot_id: str, spec=None) -> None:
        return None

    def vector_search(
        self,
        snapshot_id: str,
        query_vector,
        *,
        limit: int = 20,
        document_ids=None,
        index_name: str = "national_passage_embedding",
        model_version=None,
        preprocessing=None,
        dimensions=None,
    ):
        wanted = set(document_ids) if document_ids is not None else None
        records = [
            replace(record, score=1.0)
            for record in self._records.get(snapshot_id, [])
            if wanted is None or record.document_id in wanted
        ]
        return records[:limit]




def test_real_cases_fixture_shape_and_required_cases() -> None:
    payload = _load_fixture()
    cases = validate_real_cases(payload)
    by_id = {case["case_id"]: case for case in cases}

    assert payload["synthetic_fixture"] is False
    assert payload["origin"].strip()
    assert payload["snapshot_notice"].strip()
    assert payload["verified_at"] == "2026-12-16"
    assert len(cases) == 7
    assert len(by_id) == len(cases)

    case_37 = by_id["real-37-2024-qh15-effective-date"]
    citation_37 = case_37["expected_citations"][0]
    assert citation_37["source_id"] == "169991"
    assert citation_37["document_number"] == "37/2024/QH15"
    assert citation_37["structural_path"] == "main/article:2"
    assert "01 tháng 01 năm 2025" in citation_37["quote"]
    assert "trừ trường hợp quy định tại Điều 3 của Luật này." in citation_37["quote"]
    assert (
        citation_37["legal_content_hash"]
        == "b1e050598babab8d42de3a025122301527a24bd9b55694605da424c98642ccf3"
    )
    assert case_37["availability"]["required_document_numbers"] == ["37/2024/QH15"]

    case_285 = by_id["real-285-2024-nq-hdnd-empty-refusal"]
    assert case_285["expected_status"] == "out_of_coverage"
    assert case_285["expected_reason"] == "no_evidence_in_snapshot"
    assert case_285["expected_citations"] == []
    assert case_285["availability"]["source_id"] == "168393"
    assert (
        case_285["availability"]["legal_content_hash"]
        == "96ec19d317c6f632d36c6d63bc2b5e512a84273f4a9675d551774015649529e4"
    )
    assert case_285["availability"]["expected_span_count"] == 0

    case_03 = by_id["real-03-2017-tt-bvhttdl-definition"]
    assert "Thông tư 03/2017/TT-BVHTTDL" in case_03["query"]
    assert "định nghĩa người lao động" in case_03["query"]
    assert case_03["verification_status"] == "unverifiable"
    assert case_03["expected_citations"] == []
    assert case_03["availability"]["required_document_numbers"] == [
        "03/2017/TT-BVHTTDL"
    ]

    case_134_clarify = by_id[
        "real-134-2026-qd-ubnd-duplicate-clarification"
    ]
    case_134_choice = by_id["real-134-2026-qd-ubnd-lam-dong-choice"]
    assert case_134_clarify["expected_status"] == "needs_clarification"
    assert case_134_clarify["expected_reason"] == "duplicate_document_number"
    assert case_134_clarify["availability"]["min_candidates"] == 2
    assert case_134_choice["jurisdiction"] == "Lâm Đồng"
    assert case_134_choice["availability"]["min_candidates"] == 2
    assert case_134_choice["expected_citations"][0]["document_number"] == (
        "134/2026/QĐ-UBND"
    )

    case_14_clarify = by_id[
        "real-14-2024-qd-ubnd-duplicate-clarification"
    ]
    case_14_choice = by_id["real-14-2024-qd-ubnd-binh-duong-choice"]
    assert case_14_clarify["expected_status"] == "needs_clarification"
    assert case_14_clarify["expected_reason"] == "duplicate_document_number"
    assert case_14_clarify["expected_missing_fields"] == ["jurisdiction"]
    assert sorted(case_14_clarify["expected_candidate_source_ids"]) == [
        "168148",
        "168247",
    ]
    assert case_14_clarify["availability"]["min_candidates"] == 2
    citation_14 = case_14_choice["expected_citations"][0]
    assert case_14_choice["jurisdiction"] == "Bình Dương"
    assert citation_14["source_id"] == "168247"
    assert citation_14["document_number"] == "14/2024/QĐ-UBND"
    assert citation_14["structural_path"] == "main/article:2"
    assert "Bình Dương" in citation_14["quote"]
    assert (
        citation_14["legal_content_hash"]
        == "0b0c3b7bebb838d14f2388ed51e9636d6f809b77ae8a49e938335f562766da62"
    )
    assert citation_14["revision_id"] == "revp_7c1fdca7cfa6423bb808990b"
    assert citation_14["span_id"] == "span_5656551f55d2b7f6cebc5e68"
    assert case_14_choice["availability"]["source_id"] == "168247"
    assert case_14_choice["availability"]["min_candidates"] == 2


def test_validate_real_cases_rejects_malformed_fixture() -> None:
    payload = _load_fixture()
    missing_meta = copy.deepcopy(payload)
    missing_meta.pop("verified_at")
    with pytest.raises(RealCaseFixtureError):
        validate_real_cases(missing_meta)

    duplicate = copy.deepcopy(payload)
    duplicate["cases"].append(copy.deepcopy(duplicate["cases"][0]))
    with pytest.raises(RealCaseFixtureError):
        validate_real_cases(duplicate)

    bad_hash = copy.deepcopy(payload)
    bad_hash["cases"][0]["expected_citations"][0]["legal_content_hash"] = "not-a-hash"
    with pytest.raises(RealCaseFixtureError):
        validate_real_cases(bad_hash)

    bad_mode = copy.deepcopy(payload)
    bad_mode["cases"][0]["mode"] = "answer"
    with pytest.raises(RealCaseFixtureError):
        validate_real_cases(bad_mode)

    bad_min = copy.deepcopy(payload)
    bad_min["cases"][4]["availability"]["min_candidates"] = 0
    with pytest.raises(RealCaseFixtureError):
        validate_real_cases(bad_min)

    bad_verification = copy.deepcopy(payload)
    bad_verification["cases"][2]["verification_status"] = "guessed"
    with pytest.raises(RealCaseFixtureError):
        validate_real_cases(bad_verification)


def test_real_acceptance_fulltext_repeat_deterministic_and_hybrid_blocked(
    tmp_path: Path,
) -> None:
    store, snapshot_id, revision_id = _create_store(tmp_path)
    backend = LocalSearchBackend(store)
    parsed, span = _article_span(store, revision_id)
    citation = _expected_citation(
        parsed,
        span,
        source_id="169991",
        number="37/2024/QH15",
    )
    cases_path = _write_cases(
        tmp_path / "cases.json",
        [
            _case(
                "synthetic-37-effective",
                query="Điều 2 Luật 37/2024/QH15 quy định gì?",
                expected_citations=[citation],
                availability={
                    "required_document_numbers": ["37/2024/QH15"],
                    "source_id": "169991",
                    "legal_content_hash": parsed["legal_content_hash"],
                },
            )
        ],
    )

    report = run_acceptance_real(
        data_dir=store.data_dir,
        snapshot_id=snapshot_id,
        cases_path=cases_path,
        repeat=2,
        store=None,
        backend=backend,
    )

    assert report["deterministic_repeat_equal"] is True
    assert report["passed"] is False
    assert len(report["runs"]) == 2
    first, second = report["runs"]
    assert first["fulltext"]["status"] == "passed"
    assert first["fulltext"]["passed"] == 1
    assert first["fulltext"]["failed"] == 0
    assert first["fulltext"]["blocked"] == 0
    assert first["fulltext"]["citation_precision"] == 1.0
    assert first["fulltext"]["citation_recall"] == 1.0
    assert first["fulltext"]["cases_detail"] == second["fulltext"]["cases_detail"]
    assert first["hybrid"]["status"] == "blocked"
    assert "vector_index_missing" in first["hybrid"]["blocked_reason"]
    assert first["hybrid"]["passed"] == 0
    assert first["hybrid"]["blocked"] == 1
    assert first["hybrid"]["cases_detail"] == second["hybrid"]["cases_detail"]
    assert report["summary"]["passed"] is False
    assert "vector_index_missing" in " ".join(report["summary"]["blocked_reasons"])


def test_real_acceptance_runs_hybrid_with_injected_provider_and_backend(
    tmp_path: Path,
) -> None:
    store, snapshot_id, revision_id = _create_store(tmp_path)
    parsed, span = _article_span(store, revision_id)
    citation = _expected_citation(
        parsed,
        span,
        source_id="169991",
        number="37/2024/QH15",
    )
    spec = EmbeddingSpec(
        model_name="unit-test/model",
        model_version="immutable-rev-1",
        preprocessing="unit-test-preprocess-v1",
        dimensions=2,
        index_name="national_passage_embedding",
        chunking_version="structural-line-sentence-v1",
    )
    store.save_snapshot_vector_index(
        snapshot_id,
        mode="hybrid",
        model_name=spec.model_name,
        model_version=spec.model_version,
        preprocessing=spec.preprocessing,
        dimensions=spec.dimensions,
        chunking_version=spec.chunking_signature,
        index_name=spec.index_name,
        chunk_count=1,
        passage_count=1,
    )
    store.pin_snapshot_vector_config(
        snapshot_id,
        profile="hybrid",
        index_name=spec.index_name,
        model_name=spec.model_name,
        model_version=spec.model_version,
        preprocessing=spec.preprocessing,
        dimensions=spec.dimensions,
        chunking_version=spec.chunking_signature,
    )
    backend = _HybridLocalBackend(store)
    provider = _FakeEmbeddingProvider(spec)
    cases_path = _write_cases(
        tmp_path / "cases.json",
        [
            _case(
                "synthetic-37-effective",
                query="Điều 2 Luật 37/2024/QH15 quy định gì?",
                expected_citations=[citation],
                expected_facts=["trừ trường hợp quy định tại Điều 3 của Luật này."],
                availability={
                    "required_document_numbers": ["37/2024/QH15"],
                    "source_id": "169991",
                },
            )
        ],
    )

    report = run_acceptance_real(
        data_dir=store.data_dir,
        snapshot_id=snapshot_id,
        cases_path=cases_path,
        repeat=2,
        store=store,
        backend=backend,
        embedding_provider=provider,
        embedding_spec=spec,
    )

    assert report["passed"] is True
    assert report["deterministic_repeat_equal"] is True
    for run in report["runs"]:
        for mode in ("fulltext", "hybrid"):
            assert run[mode]["status"] == "passed"
            assert run[mode]["passed"] == 1
            assert run[mode]["failed"] == 0
            assert run[mode]["blocked"] == 0
            assert run[mode]["citation_precision"] == 1.0
            assert run[mode]["citation_recall"] == 1.0
    assert (
        report["runs"][0]["hybrid"]["cases_detail"]
        == report["runs"][1]["hybrid"]["cases_detail"]
    )
    output = write_acceptance_real_report(report, tmp_path / "report.json")
    written = json.loads(output.read_text(encoding="utf-8"))
    assert written["passed"] is True
    assert written["summary"]["passed"] is True


def test_real_acceptance_strict_citation_check_rejects_wrong_and_extra_citations(
    tmp_path: Path,
) -> None:
    store, snapshot_id, revision_id = _create_store(
        tmp_path,
        content_html=(
            "<p>Điều 1. Phạm vi điều chỉnh</p>"
            "<p>Quy định phạm vi thử nghiệm.</p>"
            "<p>Điều 2. Hiệu lực thi hành</p>"
            "<p>Luật này có hiệu lực thi hành từ ngày 01 tháng 01 năm 2025.</p>"
        ),
    )
    backend = LocalSearchBackend(store)
    parsed, span2 = _article_span(store, revision_id, article="2")
    _, span1 = _article_span(store, revision_id, article="1")
    wrong_citation = _expected_citation(
        parsed,
        span1,
        source_id="169991",
        number="37/2024/QH15",
    )
    cases_path = _write_cases(
        tmp_path / "cases.json",
        [
            _case(
                "synthetic-wrong-citation",
                query="Điều 2 Luật 37/2024/QH15 quy định gì?",
                expected_citations=[wrong_citation],
                availability={"required_document_numbers": ["37/2024/QH15"]},
                # query targets article 2 but expectation is article 1
            ),
            _case(
                "synthetic-extra-citation",
                query="Điều 2 Luật 37/2024/QH15 quy định gì?",
                expected_citations=[],
                availability={"required_document_numbers": ["37/2024/QH15"]},
            ),
            _case(
                "synthetic-exact-citation",
                query="Điều 2 Luật 37/2024/QH15 quy định gì?",
                expected_citations=[
                    _expected_citation(
                        parsed,
                        span2,
                        source_id="169991",
                        number="37/2024/QH15",
                    )
                ],
                availability={"required_document_numbers": ["37/2024/QH15"]},
            ),
        ],
    )

    report = run_acceptance_real(
        data_dir=store.data_dir,
        snapshot_id=snapshot_id,
        cases_path=cases_path,
        repeat=1,
        store=store,
        backend=backend,
    )
    mode = report["runs"][0]["fulltext"]
    details = {item["case_id"]: item for item in mode["cases_detail"]}
    assert mode["status"] == "failed"
    assert mode["passed"] == 1
    assert mode["failed"] == 2
    assert mode["blocked"] == 0
    wrong = details["synthetic-wrong-citation"]
    assert wrong["status"] == "failed"
    assert wrong["citation_pass"] is False
    assert wrong["matched_expected_citations"] == 0
    assert wrong["unexpected_actual_citations"] == 1
    assert wrong["missing_expected_citations"] == 1
    extra = details["synthetic-extra-citation"]
    assert extra["status"] == "failed"
    assert extra["citation_pass"] is False
    assert extra["expected_citation_count"] == 0
    assert extra["actual_citation_count"] == 1
    assert extra["unexpected_actual_citations"] == 1
    exact = details["synthetic-exact-citation"]
    assert exact["status"] == "passed"
    assert exact["citation_pass"] is True
    assert exact["matched_expected_citations"] == 1
    assert mode["citation_precision"] == 0.333333
    assert mode["citation_recall"] == 0.5
    assert report["passed"] is False


def test_real_acceptance_rejects_duplicate_actual_citations(tmp_path: Path) -> None:
    store, snapshot_id, revision_id = _create_store(tmp_path)
    parsed, span = _article_span(store, revision_id)
    citation = _expected_citation(
        parsed,
        span,
        source_id="169991",
        number="37/2024/QH15",
    )
    case = _case(
        "synthetic-duplicate-citation",
        query="Điều 2 Luật 37/2024/QH15 quy định gì?",
        expected_citations=[citation],
        availability={"required_document_numbers": ["37/2024/QH15"]},
    )
    verified = citation_for(span["span_id"], snapshot_id, store=store)
    assert verified.status == "valid"
    result = Answer(
        snapshot_id=snapshot_id,
        mode="lookup",
        status="quoted",
        reason=None,
        answer="Theo 37/2024/QH15: “Điều 2...”",
        citations=(verified, verified),
        coverage={},
    )
    detail = _evaluate_case(case, result, store=store, snapshot_id=snapshot_id)
    assert detail["status"] == "failed"
    assert detail["citation_pass"] is False
    assert detail["actual_citation_count"] == 2
    assert detail["matched_expected_citations"] == 1
    assert detail["unexpected_actual_citations"] == 1
    assert detail["duplicate_actual_citations"] == 1


def test_real_acceptance_blocks_missing_stale_and_insufficient_data(
    tmp_path: Path,
) -> None:
    store = NationalStore(tmp_path / "data")
    document = make_source_document(
        "",
        source_id="168393",
        document_number="285/2024/NQ-HĐND",
        title="Nghị quyết trống",
    )
    _, revision_id, _ = persist_document(store, document)
    snapshot_id = "snap-blocked"
    store.create_snapshot(snapshot_id, [revision_id])
    parsed = store.get_parsed_revision(revision_id)
    assert parsed is not None
    spans = store.list_spans(revision_id)
    actual_hash = parsed["legal_content_hash"]
    backend = LocalSearchBackend(store)
    cases_path = _write_cases(
        tmp_path / "cases.json",
        [
            _case(
                "missing-document",
                query="Thông tư 03/2017/TT-BVHTTDL định nghĩa gì?",
                availability={"required_document_numbers": ["03/2017/TT-BVHTTDL"]},
            ),
            _case(
                "stale-span-count",
                query="Nghị quyết 285/2024/NQ-HĐND quy định gì?",
                expected_status="out_of_coverage",
                expected_reason="no_evidence_in_snapshot",
                availability={
                    "required_document_numbers": ["285/2024/NQ-HĐND"],
                    "source_id": "168393",
                    "legal_content_hash": actual_hash,
                    "expected_span_count": len(spans) + 1,
                },
            ),
            _case(
                "stale-hash",
                query="Nghị quyết 285/2024/NQ-HĐND qu định gì?",
                availability={
                    "required_document_numbers": ["285/2024/NQ-HĐND"],
                    "source_id": "168393",
                    "legal_content_hash": (
                        "96ec19d317c6f632d36c6d63bc2b5e512a84273f4a9675d551774015649529e4"
                    ),
                },
            ),
            _case(
                "insufficient-candidates",
                query="Nghị quyết 285/2024/NQ-HĐND quy định gì?",
                expected_status="needs_clarification",
                expected_reason="duplicate_document_number",
                availability={
                    "required_document_numbers": ["285/2024/NQ-HĐND"],
                    "min_candidates": 2,
                    "candidate_document_number": "285/2024/NQ-HĐND",
                },
            ),
            _case(
                "unverifiable-expectation",
                query="Nghị quyết 285/2024/NQ-HĐND quy định gì?",
                expected_status="out_of_coverage",
                expected_reason="no_evidence_in_snapshot",
                verification_status="unverifiable",
                availability={
                    "required_document_numbers": ["285/2024/NQ-HĐND"],
                    "source_id": "168393",
                    "legal_content_hash": actual_hash,
                    "expected_span_count": len(spans),
                },
            ),
        ],
    )
    report = run_acceptance_real(
        data_dir=store.data_dir,
        snapshot_id=snapshot_id,
        cases_path=cases_path,
        repeat=1,
        store=store,
        backend=backend,
    )
    mode = report["runs"][0]["fulltext"]
    assert mode["status"] == "blocked"
    assert mode["passed"] == 0
    assert mode["failed"] == 0
    assert mode["blocked"] == 5
    reasons = {
        item["case_id"]: item["blocked_reason"] for item in mode["cases_detail"]
    }
    assert reasons["missing-document"].startswith("missing_document:")
    assert reasons["stale-span-count"].startswith("span_count_mismatch:")
    assert reasons["stale-hash"].startswith("legal_content_hash_mismatch:")
    assert reasons["insufficient-candidates"].startswith("insufficient_candidates:")
    assert reasons["unverifiable-expectation"] == "expectation_unverified"
    assert report["passed"] is False
    assert report["deterministic_repeat_equal"] is True
    assert report["summary"]["modes"]["fulltext"]["status"] == "blocked"
    assert report["summary"]["modes"]["hybrid"]["status"] == "blocked"


def test_real_acceptance_blocks_missing_or_not_ready_snapshot(tmp_path: Path) -> None:
    store, snapshot_id, _ = _create_store(tmp_path)
    cases_path = _write_cases(
        tmp_path / "cases.json",
        [_case("any-case", query="Điều 2 Luật 37/2024/QH15 quy định gì?")],
    )
    missing = run_acceptance_real(
        data_dir=tmp_path,
        snapshot_id="snap-does-not-exist",
        cases_path=cases_path,
        repeat=1,
        store=store,
        backend=LocalSearchBackend(store),
    )
    assert missing["passed"] is False
    for mode in ("fulltext", "hybrid"):
        assert missing["runs"][0][mode]["status"] == "blocked"
        assert "snapshot_missing" in missing["runs"][0][mode]["blocked_reason"]
        assert missing["runs"][0][mode]["blocked"] == 1

    store.update_snapshot_status(snapshot_id, "publishing")
    not_ready = run_acceptance_real(
        data_dir=tmp_path,
        snapshot_id=snapshot_id,
        cases_path=cases_path,
        repeat=1,
        store=store,
        backend=LocalSearchBackend(store),
    )
    assert not_ready["passed"] is False
    for mode in ("fulltext", "hybrid"):
        assert "snapshot_not_ready" in not_ready["runs"][0][mode]["blocked_reason"]
    assert not_ready["snapshot_status"] == "publishing"
