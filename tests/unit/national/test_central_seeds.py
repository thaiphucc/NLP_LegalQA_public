"""Tests for the mandatory central seed registry."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from legal_scraper.national.central_seeds import load_central_seeds
from legal_scraper.national.priority import ingestion_priority


def test_default_central_seeds_are_verified_central_documents() -> None:
    seeds = load_central_seeds("phapluat.gov.vn")
    assert seeds
    assert any(seed["source_id"] == "169991" for seed in seeds)
    assert len({seed["source_id"] for seed in seeds}) == len(seeds)
    for seed in seeds:
        assert seed["document_number"]
        assert ingestion_priority(
            document_number=seed["document_number"],
            doc_type=seed.get("doc_type"),
        ) == 0


def test_central_seed_file_override_accepts_source_mapping(tmp_path: Path) -> None:
    path = tmp_path / "seeds.json"
    path.write_text(
        json.dumps(
            {
                "phapluat.gov.vn": [
                    {"source_id": "seed-1", "document_number": "01/2024/NĐ-CP"},
                    "seed-1",
                    "seed-2",
                ]
            }
        ),
        encoding="utf-8",
    )
    assert load_central_seeds("phapluat.gov.vn", path) == [
        {"source_id": "seed-1", "document_number": "01/2024/NĐ-CP"},
        {"source_id": "seed-2"},
    ]


def test_central_seed_file_rejects_invalid_shape(tmp_path: Path) -> None:
    path = tmp_path / "seeds.json"
    path.write_text(json.dumps({"seeds": "not-a-list"}), encoding="utf-8")
    with pytest.raises(ValueError, match="list"):
        load_central_seeds("phapluat.gov.vn", path)
