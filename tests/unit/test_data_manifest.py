import hashlib
import json

import pytest

from scripts.build_data_manifest import build_rows


def test_build_rows_records_source_metadata_and_hashes(tmp_path):
    data_dir = tmp_path / "data"
    raw_dir = data_dir / "raw"
    parsed_dir = data_dir / "parsed"
    raw_dir.mkdir(parents=True)
    parsed_dir.mkdir()
    document_id = "example-guid"
    text = "Điều 1. Nội dung"
    (raw_dir / f"{document_id}.txt").write_text(text, encoding="utf-8")
    (parsed_dir / f"{document_id}.json").write_text("{}", encoding="utf-8")
    metadata = {
        "docGUId": document_id,
        "docIdentity": "1/2026/NĐ-CP",
        "docName": "Văn bản mẫu",
        "effectDate": "2026-01-01T00:00:00",
        "effectStatus": {"effectStatusName": "Còn hiệu lực"},
        "_provenance": {
            "source_url": "https://example.test/document",
            "retrieved_at": "2026-01-02T03:04:05+00:00",
            "generator_command": "uv run legal-scraper get example-guid -o data/raw",
        },
    }
    (raw_dir / f"{document_id}.json").write_text(
        json.dumps(metadata, ensure_ascii=False), encoding="utf-8"
    )

    row = build_rows(data_dir, legacy_retrieved_at=None)[0]

    assert row["document_number"] == "1/2026/NĐ-CP"
    assert row["source_url"] == "https://example.test/document"
    assert row["sha256"] == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert row["raw_generator_command"].startswith("uv run legal-scraper get")


def test_build_rows_requires_timestamp_for_legacy_files(tmp_path):
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    (raw_dir / "legacy.json").write_text(
        json.dumps({"docGUId": "legacy"}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="no recorded retrieval time"):
        build_rows(tmp_path / "data", legacy_retrieved_at=None)
