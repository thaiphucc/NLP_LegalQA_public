"""Verified central-level seed registry for strict central-first ingestion."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence


DEFAULT_CENTRAL_SEEDS: dict[str, tuple[dict[str, str], ...]] = {
    "phapluat.gov.vn": (
        {
            "source_id": "168255",
            "document_number": "04/2024/TT-BNV",
            "doc_type": "Thông tư",
            "issue_date": "2024-06-27",
        },
        {
            "source_id": "168107",
            "document_number": "05/2024/TT-BNV",
            "doc_type": "Thông tư",
            "issue_date": "2024-06-27",
        },
        {
            "source_id": "172475",
            "document_number": "35/2024/QH15",
            "doc_type": "Luật",
            "issue_date": "2024-06-27",
        },
        {
            "source_id": "170620",
            "document_number": "36/2024/QH15",
            "doc_type": "Luật",
            "issue_date": "2024-06-27",
        },
        {
            "source_id": "169991",
            "document_number": "37/2024/QH15",
            "doc_type": "Luật",
            "issue_date": "2024-06-27",
        },
        {
            "source_id": "172437",
            "document_number": "38/2024/QH15",
            "doc_type": "Luật",
            "issue_date": "2024-06-27",
        },
        {
            "source_id": "168381",
            "document_number": "71/2024/NĐ-CP",
            "doc_type": "Nghị định",
            "issue_date": "2024-06-27",
        },
    )
}


def _normalize_seed(item: Any) -> dict[str, str]:
    if isinstance(item, str):
        source_id = item.strip()
        if not source_id:
            raise ValueError("central seed source_id must be non-empty")
        return {"source_id": source_id}
    if not isinstance(item, Mapping):
        raise ValueError("central seed must be a source_id string or object")
    source_id = str(item.get("source_id") or "").strip()
    if not source_id:
        raise ValueError("central seed source_id must be non-empty")
    normalized = {"source_id": source_id}
    for key in ("document_number", "doc_type", "issue_date", "title"):
        value = item.get(key)
        if value is not None and str(value).strip():
            normalized[key] = str(value).strip()
    return normalized


def load_central_seeds(
    source: str,
    path: str | Path | None = None,
) -> list[dict[str, str]]:
    """Load verified central seed records; file override must contain verified IDs."""
    if path is not None:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(payload, Mapping):
            raw_items = payload.get(source, payload.get("seeds"))
        else:
            raw_items = payload
        if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)):
            raise ValueError(
                "central seed file must contain a list or source-mapped list"
            )
        seeds = [_normalize_seed(item) for item in raw_items]
    else:
        seeds = [
            _normalize_seed(item)
            for item in DEFAULT_CENTRAL_SEEDS.get(source, ())
        ]
    seen: set[str] = set()
    unique: list[dict[str, str]] = []
    for seed in seeds:
        source_id = seed["source_id"]
        if source_id in seen:
            continue
        seen.add(source_id)
        unique.append(seed)
    return unique
