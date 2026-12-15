"""Central-first ingestion priority rules for the national legal corpus."""

from __future__ import annotations

import json
import re
from typing import Any, Iterable, Mapping

from legal_scraper.national.documents import infer_document_scope


_LOCAL_NUMBER_RE = re.compile(
    r"(?:Q[ĐD]|NQ|CT|TT)-(?:UBND|HĐND)\b",
    re.IGNORECASE,
)
_CENTRAL_NUMBER_RE = re.compile(
    r"(?:/QH\d*$|/N[ĐD]-CP$|/Q[ĐD]-TTg$|/NQ-CP$|/TT-[A-ZĐ]+$|/Q[ĐD]-TTg$)",
    re.IGNORECASE,
)
_CENTRAL_TYPES = {
    "luật",
    "nghị định",
    "thông tư",
    "lệnh",
    "pháp lệnh",
}


def ingestion_priority(
    *,
    document_number: str | None = None,
    doc_type: str | None = None,
    level: str | None = None,
    organs: Iterable[str] = (),
) -> int:
    """Lower is fetched earlier: central=0, unknown=1, local=2."""
    cleaned_level = str(level or "").strip().casefold()
    if cleaned_level == "central":
        return 0
    if cleaned_level == "local":
        return 2
    inferred_jurisdiction, inferred_level, _ = infer_document_scope(organs)
    if inferred_level == "central":
        return 0
    if inferred_level == "local":
        return 2
    number = str(document_number or "").strip()
    if number:
        if _LOCAL_NUMBER_RE.search(number):
            return 2
        if _CENTRAL_NUMBER_RE.search(number):
            return 0
    lowered_type = str(doc_type or "").strip().casefold()
    if lowered_type in _CENTRAL_TYPES:
        return 0
    return 1


def source_record_priority(record: Mapping[str, Any] | None) -> int:
    if record is None:
        return 1
    organs_raw = record.get("organs_json") or "[]"
    try:
        parsed_organs = json.loads(str(organs_raw))
    except (TypeError, json.JSONDecodeError):
        parsed_organs = []
    organs = (
        [str(item) for item in parsed_organs]
        if isinstance(parsed_organs, list)
        else []
    )
    return ingestion_priority(
        document_number=record.get("document_number"),
        doc_type=record.get("doc_type"),
        level=record.get("level"),
        organs=organs,
    )
