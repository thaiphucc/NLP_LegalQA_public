"""Source configuration, bounded live access, and search-response normalization.

The portal client deliberately keeps the HTTP transport behind a small protocol.
Production uses :class:`RequestsTransport` with TLS verification enabled; tests
and offline exports use injected transports with the same contract.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import time
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Protocol
from urllib.parse import parse_qs, quote, unquote, urlencode, urlsplit, urlunsplit

import requests


logger = logging.getLogger(__name__)

FORBIDDEN_PATH_MARKERS = ("/download",)
DEFAULT_ALLOWED_PATHS = frozenset(
    {
        "/api/legal-documents",
        "/api/legal-documents/detail",
        "/sitemap.xml",
    }
)
_SEARCH_RESPONSE_DOC_ID_KEYS = ("docGUId", "docGuid", "docId")
_DOCUMENT_NUMBER_KEYS = ("docIdentity", "documentNumber", "docNum", "soHieu")
_TITLE_KEYS = ("docName", "docNameClear", "title")
_ISSUE_DATE_KEYS = ("issueDate", "issueDateStr", "issuedDate")
_DOC_GROUP_KEYS = ("docGroup", "docGroupName")
_DOC_TYPE_KEYS = ("docType", "docTypeName")
_EFFECT_STATUS_KEYS = ("effectStatus", "effectStatusName")


class NationalError(RuntimeError):
    """Base error for the national corpus pipeline."""


class OfflineModeError(NationalError):
    """Raised when a network operation is attempted without an offline source."""


class SourceBlockedError(NationalError):
    """Permanent stop condition for a source request."""

    def __init__(
        self,
        reason: str,
        *,
        detail: str | None = None,
        status_code: int | None = None,
    ) -> None:
        self.reason = reason
        self.detail = detail
        self.status_code = status_code
        message = reason if detail is None else f"{reason}: {detail}"
        super().__init__(message)


class SchemaMismatchError(SourceBlockedError):
    """The source returned a response outside the observed contract."""

    def __init__(self, detail: str | None = None) -> None:
        super().__init__("schema_mismatch", detail=detail)


class SourceRequestError(NationalError):
    """A bounded retryable request failed without a permanent source stop."""

    def __init__(self, reason: str, *, detail: str | None = None) -> None:
        self.reason = reason
        self.detail = detail
        message = reason if detail is None else f"{reason}: {detail}"
        super().__init__(message)


class OfflineResponseMissingError(SourceRequestError):
    """An offline export did not contain the requested search page."""

    def __init__(self, detail: str) -> None:
        super().__init__("offline_response_missing", detail=detail)


class SourceNotFoundError(NationalError):
    """A detail endpoint returned HTTP 404 for a known source identifier."""

    def __init__(
        self,
        source_id: str,
        source_url: str | None = None,
        readable_url: str | None = None,
    ) -> None:
        self.source_id = source_id
        self.source_url = source_url
        self.readable_url = readable_url
        self.status_code = 404
        super().__init__(f"source_not_found: {source_id}")


def to_ddmmyyyy(value: date) -> str:
    return value.strftime("%d/%m/%Y")


def parse_issue_date(value: Any) -> date | None:
    """Parse observed portal date representations without inventing a date."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    candidate = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        return datetime.fromisoformat(candidate).date()
    except ValueError:
        pass
    if len(text) >= 10:
        try:
            return date.fromisoformat(text[:10])
        except ValueError:
            pass
    for fmt in ("%d/%m/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def revision_id_for(document_id: str, legal_content_hash: str) -> str:
    raw = f"{document_id}|{legal_content_hash}".encode("utf-8")
    return "rev_" + hashlib.sha256(raw).hexdigest()[:32]


def canonical_json_hash(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _coerce_nonnegative_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


_TEXT_MAPPING_KEYS = (
    "name",
    "title",
    "value",
    "docGroupName",
    "docTypeName",
    "effectStatusName",
    "fieldName",
    "organName",
    "signerName",
    "regionCode",
    "regionName",
    "localityCode",
    "localityName",
    "fileTypeName",
    "majorName",
    "code",
)


def _text_with_key(value: Any) -> tuple[str | None, str | None]:
    if value is None:
        return None, None
    if isinstance(value, Mapping):
        for key in _TEXT_MAPPING_KEYS:
            nested = value.get(key)
            if isinstance(nested, str) and nested.strip():
                return nested.strip(), key
        return None, None
    if isinstance(value, (str, int)):
        text = str(value).strip()
        return (text, None) if text else (None, None)
    return None, None


def _text(value: Any) -> str | None:
    return _text_with_key(value)[0]


def _first_text(mapping: Mapping[str, Any], keys: Iterable[str]) -> str | None:
    for key in keys:
        if key in mapping:
            text = _text(mapping.get(key))
            if text is not None:
                return text
    return None


def _named_values(raw: Any, *, split_string: bool = False) -> tuple[str, ...]:
    names: list[str] = []
    if raw is None:
        return ()
    items: Iterable[Any]
    if isinstance(raw, str):
        if split_string and "," in raw:
            items = raw.split(",")
        else:
            items = [raw]
    elif isinstance(raw, Mapping):
        items = [raw]
    elif isinstance(raw, Iterable):
        items = raw
    else:
        items = [raw]
    for item in items:
        name = _text(item)
        if name and name not in names:
            names.append(name)
    return tuple(names)


def _extract_fields(doc: Mapping[str, Any]) -> tuple[str, ...]:
    raw = doc.get("fields")
    if raw is None:
        raw = doc.get("fieldName")
    if raw is None:
        raw = doc.get("fieldNames")
    return _named_values(raw, split_string=True)


def _extract_organs(doc: Mapping[str, Any]) -> tuple[str, ...]:
    raw = doc.get("organs")
    if raw is None:
        raw = doc.get("organName")
    return _named_values(raw, split_string=True)


def _extract_regions(doc: Mapping[str, Any]) -> tuple[str, ...]:
    raw = doc.get("regions")
    if raw is None:
        raw = doc.get("regionNames")
    if raw is None:
        raw = doc.get("localityName")
    return _named_values(raw, split_string=True)


def _extract_doc_group(doc: Mapping[str, Any]) -> str | None:
    return _first_text(doc, _DOC_GROUP_KEYS)


def _extract_doc_type(doc: Mapping[str, Any]) -> str | None:
    return _first_text(doc, _DOC_TYPE_KEYS)


def _extract_effect_status(doc: Mapping[str, Any]) -> str | None:
    return _first_text(doc, _EFFECT_STATUS_KEYS)


def _first_raw_issue_date(doc: Mapping[str, Any]) -> Any:
    for key in _ISSUE_DATE_KEYS:
        if key in doc and doc.get(key) not in (None, ""):
            return doc.get(key)
    return None


@dataclass(frozen=True)
class MetadataEvidence:
    field_name: str
    value: str
    evidence_type: str
    field_path: str
    source_hash: str | None = None
    source_tab: str | None = None
    taxonomy_hash: str | None = None


@dataclass(frozen=True)
class TaxonomyCatalog:
    source: str
    version: str
    effective_from: date
    effective_to: date | None
    mappings: Mapping[str, Mapping[str, str]]
    taxonomy_hash: str
    raw_body: bytes = field(default=b"", repr=False, compare=False)

    def applicable_on(self, as_of: date | None) -> bool:
        if as_of is None:
            return False
        if as_of < self.effective_from:
            return False
        if self.effective_to is not None and as_of > self.effective_to:
            return False
        return True

    def lookup(
        self,
        kind: str,
        identifier: str,
        *,
        as_of: date | None,
    ) -> str | None:
        if not self.applicable_on(as_of):
            return None
        canonical = _canonical_taxonomy_kind(kind)
        mapping = self.mappings.get(canonical) or {}
        value = mapping.get(str(identifier).strip())
        return value

    @classmethod
    def from_bytes(
        cls,
        raw: bytes,
        *,
        expected_source: str | None = None,
    ) -> "TaxonomyCatalog":
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("taxonomy file is not valid JSON") from exc
        if not isinstance(payload, Mapping):
            raise ValueError("taxonomy file must contain a JSON object")
        if payload.get("official") is not True:
            raise ValueError("taxonomy must be explicitly marked official=true")
        source = str(payload.get("source") or "").strip()
        version = str(payload.get("version") or "").strip()
        if not source or not version:
            raise ValueError("taxonomy requires source and version")
        if expected_source is not None and source != expected_source:
            raise ValueError("taxonomy source does not match portal source")
        effective_from = parse_issue_date(
            payload.get("effective_from", payload.get("effective_date"))
        )
        if effective_from is None:
            raise ValueError("taxonomy requires effective_from")
        effective_to_raw = payload.get("effective_to")
        effective_to = (
            parse_issue_date(effective_to_raw) if effective_to_raw else None
        )
        if effective_to is not None and effective_to < effective_from:
            raise ValueError("taxonomy effective_to must be >= effective_from")
        raw_mappings = payload.get("mappings")
        if not isinstance(raw_mappings, Mapping):
            raise ValueError("taxonomy requires a mappings object")
        mappings: dict[str, dict[str, str]] = {}
        for raw_kind, raw_entries in raw_mappings.items():
            kind = _canonical_taxonomy_kind(str(raw_kind))
            entries: dict[str, str] = {}
            if isinstance(raw_entries, Mapping):
                iterable = raw_entries.items()
            elif isinstance(raw_entries, list):
                iterable = []
                for item in raw_entries:
                    if not isinstance(item, Mapping):
                        raise ValueError("taxonomy mapping entries must be objects")
                    identifier = item.get("id", item.get("code", item.get("key")))
                    name = item.get("name", item.get("value", item.get("label")))
                    if identifier is None or name is None:
                        raise ValueError("taxonomy mapping entry requires id and name")
                    iterable.append((identifier, name))
            else:
                raise ValueError("taxonomy mappings must be objects or lists")
            for raw_id, raw_name in iterable:
                identifier = str(raw_id).strip()
                name = str(raw_name).strip()
                if not identifier or not name:
                    raise ValueError("taxonomy mapping entries must be non-empty")
                existing = entries.get(identifier)
                if existing is not None and existing != name:
                    raise ValueError(
                        f"taxonomy mapping conflict for {kind}:{identifier}"
                    )
                entries[identifier] = name
            mappings[kind] = entries
        return cls(
            source=source,
            version=version,
            effective_from=effective_from,
            effective_to=effective_to,
            mappings=mappings,
            taxonomy_hash=hashlib.sha256(raw).hexdigest(),
            raw_body=raw,
        )

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        expected_source: str | None = None,
    ) -> "TaxonomyCatalog":
        return cls.from_bytes(
            Path(path).read_bytes(),
            expected_source=expected_source,
        )


def _canonical_taxonomy_kind(kind: str) -> str:
    normalized = kind.strip().casefold().replace("-", "_")
    aliases = {
        "doc_group": "doc_group",
        "docgroup": "doc_group",
        "docgroups": "doc_group",
        "group": "doc_group",
        "groups": "doc_group",
        "field": "fields",
        "fields": "fields",
        "region": "regions",
        "regions": "regions",
        "organ": "organs",
        "organs": "organs",
    }
    return aliases.get(normalized, normalized)


def _named_values_with_paths(
    raw: Any,
    *,
    split_string: bool = False,
    path: str,
) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    if raw is None:
        return pairs

    def add(text: str | None, item_path: str) -> None:
        if not text:
            return
        if any(existing == text for existing, _ in pairs):
            return
        pairs.append((text, item_path))

    if isinstance(raw, str):
        if split_string and "," in raw:
            for index, part in enumerate(raw.split(",")):
                add(part.strip(), f"{path}[{index}]")
        else:
            add(raw.strip(), path)
        return pairs
    if isinstance(raw, Mapping):
        text, subkey = _text_with_key(raw)
        item_path = f"{path}.{subkey}" if subkey else path
        add(text, item_path)
        return pairs
    if isinstance(raw, Iterable):
        for index, item in enumerate(raw):
            text, subkey = _text_with_key(item)
            item_path = f"{path}[{index}]"
            if isinstance(item, Mapping) and subkey:
                item_path = f"{item_path}.{subkey}"
            add(text, item_path)
        return pairs
    text, subkey = _text_with_key(raw)
    add(text, f"{path}.{subkey}" if subkey else path)
    return pairs


def _named_values_from_keys(
    doc: Mapping[str, Any],
    keys: Iterable[str],
    *,
    split_string: bool = True,
) -> list[tuple[str, str]]:
    for key in keys:
        if key not in doc or doc.get(key) is None:
            continue
        pairs = _named_values_with_paths(
            doc.get(key),
            split_string=split_string,
            path=f"data.{key}",
        )
        if pairs:
            return pairs
        return []
    return []


def _first_text_with_path(
    doc: Mapping[str, Any],
    keys: Iterable[str],
    *,
    path_prefix: str = "data",
) -> tuple[str | None, str | None]:
    for key in keys:
        if key not in doc:
            continue
        value = doc.get(key)
        text, subkey = _text_with_key(value)
        if text is None:
            continue
        path = f"{path_prefix}.{key}"
        if isinstance(value, Mapping) and subkey:
            path = f"{path}.{subkey}"
        return text, path
    return None, None


def _first_raw_date_with_path(
    doc: Mapping[str, Any],
    keys: Iterable[str],
) -> tuple[Any, str | None]:
    for key in keys:
        if key in doc and doc.get(key) not in (None, ""):
            return doc.get(key), f"data.{key}"
    return None, None


def _taxonomy_ids_from_keys(
    doc: Mapping[str, Any],
    keys: Iterable[str],
) -> list[tuple[str, str]]:
    for key in keys:
        if key not in doc or doc.get(key) is None:
            continue
        raw = doc.get(key)
        pairs = _named_values_with_paths(
            raw,
            split_string=True,
            path=f"data.{key}",
        )
        if pairs:
            return pairs
        return []
    return []


def normalize_source_metadata(
    data: Mapping[str, Any],
    *,
    source: str,
    response_hash: str | None = None,
    response_tab: str | None = None,
    taxonomy: TaxonomyCatalog | None = None,
    as_of: date | None = None,
) -> dict[str, Any]:
    """Shared name-first metadata normalization for search, detail, and backfill."""
    evidence: list[MetadataEvidence] = []

    def add(
        field_name: str,
        value: str | None,
        evidence_type: str,
        field_path: str | None,
        *,
        taxonomy_hash: str | None = None,
    ) -> None:
        if value is None or not str(value).strip():
            return
        evidence.append(
            MetadataEvidence(
                field_name=field_name,
                value=str(value).strip(),
                evidence_type=evidence_type,
                field_path=field_path or f"data.{field_name}",
                source_hash=response_hash,
                source_tab=response_tab,
                taxonomy_hash=taxonomy_hash,
            )
        )

    document_number, document_number_path = _first_text_with_path(
        data, _DOCUMENT_NUMBER_KEYS
    )
    add("document_number", document_number, "official", document_number_path)
    title, title_path = _first_text_with_path(data, _TITLE_KEYS)
    add("title", title, "official", title_path)

    issue_raw, issue_path = _first_raw_date_with_path(data, _ISSUE_DATE_KEYS)
    issue_date = parse_issue_date(issue_raw)
    add(
        "issue_date",
        issue_date.isoformat() if issue_date else None,
        "official",
        issue_path,
    )
    effect_raw, effect_path = _first_raw_date_with_path(
        data, ("effectDate", "effectiveDate")
    )
    effect_date = parse_issue_date(effect_raw)
    add(
        "effect_date",
        effect_date.isoformat() if effect_date else None,
        "official",
        effect_path,
    )
    expire_raw, expire_path = _first_raw_date_with_path(
        data, ("expireDate", "expiryDate")
    )
    expire_date = parse_issue_date(expire_raw)
    add(
        "expire_date",
        expire_date.isoformat() if expire_date else None,
        "official",
        expire_path,
    )

    doc_type, doc_type_path = _first_text_with_path(data, _DOC_TYPE_KEYS)
    add("doc_type", doc_type, "official", doc_type_path)
    effect_status, effect_status_path = _first_text_with_path(
        data, _EFFECT_STATUS_KEYS
    )
    add("effect_status", effect_status, "official", effect_status_path)

    doc_group, doc_group_path = _first_text_with_path(data, _DOC_GROUP_KEYS)
    if doc_group is not None:
        add("doc_group", doc_group, "official", doc_group_path)
    elif taxonomy is not None:
        ids = _taxonomy_ids_from_keys(
            data,
            ("docGroupId", "docGroupIds", "docGroupCode", "docGroupCodes"),
        )
        decoded: list[str] = []
        if ids:
            for identifier, _ in ids:
                name = taxonomy.lookup("doc_group", identifier, as_of=as_of)
                if name is None:
                    decoded = []
                    break
                decoded.append(name)
        if decoded and len(set(decoded)) == 1:
            doc_group = decoded[0]
            for _, path in ids:
                add(
                    "doc_group",
                    doc_group,
                    "official",
                    path,
                    taxonomy_hash=taxonomy.taxonomy_hash,
                )

    field_pairs = _named_values_from_keys(
        data, ("fields", "fieldName", "fieldNames")
    )
    fields = tuple(value for value, _ in field_pairs)
    for value, path in field_pairs:
        add("fields", value, "official", path)
    if not fields and taxonomy is not None:
        ids = _taxonomy_ids_from_keys(
            data,
            ("fieldIds", "fieldId", "fieldCodes", "fieldCode"),
        )
        decoded: list[tuple[str, str]] = []
        if ids:
            for identifier, path in ids:
                name = taxonomy.lookup("fields", identifier, as_of=as_of)
                if name is None:
                    decoded = []
                    break
                decoded.append((name, path))
        if decoded:
            fields = tuple(
                dict.fromkeys(name for name, _ in decoded)
            )
            for name, path in decoded:
                add(
                    "fields",
                    name,
                    "official",
                    path,
                    taxonomy_hash=taxonomy.taxonomy_hash,
                )

    organ_pairs = _named_values_from_keys(data, ("organs", "organName"))
    organs = tuple(value for value, _ in organ_pairs)
    for value, path in organ_pairs:
        add("organs", value, "official", path)

    region_pairs = _named_values_from_keys(
        data, ("regions", "regionNames", "localityName")
    )
    explicit_regions = {value for value, _ in region_pairs}
    code_pairs: list[tuple[str, str]] = []
    for key in ("regionCodes", "locality", "localityCode"):
        if key not in data or data.get(key) in (None, ""):
            continue
        for value, path in _named_values_with_paths(
            data.get(key),
            split_string=True,
            path=f"data.{key}",
        ):
            if value not in explicit_regions:
                code_pairs.append((value, path))
                explicit_regions.add(value)
    regions_pairs = list(region_pairs)
    if code_pairs:
        decoded_regions: list[tuple[str, str, str | None]] = []
        if taxonomy is not None:
            for identifier, path in code_pairs:
                name = taxonomy.lookup("regions", identifier, as_of=as_of)
                if name is None:
                    decoded_regions = []
                    break
                decoded_regions.append((name, path, taxonomy.taxonomy_hash))
        if decoded_regions:
            regions_pairs = list(region_pairs) + [
                (name, path) for name, path, _ in decoded_regions
            ]
            for name, path, taxonomy_hash in decoded_regions:
                add(
                    "regions",
                    name,
                    "official",
                    path,
                    taxonomy_hash=taxonomy_hash,
                )
        else:
            regions_pairs.extend(code_pairs)
            for value, path in code_pairs:
                add("regions", value, "official", path)
    regions = tuple(value for value, _ in regions_pairs)
    for value, path in region_pairs:
        add("regions", value, "official", path)

    signer_pairs = _named_values_from_keys(data, ("signers", "signerName"))
    signers = tuple(value for value, _ in signer_pairs)
    for value, path in signer_pairs:
        add("signers", value, "official", path)

    major_pairs = _named_values_with_paths(
        data.get("majors"),
        split_string=False,
        path="data.majors",
    )
    inferred_fields = tuple(value for value, _ in major_pairs)
    for value, path in major_pairs:
        add("fields", value, "inferred", path)

    return {
        "document_number": document_number,
        "title": title or "",
        "issue_date": issue_date,
        "effect_date": effect_date,
        "expire_date": expire_date,
        "doc_group": doc_group,
        "doc_type": doc_type,
        "effect_status": effect_status,
        "organs": organs,
        "fields": fields,
        "regions": regions,
        "signers": signers,
        "inferred_fields": inferred_fields,
        "evidence": tuple(evidence),
    }


def classify_date_bucket(
    issue_date: date | None,
    range_start: date | None,
    range_end: date | None,
) -> str:
    if issue_date is None:
        return "undated"
    if range_start is not None and issue_date < range_start:
        return "outside_range"
    if range_end is not None and issue_date > range_end:
        return "outside_range"
    return "in_range"


def classify_group_bucket(doc_group: str | None) -> str:
    if doc_group is None or not doc_group.strip():
        return "unknown_group"
    normalized = doc_group.strip().casefold()
    if normalized in {"chưa phân loại", "khong phan loai", "unknown"}:
        return "unknown_group"
    return "classified_group"


def classify_field_bucket(fields: Iterable[str]) -> str:
    cleaned = [field.strip() for field in fields if field and field.strip()]
    if not cleaned:
        return "unclassified"
    known = [
        field
        for field in cleaned
        if field.casefold() not in {"chưa phân loại", "khong phan loai", "unknown"}
    ]
    return "classified" if known else "unclassified"


@dataclass(frozen=True)
class SourceConfig:
    """Source-specific request contract and bounded-access defaults."""

    name: str = "phapluat.gov.vn"
    base_url: str = "https://phapluat.gov.vn"
    search_path: str = "/api/legal-documents"
    detail_path: str = "/api/legal-documents/detail"
    sitemap_path: str = "/sitemap.xml"
    allowed_hosts: frozenset[str] = frozenset({"phapluat.gov.vn"})
    allowed_paths: frozenset[str] = DEFAULT_ALLOWED_PATHS
    sitemap_child_paths: frozenset[str] = frozenset()
    sitemap_max_depth: int = 2
    sitemap_max_files: int = 8
    sitemap_max_total_bytes: int = 10 * 1024 * 1024
    sitemap_max_ids: int = 50_000
    page_size: int = 10
    truncation_threshold: int = 10_000
    max_page_rechecks: int = 2
    min_interval_seconds: float = 1.0
    timeout_seconds: float = 20.0
    max_response_bytes: int = 5_000_000
    max_retries: int = 3
    max_retry_after_seconds: float = 60.0
    max_requests_per_run: int = 100
    user_agent: str = "LegalQA-national-corpus/1.0"

    def __post_init__(self) -> None:
        if not self.base_url.startswith("https://"):
            raise ValueError("source base_url must use HTTPS")
        if self.page_size < 1:
            raise ValueError("page_size must be >= 1")
        if self.truncation_threshold < 1:
            raise ValueError("truncation_threshold must be >= 1")
        if self.max_retries < 0 or self.max_page_rechecks < 0:
            raise ValueError("retry and recheck counts must be >= 0")
        if self.min_interval_seconds < 0 or self.timeout_seconds <= 0:
            raise ValueError("rate limit must be >= 0 and timeout must be > 0")
        if self.max_response_bytes < 1 or self.max_requests_per_run < 1:
            raise ValueError("response and request limits must be >= 1")
        paths = {
            self.search_path,
            self.detail_path,
            self.sitemap_path,
            *self.allowed_paths,
            *self.sitemap_child_paths,
        }
        for path in paths:
            if any(marker in path for marker in FORBIDDEN_PATH_MARKERS):
                raise ValueError(f"forbidden source path: {path}")
        for path in self.sitemap_child_paths:
            if not str(path).startswith("/") or "?" in str(path):
                raise ValueError(f"invalid sitemap child path: {path}")
        if (
            self.sitemap_max_depth < 0
            or self.sitemap_max_files < 1
            or self.sitemap_max_total_bytes < 1
            or self.sitemap_max_ids < 1
        ):
            raise ValueError("sitemap limits must be positive (depth may be zero)")

    @property
    def effective_allowed_paths(self) -> frozenset[str]:
        return frozenset(
            {*self.allowed_paths, *self.sitemap_child_paths}
        )

    @property
    def search_url(self) -> str:
        return f"{self.base_url.rstrip('/')}{self.search_path}"

    @property
    def detail_url(self) -> str:
        return f"{self.base_url.rstrip('/')}{self.detail_path}"

    @property
    def sitemap_url(self) -> str:
        return f"{self.base_url.rstrip('/')}{self.sitemap_path}"

    def build_search_payload(
        self,
        start: date,
        end: date,
        page: int,
        size: int,
    ) -> dict[str, Any]:
        return {
            "keywords": "",
            "isSearchExact": 0,
            "docGroupIds": ["NEW"],
            "documentType": ["NEW"],
            "searchOptions": 4,
            "languageId": 1,
            "searchByDate": "issueDate",
            "sortBy": "issueDate",
            "sortOrder": "desc",
            "issueDateFrom": to_ddmmyyyy(start),
            "issueDateTo": to_ddmmyyyy(end),
            "pageIndex": page,
            "rowAmount": size,
            "qtdcListFilter": {"qtdcListScope": "all"},
        }

    def search_filters(self) -> dict[str, Any]:
        template = self.build_search_payload(date(2000, 1, 1), date(2000, 1, 1), 0, self.page_size)
        for key in ("issueDateFrom", "issueDateTo", "pageIndex", "rowAmount"):
            template.pop(key, None)
        return template


@dataclass(frozen=True)
class LiveAuthorization:
    """Explicit scope approval required before any online request."""

    authorization_id: str
    source: str
    scope: str
    approved_by: str
    approved_at: date
    allowed_hosts: frozenset[str]
    allowed_paths: frozenset[str]
    max_requests: int
    expires_at: date | None = None

    def __post_init__(self) -> None:
        if not self.authorization_id or not self.source or not self.scope:
            raise ValueError("authorization identity fields are required")
        if not self.approved_by:
            raise ValueError("approved_by is required")
        if self.max_requests < 1:
            raise ValueError("max_requests must be >= 1")
        if not self.allowed_hosts or not self.allowed_paths:
            raise ValueError("authorization host and path scopes are required")
        for path in self.allowed_paths:
            if any(marker in path for marker in FORBIDDEN_PATH_MARKERS):
                raise ValueError(f"forbidden authorized path: {path}")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "LiveAuthorization":
        required = (
            "authorization_id",
            "source",
            "scope",
            "approved_by",
            "approved_at",
            "allowed_hosts",
            "allowed_paths",
            "max_requests",
        )
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f"authorization missing fields: {', '.join(missing)}")
        approved_at = parse_issue_date(data["approved_at"])
        if approved_at is None:
            raise ValueError("approved_at must be a date")
        expires_raw = data.get("expires_at")
        expires_at = parse_issue_date(expires_raw) if expires_raw else None
        return cls(
            authorization_id=str(data["authorization_id"]),
            source=str(data["source"]),
            scope=str(data["scope"]),
            approved_by=str(data["approved_by"]),
            approved_at=approved_at,
            allowed_hosts=frozenset(str(item) for item in data["allowed_hosts"]),
            allowed_paths=frozenset(str(item) for item in data["allowed_paths"]),
            max_requests=int(data["max_requests"]),
            expires_at=expires_at,
        )


@dataclass(frozen=True)
class SourceRecord:
    source: str
    source_id: str
    document_number: str | None = None
    issue_date: date | None = None
    title: str = ""
    doc_group: str | None = None
    doc_type: str | None = None
    fields: tuple[str, ...] = ()
    organs: tuple[str, ...] = ()
    regions: tuple[str, ...] = ()
    effect_status: str | None = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)


@dataclass(frozen=True)
class SearchPage:
    reported_total: int
    records: tuple[SourceRecord, ...]
    page: int
    size: int
    fingerprint: str
    raw_payload: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)


@dataclass(frozen=True)
class RawResponse:
    status_code: int
    headers: Mapping[str, str]
    body: bytes
    url: str
    source_url: str | None = None
    fetched_at: datetime | None = None
    response_hash: str | None = None


class HttpTransport(Protocol):
    def request(
        self,
        method: str,
        url: str,
        *,
        json: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 20.0,
        verify: bool = True,
        allow_redirects: bool = False,
        max_bytes: int = 5_000_000,
    ) -> RawResponse: ...


class RequestsTransport:
    """Requests-backed transport with streaming response-size enforcement."""

    def __init__(self) -> None:
        self.session = requests.Session()
        self.session.trust_env = False
        self.session.cookies.clear()
        self.session.headers.clear()

    def request(
        self,
        method: str,
        url: str,
        *,
        json: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 20.0,
        verify: bool = True,
        allow_redirects: bool = False,
        max_bytes: int = 5_000_000,
    ) -> RawResponse:
        response = self.session.request(
            method,
            url,
            json=json,
            params=params,
            headers=headers,
            timeout=timeout,
            verify=verify,
            allow_redirects=allow_redirects,
            stream=True,
        )
        try:
            chunks: list[bytes] = []
            total = 0
            for chunk in response.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    raise SourceBlockedError("response_too_large")
                chunks.append(chunk)
            body = b"".join(chunks)
        finally:
            response.close()
        return RawResponse(
            status_code=response.status_code,
            headers={str(key): str(value) for key, value in response.headers.items()},
            body=body,
            url=str(response.url),
        )


class OfflineTransport:
    """Deterministic search transport backed by an allowed offline export."""

    def __init__(self, responses: Iterable[Mapping[str, Any]]) -> None:
        self._responses: list[Mapping[str, Any]] = [dict(item) for item in responses]

    @classmethod
    def from_file(cls, path: str | Path) -> "OfflineTransport":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping) or not isinstance(payload.get("responses"), list):
            raise ValueError("offline export must contain a responses list")
        return cls(payload["responses"])

    def _as_iso(self, value: Any) -> str | None:
        parsed = parse_issue_date(value)
        return parsed.isoformat() if parsed else None

    @staticmethod
    def _entry_body(entry: Mapping[str, Any]) -> bytes:
        if "body_base64" in entry:
            try:
                raw_body = base64.b64decode(str(entry["body_base64"]), validate=True)
            except (ValueError, TypeError) as exc:
                raise SourceRequestError(
                    "offline_invalid_base64",
                    detail=str(exc),
                ) from exc
        elif "payload" in entry:
            raw_body = json_mod_dumps(entry["payload"])
        else:
            raw_body = str(entry.get("body", "")).encode("utf-8")
        expected_hash = entry.get("response_hash")
        if expected_hash:
            actual_hash = hashlib.sha256(raw_body).hexdigest()
            if actual_hash != str(expected_hash):
                raise SourceRequestError(
                    "offline_response_hash_mismatch",
                    detail=f"expected {expected_hash} got {actual_hash}",
                )
        return raw_body

    @staticmethod
    def _entry_datetime(value: Any) -> datetime | None:
        if value is None:
            return None
        if isinstance(value, datetime):
            return value
        text = str(value).strip()
        if not text:
            return None
        candidate = text[:-1] + "+00:00" if text.endswith("Z") else text
        try:
            parsed = datetime.fromisoformat(candidate)
        except ValueError:
            parsed_date = parse_issue_date(text)
            if parsed_date is None:
                return None
            return datetime(
                parsed_date.year,
                parsed_date.month,
                parsed_date.day,
                tzinfo=timezone.utc,
            )
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed

    def request(
        self,
        method: str,
        url: str,
        *,
        json: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 20.0,
        verify: bool = True,
        allow_redirects: bool = False,
        max_bytes: int = 5_000_000,
    ) -> RawResponse:
        body = json or {}
        path = urlsplit(url).path
        if method.upper() == "GET" and path == "/api/legal-documents/detail":
            query = params or {}
            wanted_id = str(query.get("docGUId", "")).strip()
            wanted_tab = str(query.get("tabName", "noidung")).strip()
            for entry in self._responses:
                if entry.get("kind") != "detail":
                    continue
                entry_id = str(entry.get("source_id", entry.get("doc_id", ""))).strip()
                entry_tab = str(entry.get("tab", "noidung")).strip()
                if entry_id != wanted_id or entry_tab != wanted_tab:
                    continue
                status = int(entry.get("status", 200))
                headers_out = {"content-type": "application/json; charset=utf-8"}
                headers_out.update(
                    {str(key): str(value) for key, value in (entry.get("headers") or {}).items()}
                )
                raw_body = self._entry_body(entry)
                return RawResponse(
                    status_code=status,
                    headers=headers_out,
                    body=raw_body,
                    url=url,
                    source_url=(
                        str(entry["source_url"]) if entry.get("source_url") else None
                    ),
                    fetched_at=self._entry_datetime(entry.get("fetched_at")),
                    response_hash=(
                        str(entry["response_hash"])
                        if entry.get("response_hash")
                        else hashlib.sha256(raw_body).hexdigest()
                    ),
                )
            raise OfflineResponseMissingError(
                f"no offline detail response for {wanted_id} tab {wanted_tab}"
            )
        if method.upper() == "GET":
            requested_path = urlsplit(url).path
            for entry in self._responses:
                if entry.get("kind") not in {"sitemap", "sitemap_url", "xml"}:
                    continue
                entry_url = str(entry.get("url") or entry.get("source_url") or "")
                entry_path = (
                    urlsplit(entry_url).path
                    if entry_url.startswith(("https://", "http://"))
                    else entry_url
                )
                if entry_url != url and entry_path != requested_path:
                    continue
                status = int(entry.get("status", 200))
                headers_out = {"content-type": "application/xml; charset=utf-8"}
                headers_out.update(
                    {
                        str(key): str(value)
                        for key, value in (entry.get("headers") or {}).items()
                    }
                )
                raw_body = self._entry_body(entry)
                return RawResponse(
                    status_code=status,
                    headers=headers_out,
                    body=raw_body,
                    url=url,
                    source_url=entry_url or url,
                    fetched_at=self._entry_datetime(entry.get("fetched_at")),
                    response_hash=(
                        str(entry["response_hash"])
                        if entry.get("response_hash")
                        else hashlib.sha256(raw_body).hexdigest()
                    ),
                )
            raise OfflineResponseMissingError(
                f"no offline sitemap response for {url}"
            )
        if method.upper() != "POST" or path != "/api/legal-documents":
            raise OfflineResponseMissingError(f"unsupported offline request: {method} {path}")
        wanted_start = self._as_iso(body.get("issueDateFrom"))
        wanted_end = self._as_iso(body.get("issueDateTo"))
        wanted_page = body.get("pageIndex")
        wanted_size = body.get("rowAmount")
        for entry in self._responses:
            if entry.get("kind", "search") != "search":
                continue
            entry_start = self._as_iso(entry.get("start"))
            entry_end = self._as_iso(entry.get("end"))
            if entry_start != wanted_start or entry_end != wanted_end:
                continue
            if int(entry.get("page", 0)) != wanted_page:
                continue
            if entry.get("size") is not None and int(entry["size"]) != wanted_size:
                continue
            status = int(entry.get("status", 200))
            headers_out = {"content-type": "application/json; charset=utf-8"}
            headers_out.update(
                {str(key): str(value) for key, value in (entry.get("headers") or {}).items()}
            )
            raw_body = self._entry_body(entry)
            return RawResponse(
                status_code=status,
                headers=headers_out,
                body=raw_body,
                url=url,
                source_url=(
                    str(entry["source_url"]) if entry.get("source_url") else None
                ),
                fetched_at=self._entry_datetime(entry.get("fetched_at")),
                response_hash=(
                    str(entry["response_hash"])
                    if entry.get("response_hash")
                    else hashlib.sha256(raw_body).hexdigest()
                ),
            )
        raise OfflineResponseMissingError(
            f"no offline response for {wanted_start}..{wanted_end} page {wanted_page}"
        )


def json_mod_dumps(payload: Any) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def _decode_json_response(raw: RawResponse) -> Any:
    try:
        return json.loads(raw.body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SchemaMismatchError("invalid JSON response") from exc


def _header(headers: Mapping[str, str], name: str) -> str | None:
    lowered = name.casefold()
    for key, value in headers.items():
        if key.casefold() == lowered:
            return value
    return None


def _is_json_payload(raw: RawResponse) -> bool:
    content_type = (_header(raw.headers, "content-type") or "").casefold()
    if "json" in content_type:
        return True
    stripped = raw.body.lstrip()
    return stripped.startswith((b"{", b"["))


def _looks_like_captcha(raw: RawResponse) -> bool:
    if b"captcha" not in raw.body.lower():
        return False
    if _is_json_payload(raw):
        try:
            payload = json.loads(raw.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return True
        if (
            isinstance(payload, Mapping)
            and payload.get("success") is True
            and isinstance(payload.get("data"), Mapping)
        ):
            return False
    return True


def _parse_retry_after(raw: RawResponse, *, wall_clock: Callable[[], float]) -> float:
    value = _header(raw.headers, "Retry-After")
    if value is None or not value.strip():
        return 0.0
    text = value.strip()
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    try:
        parsed = parsedate_to_datetime(text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=datetime.now().astimezone().tzinfo)
        return max(0.0, parsed.timestamp() - wall_clock())
    except (TypeError, ValueError, OverflowError):
        return 0.0


class Portal:
    """Portal search API client enforcing online/offline access boundaries."""

    def __init__(
        self,
        config: SourceConfig | None = None,
        *,
        live: bool = False,
        authorization: LiveAuthorization | None = None,
        transport: HttpTransport | None = None,
        monotonic: Callable[[], float] | None = None,
        sleeper: Callable[[float], None] | None = None,
        wall_clock: Callable[[], float] | None = None,
        taxonomy: TaxonomyCatalog | None = None,
    ) -> None:
        self.config = config or SourceConfig()
        self.live = live
        self.authorization = authorization
        self.taxonomy = taxonomy
        self.response_log: list[dict[str, Any]] = []
        self._transport = transport
        self._monotonic = monotonic or time.monotonic
        self._sleeper = sleeper or time.sleep
        self._wall_clock = wall_clock or time.time
        self._requests_made = 0
        self._next_allowed = 0.0
        self.last_sitemap_report: dict[str, Any] | None = None

    @property
    def requests_made(self) -> int:
        return self._requests_made

    def _validate_url(self, url: str) -> str:
        parsed = urlsplit(url)
        if parsed.scheme != "https":
            raise SourceBlockedError("insecure_transport")
        if parsed.username or parsed.password:
            raise SourceBlockedError("userinfo_not_allowed")
        try:
            port = parsed.port
        except ValueError as exc:
            raise SourceBlockedError("invalid_port") from exc
        if port not in (None, 443):
            raise SourceBlockedError("port_not_allowed", detail=str(port))
        if not parsed.hostname or parsed.hostname not in self.config.allowed_hosts:
            raise SourceBlockedError("host_not_allowed", detail=parsed.hostname)
        lowered_path = parsed.path.casefold()
        if any(marker in lowered_path for marker in FORBIDDEN_PATH_MARKERS):
            raise SourceBlockedError("path_not_allowed", detail=parsed.path)
        if any(token in lowered_path for token in ("%2f", "%5c", "%2e")):
            raise SourceBlockedError("path_not_allowed", detail=parsed.path)
        decoded_path = unquote(parsed.path)
        if (
            any(marker in decoded_path.casefold() for marker in FORBIDDEN_PATH_MARKERS)
            or ".." in decoded_path
            or "\\" in decoded_path
        ):
            raise SourceBlockedError("path_not_allowed", detail=parsed.path)
        if parsed.path not in self.config.effective_allowed_paths:
            raise SourceBlockedError("path_not_allowed", detail=parsed.path)
        if self.live:
            auth = self.authorization
            if auth is None:
                raise SourceBlockedError("live_not_authorized")
            if auth.source != self.config.name:
                raise SourceBlockedError("authorization_source_mismatch")
            if auth.expires_at is not None:
                today = datetime.fromtimestamp(self._wall_clock()).date()
                if today > auth.expires_at:
                    raise SourceBlockedError("authorization_expired")
            if parsed.hostname not in auth.allowed_hosts:
                raise SourceBlockedError("host_not_allowed", detail=parsed.hostname)
            if parsed.path not in auth.allowed_paths:
                raise SourceBlockedError("path_not_allowed", detail=parsed.path)
        return parsed.path

    def _get_transport(self) -> HttpTransport:
        if self._transport is not None:
            return self._transport
        if self.live:
            self._transport = RequestsTransport()
            return self._transport
        raise OfflineModeError("offline portal has no transport; pass an offline export or --live")

    def _live_request_limit(self) -> int:
        configured = self.config.max_requests_per_run
        if self.authorization is not None:
            return min(configured, self.authorization.max_requests)
        return configured

    def _await_live_slot(self) -> None:
        if not self.live:
            return
        if self._requests_made >= self._live_request_limit():
            raise SourceBlockedError("request_budget_exhausted")
        now = self._monotonic()
        wait = self._next_allowed - now
        if wait > 0:
            self._sleeper(wait)
            now = self._monotonic()
        self._next_allowed = now + self.config.min_interval_seconds

    def _backoff_seconds(self, attempt: int) -> float:
        base = max(self.config.min_interval_seconds, 1.0)
        return min(base * (2**attempt), self.config.max_retry_after_seconds)

    def _request_raw(
        self,
        method: str,
        url: str,
        *,
        json_payload: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> RawResponse:
        self._validate_url(url)
        transport = self._get_transport()
        headers = {
            "Accept": "application/json, application/xml;q=0.9",
            "User-Agent": self.config.user_agent,
        }
        if method.upper() == "POST":
            headers["Content-Type"] = "application/json"
        max_attempts = 1 + self.config.max_retries
        for attempt in range(max_attempts):
            self._await_live_slot()
            if self.live:
                self._requests_made += 1
            try:
                raw = transport.request(
                    method,
                    url,
                    json=json_payload,
                    params=params,
                    headers=headers,
                    timeout=self.config.timeout_seconds,
                    verify=True,
                    allow_redirects=False,
                    max_bytes=self.config.max_response_bytes,
                )
            except SourceBlockedError:
                raise
            except (requests.RequestException, OSError, TimeoutError) as exc:
                if attempt >= self.config.max_retries:
                    raise SourceRequestError(
                        "transient_network_error",
                        detail=type(exc).__name__,
                    ) from exc
                self._sleeper(self._backoff_seconds(attempt))
                continue

            status = raw.status_code
            if status in (401, 403):
                raise SourceBlockedError(f"http_{status}", status_code=status)
            if status == 429:
                if attempt >= self.config.max_retries:
                    raise SourceBlockedError("http_429", status_code=status)
                retry_after = _parse_retry_after(raw, wall_clock=self._wall_clock)
                if retry_after > self.config.max_retry_after_seconds:
                    raise SourceBlockedError("retry_after_too_long", status_code=status)
                self._sleeper(max(retry_after, self.config.min_interval_seconds))
                continue
            if 500 <= status <= 599:
                if attempt >= self.config.max_retries:
                    raise SourceRequestError("http_5xx_exhausted", detail=str(status))
                self._sleeper(self._backoff_seconds(attempt))
                continue
            if 300 <= status <= 399:
                raise SourceBlockedError("unexpected_redirect", status_code=status)
            if status >= 400:
                raise SourceBlockedError(f"http_{status}", status_code=status)
            if len(raw.body) > self.config.max_response_bytes:
                raise SourceBlockedError("response_too_large")
            if _looks_like_captcha(raw):
                raise SourceBlockedError("captcha", status_code=status)
            fetched_at = raw.fetched_at or datetime.fromtimestamp(
                self._wall_clock(), tz=timezone.utc
            )
            parsed_path = urlsplit(url).path
            query = dict(params or {})
            source_url = raw.source_url or (
                f"{url}?{urlencode(query)}" if query else url
            )
            content_type = _header(raw.headers, "content-type")
            self.response_log.append(
                {
                    "kind": (
                        "detail"
                        if parsed_path == self.config.detail_path
                        else "search"
                        if parsed_path == self.config.search_path
                        else "other"
                    ),
                    "method": method.upper(),
                    "url": raw.url or url,
                    "source_url": source_url,
                    "params": query,
                    "source_id": (
                        str(query.get("docGUId")).strip()
                        if query.get("docGUId") is not None
                        else None
                    ),
                    "tab": (
                        str(query.get("tabName") or "noidung").strip()
                        if parsed_path == self.config.detail_path
                        else None
                    ),
                    "status": raw.status_code,
                    "headers": {"content-type": content_type} if content_type else {},
                    "body": raw.body,
                    "response_hash": hashlib.sha256(raw.body).hexdigest(),
                    "fetched_at": fetched_at.isoformat(),
                    "readable_url": (
                        f"{self.config.base_url.rstrip('/')}/legal-documents/"
                        f"{quote(str(query.get('docGUId')).strip(), safe='')}"
                        if parsed_path == self.config.detail_path
                        and query.get("docGUId") is not None
                        else None
                    ),
                }
            )
            return raw

        raise SourceRequestError("request_retries_exhausted")

    def _request_json(
        self,
        method: str,
        url: str,
        *,
        json_payload: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        raw = self._request_raw(method, url, json_payload=json_payload, params=params)
        return _decode_json_response(raw)

    def detail(self, source_id: str) -> Any:
        """Fetch one document detail, consulting the summary tab only if needed."""
        cleaned_id = str(source_id).strip()
        if not cleaned_id:
            raise ValueError("source_id must be non-empty")
        from legal_scraper.national.documents import (
            detail_needs_summary,
            merge_detail_metadata,
            parse_detail_response,
        )

        params = {"docGUId": cleaned_id, "tabName": "noidung"}
        source_url = f"{self.config.detail_url}?{urlencode(params)}"
        readable_url = (
            f"{self.config.base_url.rstrip('/')}/legal-documents/"
            f"{quote(cleaned_id, safe='')}"
        )
        try:
            raw = self._request_raw("GET", self.config.detail_url, params=params)
        except SourceBlockedError as exc:
            if exc.status_code == 404:
                raise SourceNotFoundError(cleaned_id, source_url, readable_url) from exc
            raise
        payload = _decode_json_response(raw)
        response_hash = hashlib.sha256(raw.body).hexdigest()
        fetched_at = raw.fetched_at or datetime.fromtimestamp(
            self._wall_clock(), tz=timezone.utc
        )
        source_url = raw.source_url or source_url
        document = parse_detail_response(
            payload,
            source=self.config.name,
            source_id=cleaned_id,
            source_url=source_url,
            readable_url=readable_url,
            response_hash=response_hash,
            fetched_at=fetched_at,
            http_status=raw.status_code,
            response_body=raw.body,
            converter_version="html-v1",
            response_tab="noidung",
            taxonomy=self.taxonomy,
        )
        if not detail_needs_summary(document):
            return document
        summary_params = {"docGUId": cleaned_id, "tabName": "tomtat"}
        summary_url = f"{self.config.detail_url}?{urlencode(summary_params)}"
        try:
            summary_raw = self._request_raw(
                "GET",
                self.config.detail_url,
                params=summary_params,
            )
        except SourceBlockedError as exc:
            if exc.status_code == 404:
                logger.warning(
                    "summary tab missing for source_id=%s; keeping explicit missing fields",
                    cleaned_id,
                )
                return document
            raise
        summary_payload = _decode_json_response(summary_raw)
        summary_hash = hashlib.sha256(summary_raw.body).hexdigest()
        summary_fetched_at = summary_raw.fetched_at or datetime.fromtimestamp(
            self._wall_clock(), tz=timezone.utc
        )
        summary_url = summary_raw.source_url or summary_url
        summary_document = parse_detail_response(
            summary_payload,
            source=self.config.name,
            source_id=cleaned_id,
            source_url=summary_url,
            readable_url=readable_url,
            response_hash=summary_hash,
            fetched_at=summary_fetched_at,
            http_status=summary_raw.status_code,
            response_body=summary_raw.body,
            converter_version="html-v1",
            response_tab="tomtat",
            taxonomy=self.taxonomy,
        )
        return merge_detail_metadata(
            document,
            summary_document,
            summary_response_hash=summary_hash,
            summary_source_url=summary_url,
            summary_fetched_at=summary_fetched_at,
            summary_response_body=summary_raw.body,
        )

    def search(
        self,
        start: date,
        end: date,
        page: int,
        size: int,
    ) -> SearchPage:
        if start > end:
            raise ValueError("start date must be <= end date")
        if page < 0:
            raise ValueError("page must be >= 0")
        if size < 1:
            raise ValueError("size must be >= 1")
        payload = self.config.build_search_payload(start, end, page, size)
        response = self._request_json(
            "POST",
            self.config.search_url,
            json_payload=payload,
        )
        return self._normalize_search_response(response, page=page, size=size)

    def _normalize_search_response(
        self,
        payload: Any,
        *,
        page: int,
        size: int,
    ) -> SearchPage:
        if not isinstance(payload, Mapping):
            raise SchemaMismatchError("search response is not an object")
        data = payload.get("data")
        if not isinstance(data, Mapping):
            raise SchemaMismatchError("missing data object")
        docs = data.get("docs")
        if not isinstance(docs, list):
            raise SchemaMismatchError("missing data.docs list")
        response_fingerprint = canonical_json_hash(payload)
        total = _coerce_nonnegative_int(data.get("rowCount"))
        if total is None:
            raise SchemaMismatchError("missing or invalid data.rowCount")
        records: list[SourceRecord] = []
        for item in docs:
            if not isinstance(item, Mapping):
                raise SchemaMismatchError("search document is not an object")
            raw_id = None
            for key in _SEARCH_RESPONSE_DOC_ID_KEYS:
                if item.get(key) not in (None, ""):
                    raw_id = item.get(key)
                    break
            if raw_id is None or not str(raw_id).strip():
                raise SchemaMismatchError("search document missing docGUId")
            normalized_metadata = normalize_source_metadata(
                item,
                source=self.config.name,
                response_hash=response_fingerprint,
                response_tab="search",
                taxonomy=self.taxonomy,
                as_of=parse_issue_date(_first_raw_issue_date(item)),
            )
            record = SourceRecord(
                source=self.config.name,
                source_id=str(raw_id).strip(),
                document_number=normalized_metadata["document_number"],
                issue_date=normalized_metadata["issue_date"],
                title=normalized_metadata["title"],
                doc_group=normalized_metadata["doc_group"],
                doc_type=normalized_metadata["doc_type"],
                fields=tuple(normalized_metadata["fields"]),
                organs=tuple(normalized_metadata["organs"]),
                regions=tuple(normalized_metadata["regions"]),
                effect_status=normalized_metadata["effect_status"],
                raw=dict(item),
            )
            records.append(record)
        return SearchPage(
            reported_total=total,
            records=tuple(records),
            page=page,
            size=size,
            fingerprint=canonical_json_hash(payload),
            raw_payload=dict(payload),
        )

    def _sitemap_path_authorization_reason(
        self,
        parsed: Any,
        *,
        root: bool,
    ) -> str | None:
        path = parsed.path
        if root:
            if path != self.config.sitemap_path:
                return "path_not_allowed"
        else:
            if (
                path not in self.config.sitemap_child_paths
                and path != self.config.sitemap_path
            ):
                return "child_path_not_configured"
        if path not in self.config.effective_allowed_paths:
            return "path_not_allowed"
        if self.live:
            auth = self.authorization
            if auth is None:
                raise SourceBlockedError("live_not_authorized")
            if auth.source != self.config.name:
                raise SourceBlockedError("authorization_source_mismatch")
            if auth.expires_at is not None:
                today = datetime.fromtimestamp(self._wall_clock()).date()
                if today > auth.expires_at:
                    raise SourceBlockedError("authorization_expired")
            hostname = (parsed.hostname or "").casefold()
            if hostname not in {item.casefold() for item in auth.allowed_hosts}:
                return "host_not_allowed"
            if path not in auth.allowed_paths:
                return "not_authorized"
        return None

    def sitemap_ids(self) -> list[str]:
        root_url = self.config.sitemap_url
        root_parsed, root_reason = _parse_safe_source_url(
            root_url,
            allowed_hosts=self.config.allowed_hosts,
        )
        if root_parsed is None or root_reason:
            raise SourceBlockedError(
                root_reason or "path_not_allowed",
                detail=root_url,
            )
        authorization_reason = self._sitemap_path_authorization_reason(
            root_parsed,
            root=True,
        )
        if authorization_reason:
            raise SourceBlockedError(
                authorization_reason,
                detail=root_parsed.path,
            )
        max_depth = self.config.sitemap_max_depth
        max_files = self.config.sitemap_max_files
        max_total_bytes = self.config.sitemap_max_total_bytes
        max_ids = self.config.sitemap_max_ids
        skipped: list[dict[str, str]] = []
        skipped_counts: dict[str, int] = {}
        report: dict[str, Any] = {
            "root_url": root_url,
            "status": "running",
            "files_fetched": 0,
            "max_files": max_files,
            "max_depth": max_depth,
            "total_bytes": 0,
            "max_total_bytes": max_total_bytes,
            "unique_ids": 0,
            "max_ids": max_ids,
            "duplicate_id_count": 0,
            "skipped": skipped,
            "skipped_counts": skipped_counts,
            "truncated": False,
            "partial": False,
            "stop_reason": None,
        }
        self.last_sitemap_report = report

        def note_skip(url: str, reason: str) -> None:
            skipped_counts[reason] = skipped_counts.get(reason, 0) + 1
            if len(skipped) < 50:
                skipped.append({"url": url, "reason": reason})

        ids: list[str] = []
        seen_ids: set[str] = set()
        visited: set[str] = set()
        queue: deque[tuple[str, int, bool]] = deque(
            [(_sitemap_url_key(root_parsed), 0, True)]
        )
        queued_keys = {_sitemap_url_key(root_parsed)}
        duplicates = 0
        truncation = False
        partial = False
        stop_reason: str | None = None
        try:
            while queue:
                url, depth, is_root = queue.popleft()
                parsed, reason = _parse_safe_source_url(
                    url,
                    allowed_hosts=self.config.allowed_hosts,
                )
                if parsed is None or reason:
                    if is_root:
                        raise SourceBlockedError(
                            reason or "path_not_allowed",
                            detail=url,
                        )
                    note_skip(url, reason or "invalid_url")
                    partial = True
                    continue
                key = _sitemap_url_key(parsed)
                if key in visited:
                    note_skip(url, "duplicate_url")
                    continue
                if report["files_fetched"] >= max_files:
                    truncation = True
                    stop_reason = stop_reason or "file_limit"
                    break
                if depth > max_depth:
                    truncation = True
                    partial = True
                    stop_reason = stop_reason or "depth_limit"
                    note_skip(url, "depth_limit")
                    continue
                if not is_root:
                    try:
                        auth_reason = self._sitemap_path_authorization_reason(
                            parsed,
                            root=False,
                        )
                    except SourceBlockedError:
                        raise
                    if auth_reason:
                        note_skip(url, auth_reason)
                        partial = True
                        continue
                visited.add(key)
                try:
                    raw = self._request_raw("GET", key)
                except SourceBlockedError as exc:
                    if not is_root and exc.reason == "path_not_allowed":
                        note_skip(url, "path_not_allowed")
                        partial = True
                        continue
                    raise
                if (
                    int(report["total_bytes"]) + len(raw.body)
                    > max_total_bytes
                ):
                    truncation = True
                    partial = True
                    stop_reason = stop_reason or "total_bytes_limit"
                    note_skip(url, "total_bytes_limit")
                    break
                report["total_bytes"] = int(report["total_bytes"]) + len(raw.body)
                report["files_fetched"] = int(report["files_fetched"]) + 1
                try:
                    text = raw.body.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise SchemaMismatchError("sitemap is not UTF-8") from exc
                kind, locations = parse_sitemap_document(text)
                if kind == "urlset":
                    for location in locations:
                        document_id, id_reason = _sitemap_document_id(
                            location,
                            allowed_hosts=self.config.allowed_hosts,
                        )
                        if not document_id:
                            note_skip(location, id_reason or "invalid_document_url")
                            continue
                        if document_id in seen_ids:
                            duplicates += 1
                            continue
                        if len(ids) >= max_ids:
                            truncation = True
                            partial = True
                            stop_reason = stop_reason or "id_limit"
                            note_skip(location, "id_limit")
                            break
                        seen_ids.add(document_id)
                        ids.append(document_id)
                    if stop_reason == "id_limit":
                        break
                else:
                    for location in locations:
                        child_parsed, child_reason = _parse_safe_source_url(
                            location,
                            allowed_hosts=self.config.allowed_hosts,
                        )
                        if child_parsed is None or child_reason:
                            note_skip(location, child_reason or "invalid_url")
                            partial = True
                            continue
                        child_key = _sitemap_url_key(child_parsed)
                        if child_key in visited or child_key in queued_keys:
                            note_skip(location, "duplicate_url")
                            continue
                        if depth + 1 > max_depth:
                            truncation = True
                            partial = True
                            stop_reason = stop_reason or "depth_limit"
                            note_skip(location, "depth_limit")
                            continue
                        try:
                            child_auth_reason = (
                                self._sitemap_path_authorization_reason(
                                    child_parsed,
                                    root=False,
                                )
                            )
                        except SourceBlockedError:
                            raise
                        if child_auth_reason:
                            note_skip(location, child_auth_reason)
                            partial = True
                            continue
                        queue.append((child_key, depth + 1, False))
                        queued_keys.add(child_key)
        except Exception as exc:
            report["status"] = "blocked"
            report["error"] = f"{type(exc).__name__}: {exc}"
            self.last_sitemap_report = report
            raise
        report.update(
            {
                "status": "completed",
                "files_fetched": int(report["files_fetched"]),
                "total_bytes": int(report["total_bytes"]),
                "unique_ids": len(ids),
                "duplicate_id_count": duplicates,
                "truncated": truncation,
                "partial": partial or truncation,
                "stop_reason": stop_reason,
            }
        )
        self.last_sitemap_report = report
        return ids


def _parse_allowed_hosts(allowed_host: Iterable[str] | str) -> set[str]:
    if isinstance(allowed_host, str):
        return {allowed_host}
    return {str(item) for item in allowed_host}


_XML_DTD_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


def _local_tag_name(tag: Any) -> str:
    return str(tag).rsplit("}", 1)[-1]


def parse_sitemap_document(xml_text: str) -> tuple[str, tuple[str, ...]]:
    if _XML_DTD_RE.search(xml_text):
        raise SchemaMismatchError("sitemap DTD/entity is not allowed")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise SchemaMismatchError("invalid sitemap XML") from exc
    kind = _local_tag_name(root.tag)
    if kind not in {"sitemapindex", "urlset"}:
        raise SchemaMismatchError(f"unknown sitemap root: {kind}")
    child_name = "sitemap" if kind == "sitemapindex" else "url"
    locations: list[str] = []
    for child in list(root):
        if _local_tag_name(child.tag) != child_name:
            continue
        for sub in list(child):
            if _local_tag_name(sub.tag) == "loc" and sub.text and sub.text.strip():
                locations.append(sub.text.strip())
    return kind, tuple(locations)


def _parse_safe_source_url(
    url: str,
    *,
    allowed_hosts: Iterable[str],
) -> tuple[Any, str | None]:
    hosts = {str(host).casefold() for host in allowed_hosts}
    try:
        parsed = urlsplit(str(url).strip())
    except ValueError:
        return None, "invalid_url"
    if parsed.scheme != "https":
        return None, "insecure_scheme"
    if parsed.username or parsed.password or "@" in parsed.netloc:
        return None, "userinfo_not_allowed"
    try:
        port = parsed.port
    except ValueError:
        return None, "invalid_port"
    if port not in (None, 443):
        return None, "port_not_allowed"
    hostname = (parsed.hostname or "").casefold()
    if not hostname or hostname not in hosts:
        return None, "host_not_allowed"
    lowered_path = parsed.path.casefold()
    if any(marker in lowered_path for marker in FORBIDDEN_PATH_MARKERS):
        return None, "path_not_allowed"
    if any(token in lowered_path for token in ("%2f", "%5c", "%2e")):
        return None, "path_not_allowed"
    decoded_path = unquote(parsed.path)
    if (
        any(marker in decoded_path.casefold() for marker in FORBIDDEN_PATH_MARKERS)
        or ".." in decoded_path
        or "\\" in decoded_path
    ):
        return None, "path_not_allowed"
    return parsed, None


def _sitemap_url_key(parsed: Any) -> str:
    return urlunsplit(
        (
            parsed.scheme,
            parsed.netloc.casefold(),
            parsed.path,
            parsed.query,
            "",
        )
    )


def _sitemap_document_id(
    url: str,
    *,
    allowed_hosts: Iterable[str],
) -> tuple[str | None, str | None]:
    parsed, reason = _parse_safe_source_url(url, allowed_hosts=allowed_hosts)
    if parsed is None or reason:
        return None, reason or "invalid_url"
    candidate: str | None = None
    match = re.fullmatch(r"/legal-documents/([^/]+)/?", parsed.path)
    if match:
        candidate = unquote(match.group(1)).strip()
    elif parsed.path == "/api/legal-documents/detail":
        values = parse_qs(parsed.query).get("docGUId") or []
        if values:
            candidate = values[0].strip()
    if not candidate:
        return None, "unsupported_path"
    if any(marker in candidate.casefold() for marker in FORBIDDEN_PATH_MARKERS):
        return None, "path_not_allowed"
    if "download" in candidate.casefold() or ".." in candidate or any(
        separator in candidate for separator in ("/", "\\")
    ):
        return None, "path_not_allowed"
    return candidate, None


def parse_sitemap_ids(
    xml_text: str,
    *,
    allowed_host: Iterable[str] | str = "phapluat.gov.vn",
) -> list[str]:
    """Extract document IDs from urlset sitemaps for authorized hosts only."""
    hosts = _parse_allowed_hosts(allowed_host)
    kind, locations = parse_sitemap_document(xml_text)
    if kind != "urlset":
        raise SchemaMismatchError(f"sitemap ids requires urlset root, got {kind}")
    ids: list[str] = []
    seen: set[str] = set()
    for location in locations:
        candidate, reason = _sitemap_document_id(
            location,
            allowed_hosts=hosts,
        )
        if not candidate:
            continue
        if candidate not in seen:
            seen.add(candidate)
            ids.append(candidate)
    return ids
