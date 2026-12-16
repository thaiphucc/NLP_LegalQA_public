"""Independent reference-inventory validation and reconciliation.

A reference inventory is an external, source-manager-verified list of legal
document identifiers. It is used to reconcile discovered identifiers against
the catalog, the run inventory, and a snapshot revision set. It is never used
to prove completeness from a single boolean flag, a search total, or a sitemap
from the same source.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import urlsplit

from legal_scraper.national.documents import infer_document_scope
from legal_scraper.national.identity import normalize_document_number
from legal_scraper.national.priority import ingestion_priority
from legal_scraper.national.source import parse_issue_date
from legal_scraper.national.store import NationalStore


_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_ALLOWED_LEVELS = {"central", "local", "unknown"}
_LEVEL_ALIASES = {
    "central": "central",
    "trung ương": "central",
    "trung uong": "central",
    "local": "local",
    "địa phương": "local",
    "dia phuong": "local",
    "unknown": "unknown",
    "không rõ": "unknown",
    "khong ro": "unknown",
}
_NATIONAL_LEVEL_ALIASES = {
    "national",
    "all",
    "nationwide",
    "toàn quốc",
    "toan quoc",
}
_PLACE_PREFIXES = (
    "tỉnh ",
    "tinh ",
    "thành phố ",
    "thanh pho ",
    "tp. ",
    "tp ",
    "thị xã ",
    "thi xa ",
    "quận ",
    "quan ",
    "huyện ",
    "huyen ",
    "phường ",
    "phuong ",
    "xã ",
    "xa ",
)


class ReconciliationError(ValueError):
    """The reference inventory or reconciliation request is invalid."""


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _norm_text(value: Any) -> str:
    text = unicodedata.normalize("NFC", str(value or ""))
    return re.sub(r"\s+", " ", text).strip().casefold()


def _norm_place(value: Any) -> str:
    text = _norm_text(value)
    changed = True
    while changed:
        changed = False
        for prefix in _PLACE_PREFIXES:
            if text.startswith(prefix) and len(text) > len(prefix):
                text = text[len(prefix) :].strip()
                changed = True
                break
    return text


def _first_value(mapping: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _require_mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ReconciliationError(f"{field} must be an object")
    return value


def _require_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ReconciliationError(f"{field} must be a non-empty string")
    return value.strip()


def _optional_text(value: Any, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ReconciliationError(f"{field} must be a string")
    cleaned = value.strip()
    return cleaned or None


def _parse_iso_date(value: Any, field: str, *, optional: bool = False) -> date | None:
    if value is None:
        if optional:
            return None
        raise ReconciliationError(f"{field} is required")
    if isinstance(value, date):
        return value
    if not isinstance(value, str) or not value.strip():
        raise ReconciliationError(f"{field} must be an ISO date (YYYY-MM-DD)")
    try:
        return date.fromisoformat(value.strip())
    except ValueError as exc:
        raise ReconciliationError(
            f"{field} must be an ISO date (YYYY-MM-DD)"
        ) from exc


def _read_string_list(value: Any, field: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        items: list[Any] = [value]
    elif isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
    else:
        raise ReconciliationError(f"{field} must be a string or list of strings")
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, (str, int)):
            raise ReconciliationError(f"{field} entries must be strings")
        text = str(item).strip()
        if not text:
            continue
        if text in seen:
            continue
        seen.add(text)
        cleaned.append(text)
    return tuple(cleaned)


def _normalized_set(values: Iterable[str], *, place: bool = False) -> frozenset[str]:
    normalize = _norm_place if place else _norm_text
    return frozenset(
        normalized
        for normalized in (normalize(value) for value in values)
        if normalized
    )


def _parse_level(value: Any, field: str, *, allow_none: bool = True) -> str | None:
    if value is None:
        if allow_none:
            return None
        raise ReconciliationError(f"{field} is required")
    if not isinstance(value, str) or not value.strip():
        raise ReconciliationError(f"{field} must be an organ level")
    lowered = _norm_text(value)
    if lowered not in _LEVEL_ALIASES:
        raise ReconciliationError(
            f"{field} must be one of central, local, unknown"
        )
    return _LEVEL_ALIASES[lowered]


def _validate_url(value: Any, field: str) -> str:
    text = _require_text(value, field)
    try:
        parsed = urlsplit(text)
    except ValueError as exc:
        raise ReconciliationError(f"{field} is not a valid URL") from exc
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ReconciliationError(f"{field} must be an absolute http(s) URL")
    if parsed.username or parsed.password:
        raise ReconciliationError(f"{field} must not include userinfo")
    path = parsed.path.casefold()
    if "sitemap" in path or path.startswith("/api/legal-documents"):
        raise ReconciliationError(
            f"{field} must be an independent catalog, not a sitemap or search API"
        )
    return text


@dataclass(frozen=True)
class ReferenceScope:
    date_from: date | None
    date_to: date | None
    level_mode: str
    levels: frozenset[str]
    doc_types: frozenset[str]
    regions: frozenset[str]
    is_national_scope: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "date_from": self.date_from.isoformat() if self.date_from else None,
            "date_to": self.date_to.isoformat() if self.date_to else None,
            "level_mode": self.level_mode,
            "levels": sorted(self.levels),
            "doc_types": sorted(self.doc_types),
            "regions": sorted(self.regions),
            "is_national_scope": self.is_national_scope,
        }


def _parse_scope(raw: Any) -> ReferenceScope:
    scope = _require_mapping(raw, "scope")
    date_from = _parse_iso_date(
        _first_value(scope, ("date_from", "from_date")),
        "scope.date_from",
        optional=True,
    )
    date_to = _parse_iso_date(
        _first_value(scope, ("date_to", "to_date")),
        "scope.date_to",
        optional=True,
    )
    if date_from and date_to and date_from > date_to:
        raise ReconciliationError("scope.date_from must be <= scope.date_to")

    raw_level = _first_value(scope, ("level", "levels"))
    if raw_level is None:
        raise ReconciliationError("scope.level is required")
    level_mode = "restricted"
    levels: set[str] = set()
    if isinstance(raw_level, (list, tuple, set, frozenset)):
        raw_levels = list(raw_level)
        if not raw_levels:
            raise ReconciliationError("scope.level list must not be empty")
    else:
        raw_levels = [raw_level]
    for item in raw_levels:
        if not isinstance(item, str) or not item.strip():
            raise ReconciliationError("scope.level must be a string")
        lowered = _norm_text(item)
        if lowered in _NATIONAL_LEVEL_ALIASES:
            level_mode = "national"
            levels.update({"central", "local", "unknown"})
            continue
        parsed = _parse_level(item, "scope.level", allow_none=False)
        assert parsed is not None
        levels.add(parsed)
    if not levels:
        raise ReconciliationError("scope.level is required")
    if level_mode == "national":
        levels = {"central", "local", "unknown"}

    raw_doc_types = _first_value(scope, ("doc_types", "types"))
    doc_types = frozenset(
        normalized
        for normalized in (
            _norm_text(item) for item in _read_string_list(raw_doc_types, "scope.doc_types")
        )
        if normalized
    )
    raw_regions = _first_value(scope, ("regions", "region_codes"))
    regions = frozenset(
        normalized
        for normalized in (
            _norm_place(item) for item in _read_string_list(raw_regions, "scope.regions")
        )
        if normalized
    )
    is_national_scope = (
        date_from is None
        and date_to is None
        and (
            level_mode == "national"
            or {"central", "local", "unknown"} <= levels
        )
        and not doc_types
        and not regions
    )
    return ReferenceScope(
        date_from=date_from,
        date_to=date_to,
        level_mode=level_mode,
        levels=frozenset(levels),
        doc_types=doc_types,
        regions=regions,
        is_national_scope=is_national_scope,
    )


def _resolve_level(
    explicit: str | None,
    *,
    organs: Iterable[str],
    regions: Iterable[str],
    document_number: str | None,
    doc_type: str | None,
) -> str:
    if explicit in _ALLOWED_LEVELS:
        return str(explicit)
    _, inferred, _ = infer_document_scope(organs, regions)
    if inferred in _ALLOWED_LEVELS:
        return str(inferred)
    priority = ingestion_priority(
        document_number=document_number,
        doc_type=doc_type,
        organs=organs,
    )
    if priority == 0:
        return "central"
    if priority == 2:
        return "local"
    return "unknown"


def _normalize_level_value(value: Any) -> str | None:
    if value is None:
        return None
    text = _norm_text(value)
    return _LEVEL_ALIASES.get(text)


@dataclass(frozen=True)
class ReferenceIdentifier:
    index: int
    source: str | None
    source_id: str | None
    document_number: str | None
    normalized_number: str | None
    issue_date: date
    organs: tuple[str, ...]
    regions: tuple[str, ...]
    doc_type: str | None
    level: str | None
    title: str
    url: str | None

    def canonical_key(self) -> str:
        if self.source and self.source_id:
            return f"stable:{self.source.casefold()}:{self.source_id}"
        return (
            f"metadata:{self.normalized_number or ''}:"
            f"{','.join(sorted(_normalized_set(self.organs)))}:"
            f"{','.join(sorted(_normalized_set(self.regions, place=True)))}:"
            f"{self.issue_date.isoformat()}"
        )

    def level_value(self) -> str:
        return _resolve_level(
            self.level,
            organs=self.organs,
            regions=self.regions,
            document_number=self.document_number,
            doc_type=self.doc_type,
        )

    def summary(self) -> dict[str, Any]:
        return {
            "reference_index": self.index,
            "reference_key": self.canonical_key(),
            "source": self.source,
            "source_id": self.source_id,
            "document_number": self.document_number,
            "normalized_number": self.normalized_number,
            "issue_date": self.issue_date.isoformat(),
            "organs": list(self.organs),
            "regions": list(self.regions),
            "doc_type": self.doc_type,
            "level": self.level_value(),
            "title": self.title,
            "url": self.url,
        }


@dataclass(frozen=True)
class ReferenceInventory:
    inventory_id: str | None
    publisher: str
    source_url: str
    cutoff_date: date
    scope: ReferenceScope
    coverage_criteria: tuple[str, ...]
    original_document: Mapping[str, Any]
    verification: Mapping[str, Any]
    identifiers: tuple[ReferenceIdentifier, ...]
    input_sha256: str

    def summary(self) -> dict[str, Any]:
        return {
            "inventory_id": self.inventory_id,
            "publisher": self.publisher,
            "source_url": self.source_url,
            "cutoff_date": self.cutoff_date.isoformat(),
            "scope": self.scope.to_dict(),
            "coverage_criteria": list(self.coverage_criteria),
            "original_document": dict(self.original_document),
            "verification": dict(self.verification),
            "input_sha256": self.input_sha256,
            "identifier_count": len(self.identifiers),
        }


def validate_reference_inventory(
    payload: Any,
    *,
    base_dir: Path | None = None,
    input_bytes: bytes | None = None,
) -> ReferenceInventory:
    data = _require_mapping(payload, "reference inventory")
    for key in (
        "complete",
        "is_complete",
        "national_complete",
        "coverage_complete",
        "complete_inventory",
    ):
        if key in data:
            raise ReconciliationError(
                f"completeness shortcut flag is not allowed: {key}"
            )
    source_kind = _optional_text(data.get("source_kind"), "source_kind")
    if source_kind and _norm_text(source_kind) in {
        "sitemap",
        "search",
        "search_api",
        "portal_search",
        "portal_sitemap",
    }:
        raise ReconciliationError(
            "same-source sitemap or search API cannot prove completeness"
        )

    inventory_id = _optional_text(data.get("inventory_id"), "inventory_id")
    publisher = _require_text(
        _first_value(data, ("publisher", "issuing_unit", "issuing_agency")),
        "publisher",
    )
    source_url = _validate_url(
        _first_value(data, ("source_url", "catalog_url")),
        "source_url",
    )
    cutoff_date = _parse_iso_date(
        _first_value(data, ("cutoff_date", "as_of", "snapshot_date")),
        "cutoff_date",
    )
    assert cutoff_date is not None
    scope = _parse_scope(data.get("scope"))

    criteria_raw = _first_value(data, ("coverage_criteria", "coverage_scope_criteria"))
    coverage_criteria = _read_string_list(criteria_raw, "coverage_criteria")
    if not coverage_criteria:
        raise ReconciliationError("coverage_criteria must be non-empty")

    original_raw = _first_value(
        data,
        ("original_document", "source_document", "original"),
    )
    original = _require_mapping(original_raw, "original_document")
    original_url = _validate_url(
        _first_value(original, ("url", "source_url")),
        "original_document.url",
    )
    original_sha = _require_text(original.get("sha256"), "original_document.sha256").lower()
    if not _HEX64_RE.fullmatch(original_sha):
        raise ReconciliationError(
            "original_document.sha256 must be 64 hexadecimal characters"
        )
    verified_path: str | None = None
    raw_path = _first_value(original, ("path", "file"))
    if raw_path is not None:
        path = Path(str(raw_path))
        if not path.is_absolute() and base_dir is not None:
            path = base_dir / path
        if not path.is_file():
            raise ReconciliationError(
                f"original_document.path is missing: {raw_path}"
            )
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != original_sha:
            raise ReconciliationError(
                "original_document.sha256 does not match original_document.path"
            )
        verified_path = str(path)
    original_payload: dict[str, Any] = {
        "url": original_url,
        "sha256": original_sha,
        "path": verified_path,
        "file_hash_verified": verified_path is not None,
    }

    verification_raw = _first_value(
        data,
        ("verification", "source_verification", "attestation"),
    )
    verification = _require_mapping(verification_raw, "verification")
    verified_by = _require_text(
        _first_value(
            verification,
            ("verified_by", "source_manager", "verified_manager"),
        ),
        "verification.verified_by",
    )
    verified_at = _parse_iso_date(
        _first_value(verification, ("verified_at", "verified_date")),
        "verification.verified_at",
    )
    assert verified_at is not None
    if verification.get("independent") is not True:
        raise ReconciliationError(
            "verification.independent must be explicitly true"
        )
    authority = _require_text(
        _first_value(verification, ("authority", "authority_basis")),
        "verification.authority",
    )
    scope_basis = _require_text(
        _first_value(
            verification,
            ("scope_basis", "scope_verification", "scope_check"),
        ),
        "verification.scope_basis",
    )
    verification_payload = {
        "verified_by": verified_by,
        "verified_at": verified_at.isoformat(),
        "independent": True,
        "authority": authority,
        "scope_basis": scope_basis,
    }

    raw_identifiers = data.get("identifiers")
    if not isinstance(raw_identifiers, list) or not raw_identifiers:
        raise ReconciliationError("identifiers must be a non-empty list")
    identifiers: list[ReferenceIdentifier] = []
    for index, raw_item in enumerate(raw_identifiers):
        item = _require_mapping(raw_item, f"identifiers[{index}]")
        source = _optional_text(item.get("source"), f"identifiers[{index}].source")
        source_id = _optional_text(
            _first_value(item, ("source_id", "id")),
            f"identifiers[{index}].source_id",
        )
        if bool(source) != bool(source_id):
            raise ReconciliationError(
                f"identifiers[{index}] must provide source and source_id together"
            )
        document_number = _optional_text(
            _first_value(item, ("document_number", "number")),
            f"identifiers[{index}].document_number",
        )
        normalized_number = (
            normalize_document_number(document_number) if document_number else None
        )
        if not source_id and not normalized_number:
            raise ReconciliationError(
                f"identifiers[{index}] requires source_id or document_number"
            )
        issue_date = _parse_iso_date(
            _first_value(item, ("issue_date", "issued_date")),
            f"identifiers[{index}].issue_date",
        )
        assert issue_date is not None
        organs = _read_string_list(
            _first_value(item, ("organs", "issuing_organs", "issuing_unit")),
            f"identifiers[{index}].organs",
        )
        regions = _read_string_list(
            _first_value(item, ("regions", "region_codes")),
            f"identifiers[{index}].regions",
        )
        doc_type = _optional_text(
            item.get("doc_type"),
            f"identifiers[{index}].doc_type",
        )
        level = _parse_level(
            item.get("level"),
            f"identifiers[{index}].level",
            allow_none=True,
        )
        title = _optional_text(item.get("title"), f"identifiers[{index}].title") or ""
        url = None
        if item.get("url") is not None:
            url = _validate_url(item.get("url"), f"identifiers[{index}].url")
        identifiers.append(
            ReferenceIdentifier(
                index=index,
                source=source,
                source_id=source_id,
                document_number=document_number,
                normalized_number=normalized_number,
                issue_date=issue_date,
                organs=organs,
                regions=regions,
                doc_type=doc_type,
                level=level,
                title=title,
                url=url,
            )
        )

    digest = (
        hashlib.sha256(input_bytes).hexdigest()
        if input_bytes is not None
        else hashlib.sha256(_canonical_json_bytes(data)).hexdigest()
    )
    return ReferenceInventory(
        inventory_id=inventory_id,
        publisher=publisher,
        source_url=source_url,
        cutoff_date=cutoff_date,
        scope=scope,
        coverage_criteria=coverage_criteria,
        original_document=original_payload,
        verification=verification_payload,
        identifiers=tuple(identifiers),
        input_sha256=digest,
    )


def load_reference_inventory(
    source: ReferenceInventory | Mapping[str, Any] | str | Path,
) -> ReferenceInventory:
    if isinstance(source, ReferenceInventory):
        return source
    if isinstance(source, Mapping):
        return validate_reference_inventory(source)
    path = Path(source)
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise ReconciliationError(
            f"cannot read reference inventory {path}: {exc}"
        ) from exc
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReconciliationError(
            f"reference inventory is not valid UTF-8 JSON: {exc}"
        ) from exc
    return validate_reference_inventory(
        payload,
        base_dir=path.parent,
        input_bytes=raw_bytes,
    )


def _parse_json_list(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (list, tuple)):
        return tuple(str(item) for item in value if str(item).strip())
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return ()
        if isinstance(parsed, list):
            return tuple(str(item) for item in parsed if str(item).strip())
    return ()


def _as_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, date):
        return value
    try:
        return parse_issue_date(value)
    except Exception:
        return None


def _pair_key(source: Any, source_id: Any) -> tuple[str, str]:
    return (str(source or "").strip().casefold(), str(source_id or "").strip())


@dataclass
class _Entity:
    entity_id: str
    document_id: str | None
    source_links: set[tuple[str, str]]
    canonical_number: str | None
    normalized_number: str | None
    issue_date: date | None
    organs: tuple[str, ...]
    regions: tuple[str, ...]
    doc_type: str | None
    level: str
    title: str
    discovered: bool
    has_content: bool
    searchable: bool
    reviewed_applicability: bool

    def summary(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "document_id": self.document_id,
            "source_links": [
                {"source": source, "source_id": source_id}
                for source, source_id in sorted(self.source_links)
            ],
            "document_number": self.canonical_number,
            "normalized_number": self.normalized_number,
            "issue_date": self.issue_date.isoformat() if self.issue_date else None,
            "organs": list(self.organs),
            "regions": list(self.regions),
            "doc_type": self.doc_type,
            "level": self.level,
            "title": self.title,
            "discovered": self.discovered,
            "has_content": self.has_content,
            "searchable": self.searchable,
            "reviewed_applicability": self.reviewed_applicability,
        }


@dataclass
class _Dataset:
    label: str
    entities: list[_Entity]
    metadata: dict[str, Any]
    by_stable: dict[tuple[str, str], list[_Entity]]
    sources: set[str]
    approved_doc_ids: set[str]

    @classmethod
    def build(
        cls,
        label: str,
        entities: list[_Entity],
        *,
        metadata: dict[str, Any],
        approved_doc_ids: set[str],
    ) -> "_Dataset":
        by_stable: dict[tuple[str, str], list[_Entity]] = {}
        sources: set[str] = set()
        for entity in entities:
            for pair in entity.source_links:
                by_stable.setdefault(pair, [])
                if entity not in by_stable[pair]:
                    by_stable[pair].append(entity)
                sources.add(pair[0].casefold())
        return cls(
            label=label,
            entities=entities,
            metadata=metadata,
            by_stable=by_stable,
            sources=sources,
            approved_doc_ids=approved_doc_ids,
        )


class _StoreData:
    def __init__(self, store: NationalStore) -> None:
        self.store = store
        self.documents = {
            str(row["document_id"]): row for row in store.list_documents()
        }
        self.links_by_doc: dict[str, set[tuple[str, str]]] = {}
        self.source_doc_by_pair: dict[tuple[str, str], str] = {}
        self.links_by_pair: dict[tuple[str, str], str] = {}
        for link in store.list_source_documents():
            pair = _pair_key(link.get("source"), link.get("source_id"))
            document_id = str(link.get("document_id") or "")
            if not pair[0] or not pair[1] or not document_id:
                continue
            self.links_by_doc.setdefault(document_id, set()).add(pair)
            self.source_doc_by_pair[pair] = document_id
            self.links_by_pair[pair] = document_id
        self.records_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
        for record in store.list_source_records():
            pair = _pair_key(record.get("source"), record.get("source_id"))
            if pair[0] and pair[1]:
                self.records_by_pair[pair] = record
        self.current_parsed_by_doc: dict[str, dict[str, Any]] = {}
        for parsed in store.list_current_parsed_revisions():
            document_id = parsed.get("document_id")
            if document_id:
                self.current_parsed_by_doc[str(document_id)] = parsed
        self._spans_cache: dict[str, list[dict[str, Any]]] = {}
        self.approved_doc_ids = self._load_approved_docs()

    def _load_approved_docs(self) -> set[str]:
        approved: set[str] = set()
        for rule in self.store.list_applicability_rules(review_status="approved"):
            rule_id = str(rule.get("rule_id") or "")
            if rule_id and self.store.is_rule_approved(rule_id):
                if rule.get("document_id"):
                    approved.add(str(rule["document_id"]))
        return approved

    def spans(self, revision_id: str) -> list[dict[str, Any]]:
        if revision_id not in self._spans_cache:
            self._spans_cache[revision_id] = self.store.list_spans(revision_id)
        return self._spans_cache[revision_id]

    def document_organs(self, document_id: str, fallback: Mapping[str, Any] | None = None) -> tuple[str, ...]:
        organs = tuple(self.store.get_document_organs(document_id))
        if not organs and fallback is not None:
            organs = _parse_json_list(fallback.get("organs_json"))
        return organs

    def document_regions(self, document_id: str, fallback: Mapping[str, Any] | None = None) -> tuple[str, ...]:
        regions = tuple(
            str(row["region_code"])
            for row in self.store.get_document_regions(document_id)
            if str(row.get("region_code") or "").strip()
        )
        if not regions and fallback is not None:
            regions = _parse_json_list(fallback.get("regions_json"))
        return regions


def _entity_from_document(
    data: _StoreData,
    document: Mapping[str, Any],
    *,
    source_links: set[tuple[str, str]] | None = None,
) -> _Entity:
    document_id = str(document.get("document_id"))
    current = data.store.get_current_revision(document_id) or {}
    organs = data.document_organs(document_id, current)
    regions = data.document_regions(document_id, current)
    canonical_number = document.get("canonical_number") or current.get("document_number")
    normalized_number = (
        document.get("normalized_number")
        or normalize_document_number(canonical_number)
    )
    issue_date = _as_date(document.get("issue_date") or current.get("issue_date"))
    doc_type = document.get("doc_type") or current.get("doc_type")
    level = _resolve_level(
        document.get("level") or current.get("level"),
        organs=organs,
        regions=regions,
        document_number=canonical_number,
        doc_type=doc_type,
    )
    title = str(document.get("title") or current.get("title") or "")
    links = set(data.links_by_doc.get(document_id, set()))
    if source_links:
        links.update(source_links)
    parsed = data.current_parsed_by_doc.get(document_id)
    spans = data.spans(str(parsed["revision_id"])) if parsed else []
    has_fetched = any(
        str(
            (data.records_by_pair.get(pair) or {}).get("fetch_status") or ""
        )
        == "fetched"
        for pair in links
    )
    has_content = has_fetched or any(
        str(span.get("text") or "").strip() for span in spans
    )
    searchable = any(
        str(span.get("text") or "").strip()
        and not bool(span.get("review_required"))
        for span in spans
    )
    return _Entity(
        entity_id=f"doc:{document_id}",
        document_id=document_id,
        source_links=links,
        canonical_number=str(canonical_number) if canonical_number else None,
        normalized_number=normalized_number,
        issue_date=issue_date,
        organs=tuple(organs),
        regions=tuple(regions),
        doc_type=str(doc_type) if doc_type else None,
        level=level,
        title=title,
        discovered=True,
        has_content=has_content,
        searchable=searchable,
        reviewed_applicability=document_id in data.approved_doc_ids,
    )


def _entity_from_record(
    pair: tuple[str, str],
    record: Mapping[str, Any] | None,
) -> _Entity:
    record = record or {}
    canonical_number = record.get("document_number")
    normalized_number = normalize_document_number(canonical_number)
    organs = _parse_json_list(record.get("organs_json"))
    regions = _parse_json_list(record.get("regions_json"))
    issue_date = _as_date(record.get("issue_date"))
    doc_type = record.get("doc_type")
    level = _resolve_level(
        record.get("level"),
        organs=organs,
        regions=regions,
        document_number=canonical_number,
        doc_type=doc_type,
    )
    return _Entity(
        entity_id=f"src:{pair[0]}:{pair[1]}",
        document_id=None,
        source_links={pair},
        canonical_number=str(canonical_number) if canonical_number else None,
        normalized_number=normalized_number,
        issue_date=issue_date,
        organs=tuple(organs),
        regions=tuple(regions),
        doc_type=str(doc_type) if doc_type else None,
        level=level,
        title=str(record.get("title") or ""),
        discovered=True,
        has_content=str(record.get("fetch_status") or "") == "fetched",
        searchable=False,
        reviewed_applicability=False,
    )


def _store_dataset(data: _StoreData) -> _Dataset:
    entities: list[_Entity] = []
    for document in data.documents.values():
        entities.append(_entity_from_document(data, document))
    linked_pairs = set(data.source_doc_by_pair)
    for pair in sorted(set(data.records_by_pair) - linked_pairs):
        entities.append(_entity_from_record(pair, data.records_by_pair[pair]))
    return _Dataset.build(
        "store",
        entities,
        metadata={},
        approved_doc_ids=data.approved_doc_ids,
    )


def _run_dataset(data: _StoreData, run_id: str) -> _Dataset:
    run = data.store.get_run(run_id)
    if run is None:
        raise KeyError(f"unknown run_id: {run_id}")
    pairs: set[tuple[str, str]] = set()
    for record in data.store.run_source_records(run_id):
        pair = _pair_key(record.get("source"), record.get("source_id"))
        if pair[0] and pair[1]:
            pairs.add(pair)
    run_source = str(run.get("source") or "")
    for source_id in data.store.discovery_source_ids(
        run_id=run_id,
        source=run_source if run_source else None,
    ):
        pair = _pair_key(run_source, source_id)
        if pair[0] and pair[1]:
            pairs.add(pair)
    document_ids: set[str] = set()
    standalone_pairs: list[tuple[str, str]] = []
    for pair in pairs:
        document_id = data.source_doc_by_pair.get(pair)
        if document_id and document_id in data.documents:
            document_ids.add(document_id)
        else:
            standalone_pairs.append(pair)
    entities: list[_Entity] = []
    for document_id in sorted(document_ids):
        entities.append(
            _entity_from_document(
                data,
                data.documents[document_id],
                source_links={
                    pair for pair in pairs if data.source_doc_by_pair.get(pair) == document_id
                },
            )
        )
    for pair in sorted(standalone_pairs):
        entities.append(_entity_from_record(pair, data.records_by_pair.get(pair)))
    return _Dataset.build(
        "run",
        entities,
        metadata={"run_id": run_id},
        approved_doc_ids=data.approved_doc_ids,
    )


def _frozen_snapshot_entity(
    data: _StoreData,
    row: Mapping[str, Any],
    revision_id: str,
) -> _Entity:
    metadata = row.get("metadata")
    if not isinstance(metadata, Mapping):
        metadata = {}
    document = metadata.get("document")
    if not isinstance(document, Mapping):
        document = {}
    revision = metadata.get("revision")
    if not isinstance(revision, Mapping):
        revision = {}
    collections = metadata.get("collections")
    if not isinstance(collections, Mapping):
        collections = {}
    document_id_raw = (
        metadata.get("document_id")
        or document.get("document_id")
        or row.get("document_id")
    )
    document_id = str(document_id_raw) if document_id_raw else None
    organs = _parse_json_list(revision.get("organs"))
    if not organs:
        organs = _parse_json_list(collections.get("organs"))
    regions = _parse_json_list(revision.get("regions"))
    if not regions:
        collection_regions: list[str] = []
        for region in collections.get("regions") or []:
            if isinstance(region, Mapping):
                code = str(region.get("region_code") or "").strip()
            else:
                code = str(region).strip()
            if code:
                collection_regions.append(code)
        regions = tuple(collection_regions)
    canonical_number = (
        revision.get("document_number")
        or document.get("canonical_number")
    )
    normalized_number = (
        document.get("normalized_number")
        or normalize_document_number(canonical_number)
    )
    issue_date = _as_date(
        revision.get("issue_date") or document.get("issue_date")
    )
    doc_type = revision.get("doc_type") or document.get("doc_type")
    level = _resolve_level(
        revision.get("level") or document.get("level"),
        organs=organs,
        regions=regions,
        document_number=canonical_number,
        doc_type=doc_type,
    )
    title = str(
        revision.get("title")
        or document.get("title")
        or ""
    )
    source_links: set[tuple[str, str]] = set()
    for mapping in metadata.get("source_mappings") or []:
        if not isinstance(mapping, Mapping):
            continue
        pair = _pair_key(mapping.get("source"), mapping.get("source_id"))
        if pair[0] and pair[1]:
            source_links.add(pair)
    for source, source_id in (
        (metadata.get("source"), metadata.get("source_id")),
        (revision.get("source"), revision.get("source_id")),
    ):
        pair = _pair_key(source, source_id)
        if pair[0] and pair[1]:
            source_links.add(pair)
    spans = data.spans(revision_id)
    has_content = any(
        str(span.get("text") or "").strip() for span in spans
    )
    searchable = any(
        str(span.get("text") or "").strip()
        and not bool(span.get("review_required"))
        for span in spans
    )
    entity_id = (
        f"doc:{document_id}" if document_id else f"rev:{revision_id}"
    )
    return _Entity(
        entity_id=entity_id,
        document_id=document_id,
        source_links=source_links,
        canonical_number=str(canonical_number) if canonical_number else None,
        normalized_number=normalized_number,
        issue_date=issue_date,
        organs=tuple(organs),
        regions=tuple(regions),
        doc_type=str(doc_type) if doc_type else None,
        level=level,
        title=title,
        discovered=True,
        has_content=has_content,
        searchable=searchable,
        reviewed_applicability=document_id in data.approved_doc_ids
        if document_id
        else False,
    )


def _merge_snapshot_entity(existing: _Entity, incoming: _Entity) -> None:
    existing.source_links.update(incoming.source_links)
    existing.has_content = existing.has_content or incoming.has_content
    existing.searchable = existing.searchable or incoming.searchable
    existing.reviewed_applicability = (
        existing.reviewed_applicability or incoming.reviewed_applicability
    )


def _snapshot_dataset(
    data: _StoreData,
    *,
    snapshot_id: str | None,
    snapshot_revision_ids: Sequence[str] | None,
) -> _Dataset | None:
    revision_ids: list[str] | None
    if snapshot_revision_ids is not None:
        revision_ids = sorted({str(item) for item in snapshot_revision_ids})
    elif snapshot_id is not None:
        snapshot = data.store.get_snapshot(snapshot_id)
        if snapshot is None:
            raise KeyError(f"unknown snapshot_id: {snapshot_id}")
        revision_ids = data.store.list_snapshot_revisions(snapshot_id)
    else:
        return None
    frozen_by_revision: dict[str, Mapping[str, Any]] = {}
    if snapshot_id is not None:
        for row in data.store.list_snapshot_revision_metadata(snapshot_id):
            revision_key = str(row.get("revision_id") or "")
            if revision_key:
                frozen_by_revision[revision_key] = row
    by_document: dict[str, _Entity] = {}
    if frozen_by_revision:
        for revision_id in revision_ids:
            row = frozen_by_revision.get(revision_id)
            if row is None:
                continue
            entity = _frozen_snapshot_entity(data, row, revision_id)
            existing = by_document.get(entity.entity_id)
            if existing is None:
                by_document[entity.entity_id] = entity
            else:
                _merge_snapshot_entity(existing, entity)
        return _Dataset.build(
            "snapshot",
            list(by_document.values()),
            metadata={
                "snapshot_id": snapshot_id,
                "revision_ids": revision_ids,
                "revision_count": len(revision_ids),
            },
            approved_doc_ids=data.approved_doc_ids,
        )
    for revision_id in revision_ids:
        parsed = data.store.get_parsed_revision(revision_id)
        if parsed is None:
            continue
        legal_revision_id = str(parsed.get("legal_revision_id") or revision_id)
        legal = data.store.get_legal_revision(legal_revision_id) or {}
        document_id_raw = parsed.get("document_id") or legal.get("document_id")
        document_id = str(document_id_raw) if document_id_raw else None
        document = data.documents.get(document_id) if document_id else None
        pair = _pair_key(parsed.get("source"), parsed.get("source_id"))
        organs = _parse_json_list(legal.get("organs_json"))
        regions = _parse_json_list(legal.get("regions_json"))
        if not organs and document_id:
            organs = data.document_organs(document_id, legal)
        if not regions and document_id:
            regions = data.document_regions(document_id, legal)
        canonical_number = (
            legal.get("document_number")
            or (document or {}).get("canonical_number")
        )
        normalized_number = normalize_document_number(canonical_number)
        issue_date = _as_date(
            legal.get("issue_date") or (document or {}).get("issue_date")
        )
        doc_type = legal.get("doc_type") or (document or {}).get("doc_type")
        level = _resolve_level(
            legal.get("level") or (document or {}).get("level"),
            organs=organs,
            regions=regions,
            document_number=canonical_number,
            doc_type=doc_type,
        )
        title = str(
            legal.get("title")
            or (document or {}).get("title")
            or ""
        )
        spans = data.spans(revision_id)
        has_content = any(
            str(span.get("text") or "").strip() for span in spans
        )
        searchable = any(
            str(span.get("text") or "").strip()
            and not bool(span.get("review_required"))
            for span in spans
        )
        entity_id = (
            f"doc:{document_id}" if document_id else f"rev:{revision_id}"
        )
        existing = by_document.get(entity_id)
        if existing is None:
            by_document[entity_id] = _Entity(
                entity_id=entity_id,
                document_id=document_id,
                source_links={pair} if pair[0] and pair[1] else set(),
                canonical_number=str(canonical_number) if canonical_number else None,
                normalized_number=normalized_number,
                issue_date=issue_date,
                organs=tuple(organs),
                regions=tuple(regions),
                doc_type=str(doc_type) if doc_type else None,
                level=level,
                title=title,
                discovered=True,
                has_content=has_content,
                searchable=searchable,
                reviewed_applicability=document_id in data.approved_doc_ids
                if document_id
                else False,
            )
        else:
            if pair[0] and pair[1]:
                existing.source_links.add(pair)
            existing.has_content = existing.has_content or has_content
            existing.searchable = existing.searchable or searchable
            existing.reviewed_applicability = (
                existing.reviewed_applicability
                or (
                    document_id in data.approved_doc_ids
                    if document_id
                    else False
                )
            )
    return _Dataset.build(
        "snapshot",
        list(by_document.values()),
        metadata={
            "snapshot_id": snapshot_id,
            "revision_ids": revision_ids,
            "revision_count": len(revision_ids),
        },
        approved_doc_ids=data.approved_doc_ids,
    )


def _scope_mismatch(
    *,
    issue_date: date | None,
    level: str,
    doc_type: str | None,
    regions: Iterable[str],
    scope: ReferenceScope,
) -> str | None:
    if scope.date_from is not None or scope.date_to is not None:
        if issue_date is None:
            return "missing_issue_date_for_scoped_inventory"
        if scope.date_from is not None and issue_date < scope.date_from:
            return "before_scope_date_from"
        if scope.date_to is not None and issue_date > scope.date_to:
            return "after_scope_date_to"
    if scope.level_mode != "national" and level not in scope.levels:
        return "outside_scope_level"
    if scope.doc_types:
        if not doc_type or _norm_text(doc_type) not in scope.doc_types:
            return "outside_scope_doc_type"
    if scope.regions:
        region_set = _normalized_set(regions, place=True)
        if not region_set or not (region_set & scope.regions):
            return "outside_scope_region"
    return None


def _metadata_match(ref: ReferenceIdentifier, entity: _Entity) -> bool:
    if not ref.normalized_number or not entity.normalized_number:
        return False
    if ref.normalized_number != entity.normalized_number:
        return False
    if entity.issue_date is None or ref.issue_date != entity.issue_date:
        return False
    if ref.organs:
        if not entity.organs:
            return False
        if not (_normalized_set(ref.organs) & _normalized_set(entity.organs)):
            return False
    if ref.regions:
        if not entity.regions:
            return False
        if not (
            _normalized_set(ref.regions, place=True)
            & _normalized_set(entity.regions, place=True)
        ):
            return False
    if ref.doc_type and entity.doc_type:
        if _norm_text(ref.doc_type) != _norm_text(entity.doc_type):
            return False
    if ref.level and entity.level in _ALLOWED_LEVELS:
        if ref.level != entity.level:
            return False
    return True


def _match_reference(
    ref: ReferenceIdentifier,
    dataset: _Dataset,
) -> tuple[str, _Entity | list[_Entity] | str | None]:
    if ref.source and ref.source_id:
        pair = _pair_key(ref.source, ref.source_id)
        candidates = dataset.by_stable.get(pair, [])
        if candidates:
            if len(candidates) == 1:
                return "matched", candidates[0]
            return "ambiguous", candidates
        if pair[0] in dataset.sources:
            return "missing", "same_identifier_system_id_not_found"
    candidates = [
        entity for entity in dataset.entities if _metadata_match(ref, entity)
    ]
    if not candidates:
        return "missing", "no_matching_identifier"
    if len(candidates) == 1:
        return "matched", candidates[0]
    return "ambiguous", candidates


def _ratio(numerator: int, denominator: int, method: str) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "method": method,
        "numerator": int(numerator),
        "denominator": int(denominator),
        "value": None,
    }
    if denominator > 0:
        entry["status"] = "available"
        entry["value"] = round(numerator / denominator, 6)
    else:
        entry["status"] = "unavailable"
        entry["reason"] = "denominator_zero"
    return entry


def _prepare_reference_entries(
    inventory: ReferenceInventory,
) -> tuple[list[ReferenceIdentifier], list[dict[str, Any]], list[dict[str, Any]]]:
    unique: list[ReferenceIdentifier] = []
    duplicates: list[dict[str, Any]] = []
    outside_scope: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    for ref in inventory.identifiers:
        mismatch = _scope_mismatch(
            issue_date=ref.issue_date,
            level=ref.level_value(),
            doc_type=ref.doc_type,
            regions=ref.regions,
            scope=inventory.scope,
        )
        if mismatch:
            outside_scope.append(
                {
                    "reference_index": ref.index,
                    "reference_key": ref.canonical_key(),
                    "reason": mismatch,
                    "source": ref.source,
                    "source_id": ref.source_id,
                    "document_number": ref.document_number,
                    "issue_date": ref.issue_date.isoformat(),
                }
            )
            continue
        key = ref.canonical_key()
        if key in seen:
            duplicates.append(
                {
                    "reference_index": ref.index,
                    "reference_key": key,
                    "duplicate_of_index": seen[key],
                    "reason": "duplicate_reference_identifier",
                }
            )
            continue
        seen[key] = ref.index
        unique.append(ref)
    return unique, duplicates, outside_scope


def _reconcile_dataset(
    inventory: ReferenceInventory,
    dataset: _Dataset,
    unique_refs: Sequence[ReferenceIdentifier],
    duplicates: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    matched: list[tuple[ReferenceIdentifier, _Entity]] = []
    missing: list[dict[str, Any]] = []
    ambiguous: list[dict[str, Any]] = []
    ambiguous_entity_ids: set[str] = set()
    claimed_entities: set[str] = set()
    for ref in unique_refs:
        outcome, payload = _match_reference(ref, dataset)
        if outcome == "matched":
            assert isinstance(payload, _Entity)
            matched.append((ref, payload))
            claimed_entities.add(payload.entity_id)
        elif outcome == "ambiguous":
            assert isinstance(payload, list)
            candidates = [entity for entity in payload if isinstance(entity, _Entity)]
            ambiguous_entity_ids.update(entity.entity_id for entity in candidates)
            ambiguous.append(
                {
                    "reference": ref.summary(),
                    "reason": "multiple_matching_documents",
                    "candidates": [entity.summary() for entity in candidates],
                }
            )
        else:
            missing.append(
                {
                    "reference": ref.summary(),
                    "reason": str(payload or "not_found"),
                }
            )
    denominator = len(matched) + len(missing) + len(ambiguous)
    tiers = {
        "discovered": len(matched),
        "with_content": sum(1 for _, entity in matched if entity.has_content),
        "searchable": sum(1 for _, entity in matched if entity.searchable),
        "reviewed_applicability": sum(
            1 for _, entity in matched if entity.reviewed_applicability
        ),
    }
    by_level: dict[str, dict[str, int]] = {
        level: {
            "reference": 0,
            "discovered": 0,
            "missing": 0,
            "ambiguous": 0,
            "with_content": 0,
            "searchable": 0,
            "reviewed_applicability": 0,
        }
        for level in ("central", "unknown", "local")
    }
    for ref in unique_refs:
        level = ref.level_value()
        if level not in by_level:
            level = "unknown"
        by_level[level]["reference"] += 1
    for ref, entity in matched:
        level = entity.level if entity.level in by_level else ref.level_value()
        if level not in by_level:
            level = "unknown"
        by_level[level]["discovered"] += 1
        if entity.has_content:
            by_level[level]["with_content"] += 1
        if entity.searchable:
            by_level[level]["searchable"] += 1
        if entity.reviewed_applicability:
            by_level[level]["reviewed_applicability"] += 1
    for item in missing:
        level = str(item["reference"].get("level") or "unknown")
        if level not in by_level:
            level = "unknown"
        by_level[level]["missing"] += 1
    for item in ambiguous:
        level = str(item["reference"].get("level") or "unknown")
        if level not in by_level:
            level = "unknown"
        by_level[level]["ambiguous"] += 1

    ignored_entity_ids = claimed_entities | ambiguous_entity_ids
    outside_inventory: list[dict[str, Any]] = []
    for entity in dataset.entities:
        if entity.entity_id in ignored_entity_ids:
            continue
        mismatch = _scope_mismatch(
            issue_date=entity.issue_date,
            level=entity.level,
            doc_type=entity.doc_type,
            regions=entity.regions,
            scope=inventory.scope,
        )
        if mismatch:
            continue
        outside_inventory.append(entity.summary())

    ratios = {
        "discovered": _ratio(
            tiers["discovered"],
            denominator,
            "matched_reference_identifiers / reference_identifiers",
        ),
        "with_content": _ratio(
            tiers["with_content"],
            denominator,
            "matched_reference_identifiers_with_content / reference_identifiers",
        ),
        "searchable": _ratio(
            tiers["searchable"],
            denominator,
            "matched_reference_identifiers_searchable / reference_identifiers",
        ),
        "reviewed_applicability": _ratio(
            tiers["reviewed_applicability"],
            denominator,
            "matched_reference_identifiers_with_reviewed_applicability / reference_identifiers",
        ),
    }
    return {
        "label": dataset.label,
        **dataset.metadata,
        "reference_entries": len(inventory.identifiers),
        "denominator": denominator,
        "matched": len(matched),
        "missing": missing,
        "ambiguous": ambiguous,
        "duplicates": list(duplicates),
        "outside_inventory": outside_inventory,
        "outside_inventory_count": len(outside_inventory),
        "tiers": tiers,
        "by_level": by_level,
        "ratios": ratios,
    }


def build_reconciliation_report(
    store: NationalStore,
    reference_inventory: ReferenceInventory | Mapping[str, Any] | str | Path,
    *,
    run_id: str | None = None,
    snapshot_id: str | None = None,
    snapshot_revision_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    inventory = load_reference_inventory(reference_inventory)
    data = _StoreData(store)
    unique_refs, duplicates, outside_scope = _prepare_reference_entries(inventory)
    store_dataset = _store_dataset(data)
    store_report = _reconcile_dataset(
        inventory,
        store_dataset,
        unique_refs,
        duplicates,
    )
    run_report = None
    if run_id is not None:
        run_report = _reconcile_dataset(
            inventory,
            _run_dataset(data, run_id),
            unique_refs,
            duplicates,
        )
    snapshot_report = None
    if snapshot_id is not None or snapshot_revision_ids is not None:
        snapshot_dataset = _snapshot_dataset(
            data,
            snapshot_id=snapshot_id,
            snapshot_revision_ids=snapshot_revision_ids,
        )
        if snapshot_dataset is not None:
            snapshot_report = _reconcile_dataset(
                inventory,
                snapshot_dataset,
                unique_refs,
                duplicates,
            )

    denominator = int(store_report["denominator"])
    if inventory.scope.is_national_scope and denominator > 0:
        complete = (
            not store_report["missing"]
            and not store_report["ambiguous"]
            and int(store_report["outside_inventory_count"]) == 0
        )
        national_completeness = "complete" if complete else "incomplete"
        national_ratios = store_report["ratios"]
    else:
        national_completeness = "unknown"
        national_ratios = None
    return {
        "schema_version": 1,
        "inventory": inventory.summary(),
        "reference": {
            "total_entries": len(inventory.identifiers),
            "unique_in_scope": len(unique_refs),
            "outside_scope": outside_scope,
            "duplicates": duplicates,
        },
        "national_scope": inventory.scope.is_national_scope,
        "national_completeness": national_completeness,
        "national_ratios": national_ratios,
        "scope_ratios": store_report["ratios"],
        "scopes": {
            "run": run_report,
            "store": store_report,
            "snapshot": snapshot_report,
        },
    }
