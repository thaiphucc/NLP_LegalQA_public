"""Source document details, legal normalization, and content-addressed objects."""

from __future__ import annotations

import hashlib
import html as html_lib
import json
import logging
import os
import re
import unicodedata
import uuid
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from legal_scraper.national.identity import (
    IdentityCandidate,
    IdentityDecision,
    find_loss_candidates,
    record_link_loss,
    resolve_identity,
)
from legal_scraper.national.source import (
    MetadataEvidence,
    NationalError,
    SchemaMismatchError,
    SourceNotFoundError,
    TaxonomyCatalog,
    _extract_doc_group,
    _extract_doc_type,
    _extract_effect_status,
    _extract_fields,
    _extract_organs,
    _extract_regions,
    _first_raw_issue_date,
    _first_text,
    _named_values,
    classify_field_bucket,
    classify_group_bucket,
    normalize_source_metadata,
    parse_issue_date,
)
from legal_scraper.national.store import NationalStore


logger = logging.getLogger(__name__)

_HTML_TAG_RE = re.compile(r"<[a-zA-Z!/][^>]*>")
_BLOCK_TAGS = {
    "p",
    "div",
    "li",
    "ul",
    "ol",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "section",
    "article",
    "header",
    "footer",
    "blockquote",
    "pre",
    "table",
    "thead",
    "tbody",
    "tfoot",
    "tr",
}
_TABLE_CONTAINER_TAGS = {"table", "thead", "tbody", "tfoot"}
_SKIP_TAGS = {"script", "style", "noscript"}


class ObjectIntegrityError(NationalError):
    """A content-addressed object or revision failed hash verification."""


_LOCAL_ISSUER_RE = re.compile(
    r"^(?:ubnd|hđnd|ủy ban nhân dân|hội đồng nhân dân|tòa án nhân dân|toà án nhân dân|"
    r"viện kiểm sát nhân dân)\s+"
    r"((?:tỉnh|thành phố|tp\.?|huyện|quận|thị xã)\s+.+)$",
    re.IGNORECASE,
)
_PROVINCE_PREFIX_RE = re.compile(r"^(?:tỉnh|thành phố|tp\.?)\s+(.+)$", re.IGNORECASE)
_CENTRAL_ISSUER_PREFIXES = (
    "quốc hội",
    "chính phủ",
    "thủ tướng",
    "chủ tịch nước",
    "ủy ban thường vụ quốc hội",
    "bộ ",
    "bộ trưởng",
    "tòa án nhân dân tối cao",
    "viện kiểm sát nhân dân tối cao",
    "văn phòng chính phủ",
    "tổng cục",
    "cục ",
    "bảo hiểm xã hội việt nam",
)


def infer_document_scope(
    organs: Iterable[str],
    regions: Iterable[str] = (),
) -> tuple[str | None, str | None, tuple[str, ...]]:
    """Derive issuer-based scope hints; region values are inferred_from_issuer, not source legal scope."""
    region_values = tuple(
        re.sub(r"\s+", " ", str(item)).strip()
        for item in regions
        if str(item).strip()
    )
    if region_values:
        return region_values[0], "local", region_values
    cleaned_organs = [
        re.sub(r"\s+", " ", str(item)).strip()
        for item in organs
        if str(item).strip()
    ]
    for organ in cleaned_organs:
        match = _LOCAL_ISSUER_RE.match(organ)
        if match:
            locality = match.group(1).strip(" .,;")
            if locality:
                province = _PROVINCE_PREFIX_RE.match(locality)
                display = province.group(1).strip(" .,;") if province else locality
                if display:
                    return display, "local", (display,)
    for organ in cleaned_organs:
        lowered = organ.casefold()
        if any(lowered.startswith(prefix) for prefix in _CENTRAL_ISSUER_PREFIXES):
            return None, "central", ()
    return None, None, ()


def _clean_lines(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\xa0", " ")
    lines: list[str] = []
    for raw_line in normalized.split("\n"):
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        if not line:
            continue
        lines.append(line)
    return "\n".join(lines)


def _inline_text(text: str) -> str:
    value = unicodedata.normalize("NFC", text).replace("\xa0", " ")
    return re.sub(r"[ \t\r\n]+", " ", value)


def _render_node(node: Any) -> str:
    if isinstance(node, Comment):
        return ""
    if isinstance(node, NavigableString):
        parent = getattr(node, "parent", None)
        if parent is not None and getattr(parent, "name", None) in _SKIP_TAGS:
            return ""
        return _inline_text(str(node))
    if not isinstance(node, Tag):
        return ""
    name = (node.name or "").lower()
    if name in _SKIP_TAGS:
        return ""
    if name == "br":
        return "\n"
    if _TABLE_CONTAINER_TAGS.__contains__(name):
        if name == "table":
            rows: list[str] = []
            for row in node.find_all("tr"):
                cells = row.find_all(["th", "td"], recursive=False)
                rendered_cells: list[str] = []
                for cell in cells:
                    cell_text = _clean_lines(_render_children(cell)).replace("\n", " ").strip()
                    rendered_cells.append(cell_text)
                if rendered_cells:
                    rows.append(" | ".join(rendered_cells))
            return "\n" + "\n".join(rows) + "\n" if rows else ""
        return _render_children(node)
    rendered_children = _render_children(node)
    if name in _BLOCK_TAGS:
        return f"\n{rendered_children}\n"
    return rendered_children


def _render_children(node: Tag) -> str:
    return "".join(_render_node(child) for child in node.children)


def normalize_legal_text(content: str | None) -> str:
    """Convert portal HTML or plain text into deterministic canonical text."""
    if content is None:
        return ""
    if not isinstance(content, str):
        raise TypeError("legal content must be a string")
    if not content.strip():
        return ""
    if _HTML_TAG_RE.search(content):
        soup = BeautifulSoup(content, "html.parser")
        rendered = _render_children(soup)
    else:
        rendered = html_lib.unescape(content)
    return _clean_lines(rendered)


def sanitize_metadata(value: Any) -> Any:
    """Recursively remove internal/private fields from public metadata."""
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            if key_text.startswith("_") or key_text in {"docContent", "docFiles"}:
                continue
            cleaned[key_text] = sanitize_metadata(item)
        return cleaned
    if isinstance(value, list):
        return [sanitize_metadata(item) for item in value]
    if isinstance(value, tuple):
        return [sanitize_metadata(item) for item in value]
    return value


def canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")


@dataclass(frozen=True)
class AttachmentRef:
    attachment_id: str
    url: str | None = None
    file_type: str | None = None
    data_source_id: str | None = None
    allowed: bool = False
    scanned: bool = False
    page_count: int | None = None
    images: tuple[str, ...] = ()


@dataclass(frozen=True)
class SourceDocument:
    source: str
    source_id: str
    document_number: str | None = None
    title: str = ""
    issue_date: date | None = None
    effect_date: date | None = None
    expire_date: date | None = None
    doc_group: str | None = None
    doc_type: str | None = None
    effect_status: str | None = None
    organs: tuple[str, ...] = ()
    fields: tuple[str, ...] = ()
    regions: tuple[str, ...] = ()
    signers: tuple[str, ...] = ()
    attachments: tuple[AttachmentRef, ...] = ()
    content_html: str | None = None
    content_text: str | None = None
    raw_metadata: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)
    response_hash: str | None = None
    response_body: bytes | None = field(default=None, repr=False, compare=False)
    response_tab: str = "noidung"
    source_url: str | None = None
    readable_url: str | None = None
    fetched_at: datetime | None = None
    http_status: int = 200
    converter_version: str = "html-v1"
    summary_response_hash: str | None = None
    summary_response_body: bytes | None = field(default=None, repr=False, compare=False)
    summary_source_url: str | None = None
    summary_fetched_at: datetime | None = None
    summary_raw_metadata: Mapping[str, Any] = field(
        default_factory=dict,
        repr=False,
        compare=False,
    )
    content_source_tab: str | None = None
    metadata_evidence: tuple[MetadataEvidence, ...] = field(
        default=(),
        repr=False,
        compare=False,
    )
    metadata_conflicts: tuple[dict[str, Any], ...] = field(
        default=(),
        repr=False,
        compare=False,
    )
    jurisdiction: str | None = None
    level: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "organs", tuple(self.organs))
        object.__setattr__(self, "fields", tuple(self.fields))
        object.__setattr__(self, "regions", tuple(self.regions))
        object.__setattr__(self, "signers", tuple(self.signers))
        object.__setattr__(self, "attachments", tuple(self.attachments))
        object.__setattr__(self, "metadata_evidence", tuple(self.metadata_evidence))
        object.__setattr__(self, "metadata_conflicts", tuple(self.metadata_conflicts))
        if self.content_text is None and self.content_html and self.content_html.strip():
            normalized = normalize_legal_text(self.content_html).strip()
            object.__setattr__(self, "content_text", normalized or None)
        elif self.content_text is not None:
            normalized = normalize_legal_text(self.content_text).strip()
            object.__setattr__(self, "content_text", normalized or None)

    @property
    def missing_fields(self) -> tuple[str, ...]:
        missing: list[str] = []
        if not self.content_text:
            missing.append("content_text")
        if not self.document_number:
            missing.append("document_number")
        if not self.title:
            missing.append("title")
        if self.issue_date is None:
            missing.append("issue_date")
        if self.effect_date is None:
            missing.append("effect_date")
        if not self.doc_type:
            missing.append("doc_type")
        if not self.doc_group:
            missing.append("doc_group")
        if not self.organs:
            missing.append("organs")
        if classify_field_bucket(self.fields) == "unclassified":
            missing.append("fields")
        return tuple(missing)

    @property
    def has_any_metadata(self) -> bool:
        return bool(
            self.title
            or self.document_number
            or self.issue_date
            or self.effect_date
            or self.organs
            or self.fields
            or self.doc_type
            or self.doc_group
            or self.raw_metadata
        )

    @property
    def has_ocr_attachment(self) -> bool:
        return any(attachment.allowed and attachment.scanned for attachment in self.attachments)

    def legal_payload(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "document_number": self.document_number,
            "issue_date": self.issue_date.isoformat() if self.issue_date else None,
            "effect_date": self.effect_date.isoformat() if self.effect_date else None,
            "expire_date": self.expire_date.isoformat() if self.expire_date else None,
            "doc_group": self.doc_group,
            "doc_type": self.doc_type,
            "effect_status": self.effect_status,
            "organs": list(self.organs),
            "fields": list(self.fields),
            "regions": list(self.regions),
            "content_text": self.content_text or "",
        }

    @property
    def legal_content_hash(self) -> str:
        return hashlib.sha256(canonical_json_bytes(self.legal_payload())).hexdigest()

    @property
    def missing_fields_json(self) -> str:
        return json.dumps(list(self.missing_fields), ensure_ascii=False)


@dataclass(frozen=True)
class StoredDocument:
    document_id: str
    revision_id: str
    legal_content_hash: str
    response_hash: str
    fetch_status: str
    identity: IdentityDecision
    created_new_revision: bool
    invalidated_approval_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class FetchOutcome:
    status: str
    source_id: str
    stored: StoredDocument | None = None
    candidates: tuple[IdentityCandidate, ...] = ()
    error: str | None = None


def _first_date(data: Mapping[str, Any], keys: Iterable[str]) -> date | None:
    for key in keys:
        if key in data and data.get(key) not in (None, ""):
            parsed = parse_issue_date(data.get(key))
            if parsed is not None:
                return parsed
    return None


def _extract_attachment_id(source: str, source_id: str, url: str | None, index: int) -> str:
    raw = f"{source}|{source_id}|{url or index}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _parse_attachments(source: str, source_id: str, data: Mapping[str, Any]) -> tuple[AttachmentRef, ...]:
    raw_files = data.get("docFiles")
    if not isinstance(raw_files, list):
        return ()
    attachments: list[AttachmentRef] = []
    for index, item in enumerate(raw_files):
        if not isinstance(item, Mapping):
            continue
        url = _first_text(item, ("filePath", "url"))
        file_type = _first_text(item, ("fileType", "fileTypeName"))
        data_source = item.get("dataSourceId")
        attachments.append(
            AttachmentRef(
                attachment_id=_extract_attachment_id(source, source_id, url, index),
                url=url,
                file_type=file_type,
                data_source_id=str(data_source) if data_source is not None else None,
                allowed=False,
                scanned=False,
            )
        )
    return tuple(attachments)


def _merge_attachments(
    primary: Iterable[AttachmentRef],
    summary: Iterable[AttachmentRef],
) -> tuple[AttachmentRef, ...]:
    merged: list[AttachmentRef] = []
    by_key: dict[tuple[Any, ...], int] = {}

    def key_for(attachment: AttachmentRef) -> tuple[Any, ...]:
        return (
            attachment.url,
            attachment.data_source_id,
            attachment.file_type,
        )

    for attachment in (*tuple(primary), *tuple(summary)):
        key = key_for(attachment)
        if key not in by_key:
            # Also dedupe identical URLs when only one tab carries the file type.
            url_key = (attachment.url, attachment.data_source_id)
            existing_index = next(
                (
                    index
                    for index, existing in enumerate(merged)
                    if (existing.url, existing.data_source_id) == url_key
                    and attachment.url is not None
                ),
                None,
            )
            if existing_index is not None:
                existing = merged[existing_index]
                if existing.file_type is None and attachment.file_type is not None:
                    merged[existing_index] = replace(
                        existing,
                        file_type=attachment.file_type,
                    )
                by_key[key] = existing_index
                continue
            by_key[key] = len(merged)
            merged.append(attachment)
            continue
        index = by_key[key]
        existing = merged[index]
        if existing.file_type is None and attachment.file_type is not None:
            merged[index] = replace(existing, file_type=attachment.file_type)
    return tuple(merged)


def _merge_evidence(
    primary: SourceDocument,
    summary: SourceDocument,
) -> tuple[tuple[MetadataEvidence, ...], tuple[dict[str, Any], ...]]:
    combined: list[MetadataEvidence] = []
    seen: set[MetadataEvidence] = set()
    for item in (*primary.metadata_evidence, *summary.metadata_evidence):
        if item in seen:
            continue
        seen.add(item)
        combined.append(item)

    def values_by_tab(
        document: SourceDocument,
        field_name: str,
    ) -> set[str]:
        return {
            item.value
            for item in document.metadata_evidence
            if item.field_name == field_name
            and item.evidence_type == "official"
            and (item.source_hash in {None, document.response_hash})
            and (item.source_tab in {None, document.response_tab})
        }

    conflicts: list[dict[str, Any]] = []
    field_names = sorted({item.field_name for item in combined})
    for field_name in field_names:
        primary_values = values_by_tab(primary, field_name)
        summary_values = values_by_tab(summary, field_name)
        if not primary_values or not summary_values:
            continue
        if primary_values == summary_values:
            continue
        if field_name == "fields":
            if classify_field_bucket(primary_values) != "classified" or classify_field_bucket(
                summary_values
            ) != "classified":
                continue
        if field_name == "doc_group":
            primary_group = next(iter(primary_values), None)
            summary_group = next(iter(summary_values), None)
            if (
                classify_group_bucket(primary_group) != "classified_group"
                or classify_group_bucket(summary_group) != "classified_group"
            ):
                continue
        conflicts.append(
            {
                "field_name": field_name,
                "primary_values": sorted(primary_values),
                "summary_values": sorted(summary_values),
                "primary_hash": primary.response_hash or primary.summary_response_hash,
                "summary_hash": summary.response_hash
                or summary.summary_response_hash,
                "primary_tab": primary.response_tab,
                "summary_tab": summary.response_tab,
            }
        )
    return tuple(combined), tuple(conflicts)


def _extract_document_regions(data: Mapping[str, Any]) -> tuple[str, ...]:
    values: list[str] = list(_extract_regions(data))
    for key in ("regionCodes", "locality", "localityCode"):
        if key in data:
            for item in _named_values(data.get(key), split_string=True):
                if item not in values:
                    values.append(item)
    return tuple(values)


def parse_detail_response(
    payload: Any,
    *,
    source: str,
    source_id: str,
    source_url: str,
    readable_url: str,
    response_hash: str,
    fetched_at: datetime,
    http_status: int = 200,
    response_body: bytes | None = None,
    converter_version: str = "html-v1",
    response_tab: str = "noidung",
    taxonomy: TaxonomyCatalog | None = None,
) -> SourceDocument:
    if not isinstance(payload, Mapping):
        raise SchemaMismatchError("detail response is not an object")
    if payload.get("success") is not True:
        raise SchemaMismatchError("detail success is not true")
    data = payload.get("data")
    if not isinstance(data, Mapping):
        raise SchemaMismatchError("detail missing data object")
    returned_id = data.get("docGUId")
    if returned_id is None or not str(returned_id).strip():
        raise SchemaMismatchError("detail missing docGUId")
    if str(returned_id).strip() != str(source_id).strip():
        raise SchemaMismatchError("detail returned ID does not match request")
    if "docType" in data and data.get("docType") is not None:
        if not isinstance(data.get("docType"), (str, Mapping)):
            raise SchemaMismatchError("invalid docType")
    raw_content = data.get("docContent")
    if raw_content is not None and not isinstance(raw_content, str):
        raise SchemaMismatchError("docContent must be a string")
    content_html = raw_content if isinstance(raw_content, str) and raw_content.strip() else None
    content_text = normalize_legal_text(content_html).strip() or None if content_html else None

    issue_raw = _first_raw_issue_date(data)
    issue_date = parse_issue_date(issue_raw)
    effect_date = _first_date(data, ("effectDate", "effectiveDate"))
    expire_date = _first_date(data, ("expireDate", "expiryDate"))
    metadata = sanitize_metadata(data)
    normalized = normalize_source_metadata(
        data,
        source=source,
        response_hash=response_hash,
        response_tab=response_tab,
        taxonomy=taxonomy,
        as_of=issue_date or effect_date or fetched_at.date(),
    )
    organs = tuple(normalized["organs"])
    extracted_regions = tuple(normalized["regions"])
    jurisdiction, level, derived_regions = infer_document_scope(
        organs,
        extracted_regions,
    )
    regions = extracted_regions or derived_regions
    evidence = list(normalized["evidence"])
    if content_text:
        evidence.append(
            MetadataEvidence(
                field_name="content_text",
                value=content_text,
                evidence_type="official",
                field_path="data.docContent",
                source_hash=response_hash,
                source_tab=response_tab,
            )
        )
    return SourceDocument(
        source=source,
        source_id=str(source_id).strip(),
        document_number=normalized["document_number"],
        title=normalized["title"],
        issue_date=issue_date,
        effect_date=effect_date,
        expire_date=expire_date,
        doc_group=normalized["doc_group"],
        doc_type=normalized["doc_type"],
        effect_status=normalized["effect_status"],
        organs=organs,
        fields=tuple(normalized["fields"]),
        regions=regions,
        jurisdiction=jurisdiction,
        level=level,
        signers=tuple(normalized["signers"]),
        attachments=_parse_attachments(source, source_id, data),
        content_html=content_html,
        content_text=content_text,
        raw_metadata=metadata,
        response_hash=response_hash,
        response_body=response_body,
        response_tab=response_tab,
        source_url=source_url,
        readable_url=readable_url,
        fetched_at=fetched_at,
        http_status=http_status,
        converter_version=converter_version,
        content_source_tab=response_tab if content_text else None,
        metadata_evidence=tuple(evidence),
        summary_raw_metadata={},
    )


def detail_needs_summary(document: SourceDocument) -> bool:
    return bool(document.missing_fields)


def merge_detail_metadata(
    primary: SourceDocument,
    summary: SourceDocument,
    *,
    summary_response_hash: str,
    summary_source_url: str | None,
    summary_fetched_at: datetime | None,
    summary_response_body: bytes | None = None,
) -> SourceDocument:
    def pick(primary_value: Any, summary_value: Any) -> Any:
        if primary_value is not None and primary_value != "" and primary_value != ():
            return primary_value
        return summary_value

    fields = primary.fields
    if classify_field_bucket(fields) == "unclassified":
        if classify_field_bucket(summary.fields) == "classified":
            fields = summary.fields
    merged_organs = pick(primary.organs, summary.organs) or ()
    merged_regions = pick(primary.regions, summary.regions) or ()
    merged_signers = pick(primary.signers, summary.signers) or ()
    merged_doc_group = primary.doc_group
    if classify_group_bucket(merged_doc_group) != "classified_group":
        if classify_group_bucket(summary.doc_group) == "classified_group":
            merged_doc_group = summary.doc_group
    if primary.content_text:
        content_html = primary.content_html
        content_text = primary.content_text
        content_source_tab = primary.content_source_tab or primary.response_tab
    elif summary.content_text:
        content_html = summary.content_html
        content_text = summary.content_text
        content_source_tab = summary.content_source_tab or summary.response_tab
    else:
        content_html = None
        content_text = None
        content_source_tab = None
    merged_evidence, conflicts = _merge_evidence(primary, summary)
    return replace(
        primary,
        document_number=pick(primary.document_number, summary.document_number),
        title=pick(primary.title, summary.title) or "",
        issue_date=pick(primary.issue_date, summary.issue_date),
        effect_date=pick(primary.effect_date, summary.effect_date),
        expire_date=pick(primary.expire_date, summary.expire_date),
        doc_group=merged_doc_group,
        doc_type=pick(primary.doc_type, summary.doc_type),
        effect_status=pick(primary.effect_status, summary.effect_status),
        organs=tuple(merged_organs),
        fields=tuple(fields),
        regions=tuple(merged_regions),
        signers=tuple(merged_signers),
        attachments=_merge_attachments(primary.attachments, summary.attachments),
        content_html=content_html,
        content_text=content_text,
        raw_metadata=primary.raw_metadata,
        summary_raw_metadata=sanitize_metadata(summary.raw_metadata),
        content_source_tab=content_source_tab,
        metadata_evidence=merged_evidence,
        metadata_conflicts=conflicts,
        summary_response_hash=summary_response_hash,
        summary_response_body=summary_response_body,
        summary_source_url=summary_source_url,
        summary_fetched_at=summary_fetched_at,
    )


def _response_envelope_bytes(document: SourceDocument) -> bytes:
    envelope = {
        "source": document.source,
        "source_id": document.source_id,
        "tab": document.response_tab,
        "metadata": sanitize_metadata(document.raw_metadata),
        "content_html": document.content_html,
        "document_number": document.document_number,
        "title": document.title,
        "issue_date": document.issue_date.isoformat() if document.issue_date else None,
        "effect_date": document.effect_date.isoformat() if document.effect_date else None,
        "expire_date": document.expire_date.isoformat() if document.expire_date else None,
        "doc_group": document.doc_group,
        "doc_type": document.doc_type,
        "effect_status": document.effect_status,
        "organs": list(document.organs),
        "fields": list(document.fields),
        "regions": list(document.regions),
    }
    return canonical_json_bytes(envelope)


def source_document_from_payload(
    *,
    source: str,
    source_id: str,
    payload: Mapping[str, Any],
    response_hash: str | None = None,
    response_body: bytes | None = None,
    response_tab: str = "noidung",
    source_url: str | None = None,
    readable_url: str | None = None,
    fetched_at: datetime | None = None,
    raw_metadata: Mapping[str, Any] | None = None,
    summary_raw_metadata: Mapping[str, Any] | None = None,
    summary_response_hash: str | None = None,
    summary_response_body: bytes | None = None,
    summary_source_url: str | None = None,
    summary_fetched_at: datetime | None = None,
    content_source_tab: str | None = None,
    metadata_evidence: Iterable[MetadataEvidence] = (),
    metadata_conflicts: Iterable[Mapping[str, Any]] = (),
    attachments: Iterable[AttachmentRef] = (),
    http_status: int = 200,
    converter_version: str = "html-v1",
) -> SourceDocument:
    def payload_date(key: str) -> date | None:
        raw_value = payload.get(key)
        if not raw_value:
            return None
        return parse_issue_date(str(raw_value))

    return SourceDocument(
        source=source,
        source_id=source_id,
        title=str(payload.get("title") or ""),
        document_number=payload.get("document_number"),
        issue_date=payload_date("issue_date"),
        effect_date=payload_date("effect_date"),
        expire_date=payload_date("expire_date"),
        doc_group=payload.get("doc_group"),
        doc_type=payload.get("doc_type"),
        effect_status=payload.get("effect_status"),
        organs=tuple(payload.get("organs") or ()),
        fields=tuple(payload.get("fields") or ()),
        regions=tuple(payload.get("regions") or ()),
        content_text=str(payload.get("content_text") or ""),
        content_html=None,
        raw_metadata=sanitize_metadata(raw_metadata or {}),
        response_hash=response_hash,
        response_body=response_body,
        response_tab=response_tab,
        source_url=source_url,
        readable_url=readable_url,
        fetched_at=fetched_at,
        http_status=http_status,
        converter_version=converter_version,
        summary_response_hash=summary_response_hash,
        summary_response_body=summary_response_body,
        summary_source_url=summary_source_url,
        summary_fetched_at=summary_fetched_at,
        summary_raw_metadata=sanitize_metadata(summary_raw_metadata or {}),
        content_source_tab=content_source_tab,
        metadata_evidence=tuple(metadata_evidence),
        metadata_conflicts=tuple(dict(item) for item in metadata_conflicts),
        attachments=tuple(attachments),
    )


def _response_datetime(row: Mapping[str, Any]) -> datetime | None:
    raw = row.get("fetched_at")
    if not raw:
        return None
    text = str(raw).strip()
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


def _load_response_bytes(
    store: NationalStore,
    row: Mapping[str, Any],
) -> bytes:
    object_path = store.data_dir / str(row.get("object_path") or "")
    try:
        raw = object_path.read_bytes()
    except OSError as exc:
        raise ObjectIntegrityError(
            f"response object missing: {object_path}"
        ) from exc
    expected_hash = str(row.get("response_hash") or "")
    actual_hash = hashlib.sha256(raw).hexdigest()
    if not expected_hash or actual_hash != expected_hash:
        raise ObjectIntegrityError(
            f"response object hash mismatch: {row.get('response_hash')}"
        )
    expected_size = row.get("byte_size")
    if expected_size is not None and int(expected_size) != len(raw):
        raise ObjectIntegrityError("response object size mismatch")
    return raw


def _find_summary_response_row(
    store: NationalStore,
    responses: list[dict[str, Any]],
    primary_row: Mapping[str, Any],
    *,
    legal_revision_id: str | None,
    legal_hash: str | None,
) -> dict[str, Any] | None:
    summary_rows = [row for row in responses if str(row.get("tab")) == "tomtat"]
    if not summary_rows:
        return None
    by_key = {
        (str(row.get("response_hash")), str(row.get("tab"))): row
        for row in summary_rows
    }
    if legal_revision_id:
        evidence = store.get_metadata_evidence(legal_revision_id)
        evidence_hashes = {
            str(item["source_hash"])
            for item in evidence
            if item.get("source_tab") == "tomtat" and item.get("source_hash")
        }
        if len(evidence_hashes) == 1:
            hash_value = next(iter(evidence_hashes))
            row = by_key.get((hash_value, "tomtat"))
            if row is not None:
                return row
        if len(evidence_hashes) > 1:
            return None
    if legal_hash:
        linked = [
            row
            for row in summary_rows
            if str(row.get("legal_content_hash") or "") == legal_hash
        ]
        if len(linked) == 1:
            return linked[0]
    same_fetch = [
        row
        for row in summary_rows
        if str(row.get("fetched_at") or "") == str(primary_row.get("fetched_at") or "")
    ]
    if len(same_fetch) == 1:
        return same_fetch[0]
    if len(summary_rows) == 1:
        return summary_rows[0]
    return None


def load_stored_source_document(
    store: NationalStore,
    source: str,
    source_id: str,
    *,
    legal_revision_id: str | None = None,
    taxonomy: TaxonomyCatalog | None = None,
) -> SourceDocument:
    cleaned_source = str(source).strip()
    cleaned_id = str(source_id).strip()
    if legal_revision_id is None:
        link = store.get_source_document(cleaned_source, cleaned_id)
        if link is not None:
            document = store.get_document(str(link["document_id"]))
            if document is not None and document.get("current_revision_id"):
                legal_revision_id = str(document["current_revision_id"])
    if legal_revision_id is None:
        raise KeyError(f"no legal revision for {cleaned_source}:{cleaned_id}")
    legal_rev = store.get_legal_revision(legal_revision_id)
    if legal_rev is None:
        raise KeyError(f"unknown legal revision: {legal_revision_id}")
    legal_payload = load_legal_payload(store, legal_revision_id)
    legal_hash = str(legal_rev.get("legal_content_hash") or "")
    primary_hash = str(legal_rev.get("response_hash") or "")
    responses = store.get_source_responses(cleaned_source, cleaned_id)
    primary_row = next(
        (
            row
            for row in responses
            if str(row.get("response_hash") or "") == primary_hash
            and str(row.get("tab") or "") != "tomtat"
        ),
        None,
    )
    if primary_row is None and primary_hash:
        primary_row = next(
            (
                row
                for row in responses
                if str(row.get("response_hash") or "") == primary_hash
            ),
            None,
        )
    if primary_row is None:
        metadata = {}
        return source_document_from_payload(
            source=cleaned_source,
            source_id=cleaned_id,
            payload=legal_payload,
            metadata_evidence=store.get_metadata_evidence(legal_revision_id),
        )

    raw = _load_response_bytes(store, primary_row)
    try:
        parsed_payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ObjectIntegrityError("response object is not valid UTF-8 JSON") from exc
    primary_tab = str(primary_row.get("tab") or "noidung")
    primary_url = str(primary_row.get("source_url") or "")
    readable_url = primary_row.get("readable_url")
    fetched_at = _response_datetime(primary_row)
    document: SourceDocument | None = None
    if (
        isinstance(parsed_payload, Mapping)
        and parsed_payload.get("success") is True
        and isinstance(parsed_payload.get("data"), Mapping)
    ):
        document = parse_detail_response(
            parsed_payload,
            source=cleaned_source,
            source_id=cleaned_id,
            source_url=primary_url,
            readable_url=str(readable_url or ""),
            response_hash=primary_hash,
            fetched_at=fetched_at or datetime.now(timezone.utc),
            http_status=int(primary_row.get("status_code") or 200),
            response_body=raw,
            converter_version=str(primary_row.get("converter_version") or "html-v1"),
            response_tab=primary_tab,
            taxonomy=taxonomy,
        )
    else:
        envelope_metadata = (
            parsed_payload.get("metadata")
            if isinstance(parsed_payload, Mapping)
            else {}
        )
        document = source_document_from_payload(
            source=cleaned_source,
            source_id=cleaned_id,
            payload=legal_payload,
            response_hash=primary_hash,
            response_body=raw,
            response_tab=primary_tab,
            source_url=primary_url,
            readable_url=str(readable_url) if readable_url else None,
            fetched_at=fetched_at,
            raw_metadata=(
                envelope_metadata
                if isinstance(envelope_metadata, Mapping)
                else {}
            ),
            content_source_tab=str(
                (parsed_payload.get("content_source_tab") if isinstance(parsed_payload, Mapping) else None)
                or ("noidung" if legal_payload.get("content_text") else None)
            ),
        )

    summary_row = _find_summary_response_row(
        store,
        responses,
        primary_row,
        legal_revision_id=legal_revision_id,
        legal_hash=legal_hash,
    )
    if summary_row is not None:
        summary_raw = _load_response_bytes(store, summary_row)
        try:
            summary_payload = json.loads(summary_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ObjectIntegrityError(
                "summary response object is not valid UTF-8 JSON"
            ) from exc
        summary_hash = str(summary_row.get("response_hash") or "")
        summary_url = str(summary_row.get("source_url") or "")
        summary_fetched_at = _response_datetime(summary_row)
        if (
            isinstance(summary_payload, Mapping)
            and summary_payload.get("success") is True
            and isinstance(summary_payload.get("data"), Mapping)
        ):
            summary_document = parse_detail_response(
                summary_payload,
                source=cleaned_source,
                source_id=cleaned_id,
                source_url=summary_url,
                readable_url=str(readable_url or ""),
                response_hash=summary_hash,
                fetched_at=summary_fetched_at or fetched_at or datetime.now(timezone.utc),
                http_status=int(summary_row.get("status_code") or 200),
                response_body=summary_raw,
                converter_version=str(
                    summary_row.get("converter_version") or "html-v1"
                ),
                response_tab=str(summary_row.get("tab") or "tomtat"),
                taxonomy=taxonomy,
            )
            document = merge_detail_metadata(
                document,
                summary_document,
                summary_response_hash=summary_hash,
                summary_source_url=summary_url,
                summary_fetched_at=summary_fetched_at,
                summary_response_body=summary_raw,
            )
        else:
            envelope_metadata = (
                summary_payload.get("metadata")
                if isinstance(summary_payload, Mapping)
                else {}
            )
            document = replace(
                document,
                summary_response_hash=summary_hash,
                summary_response_body=summary_raw,
                summary_source_url=summary_url,
                summary_fetched_at=summary_fetched_at,
                summary_raw_metadata=sanitize_metadata(
                    envelope_metadata if isinstance(envelope_metadata, Mapping) else {}
                ),
            )
    return document


def _write_object_atomic(path: Path, data: bytes, expected_hash: str) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = path.read_bytes()
        if hashlib.sha256(existing).hexdigest() != expected_hash:
            raise ObjectIntegrityError(f"existing object hash mismatch: {path}")
        return False
    temp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp_path.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        temp_path = None
        return True
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                logger.warning("failed to remove temporary object file: %s", temp_path, exc_info=True)


def _fetch_status(document: SourceDocument) -> tuple[str, str | None]:
    if document.content_text:
        status = "fetched"
    elif document.has_ocr_attachment:
        status = "ocr_review"
    elif document.has_any_metadata:
        status = "metadata_only"
    else:
        status = "no_content"
    missing = document.missing_fields
    reason = "missing:" + ",".join(missing) if missing else None
    return status, reason


def _record_document_responses(
    store: NationalStore,
    document: SourceDocument,
    *,
    legal_hash: str,
    timestamp: datetime,
) -> str:
    if document.response_body is not None:
        response_bytes = document.response_body
        response_hash = hashlib.sha256(response_bytes).hexdigest()
        if document.response_hash is not None and document.response_hash != response_hash:
            raise ObjectIntegrityError("raw response hash does not match response_body")
    else:
        response_bytes = _response_envelope_bytes(document)
        response_hash = hashlib.sha256(response_bytes).hexdigest()
    response_relative = f"objects/response/{response_hash}.bin"
    _write_object_atomic(store.data_dir / response_relative, response_bytes, response_hash)
    store.register_object(
        kind="response",
        content_hash=response_hash,
        object_path=response_relative,
        byte_size=len(response_bytes),
        now=timestamp,
    )
    content_source_tab = document.content_source_tab or (
        document.response_tab if document.content_text else None
    )
    primary_metadata_json = json.dumps(
        sanitize_metadata(document.raw_metadata),
        ensure_ascii=False,
        sort_keys=True,
    )
    store.record_source_response(
        source=document.source,
        source_id=document.source_id,
        response_hash=response_hash,
        tab=document.response_tab,
        source_url=document.source_url or "",
        readable_url=document.readable_url,
        fetched_at=document.fetched_at or timestamp,
        status_code=document.http_status,
        converter_version=document.converter_version,
        content_type="application/json",
        byte_size=len(response_bytes),
        object_path=response_relative,
        legal_content_hash=(
            None if content_source_tab == "tomtat" else legal_hash
        ),
        metadata=primary_metadata_json,
        now=timestamp,
    )
    if document.summary_response_hash and document.summary_response_body is not None:
        summary_bytes = document.summary_response_body
        summary_hash = hashlib.sha256(summary_bytes).hexdigest()
        if summary_hash != document.summary_response_hash:
            raise ObjectIntegrityError("summary response hash mismatch")
        summary_relative = f"objects/response/{summary_hash}.bin"
        _write_object_atomic(store.data_dir / summary_relative, summary_bytes, summary_hash)
        store.register_object(
            kind="response",
            content_hash=summary_hash,
            object_path=summary_relative,
            byte_size=len(summary_bytes),
            now=timestamp,
        )
        summary_metadata_json = json.dumps(
            sanitize_metadata(document.summary_raw_metadata),
            ensure_ascii=False,
            sort_keys=True,
        )
        store.record_source_response(
            source=document.source,
            source_id=document.source_id,
            response_hash=summary_hash,
            tab="tomtat",
            source_url=document.summary_source_url or "",
            readable_url=document.readable_url,
            fetched_at=document.summary_fetched_at or timestamp,
            status_code=200,
            converter_version=document.converter_version,
            content_type="application/json",
            byte_size=len(summary_bytes),
            object_path=summary_relative,
            legal_content_hash=(
                legal_hash if content_source_tab == "tomtat" else None
            ),
            metadata=summary_metadata_json,
            now=timestamp,
        )
    return response_hash


def _persist_document_evidence(
    store: NationalStore,
    document: SourceDocument,
    *,
    legal_revision_id: str,
    timestamp: datetime,
) -> None:
    if document.metadata_evidence:
        store.save_metadata_evidence(
            legal_revision_id,
            document.metadata_evidence,
            now=timestamp,
        )
    if document.metadata_conflicts:
        store.record_metadata_conflicts(
            legal_revision_id,
            document.metadata_conflicts,
            now=timestamp,
        )


def persist_document_provenance(
    store: NationalStore,
    document: SourceDocument,
    *,
    legal_revision_id: str,
    legal_hash: str,
    now: datetime | None = None,
) -> str:
    timestamp = now or datetime.now(timezone.utc)
    response_hash = _record_document_responses(
        store,
        document,
        legal_hash=legal_hash,
        timestamp=timestamp,
    )
    _persist_document_evidence(
        store,
        document,
        legal_revision_id=legal_revision_id,
        timestamp=timestamp,
    )
    return response_hash


def store_document(
    store: NationalStore,
    document: SourceDocument,
    *,
    confirm_document_id: str | None = None,
    now: datetime | None = None,
) -> StoredDocument:
    timestamp = now or datetime.now(timezone.utc)
    decision = resolve_identity(
        document,
        store=store,
        confirm_document_id=confirm_document_id,
    )
    document_id = decision.document_id

    legal_payload = document.legal_payload()
    legal_bytes = canonical_json_bytes(legal_payload)
    legal_hash = hashlib.sha256(legal_bytes).hexdigest()
    legal_relative = f"objects/legal/{legal_hash}.json"
    _write_object_atomic(store.data_dir / legal_relative, legal_bytes, legal_hash)
    store.register_object(
        kind="legal",
        content_hash=legal_hash,
        object_path=legal_relative,
        byte_size=len(legal_bytes),
        now=timestamp,
    )
    response_hash = _record_document_responses(
        store,
        document,
        legal_hash=legal_hash,
        timestamp=timestamp,
    )

    revision_result = store.create_legal_revision(
        document_id=document_id,
        source=document.source,
        source_id=document.source_id,
        legal_content_hash=legal_hash,
        response_hash=response_hash,
        document_number=document.document_number,
        title=document.title,
        issue_date=document.issue_date,
        effect_date=document.effect_date,
        expire_date=document.expire_date,
        doc_group=document.doc_group,
        doc_type=document.doc_type,
        effect_status=document.effect_status,
        fields=document.fields,
        organs=document.organs,
        regions=document.regions,
        jurisdiction=document.jurisdiction,
        level=document.level,
        object_path=legal_relative,
        now=timestamp,
    )
    _persist_document_evidence(
        store,
        document,
        legal_revision_id=str(revision_result["revision_id"]),
        timestamp=timestamp,
    )
    if revision_result.get("created_new") or revision_result.get("current_changed"):
        previous_revision_id = (
            str(revision_result["previous_revision_id"])
            if revision_result.get("previous_revision_id")
            else None
        )
        previous_active = (
            store.get_active_parsed_revision(previous_revision_id)
            if previous_revision_id
            else None
        )
        previous_active_id = (
            str(previous_active["revision_id"])
            if previous_active is not None
            else previous_revision_id
        )
        if previous_active_id and previous_active_id != str(
            revision_result["revision_id"]
        ):
            store.retire_change_candidates(previous_active_id, now=timestamp)
        store.invalidate_review_dependencies(
            document_id=document_id,
            revision_id=previous_active_id,
            target_document_id=document_id,
            target_document_number=document.document_number,
            reason="source_or_relation_changed",
            now=timestamp,
        )
    fetch_status, fetch_reason = _fetch_status(document)
    store.upsert_source_record_from_document(
        document,
        fetch_status=fetch_status,
        fetch_reason=fetch_reason,
        now=timestamp,
    )
    store.upsert_attachments(
        source=document.source,
        source_id=document.source_id,
        attachments=document.attachments,
        now=timestamp,
    )
    return StoredDocument(
        document_id=document_id,
        revision_id=str(revision_result["revision_id"]),
        legal_content_hash=legal_hash,
        response_hash=response_hash,
        fetch_status=fetch_status,
        identity=decision,
        created_new_revision=bool(revision_result["created_new"]),
        invalidated_approval_ids=tuple(revision_result["invalidated_approval_ids"]),
    )


def fetch_and_store_document(
    store: NationalStore,
    portal: Any,
    source_id: str,
    *,
    now: datetime | None = None,
) -> FetchOutcome:
    try:
        document = portal.detail(source_id)
    except SourceNotFoundError as exc:
        timestamp = now or datetime.now(timezone.utc)
        record_link_loss(
            store,
            source=portal.config.name,
            source_id=str(source_id).strip(),
            source_url=exc.source_url,
            readable_url=exc.readable_url,
            status_code=404,
            detected_at=timestamp,
            reason="http_404",
        )
        candidates = find_loss_candidates(store, portal.config.name, str(source_id).strip())
        return FetchOutcome(
            status="link_lost",
            source_id=str(source_id).strip(),
            candidates=tuple(candidates),
            error=str(exc),
        )
    stored = store_document(store, document, now=now)
    return FetchOutcome(status="stored", source_id=document.source_id, stored=stored)


def load_legal_payload(store: NationalStore, revision_id: str) -> dict[str, Any]:
    revision = store.get_legal_revision(revision_id)
    if revision is None:
        raise KeyError(f"unknown revision_id: {revision_id}")
    object_path = store.data_dir / str(revision["object_path"])
    raw = object_path.read_bytes()
    actual_hash = hashlib.sha256(raw).hexdigest()
    if actual_hash != revision["legal_content_hash"]:
        raise ObjectIntegrityError(f"legal revision hash mismatch: {revision_id}")
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ObjectIntegrityError(f"legal revision payload is not an object: {revision_id}")
    return payload
