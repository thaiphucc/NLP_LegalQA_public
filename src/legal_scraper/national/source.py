"""Source configuration, bounded live access, and search-response normalization.

The portal client deliberately keeps the HTTP transport behind a small protocol.
Production uses :class:`RequestsTransport` with TLS verification enabled; tests
and offline exports use injected transports with the same contract.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Protocol
from urllib.parse import parse_qs, quote, unquote, urlencode, urlsplit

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


def _text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        for key in (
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
            "code",
        ):
            nested = value.get(key)
            if isinstance(nested, str) and nested.strip():
                return nested.strip()
        return None
    if isinstance(value, (str, int)):
        text = str(value).strip()
        return text or None
    return None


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
        paths = {self.search_path, self.detail_path, self.sitemap_path, *self.allowed_paths}
        for path in paths:
            if any(marker in path for marker in FORBIDDEN_PATH_MARKERS):
                raise ValueError(f"forbidden source path: {path}")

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
                if "payload" in entry:
                    raw_body = json_mod_dumps(entry["payload"])
                else:
                    raw_body = str(entry.get("body", "")).encode("utf-8")
                return RawResponse(status_code=status, headers=headers_out, body=raw_body, url=url)
            raise OfflineResponseMissingError(
                f"no offline detail response for {wanted_id} tab {wanted_tab}"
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
            if "payload" in entry:
                raw_body = json_mod_dumps(entry["payload"])
            else:
                raw_body = str(entry.get("body", "")).encode("utf-8")
            return RawResponse(status_code=status, headers=headers_out, body=raw_body, url=url)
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
    ) -> None:
        self.config = config or SourceConfig()
        self.live = live
        self.authorization = authorization
        self._transport = transport
        self._monotonic = monotonic or time.monotonic
        self._sleeper = sleeper or time.sleep
        self._wall_clock = wall_clock or time.time
        self._requests_made = 0
        self._next_allowed = 0.0

    @property
    def requests_made(self) -> int:
        return self._requests_made

    def _validate_url(self, url: str) -> str:
        parsed = urlsplit(url)
        if parsed.scheme != "https":
            raise SourceBlockedError("insecure_transport")
        if not parsed.hostname or parsed.hostname not in self.config.allowed_hosts:
            raise SourceBlockedError("host_not_allowed", detail=parsed.hostname)
        if any(marker in parsed.path for marker in FORBIDDEN_PATH_MARKERS):
            raise SourceBlockedError("path_not_allowed", detail=parsed.path)
        if parsed.path not in self.config.allowed_paths:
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
        fetched_at = datetime.fromtimestamp(self._wall_clock(), tz=timezone.utc)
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
        summary_document = parse_detail_response(
            summary_payload,
            source=self.config.name,
            source_id=cleaned_id,
            source_url=summary_url,
            readable_url=readable_url,
            response_hash=summary_hash,
            fetched_at=fetched_at,
            http_status=summary_raw.status_code,
            response_body=summary_raw.body,
            converter_version="html-v1",
        )
        return merge_detail_metadata(
            document,
            summary_document,
            summary_response_hash=summary_hash,
            summary_source_url=summary_url,
            summary_fetched_at=fetched_at,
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
            record = SourceRecord(
                source=self.config.name,
                source_id=str(raw_id).strip(),
                document_number=_first_text(item, _DOCUMENT_NUMBER_KEYS),
                issue_date=parse_issue_date(_first_raw_issue_date(item)),
                title=_first_text(item, _TITLE_KEYS) or "",
                doc_group=_extract_doc_group(item),
                doc_type=_extract_doc_type(item),
                fields=_extract_fields(item),
                organs=_extract_organs(item),
                regions=_extract_regions(item),
                effect_status=_extract_effect_status(item),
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

    def sitemap_ids(self) -> list[str]:
        raw = self._request_raw("GET", self.config.sitemap_url)
        try:
            text = raw.body.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SchemaMismatchError("sitemap is not UTF-8") from exc
        return parse_sitemap_ids(text, allowed_host=self.config.allowed_hosts)


def _parse_allowed_hosts(allowed_host: Iterable[str] | str) -> set[str]:
    if isinstance(allowed_host, str):
        return {allowed_host}
    return {str(item) for item in allowed_host}


def parse_sitemap_ids(
    xml_text: str,
    *,
    allowed_host: Iterable[str] | str = "phapluat.gov.vn",
) -> list[str]:
    """Extract document IDs from sitemap URLs for authorized hosts only."""
    hosts = _parse_allowed_hosts(allowed_host)
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise SchemaMismatchError("invalid sitemap XML") from exc
    ids: list[str] = []
    seen: set[str] = set()
    for element in root.iter():
        tag = element.tag.rsplit("}", 1)[-1]
        if tag != "loc" or not element.text:
            continue
        parsed = urlsplit(element.text.strip())
        if parsed.scheme != "https" or parsed.hostname not in hosts:
            continue
        if any(marker in parsed.path for marker in FORBIDDEN_PATH_MARKERS):
            continue
        candidate: str | None = None
        match = re.fullmatch(r"/legal-documents/([^/]+)/?", parsed.path)
        if match:
            candidate = unquote(match.group(1)).strip()
        elif parsed.path == "/api/legal-documents/detail":
            values = parse_qs(parsed.query).get("docGUId") or []
            if values:
                candidate = values[0].strip()
        if candidate and candidate not in seen and "download" not in candidate.casefold():
            seen.add(candidate)
            ids.append(candidate)
    return ids
