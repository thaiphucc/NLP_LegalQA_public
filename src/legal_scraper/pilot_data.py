"""Validated, versioned evidence manifest for the LegalQA pilot.

The loader is the single authority for pilot corpus shape and integrity. It
does not decide legal validity: callers must supply a snapshot whose rows were
separately source-checked against the official attachments. The repository's
``data/pilot/corpus.json`` is that reviewed snapshot for the bounded demo
window only; it is not a finding of current nationwide validity.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date, datetime
from enum import StrEnum
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    field_validator,
    model_validator,
)


ALLOWED_SOURCE_HOSTS = frozenset(
    {
        "congbao.chinhphu.vn",
        "datafiles.chinhphu.vn",
        "vanban.chinhphu.vn",
    }
)

REQUIRED_EPOCHS: tuple[tuple[date, date], ...] = (
    (date(2024, 12, 1), date(2025, 1, 1)),
    (date(2025, 1, 1), date(2025, 2, 1)),
)

COVERAGE_FROM = date(2024, 12, 1)
COVERAGE_THROUGH = date(2025, 1, 31)
COVERAGE_END_EXCLUSIVE = date(2025, 2, 1)

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_ISO_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _require_iso_date(value: object, field_name: str) -> object:
    """Accept ISO date strings or ``date`` objects; reject datetimes/timestamps."""
    if isinstance(value, datetime):
        raise ValueError(f"{field_name} must be an ISO date, not a datetime")
    if isinstance(value, date):
        return value
    if not isinstance(value, str) or _ISO_DATE_RE.fullmatch(value) is None:
        raise ValueError(f"{field_name} must be an ISO date (YYYY-MM-DD)")
    try:
        date.fromisoformat(value)
    except ValueError:
        raise ValueError(f"{field_name} must be a valid calendar date") from None
    return value


class CitationKind(StrEnum):
    CONDUCT = "conduct"
    AMOUNT = "amount"
    TRANSITION = "transition"


class Offense(StrEnum):
    RED_LIGHT = "red_light"
    RIDER_HELMET = "rider_helmet"
    WRONG_LANE = "wrong_lane"


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Citation(_Contract):
    """One verbatim evidence excerpt and its official source coordinate."""

    kind: CitationKind
    document_number: str = Field(min_length=1)
    locator: str = Field(min_length=1)
    source_url: str = Field(min_length=1)
    attachment_sha256: str
    quote: str = Field(min_length=1)

    @field_validator("document_number", "locator", "quote")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must be a non-blank string")
        return value

    @field_validator("source_url")
    @classmethod
    def _official_https_source(cls, value: str) -> str:
        parsed = urlsplit(value)
        if parsed.scheme.lower() != "https":
            raise ValueError("source_url must use HTTPS")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("source_url must not contain userinfo")
        if parsed.hostname not in ALLOWED_SOURCE_HOSTS:
            raise ValueError(
                "source_url host must be one of: "
                + ", ".join(sorted(ALLOWED_SOURCE_HOSTS))
            )
        return value

    @field_validator("attachment_sha256")
    @classmethod
    def _sha256_hex(cls, value: str) -> str:
        if _SHA256_RE.fullmatch(value) is None:
            raise ValueError(
                "attachment_sha256 must be 64 lowercase hexadecimal characters"
            )
        return value


class ProvisionVersion(_Contract):
    """One offense's fine range and evidence for a half-open date interval."""

    id: str = Field(min_length=1)
    offense: Offense
    valid_from: date
    valid_until: date
    fine_min_vnd: StrictInt = Field(gt=0)
    fine_max_vnd: StrictInt = Field(gt=0)
    evidence: list[Citation]
    supersedes: str | None = None

    @field_validator("valid_from", "valid_until", mode="before")
    @classmethod
    def _iso_date_fields(cls, value: object, info) -> object:
        return _require_iso_date(value, info.field_name)

    @model_validator(mode="after")
    def _check_version(self) -> ProvisionVersion:
        expected_id = f"{self.offense.value}@{self.valid_from.isoformat()}"
        if self.id != expected_id:
            raise ValueError(f"id must be '{expected_id}' for offense and valid_from")
        if self.valid_until <= self.valid_from:
            raise ValueError("valid_until must be after valid_from")
        if self.fine_max_vnd < self.fine_min_vnd:
            raise ValueError(
                "fine_max_vnd must be greater than or equal to fine_min_vnd"
            )
        conduct = sum(c.kind is CitationKind.CONDUCT for c in self.evidence)
        amount = sum(c.kind is CitationKind.AMOUNT for c in self.evidence)
        if conduct != 1 or amount != 1:
            raise ValueError(
                "evidence must contain exactly one conduct citation and one amount citation"
            )
        if any(
            citation.kind
            not in (
                CitationKind.CONDUCT,
                CitationKind.AMOUNT,
                CitationKind.TRANSITION,
            )
            for citation in self.evidence
        ):
            raise ValueError("evidence contains an unsupported citation kind")
        return self


class ReviewedCorpus(_Contract):
    """A complete six-row pilot snapshot with top-level transition evidence."""

    snapshot_id: str
    reviewed_on: date
    versions: list[ProvisionVersion]
    transition_evidence: list[Citation] = Field(min_length=1)

    @field_validator("snapshot_id")
    @classmethod
    def _snapshot_id_non_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("snapshot_id must be non-blank")
        return value

    @field_validator("reviewed_on", mode="before")
    @classmethod
    def _reviewed_on_iso_date(cls, value: object) -> object:
        return _require_iso_date(value, "reviewed_on")

    @model_validator(mode="after")
    def _check_corpus(self) -> ReviewedCorpus:
        if any(
            citation.kind is not CitationKind.TRANSITION
            for citation in self.transition_evidence
        ):
            raise ValueError(
                "transition_evidence must contain only citations of kind 'transition'"
            )

        ids = [version.id for version in self.versions]
        duplicates = sorted(
            {version_id for version_id in ids if ids.count(version_id) > 1}
        )
        if duplicates:
            raise ValueError(f"duplicate version id: {duplicates[0]}")

        by_offense: dict[Offense, list[ProvisionVersion]] = {
            offense: [] for offense in Offense
        }
        for version in self.versions:
            by_offense[version.offense].append(version)

        for offense, versions in by_offense.items():
            if len(versions) != len(REQUIRED_EPOCHS):
                raise ValueError(
                    f"offense '{offense.value}' must have exactly two versions "
                    f"(missing or extra epoch); found {len(versions)}"
                )
            versions.sort(key=lambda version: version.valid_from)
            first, second = versions
            if second.valid_from < first.valid_until:
                raise ValueError(
                    f"offense '{offense.value}' has overlapping version intervals"
                )
            if second.valid_from > first.valid_until:
                raise ValueError(
                    f"offense '{offense.value}' has a gap between version intervals"
                )
            actual_epochs = (
                (first.valid_from, first.valid_until),
                (second.valid_from, second.valid_until),
            )
            if actual_epochs != REQUIRED_EPOCHS:
                raise ValueError(
                    f"offense '{offense.value}' must use epochs "
                    "[2024-12-01, 2025-01-01) and [2025-01-01, 2025-02-01)"
                )
            if first.supersedes is not None:
                raise ValueError(
                    f"first version '{first.id}' must have supersedes=null"
                )
            if second.supersedes != first.id:
                raise ValueError(
                    f"second version '{second.id}' must supersede '{first.id}'"
                )
        return self


def load_corpus(path: Path) -> ReviewedCorpus:
    """Load and validate a pilot corpus manifest from ``path``.

    Raises:
        ValueError: if the file is not a JSON object or violates the reviewed
            corpus contract. Pydantic validation errors are ``ValueError``
            subclasses, so callers may catch either.
    """

    payload, _digest = load_corpus_bytes(Path(path).read_bytes())
    return payload


def load_corpus_bytes(raw: bytes) -> tuple[ReviewedCorpus, str]:
    """Parse and hash the same corpus byte snapshot."""

    digest = hashlib.sha256(raw).hexdigest()
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("pilot corpus is not valid UTF-8 JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("pilot corpus must be a JSON object")
    return ReviewedCorpus.model_validate(payload), digest
