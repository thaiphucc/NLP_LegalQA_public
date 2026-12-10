"""Offline synthetic search aliases for the LegalQA pilot.

Aliases are discovery aids only. They are generated from official conduct
excerpts, never from incident questions or evaluation labels, and never become
legal evidence. The reviewed corpus remains the only authority for answers.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from legal_scraper.config import LLMConfig
from legal_scraper.pilot_data import CitationKind, Offense, ReviewedCorpus, load_corpus
from legal_scraper.query_rewriter import create_chat_llm

PROMPT_VERSION = "pilot-alias-v1"
ALIASES_PER_OFFENSE = 8
MIN_ALIASES_PER_OFFENSE = 4
MAX_ALIAS_CHARS = 80
ALIAS_MAX_TOKENS = 512

PromptVersion = Literal["pilot-alias-v1"]

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")

ALIAS_PROMPT_TEMPLATE = """You write Vietnamese search phrases for a legal-text retrieval index.
Prompt version: {prompt_version}
Offense label: {offense}
Official conduct excerpt(s):
{quotes}

Return exactly {count} search phrases as one JSON array of strings, with no
other text. Include colloquial Vietnamese and no-diacritic variants. Each
phrase must be at most {max_chars} characters and contain no digits. Do not
copy the excerpt, cite provisions, or mention penalties or amounts."""


def normalize_surface(value: str) -> str:
    """NFC-normalize, strip and casefold a generated phrase."""

    return unicodedata.normalize("NFC", value).strip().casefold()


def normalize_search_tokens(value: str) -> tuple[str, ...]:
    """Return accent-insensitive ASCII alphanumeric search tokens."""

    decomposed = unicodedata.normalize("NFKD", value)
    unmarked = "".join(
        character for character in decomposed if not unicodedata.combining(character)
    )
    folded = unmarked.casefold().replace("đ", "d").lower()
    return tuple(_TOKEN_RE.findall(folded))


def _search_key(tokens: Sequence[str]) -> tuple[str, ...]:
    """Canonical order-independent identity for a phrase's search tokens."""

    return tuple(sorted(set(tokens)))


def _sorted_offenses() -> tuple[Offense, ...]:
    return tuple(sorted(Offense, key=lambda offense: offense.value))


class PilotAliases(BaseModel):
    """Validated synthetic search phrases for exactly the three pilot offenses.

    This model intentionally contains no evidence, prompt, raw response or
    model-authored payload fields. Extra fields are forbidden.
    """

    model_config = ConfigDict(extra="forbid")

    aliases: dict[Offense, list[str]]
    corpus_sha256: str
    provider_model: str = Field(min_length=1)
    prompt_version: PromptVersion

    @field_validator("corpus_sha256")
    @classmethod
    def _corpus_sha256_hex(cls, value: str) -> str:
        if _SHA256_RE.fullmatch(value) is None:
            raise ValueError(
                "corpus_sha256 must be 64 lowercase hexadecimal characters"
            )
        return value

    @field_validator("provider_model")
    @classmethod
    def _provider_model_non_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("provider_model must be a non-blank string")
        return value

    @field_validator("aliases")
    @classmethod
    def _validate_aliases(
        cls, value: dict[Offense, list[str]]
    ) -> dict[Offense, list[str]]:
        if set(value) != set(Offense):
            missing = sorted(offense.value for offense in set(Offense) - set(value))
            extra = sorted(offense.value for offense in set(value) - set(Offense))
            detail = []
            if missing:
                detail.append("missing: " + ", ".join(missing))
            if extra:
                detail.append("unexpected: " + ", ".join(extra))
            raise ValueError(
                "aliases must contain exactly the three pilot offenses"
                + (f" ({'; '.join(detail)})" if detail else "")
            )

        owners: dict[tuple[str, ...], set[Offense]] = {}
        for offense in _sorted_offenses():
            seen: set[tuple[str, ...]] = set()
            for phrase in value[offense]:
                surface = normalize_surface(phrase)
                if not surface:
                    raise ValueError(f"{offense.value} alias must not be empty")
                if len(surface) > MAX_ALIAS_CHARS:
                    raise ValueError(
                        f"{offense.value} alias must be at most "
                        f"{MAX_ALIAS_CHARS} characters"
                    )
                if any(character.isdigit() for character in surface):
                    raise ValueError(f"{offense.value} alias must not contain digits")
                tokens = normalize_search_tokens(surface)
                if not tokens:
                    raise ValueError(
                        f"{offense.value} alias must contain a searchable letter"
                    )
                key = _search_key(tokens)
                if key in seen:
                    raise ValueError(
                        f"{offense.value} aliases contain a duplicate search phrase"
                    )
                seen.add(key)
                owners.setdefault(key, set()).add(offense)
            if len(seen) < MIN_ALIASES_PER_OFFENSE:
                raise ValueError(
                    f"{offense.value} requires at least "
                    f"{MIN_ALIASES_PER_OFFENSE} unique aliases"
                )

        shared = {key for key, key_owners in owners.items() if len(key_owners) > 1}
        if shared:
            raise ValueError(
                "aliases must not share a normalized search phrase across offenses"
            )
        return value


def corpus_sha256(path: Path) -> str:
    """Hash the exact corpus bytes, not a parsed or reformatted representation."""

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_aliases(
    path: Path,
    corpus_path: Path,
    *,
    corpus_bytes: bytes | None = None,
    corpus_bytes_sha256: str | None = None,
) -> PilotAliases:
    """Load aliases and require an exact corpus-byte match.

    Callers that already read the corpus can pass the same bytes/hash so the
    alias check and parsed corpus cannot come from different file versions.
    """

    path = Path(path)
    if not path.is_file():
        raise ValueError(f"configured pilot alias file does not exist: {path}")
    if (corpus_bytes is None) != (corpus_bytes_sha256 is None):
        raise ValueError("corpus bytes and hash must be supplied together")
    if corpus_bytes is not None:
        actual_hash = hashlib.sha256(corpus_bytes).hexdigest()
        if actual_hash != corpus_bytes_sha256:
            raise ValueError("corpus bytes do not match the supplied hash")
        expected_hash = actual_hash
    else:
        expected_hash = corpus_sha256(corpus_path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        raise ValueError(f"pilot alias file is not valid JSON: {path}") from None
    if not isinstance(payload, dict):
        raise ValueError("pilot alias file must contain a JSON object")
    aliases = PilotAliases.model_validate(payload)
    if aliases.corpus_sha256 != expected_hash:
        raise ValueError(
            f"pilot alias file corpus hash does not match {Path(corpus_path).name}"
        )
    return aliases


def load_aliases_or_none(path: Path | None, corpus_path: Path) -> PilotAliases | None:
    """Return None only for an intentionally unconfigured alias path."""

    if path is None:
        return None
    return load_aliases(path, corpus_path)


def build_alias_payload(
    corpus: ReviewedCorpus,
    raw_phrases: Mapping[str, Sequence[str]],
    corpus_bytes_sha256: str,
    provider_model: str,
    prompt_version: PromptVersion = PROMPT_VERSION,
) -> dict:
    """Normalize, deduplicate and validate raw phrases into a deterministic dict.

    Phrases shared across offenses are discarded before the minimum-count
    check, matching the offline generation contract. Invalid individual
    phrases (empty, overlong or digit-containing) abort the build.
    """

    corpus_offenses = {version.offense for version in corpus.versions}
    if corpus_offenses != set(Offense):
        raise ValueError("corpus must contain exactly the three pilot offenses")

    collected: dict[Offense, Sequence[str]] = {}
    for raw_offense, phrases in raw_phrases.items():
        try:
            offense = Offense(raw_offense)
        except (TypeError, ValueError):
            raise ValueError(
                f"unknown offense in alias phrases: {raw_offense!r}"
            ) from None
        if offense in collected:
            raise ValueError(f"duplicate alias phrase list for {offense.value}")
        if isinstance(phrases, str):
            raise ValueError(f"{offense.value} aliases must be a sequence of strings")
        collected[offense] = phrases

    if set(collected) != set(Offense):
        missing = sorted(offense.value for offense in set(Offense) - set(collected))
        extra = sorted(offense.value for offense in set(collected) - set(Offense))
        detail = []
        if missing:
            detail.append("missing: " + ", ".join(missing))
        if extra:
            detail.append("unexpected: " + ", ".join(extra))
        raise ValueError(
            "alias phrases must cover exactly the three pilot offenses"
            + (f" ({'; '.join(detail)})" if detail else "")
        )

    per_offense: dict[Offense, dict[tuple[str, ...], str]] = {}
    for offense in _sorted_offenses():
        seen: dict[tuple[str, ...], str] = {}
        for raw_phrase in collected[offense]:
            if not isinstance(raw_phrase, str):
                raise ValueError(f"{offense.value} aliases must be strings")
            surface = normalize_surface(raw_phrase)
            if not surface:
                raise ValueError(f"{offense.value} alias must not be empty")
            if len(surface) > MAX_ALIAS_CHARS:
                raise ValueError(
                    f"{offense.value} alias must be at most "
                    f"{MAX_ALIAS_CHARS} characters"
                )
            if any(character.isdigit() for character in surface):
                raise ValueError(f"{offense.value} alias must not contain digits")
            tokens = normalize_search_tokens(surface)
            if not tokens:
                raise ValueError(
                    f"{offense.value} alias must contain a searchable letter"
                )
            seen.setdefault(_search_key(tokens), surface)
        per_offense[offense] = seen

    owners: dict[tuple[str, ...], set[Offense]] = {}
    for offense, phrases in per_offense.items():
        for key in phrases:
            owners.setdefault(key, set()).add(offense)
    shared = {key for key, key_owners in owners.items() if len(key_owners) > 1}
    if shared:
        for phrases in per_offense.values():
            for key in shared:
                phrases.pop(key, None)

    short = [
        offense.value
        for offense, phrases in per_offense.items()
        if len(phrases) < MIN_ALIASES_PER_OFFENSE
    ]
    if short:
        raise ValueError(
            "fewer than "
            f"{MIN_ALIASES_PER_OFFENSE} aliases survive for: {', '.join(sorted(short))}"
        )

    aliases = {
        offense.value: [
            phrase
            for phrase in sorted(
                per_offense[offense].values(),
                key=lambda item: (normalize_search_tokens(item), item),
            )
        ]
        for offense in _sorted_offenses()
    }
    payload = {
        "aliases": aliases,
        "corpus_sha256": corpus_bytes_sha256,
        "provider_model": provider_model,
        "prompt_version": prompt_version,
    }
    validated = PilotAliases.model_validate(payload)
    return {
        "aliases": {
            offense.value: list(validated.aliases[offense])
            for offense in _sorted_offenses()
        },
        "corpus_sha256": validated.corpus_sha256,
        "provider_model": validated.provider_model,
        "prompt_version": validated.prompt_version,
    }


def serialize_alias_payload(payload: Mapping[str, Any]) -> str:
    """Serialize aliases deterministically with a trailing newline."""

    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def write_alias_payload(path: Path, payload: Mapping[str, Any]) -> None:
    """Write a deterministic alias payload, creating the parent directory."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialize_alias_payload(payload), encoding="utf-8")


def conduct_quotes(corpus: ReviewedCorpus, offense: Offense) -> tuple[str, ...]:
    """Return distinct official conduct excerpts for one offense only."""

    quotes: list[str] = []
    for version in corpus.versions:
        if version.offense is not offense:
            continue
        for citation in version.evidence:
            if citation.kind is CitationKind.CONDUCT and citation.quote not in quotes:
                quotes.append(citation.quote)
    return tuple(quotes)


def build_alias_prompt(corpus: ReviewedCorpus, offense: Offense) -> str:
    """Build a prompt containing only the offense label and conduct excerpts."""

    quotes = conduct_quotes(corpus, offense)
    if not quotes:
        raise ValueError(f"corpus has no conduct evidence for {offense.value}")
    return ALIAS_PROMPT_TEMPLATE.format(
        prompt_version=PROMPT_VERSION,
        offense=offense.value,
        quotes="\n".join(f"- {quote}" for quote in quotes),
        count=ALIASES_PER_OFFENSE,
        max_chars=MAX_ALIAS_CHARS,
    )


def parse_alias_response(response: object) -> list[str]:
    """Parse a model response as exactly one JSON array of strings."""

    content = getattr(response, "content", None)
    if not isinstance(content, str):
        raise ValueError("alias model response must contain text content")
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        raise ValueError(
            "alias model response must be exactly one JSON array of strings"
        ) from None
    if not isinstance(payload, list) or any(
        not isinstance(phrase, str) for phrase in payload
    ):
        raise ValueError(
            "alias model response must be exactly one JSON array of strings"
        )
    return payload


def generate_aliases(
    corpus_path: Path,
    output_path: Path,
    *,
    llm_factory: Callable[..., Any] = create_chat_llm,
) -> dict:
    """Generate, validate and write aliases using an injectable chat factory."""

    corpus_path = Path(corpus_path)
    output_path = Path(output_path)
    corpus = load_corpus(corpus_path)
    corpus_hash = corpus_sha256(corpus_path)
    config = LLMConfig.from_env(None)
    provider_model = f"{config.provider}:{config.model}"
    llm = llm_factory(provider=None, temperature=0, max_tokens=ALIAS_MAX_TOKENS)

    raw_phrases: dict[str, list[str]] = {}
    for offense in _sorted_offenses():
        response = llm.invoke(build_alias_prompt(corpus, offense))
        raw_phrases[offense.value] = parse_alias_response(response)

    payload = build_alias_payload(
        corpus,
        raw_phrases,
        corpus_hash,
        provider_model,
    )
    write_alias_payload(output_path, payload)
    return payload
