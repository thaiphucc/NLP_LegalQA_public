"""Focused tests for offline pilot alias generation and validation.

No test calls a real model or writes ``data/pilot/aliases.json``. All model
transports are replaced with deterministic fakes.
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from legal_scraper.pilot_aliases import (
    ALIAS_MAX_TOKENS,
    MAX_ALIAS_CHARS,
    MIN_ALIASES_PER_OFFENSE,
    PROMPT_VERSION,
    PilotAliases,
    build_alias_payload,
    build_alias_prompt,
    conduct_quotes,
    corpus_sha256,
    generate_aliases,
    load_aliases,
    load_aliases_or_none,
    normalize_search_tokens,
    normalize_surface,
    parse_alias_response,
    serialize_alias_payload,
    write_alias_payload,
)
from legal_scraper.pilot_data import Offense, load_corpus
from scripts.build_pilot_aliases import main as build_aliases_main


REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS_PATH = REPO_ROOT / "data" / "pilot" / "corpus.json"

PHRASES = {
    "red_light": [
        "vuot den do",
        "chay den do",
        "khong chap hanh den",
        "bo qua tin hieu",
        "den giao thong",
    ],
    "rider_helmet": [
        "khong doi mu",
        "quen mu bao hiem",
        "mu khong quai",
        "doi mu bao hiem",
        "khong cai quai",
    ],
    "wrong_lane": [
        "di sai lan",
        "lan khong dung",
        "chay nguoc chieu",
        "sai phan duong",
        "vuot dai phan cach",
    ],
}


def _raw(count: int = 5) -> dict[str, list[str]]:
    return {offense: list(phrases[:count]) for offense, phrases in PHRASES.items()}


def _payload(raw_phrases=None, corpus_path: Path = CORPUS_PATH) -> dict:
    corpus = load_corpus(corpus_path)
    return build_alias_payload(
        corpus,
        raw_phrases if raw_phrases is not None else _raw(),
        corpus_sha256(corpus_path),
        "local:test-model",
    )


def test_normalize_surface_nfc_strip_casefold() -> None:
    decomposed = unicodedata.normalize("NFD", "  KHÔNG ĐỘI MŨ  ")
    assert normalize_surface(decomposed) == "không đội mũ"


def test_normalize_search_tokens_strips_accents_and_keeps_alphanumerics() -> None:
    assert normalize_search_tokens("  KHÔNG đội mũ! ") == ("khong", "doi", "mu")
    assert normalize_search_tokens("ĐƯỜNG bộ 2025") == ("duong", "bo", "2025")


def test_aliases_deduplicate_by_normalized_search_tokens() -> None:
    raw = _raw()
    raw["rider_helmet"].append("Không đội mũ")
    raw["rider_helmet"].append("  KHONG DOI MU  ")

    payload = _payload(raw)

    assert len(payload["aliases"]["rider_helmet"]) == 5
    assert payload["aliases"]["rider_helmet"].count("khong doi mu") == 1
    assert "không đội mũ" not in payload["aliases"]["rider_helmet"]


@pytest.mark.parametrize(
    "bad_phrase",
    ["", "   ", "a" * (MAX_ALIAS_CHARS + 1), "vuot den do 2025"],
)
def test_build_rejects_empty_overlong_or_digit_phrases(bad_phrase: str) -> None:
    raw = _raw()
    raw["red_light"][0] = bad_phrase
    with pytest.raises(ValueError):
        _payload(raw)


def test_cross_offense_shared_phrase_is_discarded_before_minimum_check() -> None:
    raw = _raw(4)
    for phrases in raw.values():
        phrases.append("pham luat giao thong")

    payload = _payload(raw)

    assert all(
        len(phrases) == MIN_ALIASES_PER_OFFENSE
        for phrases in payload["aliases"].values()
    )
    for phrases in payload["aliases"].values():
        assert "pham luat giao thong" not in phrases


def test_shared_phrase_can_leave_too_few_aliases_and_aborts() -> None:
    raw = _raw(3)
    for phrases in raw.values():
        phrases.append("pham luat giao thong")

    with pytest.raises(ValueError, match="fewer than 4 aliases survive"):
        _payload(raw)


def test_payload_contains_sorted_keys_phrases_and_metadata() -> None:
    corpus_hash = corpus_sha256(CORPUS_PATH)
    payload = _payload()

    assert list(payload["aliases"]) == ["red_light", "rider_helmet", "wrong_lane"]
    for phrases in payload["aliases"].values():
        assert len(phrases) == 5
        assert phrases == sorted(
            phrases,
            key=lambda item: (normalize_search_tokens(item), item),
        )
    assert payload["corpus_sha256"] == corpus_hash
    assert payload["provider_model"] == "local:test-model"
    assert payload["prompt_version"] == PROMPT_VERSION

    text = serialize_alias_payload(payload)
    assert text.endswith("\n")
    assert json.loads(text) == payload
    assert text == serialize_alias_payload(json.loads(text))


def test_payload_requires_exact_offense_coverage() -> None:
    raw = _raw()
    del raw["wrong_lane"]
    with pytest.raises(ValueError, match="exactly the three pilot offenses"):
        _payload(raw)

    raw = _raw()
    raw["unknown"] = ["mot hai ba bon"]
    with pytest.raises(ValueError, match="unknown offense"):
        _payload(raw)


def test_pilot_aliases_rejects_extra_model_or_evidence_fields() -> None:
    payload = _payload()
    payload["evidence"] = [{"quote": "official text"}]
    with pytest.raises(ValidationError):
        PilotAliases.model_validate(payload)

    payload = _payload()
    payload["aliases"]["red_light"].append("pham luat giao thong")
    payload["aliases"]["rider_helmet"][0] = "pham luat giao thong"
    with pytest.raises(ValidationError, match="share a normalized"):
        PilotAliases.model_validate(payload)


def test_load_aliases_accepts_exact_corpus_bytes(tmp_path: Path) -> None:
    alias_path = tmp_path / "aliases.json"
    write_alias_payload(alias_path, _payload())

    loaded = load_aliases(alias_path, CORPUS_PATH)

    assert loaded.provider_model == "local:test-model"
    assert loaded.prompt_version == PROMPT_VERSION
    assert loaded.corpus_sha256 == corpus_sha256(CORPUS_PATH)


def test_load_aliases_missing_configured_path_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        load_aliases(tmp_path / "absent.json", CORPUS_PATH)


def test_load_aliases_rejects_semantically_same_reformatted_corpus(
    tmp_path: Path,
) -> None:
    reformatted = tmp_path / "corpus.json"
    reformatted.write_bytes(CORPUS_PATH.read_bytes() + b"\n")
    alias_path = tmp_path / "aliases.json"
    write_alias_payload(alias_path, _payload(corpus_path=CORPUS_PATH))

    with pytest.raises(ValueError, match="corpus hash does not match"):
        load_aliases(alias_path, reformatted)


def test_load_aliases_uses_supplied_corpus_byte_snapshot(tmp_path: Path) -> None:
    corpus_bytes = CORPUS_PATH.read_bytes()
    corpus_hash = corpus_sha256(CORPUS_PATH)
    alias_path = tmp_path / "aliases.json"
    write_alias_payload(alias_path, _payload())

    loaded = load_aliases(
        alias_path,
        tmp_path / "missing.json",
        corpus_bytes=corpus_bytes,
        corpus_bytes_sha256=corpus_hash,
    )

    assert loaded.corpus_sha256 == corpus_hash


def test_load_aliases_rejects_mismatched_supplied_corpus_bytes(tmp_path: Path) -> None:
    corpus_bytes = CORPUS_PATH.read_bytes() + b"\n"
    alias_path = tmp_path / "aliases.json"
    write_alias_payload(alias_path, _payload())

    with pytest.raises(ValueError, match="supplied hash"):
        load_aliases(
            alias_path,
            CORPUS_PATH,
            corpus_bytes=corpus_bytes,
            corpus_bytes_sha256=corpus_sha256(CORPUS_PATH),
        )


def test_none_alias_path_disables_enrichment(tmp_path: Path) -> None:
    assert load_aliases_or_none(None, CORPUS_PATH) is None
    assert load_aliases_or_none(None, tmp_path / "absent-corpus.json") is None


class _FakeLLM:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def invoke(self, prompt: str) -> SimpleNamespace:
        self.prompts.append(prompt)
        offense = next(
            offense
            for offense in Offense
            if f"Offense label: {offense.value}\n" in prompt
        )
        return SimpleNamespace(
            content=json.dumps(PHRASES[offense.value], ensure_ascii=False)
        )


def _configure_fake_env(monkeypatch: pytest.MonkeyPatch) -> str:
    secret = "sk-sentinel-never-in-prompts"
    monkeypatch.setenv("LLM_PROVIDER", "local")
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("LLM_MODEL", "fake-local-model")
    monkeypatch.setenv("LLM_API_KEY", secret)
    return secret


def test_generate_aliases_uses_only_conduct_quotes_and_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = _configure_fake_env(monkeypatch)
    fake = _FakeLLM()
    factory_calls: list[dict] = []

    def factory(**kwargs):
        factory_calls.append(kwargs)
        return fake

    output = tmp_path / "aliases.json"
    payload = generate_aliases(CORPUS_PATH, output, llm_factory=factory)

    assert factory_calls == [
        {"provider": None, "temperature": 0, "max_tokens": ALIAS_MAX_TOKENS}
    ]
    assert len(fake.prompts) == len(Offense)
    corpus = load_corpus(CORPUS_PATH)
    amount_quotes = {
        citation.quote
        for version in corpus.versions
        for citation in version.evidence
        if citation.kind.value == "amount"
    }
    for prompt in fake.prompts:
        offense = next(
            offense
            for offense in Offense
            if f"Offense label: {offense.value}\n" in prompt
        )
        assert f"Prompt version: {PROMPT_VERSION}" in prompt
        excerpt_block = prompt.split("Official conduct excerpt(s):\n", 1)[1].split(
            "\n\nReturn exactly", 1
        )[0]
        assert excerpt_block == "\n".join(
            f"- {quote}" for quote in conduct_quotes(corpus, offense)
        )
        assert build_alias_prompt(corpus, offense) == prompt
        for amount_quote in amount_quotes:
            assert amount_quote not in prompt
        for version in corpus.versions:
            for citation in version.evidence:
                assert citation.document_number not in prompt
                assert citation.locator not in prompt
                assert citation.source_url not in prompt
        assert "đồng" not in prompt
        assert secret not in prompt
        assert "127.0.0.1" not in prompt
        assert "fake-local-model" not in prompt
        lowered = prompt.casefold()
        assert "holdout" not in lowered
        assert "synthetic" not in lowered
        assert "expected" not in lowered
        assert "question" not in lowered

    assert output.is_file()
    assert json.loads(output.read_text(encoding="utf-8")) == payload
    assert payload["corpus_sha256"] == corpus_sha256(CORPUS_PATH)
    assert payload["provider_model"] == "local:fake-local-model"


def test_generate_aliases_aborts_on_malformed_model_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_fake_env(monkeypatch)

    class BadLLM:
        def invoke(self, prompt: str) -> SimpleNamespace:
            return SimpleNamespace(content="```json\n[]\n```")

    output = tmp_path / "aliases.json"
    with pytest.raises(ValueError, match="exactly one JSON array"):
        generate_aliases(CORPUS_PATH, output, llm_factory=lambda **kwargs: BadLLM())
    assert not output.exists()


def test_parse_alias_response_requires_array_of_strings() -> None:
    assert parse_alias_response(SimpleNamespace(content='["mot", "hai"]')) == [
        "mot",
        "hai",
    ]
    for content in ('{"phrases": []}', '["mot", 2]', "not json", "[1]"):
        with pytest.raises(ValueError):
            parse_alias_response(SimpleNamespace(content=content))
    with pytest.raises(ValueError):
        parse_alias_response(SimpleNamespace(content=None))


def test_cli_failure_prints_error_class_and_stage_without_exception_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    marker = "provider response body sk-sentinel-prompt-text"

    def fail(*args, **kwargs):
        raise RuntimeError(marker)

    monkeypatch.setattr("scripts.build_pilot_aliases.generate_aliases", fail)

    exit_code = build_aliases_main(
        [
            "--corpus",
            str(CORPUS_PATH),
            "--output",
            str(tmp_path / "aliases.json"),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "RuntimeError" in captured.err
    assert "stage=generation" in captured.err
    assert marker not in captured.out
    assert marker not in captured.err
    assert "sk-sentinel" not in captured.out
    assert "sk-sentinel" not in captured.err
    assert not (tmp_path / "aliases.json").exists()
