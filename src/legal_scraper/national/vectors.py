"""Structural chunking, cached embeddings, and hybrid ranking support."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from legal_scraper.national.source import NationalError
from legal_scraper.national.store import NationalStore


logger = logging.getLogger(__name__)

VECTOR_MODEL_NAME = "bkai-foundation-models/vietnamese-bi-encoder"
VECTOR_MODEL_VERSION = "main"
VECTOR_PREPROCESSING = "vi-pyvi-tokenize-v1"
VECTOR_DIMENSIONS = 768
VECTOR_INDEX_NAME = "national_passage_embedding"
CHUNKING_VERSION = "structural-line-sentence-v1"
DEFAULT_MAX_CHUNK_CHARS = 1200
_INDEX_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_CHUNKING_SIGNATURE_RE = re.compile(r"^(?P<version>.*?):max=(?P<max>\d+)$")


class VectorIndexError(NationalError):
    """Vector indexing, embedding, or retrieval precondition failed."""


class VectorIndexNotReadyError(VectorIndexError):
    """Hybrid mode was requested without a ready local model or vector index."""


@dataclass(frozen=True)
class EmbeddingSpec:
    model_name: str = VECTOR_MODEL_NAME
    model_version: str = VECTOR_MODEL_VERSION
    preprocessing: str = VECTOR_PREPROCESSING
    dimensions: int = VECTOR_DIMENSIONS
    index_name: str = VECTOR_INDEX_NAME
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS
    chunking_version: str = CHUNKING_VERSION

    def __post_init__(self) -> None:
        for field_name in (
            "model_name",
            "model_version",
            "preprocessing",
            "index_name",
            "chunking_version",
        ):
            if not str(getattr(self, field_name) or "").strip():
                raise ValueError(f"{field_name} must be non-empty")
        if int(self.dimensions) < 1:
            raise ValueError("dimensions must be >= 1")
        if int(self.max_chunk_chars) < 32:
            raise ValueError("max_chunk_chars must be >= 32")
        if not _INDEX_NAME_RE.match(self.index_name):
            raise ValueError("index_name must be a safe Neo4j identifier")

    @property
    def chunking_signature(self) -> str:
        return f"{self.chunking_version}:max={int(self.max_chunk_chars)}"

    def index_metadata(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "preprocessing": self.preprocessing,
            "dimensions": int(self.dimensions),
            "index_name": self.index_name,
            "chunking_version": self.chunking_signature,
        }


class EmbeddingProvider(Protocol):
    spec: EmbeddingSpec

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


@dataclass(frozen=True)
class PassageChunkDraft:
    chunk_id: str
    vector_key: str
    passage_id: str
    revision_id: str
    document_id: str | None
    chunk_index: int
    structural_path: str
    start_offset: int
    end_offset: int
    text: str
    input_hash: str


@dataclass(frozen=True)
class VectorIndexReport:
    snapshot_id: str
    mode: str
    model_name: str | None = None
    model_version: str | None = None
    preprocessing: str | None = None
    dimensions: int | None = None
    index_name: str | None = None
    chunking_version: str | None = None
    revisions: int = 0
    passages_considered: int = 0
    passages_embedded: int = 0
    skipped_parent_passages: int = 0
    chunks_total: int = 0
    chunks_inserted: int = 0
    computed_vectors: int = 0
    reused_vectors: int = 0
    unique_vector_keys: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "mode": self.mode,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "preprocessing": self.preprocessing,
            "dimensions": self.dimensions,
            "index_name": self.index_name,
            "chunking_version": self.chunking_version,
            "revisions": self.revisions,
            "passages_considered": self.passages_considered,
            "passages_embedded": self.passages_embedded,
            "skipped_parent_passages": self.skipped_parent_passages,
            "chunks_total": self.chunks_total,
            "chunks_inserted": self.chunks_inserted,
            "computed_vectors": self.computed_vectors,
            "reused_vectors": self.reused_vectors,
            "unique_vector_keys": self.unique_vector_keys,
        }


def embedding_spec_from_env() -> EmbeddingSpec:
    def _int(name: str, default: int) -> int:
        raw = os.environ.get(name)
        if raw is None or not raw.strip():
            return default
        return int(raw)

    return EmbeddingSpec(
        model_name=os.environ.get("NATIONAL_VECTOR_MODEL", VECTOR_MODEL_NAME),
        model_version=os.environ.get("NATIONAL_VECTOR_MODEL_VERSION", VECTOR_MODEL_VERSION),
        preprocessing=os.environ.get("NATIONAL_VECTOR_PREPROCESSING", VECTOR_PREPROCESSING),
        dimensions=_int("NATIONAL_VECTOR_DIMENSIONS", VECTOR_DIMENSIONS),
        index_name=os.environ.get("NATIONAL_VECTOR_INDEX_NAME", VECTOR_INDEX_NAME),
        max_chunk_chars=_int("NATIONAL_VECTOR_MAX_CHUNK_CHARS", DEFAULT_MAX_CHUNK_CHARS),
    )


def embedding_spec_from_index_record(record: Mapping[str, Any]) -> EmbeddingSpec:
    signature = str(record.get("chunking_version") or "")
    match = _CHUNKING_SIGNATURE_RE.match(signature)
    version = match.group("version") if match else signature or CHUNKING_VERSION
    max_chars = (
        int(match.group("max"))
        if match
        else int(os.environ.get("NATIONAL_VECTOR_MAX_CHUNK_CHARS", DEFAULT_MAX_CHUNK_CHARS))
    )
    return EmbeddingSpec(
        model_name=str(record.get("model_name") or VECTOR_MODEL_NAME),
        model_version=str(record.get("model_version") or VECTOR_MODEL_VERSION),
        preprocessing=str(record.get("preprocessing") or VECTOR_PREPROCESSING),
        dimensions=int(record.get("dimensions") or VECTOR_DIMENSIONS),
        index_name=str(record.get("index_name") or VECTOR_INDEX_NAME),
        max_chunk_chars=max_chars,
        chunking_version=version,
    )


def _is_mutable_model_version(version: str) -> bool:
    cleaned = str(version or "").strip().casefold()
    if cleaned in {"", "main", "master", "latest", "head"}:
        return True
    if "@" in cleaned:
        return cleaned.rsplit("@", 1)[1] in {"", "main", "master", "latest", "head"}
    return False


def _resolve_local_model(
    spec: EmbeddingSpec,
    model_path: str | Path | None,
) -> tuple[Path, str]:
    explicit = model_path or os.environ.get("NATIONAL_VECTOR_MODEL_PATH")
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_dir():
            raise VectorIndexNotReadyError(
                f"local embedding model directory is missing: {path}"
            )
        if not (path / "config.json").is_file():
            raise VectorIndexNotReadyError(
                f"local embedding model directory lacks config.json: {path}"
            )
        if _is_mutable_model_version(spec.model_version):
            raise VectorIndexNotReadyError(
                "local embedding model directory requires an explicit immutable model_version"
            )
        return path, spec.model_version
    hf_hub_cache = os.environ.get("HUGGINGFACE_HUB_CACHE")
    if hf_hub_cache:
        hub = Path(hf_hub_cache).expanduser()
    else:
        hf_home = os.environ.get("HF_HOME")
        base = Path(hf_home).expanduser() if hf_home else Path.home() / ".cache" / "huggingface"
        hub = base / "hub"
    model_dir = hub / ("models--" + spec.model_name.replace("/", "--"))
    snapshots = model_dir / "snapshots"
    if not snapshots.is_dir():
        raise VectorIndexNotReadyError(
            f"local embedding model is not cached: {spec.model_name} ({spec.model_version})"
        )
    snapshot = None
    ref_name = "main" if _is_mutable_model_version(spec.model_version) else spec.model_version
    ref_file = model_dir / "refs" / ref_name
    if ref_file.is_file():
        candidate = snapshots / ref_file.read_text(encoding="utf-8").strip()
        if candidate.is_dir():
            snapshot = candidate
    if (
        snapshot is None
        and not _is_mutable_model_version(spec.model_version)
        and (snapshots / spec.model_version).is_dir()
    ):
        snapshot = snapshots / spec.model_version
    if snapshot is None:
        candidates = [item for item in snapshots.iterdir() if item.is_dir()]
        if len(candidates) == 1:
            snapshot = candidates[0]
    if snapshot is None or not (snapshot / "config.json").is_file():
        raise VectorIndexNotReadyError(
            f"local embedding model snapshot is missing: {spec.model_name} ({spec.model_version})"
        )
    if _is_mutable_model_version(spec.model_version):
        if not re.fullmatch(r"[0-9a-fA-F]{40}", snapshot.name):
            raise VectorIndexNotReadyError(
                "cached embedding model snapshot has no immutable revision hash; "
                "set an explicit model_version"
            )
        resolved_version = snapshot.name.casefold()
    else:
        resolved_version = spec.model_version
    return snapshot, resolved_version


def _validate_vector(vector: Sequence[float], dimensions: int) -> list[float]:
    values = [float(item) for item in vector]
    if len(values) != int(dimensions):
        raise VectorIndexError(
            f"embedding dimension mismatch: expected {dimensions}, got {len(values)}"
        )
    if any(not math.isfinite(item) for item in values):
        raise VectorIndexError("embedding contains non-finite values")
    return values


class LocalVietnameseEmbeddingProvider:
    """Local-only wrapper around the legacy VietnameseEmbeddings class."""

    def __init__(self, spec: EmbeddingSpec, model_path: str | Path | None = None) -> None:
        resolved_path, resolved_version = _resolve_local_model(spec, model_path)
        self.spec = replace(spec, model_version=resolved_version)
        self.model_path = resolved_path
        self._embeddings: Any = None

    def _load(self) -> Any:
        if self._embeddings is None:
            try:
                from legal_scraper.embedder import VietnameseEmbeddings

                self._embeddings = VietnameseEmbeddings(
                    model_name=str(self.model_path),
                    model_kwargs={"device": "cpu", "local_files_only": True},
                    encode_kwargs={"normalize_embeddings": True},
                )
            except Exception as exc:
                logger.warning(
                    "national_embedding_model_load_failed",
                    extra={"error_type": type(exc).__name__},
                )
                raise VectorIndexNotReadyError(
                    f"cannot load local embedding model at {self.model_path}"
                ) from exc
        return self._embeddings

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        raw = self._load().embed_documents(list(texts))
        return [_validate_vector(item, self.spec.dimensions) for item in raw]

    def embed_query(self, text: str) -> list[float]:
        raw = self._load().embed_query(text)
        return _validate_vector(raw, self.spec.dimensions)


def resolve_local_embedding_spec(
    spec: EmbeddingSpec | None = None,
    *,
    model_path: str | Path | None = None,
) -> EmbeddingSpec:
    """Resolve the configured local model path/revision without loading weights."""
    effective_spec = spec or embedding_spec_from_env()
    _, resolved_version = _resolve_local_model(effective_spec, model_path)
    return replace(effective_spec, model_version=resolved_version)


def create_local_embedding_provider(
    spec: EmbeddingSpec | None = None,
    *,
    model_path: str | Path | None = None,
) -> LocalVietnameseEmbeddingProvider:
    effective_spec = spec or embedding_spec_from_env()
    return LocalVietnameseEmbeddingProvider(effective_spec, model_path=model_path)


def normalize_passage_text(text: str) -> str:
    return str(text or "").replace("\r\n", "\n").replace("\r", "\n")


def _trim_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _split_sentences(text: str, start: int, end: int) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    cursor = start
    for match in re.finditer(r"(?<=[.!?;:])\s+", text[start:end]):
        segment_end = start + match.start()
        trimmed = _trim_bounds(text, cursor, segment_end)
        if trimmed[1] > trimmed[0]:
            spans.append(trimmed)
        cursor = start + match.end()
    trimmed = _trim_bounds(text, cursor, end)
    if trimmed[1] > trimmed[0]:
        spans.append(trimmed)
    if not spans:
        trimmed = _trim_bounds(text, start, end)
        if trimmed[1] > trimmed[0]:
            spans.append(trimmed)
    return spans


def _split_long_segment(
    text: str,
    start: int,
    end: int,
    max_chars: int,
) -> list[tuple[int, int]]:
    result: list[tuple[int, int]] = []
    for sentence_start, sentence_end in _split_sentences(text, start, end):
        if sentence_end - sentence_start <= max_chars:
            result.append((sentence_start, sentence_end))
            continue
        cursor = sentence_start
        while cursor < sentence_end:
            limit = min(cursor + max_chars, sentence_end)
            if limit < sentence_end:
                space = text.rfind(" ", cursor + max_chars // 2, limit)
                if space > cursor:
                    limit = space
            trimmed = _trim_bounds(text, cursor, limit)
            if trimmed[1] > trimmed[0]:
                result.append(trimmed)
            cursor = max(limit, cursor + 1)
    return result


def _group_segments(
    text: str,
    segments: Sequence[tuple[int, int]],
    max_chars: int,
) -> list[tuple[int, int, str]]:
    chunks: list[tuple[int, int, str]] = []
    current_start: int | None = None
    current_end: int | None = None
    for start, end in segments:
        if current_start is None:
            current_start, current_end = start, end
            continue
        if end - current_start <= max_chars:
            current_end = end
            continue
        if current_end is not None:
            chunks.append((current_start, current_end, text[current_start:current_end]))
        current_start, current_end = start, end
    if current_start is not None and current_end is not None:
        chunks.append((current_start, current_end, text[current_start:current_end]))
    return chunks


def structural_chunks(text: str, *, max_chars: int = DEFAULT_MAX_CHUNK_CHARS) -> list[tuple[int, int, str]]:
    """Split a passage on structural line boundaries, then sentences, preserving offsets."""
    if max_chars < 32:
        raise ValueError("max_chars must be >= 32")
    normalized = normalize_passage_text(text)
    if not normalized.strip():
        return []
    segments: list[tuple[int, int]] = []
    offset = 0
    for line in normalized.splitlines(keepends=True):
        start = offset
        end = offset + len(line)
        offset = end
        trimmed = _trim_bounds(normalized, start, end)
        if trimmed[1] <= trimmed[0]:
            continue
        if trimmed[1] - trimmed[0] <= max_chars:
            segments.append(trimmed)
        else:
            segments.extend(_split_long_segment(normalized, trimmed[0], trimmed[1], max_chars))
    if not segments and normalized.strip():
        trimmed = _trim_bounds(normalized, 0, len(normalized))
        segments.extend(_split_long_segment(normalized, trimmed[0], trimmed[1], max_chars))
    return _group_segments(normalized, segments, max_chars)


def input_hash_for(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def vector_key_for(input_hash: str, spec: EmbeddingSpec) -> str:
    payload = {
        "input_hash": input_hash,
        "model_name": spec.model_name,
        "preprocessing": spec.preprocessing,
        "model_version": spec.model_version,
        "dimensions": int(spec.dimensions),
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _chunk_id(
    passage_id: str,
    chunk_index: int,
    input_hash: str,
    vector_key: str,
) -> str:
    raw = f"{passage_id}|{chunk_index}|{input_hash}|{vector_key}".encode("utf-8")
    return "vch_" + hashlib.sha256(raw).hexdigest()[:24]


def _drafts_for_segment(
    *,
    passage_id: str,
    revision_id: str,
    document_id: str | None,
    structural_path: str,
    base_start: int,
    segment_text: str,
    start_index: int,
    spec: EmbeddingSpec,
) -> list[PassageChunkDraft]:
    drafts: list[PassageChunkDraft] = []
    for offset, (start, end, chunk_text) in enumerate(
        structural_chunks(segment_text, max_chars=spec.max_chunk_chars)
    ):
        index = start_index + offset
        digest = input_hash_for(chunk_text)
        key = vector_key_for(digest, spec)
        drafts.append(
            PassageChunkDraft(
                chunk_id=_chunk_id(passage_id, index, digest, key),
                vector_key=key,
                passage_id=passage_id,
                revision_id=revision_id,
                document_id=document_id,
                chunk_index=index,
                structural_path=structural_path,
                start_offset=base_start + start,
                end_offset=base_start + end,
                text=chunk_text,
                input_hash=digest,
            )
        )
    return drafts


def chunk_passage(passage: Mapping[str, Any], *, spec: EmbeddingSpec) -> list[PassageChunkDraft]:
    text = normalize_passage_text(str(passage.get("text") or ""))
    passage_id = str(passage.get("span_id") or passage.get("passage_id") or "")
    revision_id = str(passage.get("revision_id") or "")
    document_id = passage.get("document_id")
    structural_path = str(passage.get("structural_path") or "")
    return _drafts_for_segment(
        passage_id=passage_id,
        revision_id=revision_id,
        document_id=str(document_id) if document_id else None,
        structural_path=structural_path,
        base_start=0,
        segment_text=text,
        start_index=0,
        spec=spec,
    )


def _gap_intervals(
    text: str,
    child_intervals: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    length = len(text)
    merged: list[tuple[int, int]] = []
    for start, end in sorted(
        (max(0, start), min(length, end))
        for start, end in child_intervals
        if end > start
    ):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    gaps: list[tuple[int, int]] = []
    cursor = 0
    for start, end in merged:
        if start > cursor:
            trimmed = _trim_bounds(text, cursor, start)
            if trimmed[1] > trimmed[0]:
                gaps.append(trimmed)
        cursor = max(cursor, end)
    if cursor < length:
        trimmed = _trim_bounds(text, cursor, length)
        if trimmed[1] > trimmed[0]:
            gaps.append(trimmed)
    return gaps


def embedding_chunks_for_spans(
    spans: Sequence[Mapping[str, Any]],
    *,
    revision_id: str,
    spec: EmbeddingSpec,
) -> tuple[list[PassageChunkDraft], int, int]:
    """Chunk leaf bodies plus non-overlapping parent-only context intervals.

    Parent spans are never embedded wholesale alongside their children, but their
    headings, amendment lead-ins, and other parent-only text remain searchable via
    gap intervals mapped to the parent span and offsets.
    """
    span_map = {
        str(span.get("span_id")): span
        for span in spans
        if span.get("span_id")
    }
    children_by_parent: dict[str, list[Mapping[str, Any]]] = {}
    for span in spans:
        parent_id = span.get("parent_span_id")
        if parent_id and str(parent_id) in span_map:
            children_by_parent.setdefault(str(parent_id), []).append(span)
    drafts: list[PassageChunkDraft] = []
    passages_embedded = 0
    skipped_parents = 0
    for span in spans:
        span_id = str(span.get("span_id") or "")
        text = normalize_passage_text(str(span.get("text") or ""))
        if not span_id or not text.strip():
            continue
        children = children_by_parent.get(span_id, [])
        intervals: list[tuple[int, int]]
        if children:
            skipped_parents += 1
            parent_start = int(span.get("start_offset") or 0)
            parent_end = int(span.get("end_offset") or (parent_start + len(text)))
            child_intervals: list[tuple[int, int]] = []
            for child in children:
                child_start = int(child.get("start_offset") or parent_start)
                child_end = int(child.get("end_offset") or parent_end)
                relative_start = max(0, min(len(text), child_start - parent_start))
                relative_end = max(0, min(len(text), child_end - parent_start))
                if relative_end > relative_start:
                    child_intervals.append((relative_start, relative_end))
            intervals = (
                _gap_intervals(text, child_intervals)
                if child_intervals
                else [(0, len(text))]
            )
        else:
            intervals = [(0, len(text))]
        passage_id = span_id
        document_id = span.get("document_id")
        structural_path = str(span.get("structural_path") or "")
        chunks: list[PassageChunkDraft] = []
        next_index = 0
        for start, end in intervals:
            segment_text = text[start:end]
            if not segment_text.strip():
                continue
            segment_chunks = _drafts_for_segment(
                passage_id=passage_id,
                revision_id=revision_id,
                document_id=str(document_id) if document_id else None,
                structural_path=structural_path,
                base_start=start,
                segment_text=segment_text,
                start_index=next_index,
                spec=spec,
            )
            chunks.extend(segment_chunks)
            next_index += len(segment_chunks)
        if chunks:
            passages_embedded += 1
            drafts.extend(chunks)
    return drafts, passages_embedded, skipped_parents


def select_embedding_spans(
    spans: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Select leaf spans only so parent articles and child clauses are not embedded twice."""
    span_ids = {str(span.get("span_id")) for span in spans if span.get("span_id")}
    parent_ids = {
        str(span.get("parent_span_id"))
        for span in spans
        if span.get("parent_span_id") and str(span.get("parent_span_id")) in span_ids
    }
    eligible: list[dict[str, Any]] = []
    skipped = 0
    for span in spans:
        if not str(span.get("text") or "").strip():
            continue
        if str(span.get("span_id")) in parent_ids:
            skipped += 1
            continue
        eligible.append(dict(span))
    return eligible, skipped


def build_vector_index(
    store: NationalStore,
    snapshot_id: str,
    *,
    mode: str,
    spec: EmbeddingSpec | None = None,
    provider: EmbeddingProvider | None = None,
    model_path: str | Path | None = None,
    now: Any = None,
) -> VectorIndexReport:
    if mode not in {"fulltext", "hybrid"}:
        raise ValueError("mode must be fulltext or hybrid")
    snapshot = store.get_snapshot(snapshot_id)
    if snapshot is None:
        raise KeyError(f"unknown snapshot: {snapshot_id}")
    if mode == "fulltext":
        return VectorIndexReport(snapshot_id=snapshot_id, mode="fulltext")

    provider_spec = getattr(provider, "spec", None) if provider is not None else None
    effective_spec = spec or provider_spec or embedding_spec_from_env()
    if provider_spec is not None and provider_spec != effective_spec:
        raise VectorIndexError("embedding provider spec does not match requested spec")
    if provider is None:
        provider = create_local_embedding_provider(effective_spec, model_path=model_path)
        effective_spec = provider.spec

    revision_ids = store.list_snapshot_revisions(snapshot_id)
    if not revision_ids:
        raise VectorIndexNotReadyError(f"snapshot has no revisions: {snapshot_id}")

    drafts: list[PassageChunkDraft] = []
    passages_considered = 0
    passages_embedded = 0
    skipped_parents = 0
    for revision_id in revision_ids:
        spans = store.list_spans(revision_id)
        passages_considered += len(spans)
        chunks, embedded, skipped = embedding_chunks_for_spans(
            spans,
            revision_id=revision_id,
            spec=effective_spec,
        )
        skipped_parents += skipped
        passages_embedded += embedded
        drafts.extend(chunks)
    if not drafts:
        raise VectorIndexNotReadyError(
            f"snapshot has no embeddable passages for hybrid mode: {snapshot_id}"
        )

    input_by_key: dict[str, str] = {}
    missing: dict[str, str] = {}
    available_before: set[str] = set()
    for draft in drafts:
        input_by_key.setdefault(draft.vector_key, draft.input_hash)
        if draft.vector_key in available_before or draft.vector_key in missing:
            continue
        if store.get_embedding_vector(draft.vector_key) is not None:
            available_before.add(draft.vector_key)
        else:
            missing[draft.vector_key] = draft.text

    computed_vectors = 0
    if missing:
        keys = list(missing.keys())
        texts = [missing[key] for key in keys]
        vectors = provider.embed_documents(texts)
        if len(vectors) != len(keys):
            raise VectorIndexError(
                f"embedding provider returned {len(vectors)} vectors for {len(keys)} inputs"
            )
        for key, text, raw_vector in zip(keys, texts, vectors):
            validated = _validate_vector(raw_vector, effective_spec.dimensions)
            created = store.save_embedding_vector(
                vector_key=key,
                input_hash=input_by_key[key],
                preprocessing=effective_spec.preprocessing,
                model_version=effective_spec.model_version,
                model_name=effective_spec.model_name,
                dimensions=effective_spec.dimensions,
                vector=validated,
                now=now,
            )
            if created:
                computed_vectors += 1

    reused_vectors = 0
    chunks_inserted = 0
    seen_new: set[str] = set()
    for draft in drafts:
        if draft.vector_key in available_before:
            reused_vectors += 1
        elif draft.vector_key in seen_new:
            reused_vectors += 1
        else:
            seen_new.add(draft.vector_key)
        inserted = store.save_vector_chunk(
            chunk_id=draft.chunk_id,
            vector_key=draft.vector_key,
            passage_id=draft.passage_id,
            revision_id=draft.revision_id,
            document_id=draft.document_id,
            chunk_index=draft.chunk_index,
            structural_path=draft.structural_path,
            start_offset=draft.start_offset,
            end_offset=draft.end_offset,
            text=draft.text,
            input_hash=draft.input_hash,
            chunking_version=effective_spec.chunking_signature,
            now=now,
        )
        if inserted:
            chunks_inserted += 1

    store.save_snapshot_vector_index(
        snapshot_id,
        mode="hybrid",
        model_name=effective_spec.model_name,
        model_version=effective_spec.model_version,
        preprocessing=effective_spec.preprocessing,
        dimensions=effective_spec.dimensions,
        chunking_version=effective_spec.chunking_signature,
        index_name=effective_spec.index_name,
        chunk_count=len(drafts),
        passage_count=passages_embedded,
        now=now,
    )
    store.pin_snapshot_vector_config(
        snapshot_id,
        profile="hybrid",
        index_name=effective_spec.index_name,
        model_name=effective_spec.model_name,
        model_version=effective_spec.model_version,
        preprocessing=effective_spec.preprocessing,
        dimensions=effective_spec.dimensions,
        chunking_version=effective_spec.chunking_signature,
    )
    return VectorIndexReport(
        snapshot_id=snapshot_id,
        mode=mode,
        model_name=effective_spec.model_name,
        model_version=effective_spec.model_version,
        preprocessing=effective_spec.preprocessing,
        dimensions=effective_spec.dimensions,
        index_name=effective_spec.index_name,
        chunking_version=effective_spec.chunking_signature,
        revisions=len(revision_ids),
        passages_considered=passages_considered,
        passages_embedded=passages_embedded,
        skipped_parent_passages=skipped_parents,
        chunks_total=len(drafts),
        chunks_inserted=chunks_inserted,
        computed_vectors=computed_vectors,
        reused_vectors=reused_vectors,
        unique_vector_keys=len({draft.vector_key for draft in drafts}),
    )


def snapshot_embedding_spec(store: NationalStore, snapshot_id: str) -> EmbeddingSpec:
    record = store.get_pinned_snapshot_vector_index(snapshot_id)
    if record is None:
        raise VectorIndexNotReadyError(
            f"hybrid index is not ready for snapshot {snapshot_id}: missing pinned vector metadata"
        )
    return embedding_spec_from_index_record(record)


def snapshot_hybrid_manifest_data(
    store: NationalStore,
    snapshot_id: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    record = store.get_pinned_snapshot_vector_index(snapshot_id)
    if record is None:
        raise VectorIndexNotReadyError(
            f"hybrid index is not ready for snapshot {snapshot_id}: missing pinned vector metadata"
        )
    spec = embedding_spec_from_index_record(record)
    chunks = store.list_vector_chunks_for_snapshot(
        snapshot_id,
        model_name=spec.model_name,
        model_version=spec.model_version,
        preprocessing=spec.preprocessing,
        dimensions=spec.dimensions,
        chunking_version=spec.chunking_signature,
    )
    if not chunks:
        raise VectorIndexNotReadyError(
            f"hybrid index is not ready for snapshot {snapshot_id}: no vector chunks"
        )
    expected_chunk_ids: set[str] = set()
    required_passages: set[str] = set()
    for revision_id in store.list_snapshot_revisions(snapshot_id):
        expected_chunks, _, _ = embedding_chunks_for_spans(
            store.list_spans(revision_id),
            revision_id=revision_id,
            spec=spec,
        )
        expected_chunk_ids.update(chunk.chunk_id for chunk in expected_chunks)
        required_passages.update(chunk.passage_id for chunk in expected_chunks)
    chunks = [chunk for chunk in chunks if str(chunk["chunk_id"]) in expected_chunk_ids]
    covered_chunks = {str(chunk["chunk_id"]) for chunk in chunks}
    missing_chunks = sorted(expected_chunk_ids - covered_chunks)
    if missing_chunks:
        raise VectorIndexNotReadyError(
            f"hybrid index is not ready for snapshot {snapshot_id}: "
            f"{len(missing_chunks)} chunk(s) lack vectors"
        )
    covered_passages = {str(chunk["passage_id"]) for chunk in chunks}
    vector_index = {
        "index_name": spec.index_name,
        "model_name": spec.model_name,
        "model_version": spec.model_version,
        "preprocessing": spec.preprocessing,
        "dimensions": int(spec.dimensions),
        "chunking_version": spec.chunking_signature,
        "chunk_count": len(chunks),
        "passage_count": len(covered_passages),
    }
    return vector_index, chunks


def rrf_fuse_rankings(
    fulltext_results: Sequence[Any],
    vector_results: Sequence[Any],
    *,
    top_k: int | None = None,
) -> list[Any]:
    """Fuse fulltext and vector passage rankings with the legacy RRF implementation."""
    from legal_scraper.retrieval import SearchResult, aggregate_search_results

    def _convert(items: Sequence[Any]) -> list[Any]:
        converted = []
        for item in items:
            converted.append(
                SearchResult(
                    uid=str(item.passage_id),
                    label=str(item.kind or "text"),
                    score=float(item.score or 0.0),
                )
            )
        return converted

    return aggregate_search_results(
        {0: _convert(fulltext_results), 1: _convert(vector_results)},
        strategy="rrf",
        top_k=top_k,
    )
