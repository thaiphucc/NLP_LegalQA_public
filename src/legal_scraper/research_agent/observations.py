"""Bounded, citation-safe rendering of graph observations for model context."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from legal_scraper.research_agent.contracts import (
    AmendmentRelation,
    Candidate,
    Evidence,
    Observation,
)

_TRUNCATED_CODE = "observation_truncated"
_MAX_TITLE_CHARS = 120
_KIND_RANK = {"article": 0, "clause": 1, "point": 2}
_VIETNAMESE_POINT_ORDER = "aăâbcdđeêghiklmnoôơpqrstuưvxy"
_VIETNAMESE_POINT_RANK = {
    letter: index for index, letter in enumerate(_VIETNAMESE_POINT_ORDER)
}
_CONFLICT_RELATION_TERMS = (
    "bãi bỏ",
    "hủy bỏ",
    "thay thế",
    "xung đột",
    "mâu thuẫn",
    "contradiction",
    "repeal",
    "replace",
)


@dataclass(frozen=True)
class RenderedObservation:
    content: str
    evidence: tuple[Evidence, ...]
    relations: tuple[AmendmentRelation, ...]
    refs: frozenset[str]


def _json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _natural_key(value: object) -> tuple[int, int, str]:
    if isinstance(value, bool):
        return (1, 0, str(value).casefold())
    if isinstance(value, int):
        return (0, value, "")
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            return (0, int(text), text)
        return (1, 0, text.casefold())
    if value is None:
        return (2, 0, "")
    return (2, 0, str(value).casefold())


def _point_key(value: object) -> tuple[int, int, str]:
    if not isinstance(value, str):
        return _natural_key(value)
    text = value.strip().casefold()
    rank = _VIETNAMESE_POINT_RANK.get(text)
    if rank is not None:
        return (0, rank, text)
    return (1, 0, text)


def _value_key(kind: str, value: object) -> tuple[int, int, str]:
    if kind == "point":
        return _point_key(value)
    return _natural_key(value)


def _uid_pairs(uid: str) -> tuple[tuple[str, str], ...] | None:
    parts = uid.split("::")
    if len(parts) not in {3, 5, 7} or not parts[0]:
        return None
    pairs: list[tuple[str, str]] = []
    for index in range(1, len(parts), 2):
        kind = parts[index].casefold()
        value = parts[index + 1]
        if kind not in _KIND_RANK or not value:
            return None
        pairs.append((kind, value))
    if not pairs or pairs[0][0] != "article":
        return None
    return tuple(pairs)


def _path_key(
    pairs: tuple[tuple[str, str], ...],
) -> tuple[tuple[int, tuple[int, int, str]], ...]:
    return tuple((_KIND_RANK[kind], _value_key(kind, value)) for kind, value in pairs)


def _ordered_evidence(observation: Observation) -> list[Evidence]:
    items = list(observation.evidence)
    if not items:
        return []
    root_uid = observation.provision_uid
    if not isinstance(root_uid, str) or not root_uid:
        return items
    groups: dict[str, list[Evidence]] = {}
    first_seen: list[str] = []
    for item in items:
        if item.uid not in groups:
            groups[item.uid] = []
            first_seen.append(item.uid)
        groups[item.uid].append(item)
    root_items = groups.pop(root_uid, None)
    root_pairs = _uid_pairs(root_uid)
    ancestors = [
        uid
        for uid in first_seen
        if uid != root_uid and uid in groups and root_uid.startswith(f"{uid}::")
    ]
    ancestor_set = set(ancestors)
    descendants = [
        uid
        for uid in first_seen
        if uid != root_uid and uid in groups and uid.startswith(f"{root_uid}::")
    ]
    descendant_set = set(descendants)
    others = [
        uid
        for uid in first_seen
        if uid != root_uid
        and uid in groups
        and uid not in ancestor_set
        and uid not in descendant_set
    ]

    def ancestor_key(
        uid: str,
    ) -> tuple[int, tuple[tuple[int, tuple[int, int, str]], ...], str]:
        pairs = _uid_pairs(uid)
        if pairs is None:
            return (1, (), uid.casefold())
        return (0, _path_key(pairs), uid.casefold())

    def descendant_key(
        uid: str,
    ) -> tuple[int, tuple[tuple[int, tuple[int, int, str]], ...], str]:
        pairs = _uid_pairs(uid)
        if pairs is None or root_pairs is None or len(pairs) < len(root_pairs):
            return (1, (), uid.casefold())
        return (0, _path_key(pairs[len(root_pairs) :]), uid.casefold())

    ordered: list[Evidence] = []
    if root_items:
        ordered.extend(root_items)
    for uid in sorted(ancestors, key=ancestor_key):
        ordered.extend(groups.pop(uid))
    for uid in sorted(descendants, key=descendant_key):
        ordered.extend(groups.pop(uid))
    for uid in others:
        ordered.extend(groups.pop(uid))
    return ordered


def _slim_candidate(candidate: Candidate, evidence_uids: set[str]) -> dict[str, Any]:
    data: dict[str, Any] = {
        "candidate_id": candidate.candidate_id,
        "uid": candidate.uid,
        "label": candidate.label,
        "uid_formatted": candidate.uid_formatted,
    }
    if candidate.title is not None and len(candidate.title) <= _MAX_TITLE_CHARS:
        data["title"] = candidate.title
    if candidate.excerpt and candidate.uid not in evidence_uids:
        data["excerpt"] = candidate.excerpt
    if candidate.score is not None:
        data["score"] = candidate.score
    return data


def _minimal_candidate(candidate: Candidate) -> dict[str, Any]:
    return {
        "candidate_id": candidate.candidate_id,
        "uid": candidate.uid,
        "label": candidate.label,
        "uid_formatted": candidate.uid_formatted,
    }


def _slim_evidence(evidence: Evidence) -> dict[str, Any]:
    data: dict[str, Any] = {
        "evidence_id": evidence.evidence_id,
        "uid": evidence.uid,
        "label": evidence.label,
        "uid_formatted": evidence.uid_formatted,
        "quote": evidence.quote,
    }
    if evidence.document_number:
        data["document_number"] = evidence.document_number
    if evidence.document_title and len(evidence.document_title) <= _MAX_TITLE_CHARS:
        data["document_title"] = evidence.document_title
    if evidence.effective_date:
        data["effective_date"] = evidence.effective_date
    if evidence.expire_date:
        data["expire_date"] = evidence.expire_date
    if evidence.status:
        data["status"] = evidence.status
    return data


def _slim_relation(relation: AmendmentRelation) -> dict[str, Any]:
    data: dict[str, Any] = {
        "amending_uid": relation.amending_uid,
        "amending_label": relation.amending_label,
        "amended_uid": relation.amended_uid,
        "amended_label": relation.amended_label,
        "relation_type": relation.relation_type,
        "scope": relation.scope,
        "via_uid": relation.via_uid,
    }
    if relation.amending_document_number:
        data["amending_document_number"] = relation.amending_document_number
    if (
        relation.amending_document_title
        and len(relation.amending_document_title) <= _MAX_TITLE_CHARS
    ):
        data["amending_document_title"] = relation.amending_document_title
    if relation.amending_ref is not None:
        data["amending_ref"] = relation.amending_ref
    if relation.amended_ref is not None:
        data["amended_ref"] = relation.amended_ref
    return data


def _observation_shell(observation: Observation) -> dict[str, Any]:
    return {
        "step": observation.step,
        "action": observation.action,
        "code": observation.code,
        "candidates": [],
        "evidence": [],
        "relations": [],
        "start_uid": observation.start_uid,
        "direction": observation.direction,
        "provision_uid": observation.provision_uid,
    }


def render_observation(
    observation: Observation,
    *,
    remaining: dict[str, Any],
    validation_errors: list[dict[str, Any]],
    max_chars: int,
) -> RenderedObservation:
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
        raise ValueError("max_chars must be a positive integer")

    shell = _observation_shell(observation)
    original_code = shell["code"]
    ordered_evidence = _ordered_evidence(observation)
    evidence_uids = {item.uid for item in observation.evidence}

    def build_wrapper(
        evidence_items: list[tuple[Evidence, dict[str, Any]]],
        relation_items: list[tuple[AmendmentRelation, dict[str, Any]]],
        candidate_map: dict[int, dict[str, Any]],
        code: str,
    ) -> dict[str, Any]:
        observation_data = dict(shell)
        observation_data["code"] = code
        observation_data["candidates"] = [
            candidate_map[index] for index in sorted(candidate_map)
        ]
        observation_data["evidence"] = [slim for _, slim in evidence_items]
        observation_data["relations"] = [slim for _, slim in relation_items]
        return {
            "observation": observation_data,
            "remaining": remaining,
            "validation_errors": validation_errors,
        }

    def serialize(
        evidence_items: list[tuple[Evidence, dict[str, Any]]],
        relation_items: list[tuple[AmendmentRelation, dict[str, Any]]],
        candidate_map: dict[int, dict[str, Any]],
        code: str,
    ) -> str:
        return _json_text(
            build_wrapper(evidence_items, relation_items, candidate_map, code)
        )

    def build_rendered(
        content: str,
        evidence_items: list[tuple[Evidence, dict[str, Any]]],
        relation_items: list[tuple[AmendmentRelation, dict[str, Any]]],
        candidate_map: dict[int, dict[str, Any]],
    ) -> RenderedObservation:
        refs: set[str] = set()
        for candidate_data in candidate_map.values():
            refs.add(candidate_data["candidate_id"])
        for relation, _ in relation_items:
            if relation.amending_ref:
                refs.add(relation.amending_ref)
            if relation.amended_ref:
                refs.add(relation.amended_ref)
        return RenderedObservation(
            content=content,
            evidence=tuple(item for item, _ in evidence_items),
            relations=tuple(item for item, _ in relation_items),
            refs=frozenset(refs),
        )

    full_evidence = [(item, _slim_evidence(item)) for item in ordered_evidence]
    full_relations = [(item, _slim_relation(item)) for item in observation.relations]
    full_candidates = {
        index: _slim_candidate(candidate, evidence_uids)
        for index, candidate in enumerate(observation.candidates)
    }
    full_content = serialize(
        full_evidence, full_relations, full_candidates, original_code
    )
    if len(full_content) <= max_chars:
        return build_rendered(
            full_content, full_evidence, full_relations, full_candidates
        )

    included_evidence: list[tuple[Evidence, dict[str, Any]]] = []
    included_relations: list[tuple[AmendmentRelation, dict[str, Any]]] = []
    included_candidates: dict[int, dict[str, Any]] = {}
    omitted_uids: set[str] = set()

    def fits(
        evidence_items: list[tuple[Evidence, dict[str, Any]]],
        relation_items: list[tuple[AmendmentRelation, dict[str, Any]]],
        candidate_map: dict[int, dict[str, Any]],
    ) -> bool:
        return (
            len(
                serialize(
                    evidence_items,
                    relation_items,
                    candidate_map,
                    _TRUNCATED_CODE,
                )
            )
            <= max_chars
        )

    if not fits([], [], {}):
        raise ValueError("max_chars is too small to render the observation")

    for item in ordered_evidence:
        slim = _slim_evidence(item)
        trial_evidence = [*included_evidence, (item, slim)]
        if fits(trial_evidence, included_relations, included_candidates):
            included_evidence.append((item, slim))
        else:
            omitted_uids.add(item.uid)

    for relation in observation.relations:
        slim = _slim_relation(relation)
        trial_relations = [*included_relations, (relation, slim)]
        if fits(included_evidence, trial_relations, included_candidates):
            included_relations.append((relation, slim))

    root_uid = observation.provision_uid or observation.start_uid
    protected_uids: set[str] = set()
    if root_uid:
        protected_uids.add(root_uid)
        protected_uids.update(
            item.uid
            for item in ordered_evidence
            if root_uid.startswith(f"{item.uid}::")
        )

    candidate_order = sorted(
        range(len(observation.candidates)),
        key=lambda index: (
            0
            if root_uid is not None and observation.candidates[index].uid == root_uid
            else 1,
            0 if observation.candidates[index].uid in omitted_uids else 1,
            index,
        ),
    )
    for index in candidate_order:
        candidate = observation.candidates[index]
        full = _slim_candidate(candidate, evidence_uids)
        minimal = _minimal_candidate(candidate)
        trial_candidates = {**included_candidates, index: full}
        if fits(included_evidence, included_relations, trial_candidates):
            included_candidates[index] = full
            continue
        if minimal != full:
            trial_candidates = {**included_candidates, index: minimal}
            if fits(included_evidence, included_relations, trial_candidates):
                included_candidates[index] = minimal
                continue
        is_deep_ref = (
            root_uid is not None and candidate.uid == root_uid
        ) or candidate.uid in omitted_uids
        if is_deep_ref:
            trial_candidates = {**included_candidates, index: minimal}
            while not fits(included_evidence, included_relations, trial_candidates):
                eviction_index = next(
                    (
                        position
                        for position in range(len(included_evidence) - 1, -1, -1)
                        if included_evidence[position][0].uid not in protected_uids
                    ),
                    None,
                )
                if eviction_index is None:
                    break
                removed, _ = included_evidence.pop(eviction_index)
                omitted_uids.add(removed.uid)
            if fits(included_evidence, included_relations, trial_candidates):
                included_candidates[index] = minimal

    content = serialize(
        included_evidence,
        included_relations,
        included_candidates,
        _TRUNCATED_CODE,
    )
    return build_rendered(
        content, included_evidence, included_relations, included_candidates
    )


class VisibleEvidence:
    """Run-scoped registry of evidence and relations actually shown to the model."""

    def __init__(self) -> None:
        self._evidence: dict[str, Evidence] = {}
        self._relations: list[AmendmentRelation] = []
        self._relation_keys: set[tuple[str, str, str, str, str]] = set()
        self._refs: set[str] = set()
        self._blocking_flags: set[str] = set()

    @property
    def blocking_flags(self) -> frozenset[str]:
        return frozenset(self._blocking_flags)

    @staticmethod
    def _relation_key(relation: AmendmentRelation) -> tuple[str, str, str, str, str]:
        return (
            relation.amending_uid,
            relation.amended_uid,
            relation.relation_type,
            relation.scope,
            relation.via_uid or "",
        )

    @staticmethod
    def _is_known_conflict(relation: AmendmentRelation) -> bool:
        normalized = relation.relation_type.casefold()
        return any(term in normalized for term in _CONFLICT_RELATION_TERMS)

    def accept(self, rendered: RenderedObservation) -> None:
        for item in rendered.evidence:
            self._evidence[item.evidence_id] = item
        for relation in rendered.relations:
            key = self._relation_key(relation)
            if key not in self._relation_keys:
                self._relation_keys.add(key)
                self._relations.append(relation)
            for ref in (relation.amending_ref, relation.amended_ref):
                if isinstance(ref, str) and ref:
                    self._refs.add(ref)
            if self._is_known_conflict(relation):
                self._blocking_flags.add("known_conflict")
        for ref in rendered.refs:
            if isinstance(ref, str) and ref:
                self._refs.add(ref)
        self._record_content_flags(rendered)

    def _record_content_flags(self, rendered: RenderedObservation) -> None:
        try:
            payload = json.loads(rendered.content)
        except (TypeError, ValueError):
            return
        if not isinstance(payload, dict):
            return
        observation_data = payload.get("observation")
        if not isinstance(observation_data, dict):
            return
        code = observation_data.get("code")
        action = observation_data.get("action")
        if code in {_TRUNCATED_CODE, "relations_truncated"}:
            self._blocking_flags.add("observation_truncated")
            if action == "follow_amendments":
                self._blocking_flags.add("relations_truncated")

    def get_evidence(self, evidence_id: str) -> Evidence | None:
        return self._evidence.get(evidence_id)

    def observed_relations(self) -> list[AmendmentRelation]:
        return list(self._relations)

    def has_ref(self, ref: str) -> bool:
        return isinstance(ref, str) and ref in self._refs


__all__ = [
    "RenderedObservation",
    "VisibleEvidence",
    "render_observation",
]
