"""Calibrated pre-RRF retrieval thresholds and discriminative-token rules.

Thresholds are keyed by embedding-model identity, preprocessing and score kind.
They are intentionally independent of acceptance cases; calibration queries live
in tests/fixtures/national/hybrid_calibration_set.json.
"""

from __future__ import annotations

import re


DEFAULT_THRESHOLDS = {
    "vector": 0.2,
    "fulltext": 0.0,
}

# (model_name, model_version, preprocessing, score_kind) -> minimum score.
CALIBRATION_THRESHOLDS = {
    (
        "acceptance/lexical-hash",
        "acceptance-lexical-v1",
        "acceptance-lowerword-hash-v1",
        "vector",
    ): 0.45,
    (
        "acceptance/lexical-hash",
        "acceptance-lexical-v1",
        "acceptance-lowerword-hash-v1",
        "fulltext",
    ): 1.0,
    (
        "bkai-foundation-models/vietnamese-bi-encoder",
        "main",
        "vi-pyvi-tokenize-v1",
        "vector",
    ): 0.3,
    (
        "bkai-foundation-models/vietnamese-bi-encoder",
        "main",
        "vi-pyvi-tokenize-v1",
        "fulltext",
    ): 0.0,
}

# Boilerplate/legal-instrument and question words cannot independently support a
# weak retrieval hit. Accented and unaccented forms are both listed.
COMMON_WORD_STOPWORDS = frozenset({
    "áp", "ap", "bản", "ban", "bao", "biết", "biet", "các", "cac", "cho",
    "có", "co", "còn", "con", "củ", "của", "cua", "điều", "dieu",
    "điểm", "diem",
    "định", "dinh", "dụng", "dung", "được", "duoc", "gì", "gi", "hãy",
    "hay", "hỏi", "hoi", "khoản", "khoan", "không", "khong", "là", "la",
    "luật", "luat", "một", "mot", "nào", "nao", "năm", "nam", "ngày",
    "ngay", "nghị", "nghi", "những", "nhung", "quy", "quyết", "quyet",
    "số", "so", "tại", "tai", "thông", "thong", "thư", "tôi", "trong",
    "tư", "tu", "và", "va", "văn", "van", "về", "ve", "vui",
})
_QUERY_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def threshold_for(
    score_kind: str,
    *,
    model_name: str,
    model_version: str,
    preprocessing: str,
) -> float:
    """Return the configured pre-RRF minimum, or the score-kind default."""
    if score_kind not in DEFAULT_THRESHOLDS:
        raise ValueError(f"unsupported retrieval score kind: {score_kind}")
    return CALIBRATION_THRESHOLDS.get(
        (model_name, model_version, preprocessing, score_kind),
        DEFAULT_THRESHOLDS[score_kind],
    )


def discriminative_tokens(text: str) -> set[str]:
    """Tokenize a query and remove tokens that only express legal boilerplate."""
    return {
        token
        for raw in _QUERY_TOKEN_RE.findall(text or "")
        if len(raw) >= 2
        and (token := raw.casefold()) not in COMMON_WORD_STOPWORDS
    }
