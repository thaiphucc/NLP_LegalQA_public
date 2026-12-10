"""Tests for the reviewed pilot corpus loader and its authoritative snapshot.

The corpus under ``data/pilot/corpus.json`` is maintainer source-reviewed
against official attachments; it is not independent legal advice or a
current-validity finding. Mutation tests copy the real payload to ``tmp_path``
so the authoritative file stays immutable.
"""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import date
from pathlib import Path

import pytest

from legal_scraper.pilot_data import (
    ALLOWED_SOURCE_HOSTS,
    COVERAGE_END_EXCLUSIVE,
    COVERAGE_FROM,
    COVERAGE_THROUGH,
    REQUIRED_EPOCHS,
    Citation,
    CitationKind,
    Offense,
    ProvisionVersion,
    ReviewedCorpus,
    load_corpus,
    load_corpus_bytes,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS_PATH = REPO_ROOT / "data" / "pilot" / "corpus.json"
OBSOLETE_FICTION_PATHS = (
    REPO_ROOT / "tests" / "fixtures" / "pilot_fictional_corpus.json",
    REPO_ROOT / "tests" / "fixtures" / "pilot_fictional_aliases.json",
    REPO_ROOT / "tests" / "fixtures" / "README.md",
)

SHA_100 = "a7449b82cd0092d5dd9ade6634cdfb3639957cb981e8f2e147d810877236ad83"
SHA_123 = "664e5d08755e92107886767c5ccd0345b89d5a31b05cb923c2fa123bf1198f4e"
SHA_168 = "7bb11b939d162499ab404aa41a940cce05dbf071d9cbae7a8898b00d4b4a48bd"

EXPECTED = {
    "red_light@2024-12-01": {
        "offense": Offense.RED_LIGHT,
        "fines": (600000, 1000000),
        "supersedes": None,
        "amount": (
            "100/2019/NĐ-CP",
            SHA_100,
            "Điều 6 khoản 4; Công báo số 21+22, trang in 22 (PDF trang 21)",
            "4. Phạt tiền từ 600.000 đồng đến 1.000.000 đồng đối với người điều khiển xe thực hiện một trong các hành vi vi phạm sau đây:",
        ),
        "conduct": (
            "100/2019/NĐ-CP",
            SHA_100,
            "Điều 6 khoản 4 điểm e; Công báo số 21+22, trang in 23 (PDF trang 22)",
            "e) Không chấp hành hiệu lệnh của đèn tín hiệu giao thông;",
        ),
    },
    "red_light@2025-01-01": {
        "offense": Offense.RED_LIGHT,
        "fines": (4000000, 6000000),
        "supersedes": "red_light@2024-12-01",
        "amount": (
            "168/2024/NĐ-CP",
            SHA_168,
            "Điều 7 khoản 7; signed PDF, trang in 19",
            "7. Phạt tiền từ 4.000.000 đồng đến 6.000.000 đồng đối với người điều khiển xe thực hiện một trong các hành vi vi phạm sau đây:",
        ),
        "conduct": (
            "168/2024/NĐ-CP",
            SHA_168,
            "Điều 7 khoản 7 điểm c; signed PDF, trang in 20",
            "c) Không chấp hành hiệu lệnh của đèn tín hiệu giao thông;",
        ),
    },
    "rider_helmet@2024-12-01": {
        "offense": Offense.RIDER_HELMET,
        "fines": (400000, 600000),
        "supersedes": None,
        "amount": (
            "100/2019/NĐ-CP",
            SHA_100,
            "Điều 6 khoản 3; Công báo số 21+22, trang in 21 (PDF trang 20)",
            "3. Phạt tiền từ 400.000 đồng đến 600.000 đồng đối với người điều khiển xe thực hiện một trong các hành vi vi phạm sau đây:",
        ),
        "conduct": (
            "123/2021/NĐ-CP",
            SHA_123,
            "Điều 2 khoản 4 điểm b, điểm n được bổ sung vào Điều 6 khoản 3 Nghị định 100/2019/NĐ-CP; signed PDF, trang in 48",
            "n) Không đội “mũ bảo hiểm cho người đi mô tô, xe máy” hoặc đội “mũ bảo hiểm cho người đi mô tô, xe máy” không cài quai đúng quy cách khi điều khiển xe tham gia giao thông trên đường bộ;",
        ),
    },
    "rider_helmet@2025-01-01": {
        "offense": Offense.RIDER_HELMET,
        "fines": (400000, 600000),
        "supersedes": "rider_helmet@2024-12-01",
        "amount": (
            "168/2024/NĐ-CP",
            SHA_168,
            "Điều 7 khoản 2; signed PDF, trang in 17",
            "2. Phạt tiền từ 400.000 đồng đến 600.000 đồng đối với người điều khiển xe thực hiện một trong các hành vi vi phạm sau đây:",
        ),
        "conduct": (
            "168/2024/NĐ-CP",
            SHA_168,
            "Điều 7 khoản 2 điểm h; signed PDF, trang in 17",
            "h) Không đội “mũ bảo hiểm cho người đi mô tô, xe máy” hoặc đội “mũ bảo hiểm cho người đi mô tô, xe máy” không cài quai đúng quy cách khi điều khiển xe tham gia giao thông trên đường bộ;",
        ),
    },
    "wrong_lane@2024-12-01": {
        "offense": Offense.WRONG_LANE,
        "fines": (400000, 600000),
        "supersedes": None,
        "amount": (
            "100/2019/NĐ-CP",
            SHA_100,
            "Điều 6 khoản 3; Công báo số 21+22, trang in 21 (PDF trang 20)",
            "3. Phạt tiền từ 400.000 đồng đến 600.000 đồng đối với người điều khiển xe thực hiện một trong các hành vi vi phạm sau đây:",
        ),
        "conduct": (
            "100/2019/NĐ-CP",
            SHA_100,
            "Điều 6 khoản 3 điểm g; Công báo số 21+22, trang in 22 (PDF trang 21)",
            "g) Điều khiển xe không đi bên phải theo chiều đi của mình; đi không đúng phần đường, làn đường quy định (làn cùng chiều hoặc làn ngược chiều); điều khiển xe đi qua dải phân cách cố định ở giữa hai phần đường xe chạy; điều khiển xe đi trên hè phố, trừ trường hợp điều khiển xe đi qua hè phố để vào nhà;",
        ),
    },
    "wrong_lane@2025-01-01": {
        "offense": Offense.WRONG_LANE,
        "fines": (600000, 800000),
        "supersedes": "wrong_lane@2024-12-01",
        "amount": (
            "168/2024/NĐ-CP",
            SHA_168,
            "Điều 7 khoản 3; signed PDF, trang in 17",
            "3. Phạt tiền từ 600.000 đồng đến 800.000 đồng đối với người điều khiển xe thực hiện một trong các hành vi vi phạm sau đây:",
        ),
        "conduct": (
            "168/2024/NĐ-CP",
            SHA_168,
            "Điều 7 khoản 3 điểm d; signed PDF, trang in 18",
            "d) Điều khiển xe không đi bên phải theo chiều đi của mình; đi không đúng phần đường, làn đường quy định (làn cùng chiều hoặc làn ngược chiều); điều khiển xe đi qua dải phân cách cố định ở giữa hai phần đường xe chạy;",
        ),
    },
}

EXPECTED_TRANSITIONS = [
    (
        "Điều 52 khoản 8 điểm d; signed PDF, trang in 109",
        "d) Bãi bỏ Điều 5, Điều 6, Điều 7, Điều 8, Điều 9, Điều 10, Điều 11;",
    ),
    (
        "Điều 53 khoản 1–2; signed PDF, trang in 110",
        "1. Nghị định này có hiệu lực thi hành từ ngày 01 tháng 01 năm 2025, trừ quy định tại khoản 2 Điều này. 2. Quy định tại điểm m khoản 3 Điều 6, điểm e khoản 4 Điều 26, điểm b khoản 1 Điều 27 của Nghị định này có hiệu lực thi hành từ ngày 01 tháng 01 năm 2026; quy định tại điểm b khoản 1 Điều 32 của Nghị định này có hiệu lực thi hành theo quy định của pháp luật bảo vệ môi trường về kiểm định khí thải xe mô tô, xe gắn máy.",
    ),
    (
        "Điều 54 khoản 1–2; signed PDF, trang in 110",
        "1. Trường hợp hành vi vi phạm hành chính về trật tự, an toàn giao thông trong lĩnh vực giao thông đường bộ xảy ra và kết thúc trước ngày Nghị định này có hiệu lực thi hành sau đó mới bị phát hiện hoặc đang xem xét giải quyết thì áp dụng nghị định đang có hiệu lực tại thời điểm thực hiện hành vi vi phạm để xử phạt. 2. Trường hợp hành vi vi phạm hành chính đang được thực hiện, thì áp dụng nghị định đang có hiệu lực tại thời điểm phát hiện hành vi vi phạm để xử phạt.",
    ),
]


def _payload() -> dict:
    return json.loads(CORPUS_PATH.read_text(encoding="utf-8"))


def _version_payload(payload: dict, version_id: str) -> dict:
    return next(v for v in payload["versions"] if v["id"] == version_id)


def _load_variant(tmp_path: Path, mutate) -> ReviewedCorpus:
    payload = _payload()
    mutate(payload)
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return load_corpus(path)


def _citation(version: ProvisionVersion, kind: CitationKind) -> Citation:
    return next(c for c in version.evidence if c.kind is kind)


def test_real_corpus_loads_with_exact_snapshot_and_six_rows():
    corpus = load_corpus(CORPUS_PATH)

    assert isinstance(corpus, ReviewedCorpus)
    assert corpus.snapshot_id == "vn-motorcycle-pilot-2024-12-01_2025-01-31-v1"
    assert corpus.reviewed_on == date(2026, 12, 10)
    assert [v.id for v in corpus.versions] == [
        "red_light@2024-12-01",
        "red_light@2025-01-01",
        "rider_helmet@2024-12-01",
        "rider_helmet@2025-01-01",
        "wrong_lane@2024-12-01",
        "wrong_lane@2025-01-01",
    ]
    assert {v.offense for v in corpus.versions} == set(Offense)


def test_coverage_constants_bound_the_demo_window():
    assert COVERAGE_FROM == date(2024, 12, 1)
    assert COVERAGE_THROUGH == date(2025, 1, 31)
    assert COVERAGE_END_EXCLUSIVE == date(2025, 2, 1)
    assert REQUIRED_EPOCHS == (
        (date(2024, 12, 1), date(2025, 1, 1)),
        (date(2025, 1, 1), date(2025, 2, 1)),
    )


@pytest.mark.parametrize("version_id", sorted(EXPECTED))
def test_exact_amounts_locators_quotes_and_lineage(version_id):
    corpus = load_corpus(CORPUS_PATH)
    version = next(v for v in corpus.versions if v.id == version_id)
    spec = EXPECTED[version_id]

    assert version.offense is spec["offense"]
    assert (version.fine_min_vnd, version.fine_max_vnd) == spec["fines"]
    assert version.supersedes == spec["supersedes"]
    assert version.valid_from == date.fromisoformat(version_id.split("@")[1])
    assert version.valid_until > version.valid_from

    for kind, key in (
        (CitationKind.AMOUNT, "amount"),
        (CitationKind.CONDUCT, "conduct"),
    ):
        citation = _citation(version, kind)
        document_number, sha, locator, quote = spec[key]
        assert citation.document_number == document_number
        assert citation.attachment_sha256 == sha
        assert citation.locator == locator
        assert citation.quote == quote
        assert citation.source_url.startswith("https://")


def test_pre_2025_helmet_row_has_insertion_and_repeal_citations():
    corpus = load_corpus(CORPUS_PATH)
    version = next(v for v in corpus.versions if v.id == "rider_helmet@2024-12-01")

    transitions = [c for c in version.evidence if c.kind is CitationKind.TRANSITION]
    assert len(transitions) == 1
    repeal = transitions[0]
    assert repeal.document_number == "123/2021/NĐ-CP"
    assert repeal.attachment_sha256 == SHA_123
    assert repeal.locator == (
        "Điều 2 khoản 36 điểm b (đoạn bãi bỏ điểm i, điểm k khoản 2); "
        "signed PDF, trang in 83"
    )
    assert repeal.quote == "b) Bãi bỏ điểm i, điểm k khoản 2;"

    insertion = _citation(version, CitationKind.CONDUCT)
    assert insertion.locator == (
        "Điều 2 khoản 4 điểm b, điểm n được bổ sung vào Điều 6 khoản 3 "
        "Nghị định 100/2019/NĐ-CP; signed PDF, trang in 48"
    )
    assert insertion.quote.startswith("n) Không đội “mũ bảo hiểm")


def test_top_level_transition_evidence_is_exact_and_all_transition_kind():
    corpus = load_corpus(CORPUS_PATH)

    assert len(corpus.transition_evidence) == 3
    for citation, (locator, quote) in zip(
        corpus.transition_evidence, EXPECTED_TRANSITIONS, strict=True
    ):
        assert citation.kind is CitationKind.TRANSITION
        assert citation.document_number == "168/2024/NĐ-CP"
        assert citation.attachment_sha256 == SHA_168
        assert citation.source_url == (
            "https://datafiles.chinhphu.vn/cpp/files/vbpq/2025/01/168-nd-cp.signed.pdf"
        )
        assert citation.locator == locator
        assert citation.quote == quote
    assert "trang in 110" in corpus.transition_evidence[2].locator
    assert "đang được thực hiện" in corpus.transition_evidence[2].quote


def test_transition_boundary_is_exactly_2025_01_01():
    corpus = load_corpus(CORPUS_PATH)
    for offense in Offense:
        rows = sorted(
            (v for v in corpus.versions if v.offense is offense),
            key=lambda v: v.valid_from,
        )
        assert [(v.valid_from, v.valid_until) for v in rows] == [
            (date(2024, 12, 1), date(2025, 1, 1)),
            (date(2025, 1, 1), date(2025, 2, 1)),
        ]
        assert rows[0].valid_until == rows[1].valid_from == date(2025, 1, 1)


def test_obsolete_fictional_fixtures_are_gone():
    for path in OBSOLETE_FICTION_PATHS:
        assert not path.exists(), f"obsolete fictional fixture remains: {path}"


def test_missing_version_is_rejected(tmp_path):
    def mutate(payload):
        payload["versions"] = [
            v for v in payload["versions"] if v["id"] != "wrong_lane@2025-01-01"
        ]

    with pytest.raises(ValueError, match="exactly two versions|missing"):
        _load_variant(tmp_path, mutate)


def test_overlapping_epochs_are_rejected(tmp_path):
    def mutate(payload):
        _version_payload(payload, "red_light@2024-12-01")["valid_until"] = "2025-01-02"

    with pytest.raises(ValueError, match="overlap"):
        _load_variant(tmp_path, mutate)


def test_gapped_epochs_are_rejected(tmp_path):
    def mutate(payload):
        _version_payload(payload, "red_light@2024-12-01")["valid_until"] = "2024-12-31"

    with pytest.raises(ValueError, match="gap"):
        _load_variant(tmp_path, mutate)


def test_duplicate_id_is_rejected(tmp_path):
    def mutate(payload):
        payload["versions"].append(copy.deepcopy(payload["versions"][0]))

    with pytest.raises(ValueError, match="duplicate"):
        _load_variant(tmp_path, mutate)


def test_extra_offense_is_rejected(tmp_path):
    def mutate(payload):
        _version_payload(payload, "red_light@2024-12-01")["offense"] = "speeding"

    with pytest.raises(ValueError, match="offense"):
        _load_variant(tmp_path, mutate)


def test_extra_epoch_is_rejected(tmp_path):
    def mutate(payload):
        extra = copy.deepcopy(_version_payload(payload, "red_light@2024-12-01"))
        extra["id"] = "red_light@2024-12-02"
        extra["valid_from"] = "2024-12-02"
        extra["valid_until"] = "2024-12-03"
        extra["supersedes"] = "red_light@2024-12-01"
        payload["versions"].append(extra)

    with pytest.raises(ValueError, match="exactly two versions|extra"):
        _load_variant(tmp_path, mutate)


def test_wrong_first_supersedes_is_rejected(tmp_path):
    def mutate(payload):
        _version_payload(payload, "red_light@2024-12-01")["supersedes"] = (
            "red_light@2024-12-01"
        )

    with pytest.raises(ValueError, match="supersede"):
        _load_variant(tmp_path, mutate)


def test_wrong_second_supersedes_is_rejected(tmp_path):
    def mutate(payload):
        _version_payload(payload, "red_light@2025-01-01")["supersedes"] = (
            "rider_helmet@2024-12-01"
        )

    with pytest.raises(ValueError, match="supersede"):
        _load_variant(tmp_path, mutate)


def test_id_must_match_offense_and_valid_from(tmp_path):
    def mutate(payload):
        _version_payload(payload, "red_light@2024-12-01")["id"] = "red_light@2024-12-02"

    with pytest.raises(ValueError, match="id"):
        _load_variant(tmp_path, mutate)


def test_missing_amount_evidence_is_rejected(tmp_path):
    def mutate(payload):
        version = _version_payload(payload, "red_light@2024-12-01")
        version["evidence"] = [c for c in version["evidence"] if c["kind"] != "amount"]

    with pytest.raises(ValueError, match="conduct.*amount|amount.*conduct"):
        _load_variant(tmp_path, mutate)


def test_duplicate_conduct_evidence_is_rejected(tmp_path):
    def mutate(payload):
        version = _version_payload(payload, "red_light@2024-12-01")
        version["evidence"].append(copy.deepcopy(version["evidence"][0]))

    with pytest.raises(ValueError, match="exactly one conduct"):
        _load_variant(tmp_path, mutate)


def test_transition_evidence_must_be_nonempty(tmp_path):
    with pytest.raises(ValueError, match="transition"):
        _load_variant(tmp_path, lambda payload: payload.update(transition_evidence=[]))


def test_transition_evidence_must_all_be_transition_kind(tmp_path):
    def mutate(payload):
        payload["transition_evidence"][0]["kind"] = "conduct"

    with pytest.raises(ValueError, match="transition"):
        _load_variant(tmp_path, mutate)


def test_malformed_attachment_hash_is_rejected(tmp_path):
    def mutate(payload):
        _version_payload(payload, "red_light@2024-12-01")["evidence"][0][
            "attachment_sha256"
        ] = "ABC123"

    with pytest.raises(ValueError, match="attachment_sha256"):
        _load_variant(tmp_path, mutate)


@pytest.mark.parametrize(
    "url",
    [
        "http://congbao.chinhphu.vn/van-ban/nghi-dinh-so-100-2019-nd-cp-30341/29265.htm",
        "https://example.com/official.pdf",
        "https://datafiles.chinhphu.vn.evil.example/168.signed.pdf",
        "https://user:pass@datafiles.chinhphu.vn/cpp/files/vbpq/2025/01/168-nd-cp.signed.pdf",
        "https://user@datafiles.chinhphu.vn/cpp/files/vbpq/2025/01/168-nd-cp.signed.pdf",
    ],
)
def test_source_url_allowlist_and_userinfo_are_enforced(tmp_path, url):
    def mutate(payload):
        _version_payload(payload, "red_light@2024-12-01")["evidence"][0][
            "source_url"
        ] = url

    with pytest.raises(ValueError, match="source_url"):
        _load_variant(tmp_path, mutate)


def test_allowed_source_hosts_are_the_official_set():
    assert ALLOWED_SOURCE_HOSTS == {
        "congbao.chinhphu.vn",
        "datafiles.chinhphu.vn",
        "vanban.chinhphu.vn",
    }


def test_reversed_fines_are_rejected(tmp_path):
    def mutate(payload):
        version = _version_payload(payload, "red_light@2024-12-01")
        version["fine_min_vnd"] = 1000001
        version["fine_max_vnd"] = 1000000

    with pytest.raises(ValueError, match="fine"):
        _load_variant(tmp_path, mutate)


@pytest.mark.parametrize("field", ["fine_min_vnd", "fine_max_vnd"])
@pytest.mark.parametrize("value", [0, -1])
def test_nonpositive_fines_are_rejected(tmp_path, field, value):
    def mutate(payload):
        _version_payload(payload, "red_light@2024-12-01")[field] = value

    with pytest.raises(ValueError, match="fine|greater than 0"):
        _load_variant(tmp_path, mutate)


@pytest.mark.parametrize("value", [True, 600000.0])
def test_bool_and_float_fines_are_rejected(tmp_path, value):
    def mutate(payload):
        _version_payload(payload, "red_light@2024-12-01")["fine_min_vnd"] = value

    with pytest.raises(ValueError, match="fine|integer"):
        _load_variant(tmp_path, mutate)


def test_invalid_calendar_date_is_rejected(tmp_path):
    def mutate(payload):
        _version_payload(payload, "red_light@2024-12-01")["valid_from"] = "2024-02-30"

    with pytest.raises(ValueError, match="valid_from|date"):
        _load_variant(tmp_path, mutate)


@pytest.mark.parametrize(
    "value",
    ["2024-12-01T00:00:00", "2024-12-01T00:00:00+00:00", "12/01/2024", "20241201"],
)
def test_non_iso_date_strings_are_rejected(tmp_path, value):
    def mutate(payload):
        _version_payload(payload, "red_light@2024-12-01")["valid_from"] = value

    with pytest.raises(ValueError, match="valid_from|ISO"):
        _load_variant(tmp_path, mutate)


def test_valid_until_must_follow_valid_from(tmp_path):
    def mutate(payload):
        _version_payload(payload, "red_light@2024-12-01")["valid_until"] = "2024-12-01"

    with pytest.raises(ValueError, match="valid_until"):
        _load_variant(tmp_path, mutate)


def test_reviewed_on_requires_iso_date(tmp_path):
    def mutate(payload):
        payload["reviewed_on"] = "2026-12-10T00:00:00"

    with pytest.raises(ValueError, match="reviewed_on|ISO"):
        _load_variant(tmp_path, mutate)


def test_load_corpus_rejects_non_object_json(tmp_path):
    path = tmp_path / "corpus.json"
    path.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="object"):
        load_corpus(path)


def test_load_corpus_bytes_parses_and_hashes_same_snapshot(tmp_path):
    raw = CORPUS_PATH.read_bytes()

    corpus, digest = load_corpus_bytes(raw)

    assert corpus.snapshot_id == "vn-motorcycle-pilot-2024-12-01_2025-01-31-v1"
    assert digest == hashlib.sha256(raw).hexdigest()

    path = tmp_path / "corpus.json"
    path.write_bytes(raw)
    assert load_corpus(path) == corpus


def test_load_corpus_bytes_rejects_invalid_utf8():
    with pytest.raises(ValueError, match="UTF-8 JSON"):
        load_corpus_bytes(b"\xff")
