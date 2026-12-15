"""Acceptance tests for national legal-document inventory and source access."""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable

import pytest

from legal_scraper.national.__main__ import main as national_main
from legal_scraper.national.catalog import (
    ingest_supplemental_ids,
    ingest_supplemental_records,
    inventory,
)
from legal_scraper.national.coverage import build_coverage
from legal_scraper.national.source import (
    LiveAuthorization,
    OfflineModeError,
    OfflineTransport,
    Portal,
    RawResponse,
    SchemaMismatchError,
    SourceBlockedError,
    SourceConfig,
    SourceRecord,
    SourceRequestError,
    OfflineResponseMissingError,
    parse_sitemap_ids,
)
from legal_scraper.national.store import NationalStore


def _json_response(
    payload: dict[str, Any],
    *,
    status: int = 200,
    headers: dict[str, str] | None = None,
    url: str = "https://phapluat.gov.vn/api/legal-documents",
) -> RawResponse:
    merged = {"content-type": "application/json; charset=utf-8"}
    if headers:
        merged.update(headers)
    return RawResponse(
        status_code=status,
        headers=merged,
        body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        url=url,
    )


def _search_payload(
    total: int,
    docs: list[dict[str, Any]],
) -> dict[str, Any]:
    return {"success": True, "data": {"rowCount": total, "docs": docs}}


def _doc(
    source_id: str | int,
    *,
    number: str = "1/2024/QH15",
    issue_date: str | None = "2024-06-27T00:00:00",
    title: str = "Văn bản mẫu",
    doc_group: str | None = "Văn bản pháp quy",
    doc_type: str | None = "Luật",
    fields: list[str] | None = None,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "docGUId": source_id,
        "docIdentity": number,
        "issueDate": issue_date,
        "docName": title,
    }
    if doc_group is not None:
        doc["docGroup"] = {"docGroupName": doc_group}
    if doc_type is not None:
        doc["docType"] = {"docTypeName": doc_type}
    if fields is not None:
        doc["fields"] = [{"fieldName": field} for field in fields]
    return doc


class FakeTransport:
    def __init__(
        self,
        handler: Callable[..., RawResponse],
    ) -> None:
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

    def request(
        self,
        method: str,
        url: str,
        *,
        json: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 0.0,
        verify: bool = True,
        allow_redirects: bool = False,
        max_bytes: int = 0,
    ) -> RawResponse:
        call = {
            "method": method,
            "url": url,
            "json": json,
            "params": params,
            "headers": headers,
            "timeout": timeout,
            "verify": verify,
            "allow_redirects": allow_redirects,
            "max_bytes": max_bytes,
        }
        self.calls.append(call)
        return self.handler(
            method,
            url,
            json=json,
            params=params,
            headers=headers,
        )


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def wall_clock(self) -> float:
        return 1_700_000_000.0 + self.now


def _authorization(**overrides: Any) -> LiveAuthorization:
    values: dict[str, Any] = {
        "authorization_id": "unit-test-auth",
        "source": "phapluat.gov.vn",
        "scope": "unit-test",
        "approved_by": "tester",
        "approved_at": date(2026, 12, 15),
        "allowed_hosts": frozenset({"phapluat.gov.vn"}),
        "allowed_paths": frozenset(
            {
                "/api/legal-documents",
                "/api/legal-documents/detail",
                "/sitemap.xml",
            }
        ),
        "max_requests": 20,
    }
    values.update(overrides)
    return LiveAuthorization(**values)


def _docs(prefix: str, count: int, issue_date: str) -> list[dict[str, Any]]:
    return [
        _doc(
            f"{prefix}-{index:05d}",
            number=f"{index}/2024/QH15",
            issue_date=issue_date,
            title=f"Văn bản {prefix} {index}",
        )
        for index in range(1, count + 1)
    ]


def _paged_handler(
    docs: list[dict[str, Any]],
) -> Callable[..., RawResponse]:
    def handler(method: str, url: str, *, json: dict[str, Any] | None = None, **_: Any) -> RawResponse:
        body = json or {}
        page = int(body["pageIndex"])
        size = int(body["rowAmount"])
        start = page * size
        return _json_response(_search_payload(len(docs), docs[start : start + size]))

    return handler


def test_portal_search_maps_ui_request_and_preserves_source_ids_as_strings() -> None:
    docs = [
        _doc(
            172475,
            number="35/2024/QH15",
            issue_date="2024-11-29T00:00:00",
            title="Luật Đường bộ",
        ),
        _doc(
            "90bbf4e1-057f-ec00-7fc6-7d7f1c487a66",
            number="35/2024/QH15",
            issue_date=None,
            title="Bản lưu cũ",
        ),
    ]
    transport = FakeTransport(lambda *args, **kwargs: _json_response(_search_payload(2, docs)))
    portal = Portal(SourceConfig(), transport=transport)

    page = portal.search(date(2024, 1, 1), date(2024, 12, 31), page=1, size=10)
    repeated = portal.search(date(2024, 1, 1), date(2024, 12, 31), page=1, size=10)

    call = transport.calls[0]
    body = call["json"]
    assert call["method"] == "POST"
    assert call["url"] == "https://phapluat.gov.vn/api/legal-documents"
    assert body["docGroupIds"] == ["NEW"]
    assert body["documentType"] == ["NEW"]
    assert body["searchOptions"] == 4
    assert body["languageId"] == 1
    assert body["searchByDate"] == "issueDate"
    assert body["sortBy"] == "issueDate"
    assert body["sortOrder"] == "desc"
    assert body["qtdcListFilter"] == {"qtdcListScope": "all"}
    assert body["issueDateFrom"] == "01/01/2024"
    assert body["issueDateTo"] == "31/12/2024"
    assert body["pageIndex"] == 1
    assert body["rowAmount"] == 10
    assert call["verify"] is True
    assert call["allow_redirects"] is False
    assert page.reported_total == 2
    assert page.records[0].source_id == "172475"
    assert page.records[0].document_number == "35/2024/QH15"
    assert page.records[0].issue_date == date(2024, 11, 29)
    assert page.records[0].title == "Luật Đường bộ"
    assert page.records[1].source_id == "90bbf4e1-057f-ec00-7fc6-7d7f1c487a66"
    assert page.records[1].issue_date is None
    assert len(page.fingerprint) == 64
    assert page.fingerprint == repeated.fingerprint


def test_portal_schema_change_fails_loudly_without_legacy_fallback() -> None:
    transport = FakeTransport(
        lambda *args, **kwargs: _json_response(
            {"success": True, "data": {"items": [], "total": 5}}
        )
    )
    portal = Portal(SourceConfig(), transport=transport)

    with pytest.raises(SchemaMismatchError):
        portal.search(date(2024, 6, 27), date(2024, 6, 27), page=0, size=10)

    assert len(transport.calls) == 1


def test_portal_offline_without_transport_refuses_to_request() -> None:
    portal = Portal(SourceConfig())

    with pytest.raises(OfflineModeError):
        portal.search(date(2024, 6, 27), date(2024, 6, 27), page=0, size=10)


def test_live_search_requires_authorization_before_any_request() -> None:
    transport = FakeTransport(lambda *args, **kwargs: _json_response(_search_payload(0, [])))
    portal = Portal(SourceConfig(), live=True, transport=transport)

    with pytest.raises(SourceBlockedError):
        portal.search(date(2024, 6, 27), date(2024, 6, 27), page=0, size=10)

    assert transport.calls == []


def test_live_search_blocks_path_outside_authorized_scope_before_request() -> None:
    transport = FakeTransport(lambda *args, **kwargs: _json_response(_search_payload(0, [])))
    auth = _authorization(allowed_paths=frozenset({"/sitemap.xml"}))
    portal = Portal(SourceConfig(), live=True, authorization=auth, transport=transport)

    with pytest.raises(SourceBlockedError, match="path_not_allowed"):
        portal.search(date(2024, 6, 27), date(2024, 6, 27), page=0, size=10)

    assert transport.calls == []


def test_live_retry_uses_tls_respects_retry_after_and_rate_limit() -> None:
    clock = FakeClock()
    responses = [
        _json_response(
            {"error": "rate limit"},
            status=429,
            headers={"Retry-After": "2"},
        ),
        _json_response(_search_payload(0, [])),
    ]
    transport = FakeTransport(lambda *args, **kwargs: responses.pop(0))
    config = SourceConfig(min_interval_seconds=1.0, max_retries=1, timeout_seconds=5.0)
    portal = Portal(
        config,
        live=True,
        authorization=_authorization(max_requests=5),
        transport=transport,
        monotonic=clock.monotonic,
        sleeper=clock.sleep,
        wall_clock=clock.wall_clock,
    )

    page = portal.search(date(2024, 6, 27), date(2024, 6, 27), page=0, size=10)

    assert page.reported_total == 0
    assert len(transport.calls) == 2
    assert all(call["verify"] is True for call in transport.calls)
    assert all(call["allow_redirects"] is False for call in transport.calls)
    assert all("cookie" not in {k.lower() for k in (call["headers"] or {})} for call in transport.calls)
    assert any(seconds >= 2.0 for seconds in clock.sleeps)


def test_live_request_budget_prevents_extra_attempts() -> None:
    clock = FakeClock()
    transport = FakeTransport(
        lambda *args, **kwargs: _json_response({"error": "rate limit"}, status=429)
    )
    portal = Portal(
        SourceConfig(max_retries=3),
        live=True,
        authorization=_authorization(max_requests=1),
        transport=transport,
        monotonic=clock.monotonic,
        sleeper=clock.sleep,
        wall_clock=clock.wall_clock,
    )

    with pytest.raises(SourceBlockedError, match="request_budget_exhausted"):
        portal.search(date(2024, 6, 27), date(2024, 6, 27), page=0, size=10)

    assert len(transport.calls) == 1


@pytest.mark.parametrize(
    ("status", "body", "error_type"),
    [
        (401, b'{"error":"unauthorized"}', SourceBlockedError),
        (200, b"<html><body>CAPTCHA required</body></html>", SourceBlockedError),
        (200, b'{"data":{"items":[],"total":0}}', SchemaMismatchError),
    ],
)
def test_live_permanent_failure_stops_after_single_request(
    status: int,
    body: bytes,
    error_type: type[Exception],
) -> None:
    transport = FakeTransport(
        lambda *args, **kwargs: RawResponse(
            status_code=status,
            headers={"content-type": "text/html"},
            body=body,
            url="https://phapluat.gov.vn/api/legal-documents",
        )
    )
    portal = Portal(
        SourceConfig(max_retries=3),
        live=True,
        authorization=_authorization(),
        transport=transport,
    )

    with pytest.raises(error_type):
        portal.search(date(2024, 6, 27), date(2024, 6, 27), page=0, size=10)

    assert len(transport.calls) == 1


def test_inventory_splits_two_years_without_querying_combined_range(
    tmp_path: Path,
) -> None:
    docs_2023 = _docs("2023", 5314, "2023-05-01T00:00:00")
    docs_2024 = _docs("2024", 7107, "2024-05-01T00:00:00")
    combined_queries: list[dict[str, Any]] = []

    def handler(method: str, url: str, *, json: dict[str, Any] | None = None, **_: Any) -> RawResponse:
        body = json or {}
        start = datetime.strptime(body["issueDateFrom"], "%d/%m/%Y").date()
        end = datetime.strptime(body["issueDateTo"], "%d/%m/%Y").date()
        if start.year == 2023 and end.year == 2023:
            subset = docs_2023
        elif start.year == 2024 and end.year == 2024:
            subset = docs_2024
        else:
            combined_queries.append(body)
            subset = docs_2023 + docs_2024
        page = int(body["pageIndex"])
        size = int(body["rowAmount"])
        offset = page * size
        return _json_response(_search_payload(len(subset), subset[offset : offset + size]))

    transport = FakeTransport(handler)
    config = SourceConfig(page_size=5000)
    portal = Portal(config, transport=transport)
    store = NationalStore(tmp_path)

    coverage = inventory(
        date(2023, 1, 1),
        date(2024, 12, 31),
        resume=False,
        portal=portal,
        store=store,
    )

    assert combined_queries == []
    assert coverage.status == "completed"
    assert coverage.inventory.unique_source_ids == 5314 + 7107
    assert coverage.inventory.rows_seen == 5314 + 7107
    assert coverage.inventory.pages == 4
    assert [part["status"] for part in coverage.partitions] == ["complete", "complete"]


def test_inventory_splits_at_threshold_and_excludes_truncated_parent_ids(
    tmp_path: Path,
) -> None:
    requests: list[dict[str, Any]] = []

    def handler(method: str, url: str, *, json: dict[str, Any] | None = None, **_: Any) -> RawResponse:
        body = json or {}
        requests.append(body)
        if body["issueDateFrom"] == "01/01/2024" and body["issueDateTo"] == "31/12/2024":
            docs = [_doc(f"parent-{i}", issue_date="2024-01-01T00:00:00") for i in range(10)]
            return _json_response(_search_payload(10_000, docs))
        start = datetime.strptime(body["issueDateFrom"], "%d/%m/%Y").date()
        doc = _doc(f"child-{start.isoformat()}", issue_date=start.isoformat() + "T00:00:00")
        return _json_response(_search_payload(1, [doc]))

    transport = FakeTransport(handler)
    portal = Portal(SourceConfig(page_size=10), transport=transport)
    store = NationalStore(tmp_path)

    coverage = inventory(
        date(2024, 1, 1),
        date(2024, 12, 31),
        resume=False,
        portal=portal,
        store=store,
    )

    assert coverage.status == "completed"
    assert coverage.inventory.unique_source_ids == 2
    assert store.run_source_ids(coverage.run_id) == sorted(
        {"child-2024-01-01", "child-2024-07-02"}
    )
    assert len(requests) == 3
    statuses = {part["partition_id"]: part["status"] for part in coverage.partitions}
    assert statuses["2024-01-01:2024-12-31"] == "split"


def test_inventory_single_day_at_threshold_remains_unresolved(
    tmp_path: Path,
) -> None:
    transport = FakeTransport(
        lambda *args, **kwargs: _json_response(
            _search_payload(
                10_000,
                [_doc(f"parent-{i}", issue_date="2024-06-27T00:00:00") for i in range(10)],
            )
        )
    )
    portal = Portal(SourceConfig(page_size=10), transport=transport)
    store = NationalStore(tmp_path)

    coverage = inventory(
        date(2024, 6, 27),
        date(2024, 6, 27),
        resume=False,
        portal=portal,
        store=store,
    )

    assert coverage.status == "unresolved_partition"
    assert coverage.inventory.unique_source_ids == 0
    assert coverage.partitions[0]["status"] == "unresolved_partition"
    assert len(transport.calls) == 1
    assert store.count_source_records() == 0


def test_inventory_single_day_44_rows_reads_all_five_pages(
    tmp_path: Path,
) -> None:
    docs = _docs("day", 44, "2024-06-27T00:00:00")
    transport = FakeTransport(_paged_handler(docs))
    portal = Portal(SourceConfig(page_size=10), transport=transport)
    store = NationalStore(tmp_path)

    coverage = inventory(
        date(2024, 6, 27),
        date(2024, 6, 27),
        resume=False,
        portal=portal,
        store=store,
    )

    assert coverage.status == "completed"
    assert coverage.inventory.unique_source_ids == 44
    assert coverage.inventory.pages == 5
    assert len(transport.calls) == 5
    assert coverage.buckets.in_range == 44
    assert coverage.buckets.undated == 0


def test_inventory_dedupes_adjacent_ranges_and_buckets_undated_records(
    tmp_path: Path,
) -> None:
    def handler(method: str, url: str, *, json: dict[str, Any] | None = None, **_: Any) -> RawResponse:
        body = json or {}
        if body["issueDateFrom"] == "01/01/2024" and body["issueDateTo"] == "02/01/2024":
            docs = [
                _doc("shared-1", issue_date="2024-01-02T00:00:00"),
                _doc("shared-2", issue_date="2024-01-01T00:00:00"),
                _doc("empty-date", issue_date=None),
            ]
            return _json_response(_search_payload(len(docs), docs))
        docs = [
            _doc("shared-1", issue_date="2024-01-02T00:00:00"),
            _doc("b-only", issue_date="2024-01-03T00:00:00"),
        ]
        return _json_response(_search_payload(len(docs), docs))

    transport = FakeTransport(handler)
    portal = Portal(SourceConfig(page_size=10), transport=transport)
    store = NationalStore(tmp_path)

    first = inventory(
        date(2024, 1, 1),
        date(2024, 1, 2),
        resume=False,
        portal=portal,
        store=store,
    )
    second = inventory(
        date(2024, 1, 2),
        date(2024, 1, 3),
        resume=False,
        portal=portal,
        store=store,
    )

    assert first.status == "completed"
    assert second.status == "completed"
    assert first.inventory.unique_source_ids == 3
    assert second.inventory.unique_source_ids == 2
    assert store.count_source_records() == 4
    assert first.buckets.undated == 1
    assert second.buckets.undated == 0
    assert first.discoveries["search"] == 3
    assert second.discoveries["search"] == 2


def test_inventory_repeated_page_marks_partition_incomplete_after_bounded_retries(
    tmp_path: Path,
) -> None:
    docs = _docs("repeat", 10, "2024-06-27T00:00:00")

    def handler(method: str, url: str, *, json: dict[str, Any] | None = None, **_: Any) -> RawResponse:
        return _json_response(_search_payload(20, docs))

    transport = FakeTransport(handler)
    config = SourceConfig(page_size=10, max_page_rechecks=1)
    portal = Portal(config, transport=transport)
    store = NationalStore(tmp_path)

    coverage = inventory(
        date(2024, 6, 27),
        date(2024, 6, 27),
        resume=False,
        portal=portal,
        store=store,
    )

    assert coverage.status == "incomplete"
    assert coverage.partitions[0]["status"] == "incomplete"
    assert "repeated_page" in (coverage.partitions[0]["reason"] or "")
    assert len(transport.calls) == 3
    assert coverage.inventory.unique_source_ids == 10
    assert store.count_pages(coverage.run_id) == 1


def test_inventory_blocked_source_makes_no_additional_requests(
    tmp_path: Path,
) -> None:
    transport = FakeTransport(
        lambda *args, **kwargs: RawResponse(
            status_code=403,
            headers={"content-type": "application/json"},
            body=b'{"error":"forbidden"}',
            url="https://phapluat.gov.vn/api/legal-documents",
        )
    )
    portal = Portal(
        SourceConfig(max_retries=3),
        live=True,
        authorization=_authorization(),
        transport=transport,
    )
    store = NationalStore(tmp_path)

    coverage = inventory(
        date(2024, 6, 27),
        date(2024, 6, 27),
        resume=False,
        portal=portal,
        store=store,
    )

    assert coverage.status == "blocked"
    assert "http_403" in (coverage.reason or "")
    assert len(transport.calls) == 1
    assert store.count_pages(coverage.run_id) == 0


def test_inventory_resume_after_interruption_matches_uninterrupted_ids(
    tmp_path: Path,
) -> None:
    docs = _docs("resume", 35, "2024-06-27T00:00:00")
    config = SourceConfig(page_size=10, max_retries=0, max_page_rechecks=1)

    def uninterrupted_handler(
        method: str,
        url: str,
        *,
        json: dict[str, Any] | None = None,
        **_: Any,
    ) -> RawResponse:
        body = json or {}
        page = int(body["pageIndex"])
        offset = page * int(body["rowAmount"])
        return _json_response(_search_payload(len(docs), docs[offset : offset + int(body["rowAmount"])]))

    uninterrupted_store = NationalStore(tmp_path / "uninterrupted")
    uninterrupted = inventory(
        date(2024, 6, 27),
        date(2024, 6, 27),
        resume=False,
        portal=Portal(config, transport=FakeTransport(uninterrupted_handler)),
        store=uninterrupted_store,
    )
    expected_ids = set(uninterrupted_store.run_source_ids(uninterrupted.run_id))

    interrupt_enabled = {"active": True}

    def flaky_handler(
        method: str,
        url: str,
        *,
        json: dict[str, Any] | None = None,
        **_: Any,
    ) -> RawResponse:
        body = json or {}
        page = int(body["pageIndex"])
        if interrupt_enabled["active"] and page == 2:
            raise ConnectionError("network dropped")
        offset = page * int(body["rowAmount"])
        return _json_response(_search_payload(len(docs), docs[offset : offset + int(body["rowAmount"])]))

    transport = FakeTransport(flaky_handler)
    portal = Portal(config, transport=transport)
    store = NationalStore(tmp_path / "resume")

    with pytest.raises(SourceRequestError):
        inventory(
            date(2024, 6, 27),
            date(2024, 6, 27),
            resume=False,
            portal=portal,
            store=store,
        )

    interrupted_run = store.latest_run()
    assert interrupted_run is not None
    assert interrupted_run["status"] == "interrupted"
    run_id = interrupted_run["run_id"]
    first_attempt_calls = len(transport.calls)
    assert store.count_pages(run_id) == 2

    interrupt_enabled["active"] = False
    resumed = inventory(
        date(2024, 6, 27),
        date(2024, 6, 27),
        resume=True,
        portal=portal,
        store=store,
    )

    assert resumed.run_id == run_id
    assert resumed.status == "completed"
    assert set(store.run_source_ids(run_id)) == expected_ids
    assert len(expected_ids) == 35
    assert len(transport.calls) - first_attempt_calls == 4
    assert store.count_pages(run_id) == 4


def test_inventory_resume_rejects_changed_fingerprint_without_mixing_data(
    tmp_path: Path,
) -> None:
    docs = _docs("changed", 25, "2024-06-27T00:00:00")
    config = SourceConfig(page_size=10, max_retries=0, max_page_rechecks=1)
    fail_page_two = {"active": True}

    def handler(
        method: str,
        url: str,
        *,
        json: dict[str, Any] | None = None,
        **_: Any,
    ) -> RawResponse:
        body = json or {}
        page = int(body["pageIndex"])
        if fail_page_two["active"] and page == 2:
            raise ConnectionError("network dropped")
        offset = page * int(body["rowAmount"])
        page_docs = list(docs[offset : offset + int(body["rowAmount"])])
        if not fail_page_two["active"] and page == 0:
            page_docs[0] = _doc("changed-0", issue_date="2024-06-27T00:00:00")
        return _json_response(_search_payload(len(docs), page_docs))

    transport = FakeTransport(handler)
    portal = Portal(config, transport=transport)
    store = NationalStore(tmp_path)

    with pytest.raises(SourceRequestError):
        inventory(
            date(2024, 6, 27),
            date(2024, 6, 27),
            resume=False,
            portal=portal,
            store=store,
        )
    run = store.latest_run()
    assert run is not None
    run_id = run["run_id"]
    calls_before_resume = len(transport.calls)
    fail_page_two["active"] = False

    resumed = inventory(
        date(2024, 6, 27),
        date(2024, 6, 27),
        resume=True,
        portal=portal,
        store=store,
    )

    assert resumed.status == "incomplete"
    assert "resume_mismatch" in (resumed.reason or "")
    assert len(transport.calls) - calls_before_resume == 1
    assert len(store.run_source_ids(run_id)) == 20
    assert "changed-0" not in store.run_source_ids(run_id)


def test_cli_inventory_returns_run_id_and_coverage_writes_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_dir = tmp_path / "data"
    output_path = tmp_path / "coverage.json"
    export_path = tmp_path / "offline_export.json"
    payload = _search_payload(3, _docs("cli", 3, "2024-06-27T00:00:00"))
    export_path.write_text(
        json.dumps(
            {
                "responses": [
                    {
                        "start": "2024-06-27",
                        "end": "2024-06-27",
                        "page": 0,
                        "payload": payload,
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    rc = national_main(
        [
            "inventory",
            "--from",
            "2024-06-27",
            "--to",
            "2024-06-27",
            "--offline-export",
            str(export_path),
            "--data-dir",
            str(data_dir),
        ]
    )
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    run_id = result["run_id"]

    assert rc == 0
    assert result["status"] == "completed"

    rc = national_main(
        [
            "coverage",
            "--run-id",
            run_id,
            "--data-dir",
            str(data_dir),
            "--output",
            str(output_path),
        ]
    )
    captured = capsys.readouterr()
    report = json.loads(output_path.read_text(encoding="utf-8"))

    assert rc == 0
    assert json.loads(captured.out)["coverage_path"] == str(output_path)
    assert report["run_id"] == run_id
    assert report["status"] == "completed"
    assert report["inventory"]["unique_source_ids"] == 3
    assert report["national_completeness"] == "unknown"


@pytest.mark.parametrize(
    "extra_args",
    [
        [],
        ["--live"],
    ],
)
def test_cli_inventory_rejects_missing_access_authorization(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    extra_args: list[str],
) -> None:
    data_dir = tmp_path / "data"

    rc = national_main(
        [
            "inventory",
            "--from",
            "2024-06-27",
            "--to",
            "2024-06-27",
            "--data-dir",
            str(data_dir),
            *extra_args,
        ]
    )
    captured = capsys.readouterr()

    assert rc == 2
    assert captured.err.strip() != ""
    assert not data_dir.exists()


def test_sitemap_parser_keeps_only_allowed_document_ids() -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>https://phapluat.gov.vn/legal-documents/172475</loc></url>
      <url><loc>https://phapluat.gov.vn/legal-documents/90bbf4e1-057f-ec00-7fc6-7d7f1c487a66</loc></url>
      <url><loc>https://phapluat.gov.vn/api/legal-documents/detail?docGUId=abc-123&amp;tabName=noidung</loc></url>
      <url><loc>https://phapluat.gov.vn/api/legal-documents/download?docGUId=blocked</loc></url>
      <url><loc>https://evil.example/legal-documents/999</loc></url>
      <url><loc>https://phapluat.gov.vn/legal-documents/172475</loc></url>
    </urlset>
    """

    ids = parse_sitemap_ids(xml, allowed_host="phapluat.gov.vn")

    assert ids == [
        "172475",
        "90bbf4e1-057f-ec00-7fc6-7d7f1c487a66",
        "abc-123",
    ]


def test_supplemental_ids_are_bucketed_and_do_not_inflate_run_inventory(
    tmp_path: Path,
) -> None:
    docs = [_doc("inventory-1", issue_date="2024-06-27T00:00:00")]
    portal = Portal(
        SourceConfig(page_size=10),
        transport=FakeTransport(_paged_handler(docs)),
    )
    store = NationalStore(tmp_path)
    coverage = inventory(
        date(2024, 6, 27),
        date(2024, 6, 27),
        resume=False,
        portal=portal,
        store=store,
    )
    run_id = coverage.run_id

    ingested = ingest_supplemental_ids(
        store,
        source="phapluat.gov.vn",
        ids=["172475"],
        discovery_kind="sitemap",
        run_id=run_id,
    )
    ingest_supplemental_records(
        store,
        [
            SourceRecord(
                source="phapluat.gov.vn",
                source_id="old-1",
                document_number="1/1990/QH12",
                issue_date=date(1990, 1, 1),
                title="Văn bản cũ",
                doc_group=None,
                doc_type="Luật",
                fields=("Chưa phân loại",),
                organs=("Quốc hội",),
                raw={},
            )
        ],
        discovery_kind="ids_file",
        run_id=run_id,
        range_start=date(2024, 1, 1),
        range_end=date(2024, 12, 31),
    )
    sitemap_record = store.get_source_record("phapluat.gov.vn", "172475")
    old_record = store.get_source_record("phapluat.gov.vn", "old-1")
    updated = build_coverage(run_id, store)

    assert ingested == 1
    assert sitemap_record is not None
    assert sitemap_record["date_bucket"] == "undated"
    assert sitemap_record["group_bucket"] == "unknown_group"
    assert sitemap_record["field_bucket"] == "unclassified"
    assert old_record is not None
    assert old_record["date_bucket"] == "outside_range"
    assert old_record["group_bucket"] == "unknown_group"
    assert old_record["field_bucket"] == "unclassified"
    assert updated.inventory.unique_source_ids == 1
    assert updated.discoveries["search"] == 1
    assert updated.discoveries["sitemap"] == 1
    assert updated.discoveries["ids_file"] == 1


def test_offline_transport_matches_requested_date_and_page(tmp_path: Path) -> None:
    export_path = tmp_path / "offline.json"
    export_path.write_text(
        json.dumps(
            {
                "responses": [
                    {
                        "start": "2024-06-27",
                        "end": "2024-06-27",
                        "page": 0,
                        "payload": _search_payload(
                            1, [_doc("offline-1", issue_date="2024-06-27T00:00:00")]
                        ),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    transport = OfflineTransport.from_file(export_path)
    portal = Portal(SourceConfig(), transport=transport)

    page = portal.search(date(2024, 6, 27), date(2024, 6, 27), page=0, size=10)

    assert [record.source_id for record in page.records] == ["offline-1"]
    assert page.reported_total == 1


SITEMAP_ROOT_XML = """<?xml version="1.0" encoding="UTF-8"?>
<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <sitemap><loc>https://phapluat.gov.vn/legal-1.xml</loc></sitemap>
  <sitemap><loc>https://phapluat.gov.vn/legal-2.xml</loc></sitemap>
</sitemapindex>
"""


def _urlset_xml(entries: list[str]) -> str:
    locations = "".join(f"<url><loc>{entry}</loc></url>" for entry in entries)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
        f"{locations}</urlset>"
    )


SITEMAP_CHILDREN: dict[str, str] = {
    "https://phapluat.gov.vn/legal-1.xml": _urlset_xml(
        [
            "https://phapluat.gov.vn/legal-documents/172475",
            "https://phapluat.gov.vn/legal-documents/172475",
            "https://phapluat.gov.vn/api/legal-documents/detail?docGUId=abc-123",
        ]
    ),
    "https://phapluat.gov.vn/legal-2.xml": _urlset_xml(
        [
            "https://phapluat.gov.vn/download/evil-host",
            "https://evil.example.com/legal-documents/999",
            "https://phapluat.gov.vn/legal-documents/%2e%2e",
            "https://phapluat.gov.vn/api/legal-documents/download?docGUId=abc-123",
        ]
    ),
}


def _offline_sitemap_config() -> SourceConfig:
    return SourceConfig(
        sitemap_child_paths=frozenset({"/legal-1.xml", "/legal-2.xml"}),
    )


def test_portal_crawls_sitemap_index_and_deduplicates_ids_before_writes() -> None:
    entries: list[dict[str, Any]] = [
        {"kind": "sitemap", "url": "https://phapluat.gov.vn/sitemap.xml", "body": SITEMAP_ROOT_XML}
    ]
    entries.extend(
        {"kind": "sitemap", "url": url, "body": body}
        for url, body in SITEMAP_CHILDREN.items()
    )
    transport = OfflineTransport(entries)
    portal = Portal(_offline_sitemap_config(), transport=transport)

    ids = portal.sitemap_ids()

    assert ids == ["172475", "abc-123"]
    report = portal.last_sitemap_report
    assert report is not None
    assert report["status"] == "completed"
    assert report["files_fetched"] == 3
    assert report["unique_ids"] == 2
    assert report["duplicate_id_count"] == 1
    assert report["partial"] is False
    skipped_reasons = report["skipped_counts"]
    assert skipped_reasons.get("host_not_allowed") == 1
    assert skipped_reasons.get("path_not_allowed") >= 2


def test_portal_sitemap_crawler_stops_on_limits() -> None:
    urls = [f"https://phapluat.gov.vn/legal-{index}.xml" for index in range(1, 12)]
    config = SourceConfig(
        sitemap_child_paths=frozenset({path.replace("https://phapluat.gov.vn", "") for path in urls}),
        sitemap_max_files=3,
        sitemap_max_depth=1,
        sitemap_max_ids=1,
    )
    root = '<?xml version="1.0"?><sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
    root += "".join(
        f"<sitemap><loc>https://phapluat.gov.vn{path}</loc></sitemap>"
        for path in sorted(config.sitemap_child_paths)
    )
    root += "</sitemapindex>"
    entries: list[dict[str, Any]] = [
        {"kind": "sitemap", "url": "https://phapluat.gov.vn/sitemap.xml", "body": root}
    ]
    for url in urls:
        entries.append(
            {
                "kind": "sitemap",
                "url": url,
                "body": _urlset_xml(
                    [
                        f"https://phapluat.gov.vn/legal-documents/doc-{index:02d}"
                        for index in range(1, 6)
                    ]
                ),
            }
        )
    transport = OfflineTransport(entries)
    portal = Portal(config, transport=transport)

    ids = portal.sitemap_ids()

    assert len(ids) == 1
    assert ids == ["doc-01"]
    report = portal.last_sitemap_report
    assert report["files_fetched"] <= 3
    assert report["truncated"] is True
    assert report["partial"] is True
    assert report["stop_reason"] in {"file_limit", "id_limit", "depth_limit"}


def test_portal_sitemap_skips_unauthorized_children_without_requests() -> None:
    transport = OfflineTransport(
        [
            {
                "kind": "sitemap",
                "url": "https://phapluat.gov.vn/sitemap.xml",
                "body": SITEMAP_ROOT_XML,
            },
            {
                "kind": "sitemap",
                "url": "https://phapluat.gov.vn/legal-1.xml",
                "body": _urlset_xml(
                    ["https://phapluat.gov.vn/legal-documents/auth-child"]
                ),
            },
            {
                "kind": "sitemap",
                "url": "https://phapluat.gov.vn/legal-2.xml",
                "body": _urlset_xml(
                    ["https://phapluat.gov.vn/legal-documents/unauth-child"]
                ),
            },
        ]
    )
    config = SourceConfig(
        sitemap_child_paths=frozenset({"/legal-1.xml", "/legal-2.xml"})
    )
    portal = Portal(
        config,
        live=True,
        authorization=_authorization(
            allowed_paths=frozenset({"/sitemap.xml", "/legal-1.xml"})
        ),
        transport=transport,
    )

    ids = portal.sitemap_ids()

    assert ids == ["auth-child"]
    report = portal.last_sitemap_report
    assert report["files_fetched"] == 2
    assert report["partial"] is True
    assert report["skipped_counts"].get("not_authorized") == 1
    assert report["stop_reason"] is None


def test_portal_sitemap_blocks_real_quota_and_captcha_failures() -> None:
    transport = OfflineTransport(
        [
            {
                "kind": "sitemap",
                "url": "https://phapluat.gov.vn/sitemap.xml",
                "status": 429,
            }
        ]
    )
    portal = Portal(SourceConfig(max_retries=0), transport=transport)
    with pytest.raises(SourceBlockedError) as excinfo:
        portal.sitemap_ids()
    assert excinfo.value.reason == "http_429"
    assert portal.last_sitemap_report["status"] == "blocked"

    transport = OfflineTransport(
        [
            {
                "kind": "sitemap",
                "url": "https://phapluat.gov.vn/sitemap.xml",
                "status": 200,
                "body": "Captcha check",
            }
        ]
    )
    portal = Portal(SourceConfig(), transport=transport)
    with pytest.raises(SourceBlockedError) as excinfo:
        portal.sitemap_ids()
    assert excinfo.value.reason == "captcha"


def test_offline_transport_replays_sitemap_files_by_url(tmp_path: Path) -> None:
    export = {
        "responses": [
            {
                "kind": "sitemap",
                "url": "https://phapluat.gov.vn/sitemap.xml",
                "body": SITEMAP_ROOT_XML,
            },
            {
                "kind": "sitemap",
                "url": "https://phapluat.gov.vn/legal-1.xml",
                "body": _urlset_xml(
                    ["https://phapluat.gov.vn/legal-documents/172475"]
                ),
            },
            {
                "kind": "sitemap",
                "url": "https://phapluat.gov.vn/legal-2.xml",
                "body": _urlset_xml(
                    ["https://phapluat.gov.vn/legal-documents/abc-123"]
                ),
            },
        ]
    }
    export_path = tmp_path / "offline_sitemap.json"
    export_path.write_text(json.dumps(export), encoding="utf-8")
    transport = OfflineTransport.from_file(export_path)
    portal = Portal(_offline_sitemap_config(), transport=transport)

    assert portal.sitemap_ids() == ["172475", "abc-123"]

    missing_path = tmp_path / "missing_sitemap.json"
    missing_path.write_text(
        json.dumps(
            {
                "responses": [
                    {
                        "kind": "sitemap",
                        "url": "https://phapluat.gov.vn/sitemap.xml",
                        "body": SITEMAP_ROOT_XML,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    transport = OfflineTransport.from_file(missing_path)
    portal = Portal(_offline_sitemap_config(), transport=transport)
    with pytest.raises(OfflineResponseMissingError):
        portal.sitemap_ids()


def test_parse_sitemap_ids_rejects_index_roots_and_malformed_xml() -> None:
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
        "<url><loc>https://phapluat.gov.vn/legal-documents/172475</loc></url>"
        "</urlset>"
    )
    assert parse_sitemap_ids(xml, allowed_host="phapluat.gov.vn") == ["172475"]

    with pytest.raises(SchemaMismatchError):
        parse_sitemap_ids(
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
            "<sitemap><loc>https://phapluat.gov.vn/legal-1.xml</loc></sitemap>"
            "</sitemapindex>",
            allowed_host="phapluat.gov.vn",
        )
    assert parse_sitemap_ids(
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
        "<url><loc>https://phapluat.gov.vn/legal-documents/bad</loc>"
        "<nested><loc>https://phapluat.gov.vn/legal-1.xml</loc></nested>"
        "</url></urlset>",
        allowed_host="phapluat.gov.vn",
    ) == ["bad"]
    with pytest.raises(SchemaMismatchError):
        parse_sitemap_ids("not xml", allowed_host="phapluat.gov.vn")


def test_portal_rejects_unsafe_sitemap_urls() -> None:
    cases = [
        "http://phapluat.gov.vn/legal-documents/doc-http",
        "https://phapluat.gov.vn:8080/legal-documents/doc-port",
        "https://user:pass@phapluat.gov.vn/legal-documents/doc-userinfo",
        "https://phapluat.gov.vn/download/doc-download",
        "https://phapluat.gov.vn/legal-documents/x%2e%2e",
        "https://evil.example.com/legal-documents/doc-host",
    ]
    transport = OfflineTransport(
        [
            {
                "kind": "sitemap",
                "url": "https://phapluat.gov.vn/sitemap.xml",
                "body": _urlset_xml(cases),
            }
        ]
    )
    portal = Portal(SourceConfig(), transport=transport)
    assert portal.sitemap_ids() == []
    report = portal.last_sitemap_report
    assert report["status"] == "completed"
    assert report["unique_ids"] == 0
    reasons = report["skipped_counts"]
    assert reasons.get("insecure_scheme") == 1
    assert reasons.get("port_not_allowed") == 1
    assert reasons.get("userinfo_not_allowed") == 1
    assert reasons.get("host_not_allowed") == 1
    assert reasons.get("path_not_allowed") == 2


def test_portal_sitemap_direct_urlset_and_cycle_dedup() -> None:
    transport = OfflineTransport(
        [
            {
                "kind": "sitemap",
                "url": "https://phapluat.gov.vn/sitemap.xml",
                "body": _urlset_xml(
                    ["https://phapluat.gov.vn/legal-documents/direct-1"]
                ),
            }
        ]
    )
    portal = Portal(SourceConfig(), transport=transport)
    assert portal.sitemap_ids() == ["direct-1"]
    assert portal.last_sitemap_report["files_fetched"] == 1

    root = """<?xml version="1.0" encoding="UTF-8"?>
<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <sitemap><loc>https://phapluat.gov.vn/sitemap.xml</loc></sitemap>
  <sitemap><loc>https://phapluat.gov.vn/legal-1.xml</loc></sitemap>
</sitemapindex>"""
    legal_1 = """<?xml version="1.0" encoding="UTF-8"?>
<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <sitemap><loc>https://phapluat.gov.vn/sitemap.xml</loc></sitemap>
  <sitemap><loc>https://phapluat.gov.vn/legal-2.xml</loc></sitemap>
</sitemapindex>"""
    transport = OfflineTransport(
        [
            {"kind": "sitemap", "url": "https://phapluat.gov.vn/sitemap.xml", "body": root},
            {"kind": "sitemap", "url": "https://phapluat.gov.vn/legal-1.xml", "body": legal_1},
            {
                "kind": "sitemap",
                "url": "https://phapluat.gov.vn/legal-2.xml",
                "body": _urlset_xml(
                    ["https://phapluat.gov.vn/legal-documents/cycle-doc"]
                ),
            },
        ]
    )
    config = SourceConfig(
        sitemap_child_paths=frozenset({"/legal-1.xml", "/legal-2.xml"})
    )
    portal = Portal(config, transport=transport)
    assert portal.sitemap_ids() == ["cycle-doc"]
    report = portal.last_sitemap_report
    assert report["files_fetched"] == 3
    assert report["skipped_counts"].get("duplicate_url", 0) >= 1
    assert report["partial"] is False


def test_portal_sitemap_malformed_xml_and_quota_stop_as_blocked() -> None:
    transport = OfflineTransport(
        [
            {
                "kind": "sitemap",
                "url": "https://phapluat.gov.vn/sitemap.xml",
                "body": "<sitemapindex",
            }
        ]
    )
    portal = Portal(SourceConfig(), transport=transport)
    with pytest.raises(SchemaMismatchError):
        portal.sitemap_ids()
    assert portal.last_sitemap_report["status"] == "blocked"

    transport = OfflineTransport(
        [
            {
                "kind": "sitemap",
                "url": "https://phapluat.gov.vn/sitemap.xml",
                "body": SITEMAP_ROOT_XML,
            },
            {
                "kind": "sitemap",
                "url": "https://phapluat.gov.vn/legal-1.xml",
                "body": _urlset_xml(
                    ["https://phapluat.gov.vn/legal-documents/quota-doc"]
                ),
            },
            {
                "kind": "sitemap",
                "url": "https://phapluat.gov.vn/legal-2.xml",
                "body": _urlset_xml(
                    ["https://phapluat.gov.vn/legal-documents/over-quota"]
                ),
            },
        ]
    )
    portal = Portal(
        _offline_sitemap_config(),
        live=True,
        authorization=_authorization(
            allowed_paths=frozenset(
                {"/sitemap.xml", "/legal-1.xml", "/legal-2.xml"}
            ),
            max_requests=2,
        ),
        transport=transport,
    )
    with pytest.raises(SourceBlockedError) as excinfo:
        portal.sitemap_ids()
    assert excinfo.value.reason == "request_budget_exhausted"
    assert portal.last_sitemap_report["status"] == "blocked"
    assert portal.last_sitemap_report["files_fetched"] == 2
    assert portal.requests_made == 2
