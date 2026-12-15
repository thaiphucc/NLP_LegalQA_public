# National Corpus Ingestion Rules

These rules are mandatory for every national-corpus crawl, backfill, recheck, and scheduler round.

## 1. Central-first priority

Ingest central-level legal documents before local documents:

1. **Central** (`priority=0`): Quốc hội, Ủy ban Thường vụ Quốc hội, Chủ tịch nước, Chính phủ, Thủ tướng Chính phủ, Bộ/cơ quan ngang bộ, TANDTC, VKSNDTC. Typical number suffixes/patterns: `.../QHxx`, `.../NĐ-CP`, `.../QĐ-TTg`, `.../NQ-CP`, `.../TT-<bộ>`.
2. **Unknown/ambiguous** (`priority=1`): missing issuer/number hints; fetch after central and before local.
3. **Local** (`priority=2`): HĐND/UBND tỉnh, thành phố, quận, huyện, thị xã; typical patterns `.../QĐ-UBND`, `.../NQ-HĐND`, `.../QĐ-HĐND`.

Rationale: central documents have the highest legal authority and are most likely to be asked about; they also govern local documents.

The ordering applies to:

- detail-fetch candidates (`fetch_documents`)
- the persistent `pending_fetch` queue
- rotated recheck ordering
- scheduler/daemon rounds

Implementation details (`src/legal_scraper/national/priority.py` + `sync.py` + `central_seeds.py`):

- **Verified central seed registry is mandatory and runs before inventory search.** CLI `sync` loads source-specific central seeds (`src/legal_scraper/national/central_seeds.py`, override with `--central-seeds-file`). Seed detail fetches run before recent/history search can consume live request budget, and unfetched seeds stay in the central-priority pending queue. Seeds must be verified central source IDs; never put local IDs in the seed registry.
- All inventory tasks (recent first so the newest search window is discovered, then history) enqueue discovered IDs into one shared pending queue before detail fetching.
- The pending queue is sorted by `(priority, recency, source_id)`: central newest first, central older, unknown, then local.
- Recheck tasks run after new central-first detail fetching so recheck traffic cannot consume the fetch budget before new central documents.
- Expand the seed registry only with source IDs verified to resolve to central documents; a broken seed is a regression because it runs before all discovery.
- A stale/failing seed is isolated from the main run status: its error is recorded in the `central_seed` task report and `warnings`, the failed seed ID is excluded from the same-run pending queue, surviving/unfetched seeds remain queued central-first, and later discovery/ingestion continues.
- `--max-fetch` and live request budgets are applied **after** central-first ordering, so a budget cap must never let local documents starve central ones.

## 2. Priority is not a legal conclusion

- Priority is an ingestion scheduling hint only. It does not decide applicability, effect status, or validity.
- Do not infer central/local solely from an ambiguous `Quyết định`/`Nghị quyết` label. Use issuer metadata first; number patterns only as a fallback; otherwise classify as unknown.
- `doc_group` remains unknown when the source does not provide it; do not fabricate it from unstable numeric IDs.
- Jurisdiction/region derived from issuer names is `derived_from_issuer`, not a confirmed legal scope.

## 3. Completeness and tier coverage

- Central-first must not permanently exclude local documents: after the central backlog within the approved scope is fetched, continue with unknown and local queues.
- Never bypass live authorization, rate limits, host/path allowlists, or response-size limits for priority.
- Every run must keep separate coverage counts by `level` (`central`, `local`, `unknown`) and by source/document.

## 4. Review and publication gates

- Unreviewed change candidates and applicability rules stay `pending_review` / `insufficient_evidence`; priority never auto-approves them.
- Amendment quotes and unknown targets must remain visibly review-flagged.
- Publish only `ready` snapshots with matching manifests, hashes, exact offsets, and fulltext index online.
- Annex and form headings (`PHỤ LỤC [SỐ] <number/Roman>`, `BIỂU MẪU [SỐ] <number/Roman>`) open their own sections only on a full-line match; reference sentences, numbered clauses and quoted amendment text must never open a section.
- An annex/form table starts only with a real header token, at least two non-empty cells and a following pipe row; it stops before layout fragments, `Người lập biểu ...` signatures, `Ghi chú:`, headings and new annexes. Sparse body rows are kept, and a missing real title or unit keeps the table review-flagged.
- Post-table `Ghi chú:` notes become `annex_note` spans under the table of the same section with exact offsets; notes without a parent table are preserved with `unbound_annex_note` and `review_required=True`.
- `annex_note` spans never produce change candidates. A citation for an annex note requires its parent table in the same revision/section with valid title and units.
- Reparse is idempotent: running `reparse` again without parser changes must report `reparsed=0` and create no new candidates while preserving old parsed objects and legal hashes.
