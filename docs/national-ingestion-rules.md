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

## 5. Two-role review workflow

- Every change candidate is visible through `review list` / `review show` (candidates LEFT JOIN review items, decisions, and rules), including candidates without votes; states are derived (`needs_evidence`, `ready_for_review`, `awaiting_second_review`, `approved`, `rejected`, `superseded`).
- Approval requires explicit `source_maintainer` and `legal_reviewer` decisions from two different people (NFC + whitespace + casefold normalized), an identical canonical proposal hash, a `ready` snapshot containing both current legal/parse revisions, a valid source citation, and current source/target revisions.
- Proposals must carry ISO dates with `valid_to > valid_from` and `verified_until >= valid_from`, explicit booleans for `central` and `applies`, local regions only for local scope, and no regions for central scope. `repeal`/`suspend` candidates require `applies=false`.
- Missing target coordinates, missing/ambiguous/exception effective dates, conflicts, or ambiguous duplicate document numbers require a non-empty `correction_basis`; target documents are resolved by document ID first and normalized number only as a legacy fallback, and target coordinates are derived from the target span path without wildcard labels.
- One valid vote per role and candidate; replaying an identical decision returns the prior result, while silently replacing a vote, using the same person for both roles, or mismatching proposals is rejected. The first approval stores `rule_id=NULL` and the proposal in `scope_json`; only the second matching approval creates/updates the single candidate rule, links both votes, and updates candidate state atomically.
- `needs_review` invalidates existing valid votes and returns the candidate for supplementation; `rejected` closes the candidate and cannot be reopened. Decisions never mutate the extracted candidate evidence text or target fields.
- Changing the current source or target legal/parse revision invalidates dependent votes and rules (source candidates become `superseded`; target-only invalidation marks candidates `needs_review`). Re-approval after invalidation requires two fresh matching votes and updates the existing rule rather than creating a second one.
- Parsed activation, old-candidate retirement, dependency invalidation, and new-candidate persistence commit in one SQLite transaction after the parsed object is safely written and hash-verified.
- `approve_rule` is test-fixture-only; production CLI/sync/acceptance paths must use the review decision workflow and never auto-approve candidates.

## 6. Metadata provenance and evidence-based enrichment

- Stored raw responses are re-read by `(source, source_id, tab, response_hash)` and their SHA-256 is verified before normalization; merged metadata is never written onto both tab rows. `noidung` and `tomtat` rows keep their own URL, fetched_at, response hash, tab, metadata, and legal-content link; content taken from `tomtat` is marked with that tab/hash.
- Response pairing is deterministic: an existing metadata-evidence summary hash, or a unique legal-content link, or a unique matching fetched_at; when a pair cannot be established, no arbitrary latest response is chosen.
- Search, detail, and backfill share the name-first metadata normalizer. Numeric IDs are decoded only through an explicit official taxonomy (`official=true`) matching the portal source and applicable on the document date; the taxonomy bytes are archived under `objects/taxonomy/<sha256>.json` and its hash is stored on evidence rows. Conflicting or ambiguous mappings are rejected.
- Migration 8 stores `source_metadata_evidence` per legal revision with field name, value, evidence type (`official`/`inferred`), field path, source hash/tab, and taxonomy hash. `majors` entries are stored only as `inferred` field hints: they never fill `doc_group`, never count as official `fields`, and never change the legal content hash.
- Metadata values from two tabs or sources that disagree produce `metadata_conflict` review items and enrich `conflict` field status; they are never silently merged. Empty/unclassified incoming values never wipe good existing fields/groups; authentic official corrections replace the current field/organ/region set through a new legal revision via `store_document`, leaving old objects/revisions untouched.
- `national enrich` replays IDs from `--ids-file` in central-first priority. Modes are `--from-store` (hash-verified replay), `--live --live-policy FILE --save-export FILE`, or `--offline-export FILE`. Live exports contain raw base64 response bytes, response hash, URL, fetched_at, source ID/tab, and only non-secret `content-type` headers.
- Enrich reports per-field status `resolved`, `unchanged`, `unavailable`, `blocked`, or `conflict`. Blocked attachments stay blocked and unpermitted `/download` paths are never fetched; scanned-but-unverified attachments enter OCR review only if explicitly permitted; without official text a document stays `metadata_only`/`empty` with zero spans, no vectors, and no citations.
- Replaying the same input twice must not create a new legal revision or review item; inferred evidence and per-tab response metadata refresh provenance only.

## 7. Bounded sitemap discovery

- Sitemap crawling is optional supplemental discovery only: it records `discoveries` of kind `sitemap` and never creates page records or a `pending_fetch` queue, never calls detail endpoints, and never competes with `search` discovery counts.
- The sitemap parser distinguishes `sitemapindex` and `urlset` roots with or without XML namespaces, reads only direct child `sitemap/loc` or `url/loc` entries, ignores nested elements, and fails with `schema_mismatch` on malformed XML or DTD/entity declarations.
- Sitemap URLs and document locations require HTTPS on an allowed host with no userinfo, no non-default port, no forbidden `/download` path, and no encoded path traversal. Every location and child URL is deduplicated before any GET, and document IDs are deduplicated before any write.
- Default crawl limits are depth 2, 8 files including the root, 10 MiB cumulative bytes, and 50,000 unique IDs, in addition to per-response byte limits, retry limits, and the live request budget. The crawl report records fetched files, bytes, new/existing/duplicate IDs, skipped reasons, truncation, partial status, and stop reason.
- Child sitemap paths must be explicitly allowlisted in `SourceConfig.sitemap_child_paths`. A child path also requires the exact path in `LiveAuthorization.allowed_paths`; authorization of the parent sitemap never extends to child paths. A missing child authorization sends no request, records the skipped reason, and marks the report `partial`.
- Sitemap scanning runs after central seeds, inventory, and priority pending fetch (and optional rechecks), writes results to the recent inventory `run_id`, and updates coverage before snapshot closure. Blocking errors, CAPTCHA, HTTP 429, or exhausted request budgets stop the sync as `blocked` rather than returning a successful empty result.
- Offline replay matches sitemap XML responses by URL. A missing offline sitemap file raises an explicit offline-missing error rather than silently returning no IDs.

## 8. Independent reference-inventory reconciliation

- A reference inventory JSON must declare `publisher` (issuing unit), `source_url`, `cutoff_date`, `scope` (`date_from`, `date_to`, `level`/`levels`, `doc_types`, `regions`), non-empty `coverage_criteria`, `original_document` (`url` and 64-hex `sha256`; optional `path` is hash-verified when present), `verification` (`verified_by`, `verified_at`, explicit `independent: true`, `authority`, `scope_basis`), and a non-empty `identifiers` list. Each identifier needs a valid ISO `issue_date` and either `source` + `source_id` or a document number, plus any available organs, regions, doc type, level, title, and URL.
- Completeness cannot be asserted with a `complete`/`is_complete` flag, a search API total, or a same-source sitemap. Such shortcut inputs fail validation. Invalid or tampered files fail loudly and never overwrite an existing good coverage report; coverage writes remain atomic.
- Matching uses `(source, source_id)` first when the identifier belongs to a source system present in the dataset. For a different identifier system it requires a unique match on normalized document number, issuing organ, region, and issue date. Duplicate reference identifiers, out-of-scope entries, ambiguous matches, missing reference IDs, and corpus IDs outside the reference inventory are reported separately.
- Reconciliation reports run, whole-store, and snapshot scopes separately (snapshot scope is populated when `snapshot --coverage-run-id` writes coverage). It compares identifier sets, not only totals, and uses the unique valid in-scope reference identifiers as the denominator. It reports discovered, with-content, searchable, and reviewed-applicability tiers overall and by central/unknown/local level, with ratios for each tier.
- Without a full independent national reference inventory, `national_completeness` stays `unknown` and national ratios are `null`; a narrow reference scope only produces ratios for that scope. A full national scope reports `incomplete` while reference IDs are missing, ambiguous, or unexplained corpus IDs remain outside the inventory; it reports `complete` for inventory reconciliation only when every valid unique reference ID is matched and no unexplained discrepancy remains. Complete IDs never imply full text, searchability, or reviewed applicability; those remain separate tier ratios and quality gaps with the cutoff date.
- `national coverage` and `national snapshot --coverage-run-id` accept `--reference-inventory FILE`. Reference missing lists are evidence for staged, approved enrichment only: they never trigger network requests, auto-fetch, daemon expansion, or fetching of sitemap-only IDs. Scheduling keeps verified central seeds first, then inventory, priority pending fetch (central, unknown, local), and rechecks; live quota rules remain unchanged.

## 9. Snapshot isolation and serving pointer

- Migration 9 freezes per-member snapshot metadata in SQLite keyed by `(snapshot_id, revision_id)` inside the `create_snapshot` transaction: document identity, number, title, organ, fields, regions, level, source mappings, provenance, and the selected revision. Its canonical JSON has a stable hash and never includes sync timestamps.
- Each snapshot copies its coverage to `releases/<snapshot_id>/coverage.json` with a recorded SHA-256; existing `runs/.../coverage.json` files stay untouched. Historic snapshots keep their original state, including early snapshots that had no coverage copy.
- Manifest v2 embeds the frozen metadata with its hash, coverage hash, profile, and pinned vector configuration (`model`, score type, preprocessing, `chunking_version`). Replaying an already published snapshot verifies hash, IDs, revisions, and profile, then uses the original published manifest artifact rather than rebuilding from current catalog state or regressing `ready` to `publishing`.
- `national migrate-snapshots --check` inspects manifest v1 read-only before any write; migration builds snapshot metadata only from stored `graph.documents`, revisions, catalog, and edges, never filling gaps from current values, and stops on missing artifacts, hash mismatches, or ambiguous mappings. Manifest v1 bytes are never rewritten.
- Graph publication adds a `SnapshotDocument` node uniquely keyed by snapshot and revision with display labels, organ/region/field relationships, source links, and confidence. It only shares immutable identities/content with matching hashes, never deletes shared edges, and never overwrites `is_current`, `superseded_by`, or child data of older revisions; re-publication is idempotent.
- Search, passage, related, number, vector, answer, and acceptance queries read snapshot-scoped metadata and the pinned vector config; `assert_hybrid_ready` requires the exact pinned config instead of guessing the latest vector record. Guarded reads verify snapshot token, hash, and scope before and after reading.
- The serving snapshot pointer lives in the catalog, initialized from the currently served snapshot; publishing a candidate snapshot never moves it. `national activate --snapshot-id ID` is the only atomic switch, after verifying SQLite integrity, manifest hash, graph, coverage, and index status. The API and `/national/*` routes serve only the pointer, never trial `ready` snapshots; `sync` applies the same gate and reuses a snapshot only when revisions, metadata hash, comparable coverage content, profile, and vector config all match. Old-snapshot replay never auto-activates or restores invalidated approvals.

## 10. QA retrieval and citation discipline

- Hybrid retrieval validates snapshot revision and legal-content hash, drops non-finite scores, and filters fulltext/vector candidates before RRF using calibrated thresholds keyed by model, model version, preprocessing, and score kind. Thresholds live with calibration config; the near-synonym and fabricated-name calibration set is separate from the 60-case acceptance set.
- A hybrid candidate must match at least one discriminative query token in title/content/number, or match an exact requested coordinate. A document-number match alone only supports document-only navigation/validity questions; when additional discriminative topic terms are present, the record must support those terms or an exact requested coordinate. Common legal words such as `nghị quyết` never qualify a passage by themselves; a fabricated name such as `Nghị quyết Sao Hỏa Lam` or a real document number with a nonexistent topic returns `out_of_coverage` in both fulltext and hybrid.
- Exact document numbers and coordinates keep priority. When a specific article/clause/point is requested but absent, search returns no substitute passage from the same document. Parent and related passages are auxiliary (`match_reason=parent|related`) and are not treated as answerable evidence.
- Lookup answers cite only the passage actually quoted (one citation); synthesis and applicability conclusions retain every citation actually used. Auxiliary-only evidence yields `out_of_coverage` / `no_evidence_in_snapshot`; review-flagged evidence yields `insufficient_evidence` / `evidence_requires_review`; failed citation verification yields `insufficient_evidence` / `citation_verification_failed`, all without citations. Duplicate document numbers still require clarification.
- Acceptance evaluation matches citations one-to-one on source ID, document number, structural path, and exact quote; duplicate, extra, wrong, or missing citations fail the case. The synthetic `national acceptance` command exits non-zero on any wrong case, unstable repeat, or missing run, and its committed report is generated only from the real run (60/60 in both modes, precision and recall 1, no extra citations).
- `national acceptance-real` runs against an existing snapshot using the real configured model, `Neo4jSearchBackend`, `answer`, and `citation_for`, without writing to the snapshot and without sample rules or the lexical test provider. Expectations in `acceptance_real_cases.json` are verified from independent source data/hash/path/quote, not from QA output; stale hashes, missing model/index, or absent data are reported as `blocked` and never count as pass. The `37/2024/QH15` Article 2 quote keeps the Article 3 exception sentence; `285/2024/NQ-HĐND` refuses citation on the verified zero-span revision; the `14/2024/QĐ-UBND` Bình Phước/Bình Dương pair exercises both duplicate clarification and jurisdiction selection; the single available Lâm Đồng `134/2026/QĐ-UBND` candidate is verified by the jurisdiction-choice case. Enriched revision expectations for sources `168393`, `168247`, and `4ed7cb00-f83b-11f1-b109-2b0e0b56980e` were updated only after checking the original raw response objects (SHA-256 verified) and normalized legal payloads. `03/2017/TT-BVHTTDL` and duplicate-number clarification for `134/2026/QĐ-UBND` are explicitly out of scope until their required source data exists.
