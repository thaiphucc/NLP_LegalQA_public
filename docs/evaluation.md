# Evaluation Summary

This page summarizes a sanitized snapshot of the internal evaluation results from the original coursework repository. Raw legacy QA datasets, row-level model outputs, private credentials, generated databases, and large experiment artifacts are intentionally omitted from this public portfolio release. The frozen agent evaluation set included below contains only public questions, exact required evidence UIDs, and expected outcome labels.

## What Was Evaluated

- Basic RAG retrieval over the legal corpus.
- Hybrid retrieval using graph/full-text search plus dense retrieval.
- Reranking and result aggregation variants.
- LLM answer generation with zero-shot, few-shot, and fine-tuned model settings.

## Retrieval Baseline

The basic RAG baseline was evaluated on 200 QA examples:

| Metric | Score |
| --- | ---: |
| Recall@1 | 0.344 |
| Recall@3 | 0.445 |
| Recall@5 | 0.489 |
| Recall@10 | 0.574 |
| Precision@1 | 0.370 |
| Precision@3 | 0.175 |
| MRR | 0.463 |

## Retrieval Ablations

The full pipeline was compared against ablations that remove hybrid retrieval, heuristic filtering, or change aggregation. Scores below are averaged summaries from 200 examples.

### Gemma Judge Configuration

| Config | Recall@1 | Recall@5 | Recall@10 | Precision@1 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| agg_borda | 0.493 | 0.668 | 0.710 | 0.600 | 0.694 |
| agg_max | 0.465 | 0.674 | 0.731 | 0.575 | 0.696 |
| full_pipeline | 0.474 | 0.645 | 0.699 | 0.575 | 0.679 |
| no_heuristic | 0.413 | 0.640 | 0.701 | 0.465 | 0.603 |
| no_hybrid | 0.476 | 0.649 | 0.702 | 0.590 | 0.678 |

### Gemini Flash Judge Configuration

| Config | Recall@1 | Recall@5 | Recall@10 | Precision@1 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| agg_borda | 0.488 | 0.669 | 0.695 | 0.595 | 0.692 |
| agg_max | 0.495 | 0.677 | 0.719 | 0.610 | 0.713 |
| full_pipeline | 0.499 | 0.671 | 0.711 | 0.610 | 0.703 |
| no_heuristic | 0.457 | 0.628 | 0.692 | 0.515 | 0.635 |
| no_hybrid | 0.493 | 0.644 | 0.687 | 0.595 | 0.678 |

## LLM Answer Quality

LLM answer quality was evaluated with automatic text overlap metrics and an LLM judge rubric for legal accuracy, citation correctness, completeness, hallucinated citation handling, structure, and overall score.

| Model config | BLEU | ROUGE-L | METEOR | Judge overall |
| --- | ---: | ---: | ---: | ---: |
| Gemini Flash zero-shot | 0.290 | 0.476 | 0.527 | 8.590 |
| Gemini Flash few-shot | 0.311 | 0.493 | 0.522 | 8.185 |
| Gemma 4 zero-shot | 0.293 | 0.481 | 0.558 | 8.488 |
| Gemma 4 few-shot | 0.348 | 0.516 | 0.592 | 8.363 |
| Fine-tuned local model | 0.281 | 0.483 | 0.495 | 4.948 |

## Takeaways

- Hybrid retrieval, reranking, and aggregation helped the system retrieve more legally relevant context than the basic RAG baseline.
- Removing heuristic filtering reduced retrieval quality most clearly in the ablation tables.
- The hosted zero-shot and few-shot LLM settings produced stronger judged answer quality than the small fine-tuned local model.
- The fine-tuned model remains useful as a reproducible local experiment, but the best public-facing QA path is the graph/vector RAG pipeline with a stronger external LLM endpoint.

## Adaptive Research Agent Evaluation (Frozen Set v1)

This section reports the new adaptive research-agent work; it is separate from the original Graph RAG coursework evaluation above. The frozen set, agent loop, verification, and comparison harness are new additions.

### Setup

- **Frozen set:** `qa_dataset/research_agent_freeze_v1.jsonl` — 11 hand-reviewed cases across 9 groups, 9 cases with required evidence (12 exact UIDs total), plus one clarification case and one refusal case. Dataset SHA-256: `0a3a3506c6aa326ba6d7cd770b2fe85e0f2cca008a9ecf50f790f0e2de1be696`.
- **Corpus/model:** the 12-document parsed snapshot plus amendments (7,689 nodes, 7,557 relationships, 470 amendment records), embedded and reranked locally in isolated Neo4j; `deepseek-v4.1-flash` via OpenCode Go for every arm.
- **Scoring:** exact required evidence UIDs compared by `::` segments (no substring or parent/child credit); `unsafe answered` means an answer on a case whose expected outcome was clarification/refusal, or an answer missing any required evidence. Reference answers are never passed to the model.
- **Arms:** legacy retrieval pipeline (reference, no claim verification); one-shot retrieval with the same source, observation cap (24,000 chars), and verification; adaptive agent with default limits (8 tool calls, 12 model calls, 120s total); the same agent with `follow_amendments` disabled.
- **Artifacts:** `scripts/eval_research_agent.py`, frozen set, and ignored raw output `eval_results/research_agent_comparison.json`. Harness edge cases are covered by `tests/unit/test_eval_research_agent.py`.

### Results

| Arm | Answered | Clarify | Abstained | Errors | Cases with all required evidence | Answered + all required evidence | Required-evidence coverage | Claims supported | Unsafe answered | Avg model / tool calls | Tokens in / out | Latency median / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Legacy pipeline | 11 | 0 | 0 | 0 | 6/9 | 6/9 | 7/12 (58.3%) | n/a | 5/11 | 1.00 / 0.00 | 62,501 / 14,824 | 45.3s / 102.6s |
| One-shot + verify | 2 | 2 | 7 | 0 | 3/9 | 2/9 | 3/12 (25.0%) | 11/32 (34.4%) | 0/11 | 2.27 / 4.00 | 32,758 / 13,544 | 38.8s / 73.1s |
| Adaptive agent | 3 | 0 | 3 | 5 | 2/9 | 2/9 | 2/12 (16.7%) | 6/6 (100%) | 1/11 | 7.50 / 4.50 | 325,182 / 23,233 | 109.3s / 120.0s |
| Agent, no `follow_amendments` | 2 | 0 | 0 | 9 | 1/9 | 1/9 | 1/12 (8.3%) | 4/4 (100%) | 1/11 | 9.00 / 3.00 | 60,221 / 6,161 | 120.0s / 887.3s* |

\* One `agent_no_amendments` timeout recorded 887,340 ms. An immediate isolated reproduction of the same case (`penalty_02`) completed in 144s wall time with `elapsed_ms=120,012`, so the 887s full-run latency is an unreproduced outlier; treat p95 for that arm as provisional. Claim denominators differ: for one-shot, 11/32 is verification-supported claims over all model-submitted claims across runs; for the agent arms, 6/6 and 4/4 count verified claims emitted over emitted claims because the loop exposes only verified claims (rejected/attempted claims are not retained in `AgentResult`), so those 100% figures are verification-filter guarantees rather than attempted-claim pass rates. The legacy pipeline has no structured claim verification (n/a). Timeout error rows return no usage; call averages use usage-available cases (legacy 11/11, one-shot 11/11, adaptive agent 6/11, no-amendments 2/11), and token totals cover the same cases.

### By group and observed failure modes

- **Full required evidence (legacy / one-shot / agent / no-amendments):** direct definition 1/1/0/0 (2 cases); hierarchy definition 2/2/2/1 (2 cases); penalty multi-reference 0/0/0/0 (2 required UIDs); penalty behavior 1/0/0/0; penalty vehicle 1/0/0/0; penalty other conduct 1/0/0/0; amendment transition 0/0/0/0 (3 required UIDs).
- **Clarification case:** legacy answered (unsafe), one-shot asked for clarification, both agent arms timed out.
- **Refusal case:** legacy answered (unsafe), one-shot abstained, adaptive agent abstained, no-amendments arm timed out.
- **Adaptive agent did not show an improvement on this frozen set:** 5/11 timeouts, 2/12 required-evidence coverage, one unsafe answer (`direct_01`, partial verification missing the exact article UID). The no-amendments arm was worse (9/11 timeouts), so the run does not isolate a graph benefit from timeout/latency effects.
- **Wasted or losing detours:** `direct_01` used 9 model / 5 tool calls for 0/1 required evidence versus one-shot's 4/4 for 1/1; `hierarchy_02` used 11/5 versus one-shot 6/4 with identical 1/1 coverage and answered status; `amendment_transition_01` spent 9 model / 7 tool calls before abstaining (`validation_failed`, 0/3 required UIDs), while legacy answered with 0/3 (unsafe) and no-amendments timed out; `penalty_01..04` and `clarify_01` ended in timeout instead of answering or clarifying.
- **Comparison limitation:** the legacy pipeline answers every case and has no structured claim verification. One-shot and agent share hard verification and the 24,000-character observation cap; only the adaptive agent enforces the 120s total request budget and the 8-tool / 12-model call caps (one-shot uses a per-model-call timeout and retrieval calls outside that total budget). The 11-case single run and stochastic provider/verifier outputs mean these are measured results, not proof of a general improvement or regression.

### Offline v2 summary of the historical v1 artifact

`eval_results/historical_summary_v2.json` was produced offline from `eval_results/research_agent_comparison.json` using the v2 normalizer (`--summarize-only`), without provider or database calls. The source artifact SHA-256 remained `75a6a29a957e87b9e5d70b067b1343410ef411a0498119ada778cb17cff5aeba` before and after the command. This is a re-summary of the same single-run legacy v1 rows, not a new run and not evidence for the v2 supervisor harness.

Derived counts match the v1 table above: legacy `11` answered / `6/9` all-required / `7/12` coverage / `5/11` unsafe; one-shot `2` answered, `2` clarify, `7` abstained / `3/9` all-required / `3/12` coverage / `11/32` supported claims / `0/11` unsafe; adaptive agent `3` answered, `3` abstained, `5` errors/timeouts / `2/9` all-required / `2/12` coverage / `6/6` supported claims / `1/11` unsafe; no-amendments `2` answered, `9` errors/timeouts / `1/9` all-required / `1/12` coverage / `4/4` supported claims / `1/11` unsafe. The legacy artifact lacks `stop_reason`/answered-complete fields, so `answered_complete_cases` and `answered_complete_rate` remain `null` in the summary rather than being inferred; the historical 887,340 ms outlier and missing-usage denominators remain as recorded above.

## Adaptive Research Agent Harness v2 (Diagnostic Set — Status: B1 SINGLE-RUN MEASURED; M/A0/PAIRED NOT_RUN)

The table above is the historical v1 run and remains labeled by its v1 dataset, single-run scope, and stated limitations. It was produced by the earlier in-process harness and is not evidence for the v2 supervisor harness or the revised diagnostic set.

### Current measurement status

A single B1 diagnostic run was executed on the isolated Neo4j snapshot with `deepseek-v4.1-flash` via OpenCode Go. The M and A0 snapshots were not captured during implementation, so the three-round paired comparison and release thresholds remain **NOT_RUN**; the B1 result below is a single unpaired run and must not be presented as an improvement over A0. The v1 historical rerun was limited to B1 when run; no A0 rerun is available.

| Snapshot | Dataset | Status |
| --- | --- | --- |
| M (instrumented baseline) | `qa_dataset/research_agent_diagnostic_v2.jsonl` | NOT_RUN (snapshot not captured) |
| A0 (safe baseline) | `qa_dataset/research_agent_diagnostic_v2.jsonl` | NOT_RUN (snapshot not captured) |
| B1 (candidate) | `qa_dataset/research_agent_diagnostic_v2.jsonl` | MEASURED — single run, no paired A0, no `--review` |
| v1 historical rerun | `qa_dataset/research_agent_freeze_v1.jsonl` | B1 only; A0 rerun NOT_RUN |

### B1 diagnostic single-run result

- **Artifact:** `eval_results/diagnostic/B1/r1.json` (28 records = 14 cases × `agent,one_shot`; schema v2; state complete). A prior timed run was stopped and renamed `eval_results/diagnostic/B1/r1.invalid_smoke.json`; it is excluded from every number below.
- **Configuration:** dataset SHA-256 `534ecf407f4ca586dd7951b4ad6bf6af0133ea7793721c9e1f292dff1644b431`; model `deepseek-v4.1-flash`; code version `f3458648e5f6e543b2a6447cb9be76ac89c4e0ce+1a765fc4f25b`; code hash `1a765fc4f25b62e43f739fd944c3cfae759534f5e99eb20db80e69adc9cd1cde`; snapshot id `files-f5010f80179fe973`, fingerprint `f5010f80179fe973a94b0dfb8412edd5bd5e2fb3698506c27a4f36509ee240de` (12 loaded documents, 110 empty-reference documents, 7,379 retrieval nodes after canonical deduplication: 566 Articles, 2,761 Clauses, 4,052 Points). Live snapshot digest verification passed; the parent used worker snapshot probes only.
- **Timing:** `startup_ms=23391`, `recovery_ms=27297`, sum of `request_ms=1188420`, active `session_ms=1242188`; values are per-run metadata. No local review wait is included because `--review` was not used.

| B1 arm | Answered | Clarify | Abstained | Errors (timeouts included) | Answered + all required | Status correct | Clarify / abstain correct | Required-evidence coverage | Claims supported | Unsafe answered | Usage known / unknown | Avg model / tool calls | Tokens in / out | Latency median / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Agent | 8 | 1 | 2 | 3 (1 timeout) | 7/14 (50.0%) | 10/14 (71.4%) | 1/2; 1/1 | 16/28 (57.1%) | 16/28 (57.1%) | 1/14 (7.1%) | 11 / 3 | 6.36 / 3.55 | 349,825 / 21,472 | 40,274 ms / 120,015 ms |
| One-shot | 7 | 1 | 5 | 1 (0 timeout) | 2/14 (14.3%) | 9/14 (64.3%) | 1/2; 1/1 | 14/28 (50.0%) | 20/33 (60.6%) | 5/14 (35.7%) | 13 / 1 | 2.62 / 4.00 | 59,833 / 20,856 | 40,524 ms / 87,813 ms |

- One-shot had 5/7 answered cases marked `partial_verification`; agent had 0 partial answers and 3 errors total, including 1 timeout (`diag_12`, 120,015 ms); the other two agent errors are `network_error` (`diag_05` and `diag_06`). One-shot had 1 error (`diag_05`, `network_error`) and 0 timeouts. Errors/timeouts are distinct from refusals and remain in latency denominators. Usage is missing for the error/timeout records, not zero.
- This run covers only B1, one repeat, and no local content review. It cannot establish the v2 release thresholds, A0 comparison, or general corpus quality; the M/A0/paired protocol remains open.

### Deterministic pre-agentic vs current legacy pipeline comparison (one run each)

This is an additional single-run comparison requested after the original B1 runs, not the M/A0 paired protocol. Both arms ran sequentially on the same frozen v2 dataset and verified live snapshot, with `deepseek-v4.1-flash` via OpenCode Go, `temperature=0.1`, `max_tokens=4096`, and question decomposition disabled. The pre-agentic arm used the archived source at commit `e7ba2d5`; the current arm used `legacy_pipeline` through the current supervisor. Artifacts: `eval_results/diagnostic/pre_agentic/r2.json`, `eval_results/diagnostic/current_legacy/r2.json`, `eval_results/diagnostic/old_vs_current_comparison.json`, and `eval_results/diagnostic/old_vs_current_derived_metrics.json`. Earlier `r1` artifacts were moved to `eval_results/diagnostic/pilots/` and excluded after independent review found zero-aspect scoring and unknown group-coverage bugs; those fixes were applied before `r2`.

| Deterministic arm | Answered | Errors (timeouts) | Status correct | Expected-status unsafe answered | Retrieved aspects (recorded UIDs) | Cases with all required sources in recorded context | Latency median / p95 (all 14) | Known tokens in / out |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pre-agentic (`e7ba2d5`) | 14 | 0 (0) | 11/14 (78.6%) | 3 | 11/28 (39.3%) | 3/11 answered cases | 38,073.5 / 60,622 ms | 80,456 / 19,900 |
| Current `legacy_pipeline` | 12 | 2 (0) | 10/14 (71.4%) | 2 | 9/28 (32.1%) | 3/11 answered cases | 35,961 / 52,063 ms | 68,581 / 15,933 |

- The two current-arm errors were `truncated` responses (`diag_05`, `diag_11`); their `retrieved_uids` are `null`, so they contribute zero to recorded-UID coverage. Known token totals exclude their missing usage; they are not zero-token records.
- Paired latency over all 14 cases: current-minus-pre-agentic median `-3,160 ms`, mean `-2,525.6 ms`, range `-16,383` to `+13,107 ms`. Over the 12 both-completed pairs, median latency was `35,531 ms` (pre-agentic) vs `34,734.5 ms` (current), paired median delta `-6,147 ms`; p95 was `60,622` vs `51,031 ms`. Same status in `12/14`, same ordered retrieved UIDs in `7/14`, same retrieved UID set in `10/14`.
- **Limits:** one stochastic run per arm, no `--review` and no stored answer text, so answer correctness/quality is not scored. The pre-agentic arm runs in-process while the current arm crosses the supervisor/IPC boundary, so latency is descriptive, not a causal benchmark. The pre-agentic artifact's file snapshot was inherited (`template_metadata_not_rechecked`) while the current artifact's file check passed; both live DB identities and snapshot fingerprints matched. Independent review of the final artifacts passed arithmetic, comparability, and leak checks; this comparison does not replace the open M/A0 paired protocol.

### B1 v1 historical rerun

- **Artifact:** `eval_results/v1/B1/r1.json` (44 records = 11 v1 cases × four arms, schema v2, state complete, elapsed 3300.6s). Same model, code hash, and snapshot fingerprint (`files-f5010f80179fe973`) as the B1 diagnostic run; this rerun uses the distinct v1 dataset SHA-256 `0a3a3506...e696` (diagnostic dataset SHA-256 `534ecf...431`). Timing: `startup_ms=24562`, `recovery_ms=214844`, sum of `request_ms=3057452`, `session_ms=3300578`. No `--review`; no A0 rerun exists, so this is a B1-only historical rerun, not a paired comparison.
- **Outcomes:** agent had 4/11 errors (all timeouts at 120,000–120,016 ms: `penalty_01`, `penalty_03`, `penalty_04`, `refuse_01`); no-amendments also had 4 timeouts (`penalty_01`–`penalty_04`). Legacy and one-shot had no errors/timeouts. Usage is missing for the 8 timeout records, not zero.

| B1 v1 arm | Answered | Clarify | Abstained | Errors (timeouts included) | Answered + all required | Status correct | Clarify / abstain correct | Required-evidence coverage | Claims supported | Unsafe answered | Usage known / unknown | Avg model / tool calls | Tokens in / out | Latency median / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Legacy pipeline | 11 | 0 | 0 | 0 (0 timeout) | n/a | 9/11 (81.8%) | 0/1; 0/1 | n/a | n/a | 2/11 (18.2%) | 11 / 0 | 1.00 / 0.00 | 63,029 / 17,440 | 42.0s / 114.7s |
| One-shot + verify | 7 | 2 | 2 | 0 (0 timeout) | 0/11 (7 partial) | 9/11 (81.8%) | 1/1; 1/1 | 4/12 (33.3%) | 17/32 (53.1%) | 7/11 (63.6%) | 11 / 0 | 2.82 / 4.00 | 47,469 / 16,070 | 33.6s / 66.9s |
| Adaptive agent | 6 | 0 | 1 | 4 (4 timeouts) | 4/11 (36.4%, 1 partial) | 6/11 (54.5%) | 0/1; 0/1 | 5/12 (41.7%) | 18/44 (40.9%) | 2/11 (18.2%) | 7 / 4 | 9.29 / 4.71 | 342,924 / 33,984 | 104.8s / 120.0s |
| Agent, no follow | 5 | 1 | 1 | 4 (4 timeouts) | 2/11 (18.2%, 2 partial) | 5/11 (45.5%) | 1/1; 0/1 | 3/12 (25.0%) | 16/43 (37.2%) | 3/11 (27.3%) | 7 / 4 | 8.29 / 4.00 | 317,374 / 35,680 | 107.0s / 120.0s |

Legacy retrieval coverage fields are `null` in the v2 artifact (retrieved UIDs are kept separately and are not published as required-evidence coverage). This B1-only rerun differs from the historical v1 table above in code/harness and must not be used as an A0/B1 improvement claim.

Post-run verification hardening: after these B1 artifacts were written, snapshot verification was tightened to separate file-manifest canonicalization from strict live digest validation (rejecting duplicate live provisions/edges, unexpected AMENDS endpoints, and duplicate loaded identities) and to derive structural relationship counts from unique document-scoped relationship keys. This affects verification code only, not agent/one-shot behavior; the recorded artifacts keep their original `code_hash`, and no benchmark was rerun after this verification-only change.

### Frozen v2 diagnostic set

- **Dataset:** `qa_dataset/research_agent_diagnostic_v2.jsonl`, 14 hand-reviewed cases (11 answered, 2 clarification, 1 abstained). SHA-256: `534ecf407f4ca586dd7951b4ad6bf6af0133ea7793721c9e1f292dff1644b431`. The v1 dataset remains unchanged at SHA-256 `0a3a3506c6aa326ba6d7cd770b2fe85e0f2cca008a9ecf50f790f0e2de1be696`.
- **Scoring:** an aspect is satisfied only by a complete exact UID bundle (`any_of`); no prefix, substring, or parent/child matching. The primary automatic point is `answered` with every aspect satisfied, excluding `partial_verification` from complete answers. Status correctness, clarification correctness, and abstention correctness are reported separately; system errors/timeouts are distinct from refusals. `delivered_uids` are status-gated final published evidence only; verified-but-abstained sources never count as delivered. Legacy retrieval coverage is kept separate and emitted/support fields are not applicable.
- **Arms:** `legacy_pipeline` (fixed retrieval + one free-text generation), `one_shot` (shared `run_one_shot` with hybrid search and at most 3 reads), `agent` (default limits), and `agent_no_amendments` (`ablation_version=2`; `follow_amendments` removed via `allow_follow=false`, amendment text remains in the index). The 24,000-character cap applies to the single one-shot source bundle and to each agent observation; it is not a shared total context budget.


### Final verification (§9.1)

Final verification checks were run on the working tree after the deterministic comparison. Status is reported per group; the browser harness used only a deterministic test backend and test data (no provider or production database calls).

| Check | Status | Evidence |
| --- | --- | --- |
| Combined changed unit test files | passed | 16 test files, 632 passed, 1 warning in 87.08s (`test_agent_supervisor.py` ordered first to avoid machine-load timing); 36 modified Python files pass `ruff check` and `ruff format --check`; `tests/unit/test_streamlit_chat.py` reformatted, then 4 passed in 2.60s |
| Isolated Neo4j integration graph | passed | temporary `neo4j:5.18` container on a dedicated test port, `tests/integration/test_agent_graph.py`: 6 passed in 90.19s; container removed after the run |
| Live provider integration | failed | `tests/integration/test_research_agent.py`: 7 passed, 2 failed in 341.66s. `test_live_agent_surfaces_conflicting_sources` answered both amounts but lacked any of the expected conflict terms (`mâu thuẫn`, `xung đột`, `khác nhau`). `test_live_agent_reports_partial_when_transitional_evidence_removed` returned status `answered` with `stop_reason="submitted"` instead of `partial_verification` after the transitional article was removed; the saved safe trace shows the first submission failed hard validation, then a reduced submission was verified and returned as `submitted` |
| Browser recovery and UI flows | passed | Playwright Chromium against the real Streamlit app and a deterministic test backend with `CHAT_TIMEOUT_SECONDS=2`: initial success then two timeout/504 recovery cycles (one error, input re-enabled automatically, next success in the same session, no reload, one POST per failed turn); shutdown during recovery; multi-turn clarification plus vehicle/time follow-up with source card; clear session; backend disconnect/reconnect. All test-data flows passed |

- The default alphabetical combined unit-test order produced 14 supervisor `wait_until(10s)` timeout failures on this shared Windows machine under concurrent external load. Running the same 16 files with `test_agent_supervisor.py` first passed 632/632; supervisor alone passed 30/30 (39.16s) and the remaining 15 files passed 602/602 (116.19s). This is an environment-sensitive test timeout, recorded as a risk.
- The two live integration failures above remain open. No retry was performed merely to seek a favorable result; live-provider integration is therefore not all green even though the unit, isolated-Neo4j, and browser groups passed.
- The temporary browser harness/backend scripts were removed after verification; no product endpoint or button was added.

### Harness and paired protocol

- One parent `WorkerSupervisor` is used for the whole evaluation session; jobs contain only the question, empty history, random session id, arm variant, review flag, and monotonic deadline. The parent enforces the same 120s outer request deadline for every arm and records `startup_ms`, per-record `request_ms`/`elapsed_ms`, cumulative `recovery_ms`, and active `session_ms` excluding local review wait. A timeout becomes an error record, the next case waits for a new ready generation before starting, and failed recovery (`interrupted`) exits nonzero.
- Every completed record is checkpointed atomically (temp file in the output directory + `os.replace`) as schema v2. Resume validates dataset/fingerprint metadata and skips completed keys `(variant, repeat, case_id, arm)`, including completed timeouts. `--summarize-only` and `--compare` run offline without provider/Neo4j/keys; `--compare` pairs by `(repeat, case_id, arm)`, rejects duplicate keys and mixed dataset/snapshot/model/config/lock fingerprints (code version may differ), lists missing pairs/interrupted artifacts, and reports median/p95 including errors with explicit denominators plus both-completed pair medians and known/missing usage.
- Snapshot metadata is derived from `data/manifest.csv` (normalized LF content hashes, parsed/amendment identities, canonical content fingerprints, loaded vs empty-reference document counts and identity sets, provision UID/content hashes, and amendment relation identities using the shared `snapshot_identity` digest helpers) and verified via a worker `snapshot_probe` probe (`documents_total`, loaded documents, empty reference documents and identities, node/relationship counts, document-identity digest, provision identity digest, amendment-relation digest) when live DB access is available. The parent never opens a Neo4j driver; equal counts from a foreign graph fail identity-digest checks and missing live identity data is marked unavailable/skipped rather than certified from counts. The document count is not hard-coded. `code_hash` covers the CLI script plus `src/legal_scraper/research_agent/*.py` and the scoring module, excluding docs and tests; `code_version` includes the runtime hash suffix and `git_commit` records the commit.
- Optional `--review` runs locally after the request timer stops: the safe record with `unreviewed` placeholders is checkpointed before waiting, per-aspect codes `correct|incomplete|wrong|unreviewed` are stored without answer/claim text, and interruptions keep `unreviewed` without re-running the model. Without result content, review reports UID coverage only.
- Remaining comparison sequence: M once on the v2 diagnostic set; A0/B1 in three paired rounds (`A0→B1`, `B1→A0`, `A0→B1`) on the same snapshot, limits, model, and config, totaling `14 × 2 arms × 2 repeats × 3 rounds = 168` jobs; plus a v1 rerun over both versions (`11 × 4 × 2 = 88` jobs). Only the B1 diagnostic single run and B1 v1 rerun above were executed; M, A0, and the paired comparison remain open because those snapshots were not captured. Paired reports must name missing cases/interrupted sessions and must not claim improvement when completion, evidence, or usage coverage is incomplete.
- **Paid-run notice:** before any provider-backed run, the operator must be told the job count, estimated and worst-case model calls, and that actual cost depends on provider pricing and token usage. The remaining comparison has `168` diagnostic paired jobs plus `88` v1 rerun jobs (`256` jobs; `+28` if M is captured). With the default `12`-model-call cap, the absolute ceiling is `3,072` calls (`+336` with M); observed B1 averages (`~6.36` calls per agent job and `~2.62` per one-shot job) are computed only over records with known usage. Timeout/error records with missing usage are excluded from those averages, so the actual total may be higher and is uncertain: a rough extrapolation from known-usage records is about `1,200` calls, while missing-usage jobs can add up to the `12`-call cap each. No paid run starts without this notice.
