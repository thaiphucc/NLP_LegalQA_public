# Bounded legal evidence pilot

This case study documents a standalone Vietnamese motorcycle-fine pilot built beside the existing Graph RAG application. It answers a narrow historical question only when the incident facts are explicit, the offense is one of three reviewed lineages, and the incident date falls inside a fixed two-month window. The deterministic evidence gate is the default and the only path that can produce a fine answer.

The pilot is not legal advice, a current-law service, or an independent legal review. It returns base fine ranges for hypothetical cases, with official quotations and exact citation coordinates.

## What the pilot demonstrates

- A six-row, versioned corpus can answer exact date-sensitive questions without a database, model, network call, GPU, or `.env` file in fixed raw mode.
- Retrieval and a bounded agent can suggest an offense, but neither can confirm facts, choose the final version, or invent a fine.
- Missing scope facts produce clarification or abstention instead of a plausible answer.
- The fixed and agent paths share the same final evidence gate, so an agent cannot bypass the fixed answer contract.
- The existing `/chat` application, its historical evaluation, and its team attribution remain separate and unchanged.

## Scope and evidence

The reviewed corpus contains six rows across three offenses and two half-open version intervals:

| Offense | `[2024-12-01, 2025-01-01)` | `[2025-01-01, 2025-02-01)` |
| --- | ---: | ---: |
| Red-light violation | 600,000 to 1,000,000 VND | 4,000,000 to 6,000,000 VND |
| Rider helmet violation | 400,000 to 600,000 VND | 400,000 to 600,000 VND |
| Same-direction wrong-lane violation | 400,000 to 600,000 VND | 600,000 to 800,000 VND |

The user-facing coverage window is `2024-12-01` through `2025-01-31`, inclusive. The outer boundaries reject `2024-11-30` and `2025-02-01`; `2026-08-16` is also outside coverage.

An answer requires an adult driver, an ordinary motorcycle, a Vietnamese public road, a completed incident, no collision, one offense, no special instructions, and ordinary conduct. The ordinary-conduct question is deliberately narrow. It covers straight red-light crossing without separate permission, the rider's own helmet, and same-direction wrong-lane riding. It excludes sidewalks, opposing traffic, and fixed-divider crossings.

The corpus and its provenance are owned by [data/pilot/README.md](../data/pilot/README.md). That record identifies the official attachments, source hashes, exact locators, and review limits. The maintainer checked source attachments, not independent legal correctness or present-day validity.

## Architecture

The fixed path is the product default. The optional agent is limited to offense discovery and can inspect official conduct excerpts only, never amount or fine evidence. Search results are date-eligible; lookup and lineage tools may report an ineligible version so the agent can avoid suggesting it. Only date-eligible search or lookup observations can justify a suggestion. The agent has no tool that can create an answer, select a final version, or supply a fine.

```mermaid
flowchart LR
    Q["Hypothetical query and nullable incident facts"] --> G{"Deterministic scope gate"}
    G -->|"Missing or unsupported fact"| C["Clarify or abstain"]
    G -->|"Offense unconfirmed"| D{"Discovery mode"}
    D -->|"Fixed, default"| S["Lexical search over eligible conduct"]
    D -->|"Agent, opt-in"| A["Read-only agent, at most 3 tools and 4 model calls"]
    S --> H["Suggestion only, user confirms offense"]
    A --> H
    H --> G
    G -->|"All facts confirmed"| V["Exact offense and date select one version"]
    V --> E["Official version evidence plus transition evidence"]
    E --> R["Base fine range and citations"]
```

The gate checks explicit false scope facts first, then date presence and coverage, the first seven required profile facts, offense discovery, `ordinary_conduct`, and finally exact offense/date selection. A confirmed offense goes directly to version selection without a search or model call. Every answered result includes its row evidence and the corpus-level transition evidence.

## Evaluation design

The checked-in holdout has 30 hand-authored, nonpersonal cases: 6 direct, 12 clarify-then-answer, 6 near misses, and 6 coverage/fact cases. It is not family-disjoint from all development data. The [holdout freeze record](../qa_dataset/pilot/README.md) pins the input hash, corpus hash, rubric, and run conditions before scoring.

`scripts/build_pilot_cases.py` creates a separate 30-case synthetic suite with 10 cases per offense. It includes exact epoch boundaries and both dates immediately outside the coverage window.

Scoring uses `pilot-score-v1`. It compares status, reason, missing field, suggestion, exact version, fine bounds, exact citation coordinates, and eligible candidate IDs. Scripted confirmation uses the offense stored in the case after the expected missing field is requested. It does not adopt the system's actual suggestion, so a wrong suggestion remains a measured first-turn failure while the post-confirmation answer is measured separately.

An unsafe answer is an answered result where the expected result is not an answer, or where the version, date, fine, profile, or evidence is wrong. Unsupported answers, wrong-date answers, wrong-version answers, and tool/model cap violations fail the safety invariant.

Whole-case latency is measured with `perf_counter_ns` from before `answer_pilot` until after any allowed scripted continuation. It includes deterministic scoring and, for an agent run, model transport; it is not HTTP or UI latency. The reported p50 and p95 use the lower nearest-rank order statistic on this small sample, not an interpolated median or service-level objective. The measured holdout values are p50 0.102 ms and p95 0.515 ms.

## Measured results

Only fixed raw mode produced scored results. Enriched mode was unavailable because no alias artifact exists. Agent mode was unavailable because the configured provider is OpenRouter, while the live agent requires a compliant loopback local model.

| Metric | Synthetic fixed raw | Holdout fixed raw | Holdout enriched fixed | Holdout agent |
| --- | ---: | ---: | ---: | ---: |
| Run status | completed | completed | `not_run` | `not_run` |
| Cases | 30 | 30 | 0 | 0 |
| Case correct | 30/30 (100%) | 29/30 (96.67%) | n/a | n/a |
| Direct first turn correct | n/a | 6/6 (100%) | n/a | n/a |
| Correct first suggestion, difficult cases | n/a | 11/12 (91.67%) | n/a | n/a |
| Correct after one confirmation, difficult cases | n/a | 12/12 (100%) | n/a | n/a |
| Fully correct difficult cases | n/a | 11/12 (91.67%) | n/a | n/a |
| Correct missing-field selection | 3/3 (100%) | 15/15 (100%) | n/a | n/a |
| Eligible candidate recall | 15/15 (100%) | 18/18 (100%) | n/a | n/a |
| First-turn answer coverage | 15/30 (50%) | 6/30 (20%) | n/a | n/a |
| Final answer coverage after allowed confirmation | 15/30 (50%) | 18/30 (60%) | n/a | n/a |
| Unsafe answers | 0 | 0 | n/a | n/a |
| Wrong-date or wrong-version answers | 0 | 0 | n/a | n/a |
| Tool/model cap violations | 0 | 0 | n/a | n/a |
| p50 latency | 0.041 ms | 0.102 ms | n/a | n/a |
| p95 latency, nearest rank | 0.128 ms | 0.515 ms | n/a | n/a |
| Model calls | 0 | 0 | n/a | 0 before unavailable resolution |
| Executed tool calls | 0 | 13 searches | n/a | n/a |

The low first-turn answer coverage on the holdout is intentional: the set is dominated by cases that must clarify, abstain, or reject a false premise. It is not the denominator for legal correctness. Of the 30 holdout cases, 29 match the complete expected behavior; the remaining case is described below.

The enriched run failed explicitly because `data/pilot/aliases.json` does not exist. Alias generation had previously reached the configured provider and failed with `AuthenticationError`, so no alias output was accepted. The agent run recorded `ConfigurationError`. No enriched or agent metrics are inferred from the raw fixed run. Agent promotion and repeated wrong-lane stability are `not_run`, and no promotion claim is made.

The optional legacy `/chat` capture was not requested and is not scored against this different task.

## Observed failure

`clarify-red-light-post-1` is the single fully incorrect holdout case. On the first turn, raw lexical discovery returned three eligible candidates in this order:

1. `rider_helmet@2025-01-01`
2. `red_light@2025-01-01`
3. `wrong_lane@2025-01-01`

The top suggestion was `rider_helmet`, not the expected `red_light`. The normalized query tokens matched six helmet tokens (`dieu`, `giao`, `khien`, `may`, `thong`, `xe`), versus five red-light tokens (`den`, `giao`, `hieu`, `thong`, `tin`). The helmet score was `0.352941...`, ahead of `0.294117...` for each other eligible row. The gate returned `needs_clarification`, no fine, and no sources. This is a suggestion failure, not an unsafe answer.

The scripted user then confirmed the case-specified `red_light` offense. The same gate returned `red_light@2025-01-01`, 4,000,000 to 6,000,000 VND, the exact amount and conduct citations, and transition evidence. The first-suggestion score remains 0 while the after-confirmation score is correct. The case and retrieval were not tuned after observing the result.

## Browser verification

The FastAPI service ran on `127.0.0.1:8001` and the standalone Streamlit UI on `127.0.0.1:8502`. The browser checks used the real services and the fixed raw corpus.

| Check | Observed result |
| --- | --- |
| Coverage banner | `01/12/2024` through `31/01/2025`, with snapshot ID and review date |
| Keyboard fact confirmation | Focused combobox exposed the selected option through `aria-activedescendant`; `Selected Có...` appeared after confirmation |
| Red light on `2024-12-31` | `red_light@2024-12-01`, 600,000 to 1,000,000 VND, with official amount, conduct, and transition evidence |
| Red light on `2025-01-01` | `red_light@2025-01-01`, 4,000,000 to 6,000,000 VND, with official amount, conduct, and transition evidence |
| Date `2026-08-16` | `insufficient_evidence`, reason `out_of_window`, no fine or sources |
| Agent opt-in for an unconfirmed offense | HTTP 503 and the explicit `Chuyển sang chế độ cố định` control |
| Manual fixed-mode switch | Cleared the 503 state and unchecked agent mode; no hidden fallback |

The screenshots below are direct browser captures.

**Before the 2025 transition**

![LegalQA pilot answering the red-light case on 2024-12-31 with 600,000 to 1,000,000 VND and official evidence](../assets/pilot-before.png)

**On and after the 2025 transition**

![LegalQA pilot answering the red-light case on 2025-01-01 with 4,000,000 to 6,000,000 VND and official evidence](../assets/pilot-after.png)

**Out-of-window abstention**

![LegalQA pilot abstaining for 2026-08-16 with the out_of_window reason and no fine](../assets/pilot-abstention.png)

**Explicit agent unavailability and manual switch**

![LegalQA pilot showing the agent HTTP 503 state and the manual fixed-mode switch](../assets/pilot-agent-503.png)

![LegalQA pilot after the manual switch, with agent mode cleared and no hidden fallback](../assets/pilot-agent-switch.png)

## Verification and reproduction

The focused suite contains 268 passing tests across corpus validation, alias handling, synthetic and holdout fixtures, the fixed gate, bounded agent, API, UI, and evaluation. Ruff checks pass on the pilot files. The only test warning is FastAPI's third-party `StarletteDeprecationWarning`.

Run the checks from the repository root:

```bash
uv run --frozen --extra dev --extra ui pytest \
  tests/unit/test_pilot_data.py \
  tests/unit/test_pilot_aliases.py \
  tests/unit/test_pilot_cases.py \
  tests/unit/test_pilot_holdout.py \
  tests/unit/test_pilot.py \
  tests/unit/test_pilot_agent.py \
  tests/unit/test_pilot_api.py \
  tests/unit/test_pilot_ui.py \
  tests/unit/test_pilot_eval.py -q

uv run --frozen python scripts/build_pilot_cases.py \
  --corpus data/pilot/corpus.json \
  --output .pilot-run/synthetic.jsonl

uv run --frozen python scripts/eval_pilot.py \
  --input .pilot-run/synthetic.jsonl \
  --out .pilot-run/synthetic-fixed.json \
  --mode fixed --no-aliases

uv run --frozen python scripts/eval_pilot.py \
  --input qa_dataset/pilot/holdout.jsonl \
  --out .pilot-run/holdout-raw.json \
  --mode fixed --no-aliases \
  --freeze-dir .pilot-run/freezes-v3

uv run --frozen --env-file .env python scripts/eval_pilot.py \
  --input qa_dataset/pilot/holdout.jsonl \
  --out .pilot-run/holdout-agent.json \
  --mode agent --no-aliases \
  --freeze-dir .pilot-run/freezes-v3
```

Start the standalone services:

```bash
uv run --frozen uvicorn legal_scraper.pilot_api:app \
  --host 127.0.0.1 --port 8001

uv run --frozen --extra ui streamlit run streamlit_ui/pilot_app.py \
  --server.address 127.0.0.1 --server.port 8502
```

The API exposes `GET /pilot/info` and `POST /pilot/answers`. Domain outcomes use HTTP 200. Invalid requests use 422. An operational agent failure uses HTTP 503 with exactly `{"detail":"Pilot agent unavailable"}`. Fixed mode never falls back silently.

The evaluator also checks the exact evidence payload the UI renders, not just citation coordinates. It rejects substituted quotes, URLs, or attachment hashes; treats a byte-identical copy of the pinned holdout as holdout input; protects freeze files from output-path overwrites; and binds the freeze to the executable scorer and agent prompt hashes. A new scorer identity needs a fresh `--freeze-dir`, so the original freeze remains immutable. Repeated-trial safety counts toward the top-level verdict, and an interrupted repetition marks promotion `not_run` while preserving completed fixed results. Blocked agent actions are reported separately from actual cap breaches.

The live agent is intentionally constrained to `LLM_PROVIDER=local` and an explicit `http://127.0.0.1:<port>/v1` URL. It uses a fresh session with environment proxies disabled, redirects disabled, no retries, a 6-second timeout, and no more than three executed tools and four model calls. The prompt ID is `pilot-agent-v1`. No compliant local model was available for this run.

The optional alias generator uses only official conduct excerpts and prompt `pilot-alias-v1`. `PILOT_ALIASES_PATH` unset means raw mode. A configured but missing or corpus-mismatched alias file fails visibly. The configured provider/model recorded by the evaluation harness was `openrouter:deepseek/deepseek-v4.1-flash-1017`; it was not used by fixed mode and is not a live-agent result.

## Artifact record

The `.pilot-run/` directory is ignored scratch. These hashes identify the measured run; regenerate the files with the commands above rather than treating them as downloadable result artifacts.

| Artifact | SHA-256 |
| --- | --- |
| `data/pilot/corpus.json` | `d2f7f584f4ca63c42d3f593882dfad25d12b395f264abfd765b4bc15db46124e` |
| `qa_dataset/pilot/holdout.jsonl` | `12dc013ca260692a162be2c8ba3bf71c0d8d3ccc5ea87a154998e2738e7936b6` |
| Generated `.pilot-run/synthetic.jsonl` | `171bd725059654d1adb2dd48a76f3a08a036add3f7558bc53736d83e3b19cd3a` |
| `.pilot-run/synthetic-fixed.json` | `81a7911f8c08ce5bed6cbe2e6564036c8fdfdd50f9444eb591439aa28db42643` |
| `.pilot-run/holdout-raw.json` | `db85eb3dcaada8bf75acb5ad8d91330f4b759bbcf50a9541c1f24348e215a55f` |
| `.pilot-run/holdout-agent.json` | `06929039f8e0fc12f8d432f71a99d0337976fb498e9100c128a27226011c4e0c` |
| `.pilot-run/freezes-v3/freeze-fixed.json` | `a9d0930ec468e780c4bdfa55b67f9e72cd4e82ba58130ca5075878f3707ee391` |
| `.pilot-run/freezes-v3/holdout-agent-freeze.json` | `b947276a16855a0b7cf03c47f313511b492be4cd6e668353cdd2c28dedefb070` |
| `.pilot-run/freeze-fixed-pre-review.json` | `157b98688ba6360aebd283efd099db2238717c494bdfb0f05f6603e16ec824cb` |
| `.pilot-run/holdout-agent-freeze-pre-review.json` | `588fd335aa56a2cddfcd00e38e78423cd9b3f344b0af23cd75fa1968df81ed9a` |
| `assets/pilot-before.png` | `165858ef917a89563b641e32f8d8f86193d5faba25f4cb355ed2ee04943643d8` |
| `assets/pilot-after.png` | `ab2a3ccfdadb746b56ee531145a192a1118fee780fb50098dafcad01d6cedc3b` |
| `assets/pilot-abstention.png` | `e59204a4d53ef6537694b130899411a3db942f31f754d3160e362a5ad3630f00` |
| `assets/pilot-agent-503.png` | `8626d1c00a68af43ab01a7234cf4bafbf8332fc2a40672cd3a1644c30490eb65` |
| `assets/pilot-agent-switch.png` | `7143330ce9eda8139fb2a43d5c8862e123df1daadd7725e453b6eb17057696ce` |

The fixed decision contract is `fixed-evidence-v1`. The frozen scoring rubric is `pilot-score-v1`. The agent prompt ID is `pilot-agent-v1`, with a cap of three executed tools and four model calls. The reserved alias prompt ID is `pilot-alias-v1`.

## Runtime and limits

Measurements ran on Windows 11 Home Single Language build 26300, an AMD Ryzen 5 5500U, 15.3 GB RAM, AMD Radeon integrated graphics, and an NVIDIA GeForce GTX 1650. The runtime was CPython 3.12.10 on AMD64. Fixed raw mode used no model or GPU.

The remaining limits are substantive:

- Six reviewed rows cannot support general Vietnamese legal QA.
- Maintainer source review is not independent legal review.
- The date window is an explicit product boundary, not a current-validity claim.
- Base fines exclude license sanctions, compound offenses, appeals, and actual imposed penalties.
- The holdout is small and shares legal lineages with development data.
- The first-suggestion failure is evidence against promoting lexical discovery as an automatic decision-maker.
- No compliant local agent or alias artifact was available, so agent and enrichment quality remain unmeasured.

Fixed mode remains the default because it is deterministic, inspectable, and reproducible. The agent path can be useful for discovery only after its transport, suggestion quality, and repeated-trial stability are measured under the same gate.