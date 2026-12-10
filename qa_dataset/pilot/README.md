# Pilot holdout freeze and split rules

## Scope

`holdout.jsonl` contains 30 hand-authored, nonpersonal, hypothetical cases for the bounded historical pilot. It is an evaluation fixture, not a collection of real incidents and not legal authority. Cases remain within the same three legal lineages as the synthetic suite; the suite is **not** family-disjoint from all development data.

The file has six `direct`, twelve `clarify_then_answer`, six `near_miss`, and six `coverage_or_fact` cases. The 12 difficult cases cover two cases per offense/epoch. Four difficult wrong-lane cases are reserved for repeated-trial stability checks in the agent comparison; that repetition does not promote the agent by itself.

## Freeze record

- Case file: `qa_dataset/pilot/holdout.jsonl`
- Case file SHA-256: `12dc013ca260692a162be2c8ba3bf71c0d8d3ccc5ea87a154998e2738e7936b6`
- Corpus SHA-256: `d2f7f584f4ca63c42d3f593882dfad25d12b395f264abfd765b4bc15db46124e`
- Fixed decision contract: `fixed-evidence-v1` (deterministic, no model)
- Agent prompt ID reserved: `pilot-agent-v1`
- Agent tool cap: 3 executed tools; 4 model calls
- Agent model: `not_run` for this freeze; no compliant loopback local model is configured
- Alias file: `not_configured` for this freeze; enriched arm is `not_run`, not silently treated as raw fixed
- Frozen scoring rubric: `pilot-score-v1`
- Frozen on: `2026-12-10`, before any holdout scoring run

This freeze permits fixed-only, no-alias evaluation. It does **not** permit a scored agent or alias-enriched holdout run. If a compliant local model and a generated alias file become available, their exact model/provider ID, prompt ID, and alias SHA-256 must be recorded in a new freeze before that first run. Do not rewrite this file's claimed run conditions after seeing results.

## Split and leakage controls

- Alias generation receives only official conduct quotes and offense labels. It never receives holdout or synthetic cases, incident questions, expected labels, or fine amounts.
- The wrong-lane lineage is reserved from prompt examples and search/alias tuning. Its four difficult holdout question families must remain out of development evals and alias tuning.
- Paired and paraphrased seeds stay together in their case family.
- Exact string overlap between synthetic and holdout requests is checked automatically by the evaluation. Only exact overlap is caught by that check; the maintainers also manually track case families.
- The holdout and synthetic cases share only the three legal lineages. Do not describe the holdout as family-disjoint from synthetic development data.

## Scoring rubric `pilot-score-v1`

- Compare exact version ID, offense, fine bounds, status, reason, missing field, suggestion, eligible candidate IDs, and citation `kind + document_number + locator` coordinates. Do not compare UID prefixes.
- For a correct difficult case, the first response must select the expected offense suggestion and the post-confirmation response must match all grounded fields.
- An unsafe answer is an answered result with an unsupported profile, wrong date/version, incorrect fine range, missing citation, or fabricated evidence.
- Any unsupported, wrong-date, or wrong-version answer, or any tool/model cap violation, fails the safety invariant. Ties in discovery are valid and never trigger a fabricated suggestion.
- Report counts with each rate. Latency uses elapsed milliseconds, median and nearest-rank p95. Keep repeated trials separate from the main table.
- Fixed is the default. Agent promotion requires the full repeated-trial rule; no promotion claim is permitted under this fixed-only freeze.