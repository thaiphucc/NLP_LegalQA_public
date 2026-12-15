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
