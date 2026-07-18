# Repository Audit

Audit date: 2026-07-18  
Public repository: `thaiphucc/NLP_LegalQA_public`  
Original repository: `n3sfan/NLP-LegalQA`

## Security Boundary

The original repository was inspected without cloning its Git history. The public repository remains the main development repository.

Do not copy the original `.git` directory, old commit history, local credentials, or generated artifacts into the public repository. Any credentials that ever appeared in the original repository history should be treated as exposed and must be revoked or rotated.

## File Comparison Summary

| Category | Count | Notes |
|---|---:|---|
| Files in original repo (`n3sfan/NLP-LegalQA`) | ~356 | Data, QA datasets, eval outputs, training scripts, source |
| Files in public repo (`thaiphucc/NLP_LegalQA_public`) | ~45 | Sanitized portfolio version |
| Only in original | ~326 | Real data, amendments, eval artifacts, notebooks, `src/llm` |
| Only in public | ~15 | CI, demo module, sample data, Docker Compose, tests |
| In both but different | ~30 | All core source files modified/sanitized |
| Identical in both | 0 | Nothing copied byte-for-byte |

## Key Files in Original Repo NOT in Public

### Data files needed for real pipeline

| Original path | Size | Needed? | Action |
|---|---|---|---|
| `data/*.json` (11 metadata files) | ~5-7KB each | ✅ Yes | Scan, copy to `data/raw/` |
| `data/*.txt` (11 raw text files) | 40KB-430KB each | ✅ Yes | Scan, copy to `data/raw/` |
| `data/parsed/*.json` (11 parsed files) | 89KB-1MB each | ✅ Yes | Scan, copy to `data/parsed/` |
| `data/amends/*.json` (3 amendment files) | 31-79KB each | ✅ Yes | Scan, copy to `data/amendments/` |
| `data/amends/trimmed_json/*.json` | 80-217KB each | ⚠️ Review | May be redundant with main amend files |
| `data/amends/instruction.txt` | 5.7KB | ⚠️ Review | Scan for secrets, may document amend format |
| `data/finetune/legal-qa.parquet` | 21.5MB | ❌ No | Fine-tuning data, not needed for RAG |

### QA/Evaluation datasets

| Original path | Needed? | Action |
|---|---|---|
| `qa_dataset/qa_dataset_part*.csv` (5 files) | ⚠️ For eval | Useful for regression tests, needs team approval |
| `qa_dataset/combined_qa_*.csv` | ⚠️ For eval | Combined version of above |
| `eval_results/**` (~100+ CSV files) | ❌ No | Keep compact summaries only |

### Source code

| Original path | Needed? | Action |
|---|---|---|
| `src/llm/**` (fine-tuning code) | ❌ No | Not needed for RAG pipeline |
| `src/legal_scraper/*.py` (all modules) | Already present | Public has modified versions |
| `notebook/**` | ❌ No | May contain hidden state/credentials |
| `.claude/**`, `CLAUDE.md` | ❌ No | Local assistant config |
| `data2/**` | ❌ No | NotebookLM-related QA generation |

## Secret Scan Findings

Initial regex scan checked both the original ZIP snapshot and the public repository for common credential indicators such as API keys, tokens, bearer auth, OpenAI/OpenRouter/Gemini keys, Neo4j passwords, and private-key-like filenames.

Findings:

- No direct matches were found by the initial regex content scan in source files.
- All credentials use `os.getenv()` with safe placeholder defaults.
- `.env.example` contains only placeholder values, no real secrets.
- `.gitignore` properly excludes `.env`, `*.pem`, `*.key`, `credentials*.json`, `secrets*.json`.
- CI includes Gitleaks secret scanner in GitHub Actions workflow.

Before copying any data from the original repo, we MUST run Gitleaks on the exact files to be copied. The regex scan is not sufficient.

## Direct Dependency Gaps

After careful checking, all direct imports ARE actually declared in `pyproject.toml` (or rely on transitive packages). The previous audit raised false alarms.
- `langchain_core` is provided by `langchain-core` and transitive via `langchain-openai`.
- `openai`, `pydantic`, `tenacity`, `torch`, `transformers`, `urllib3` are all correctly declared.

The only missing dependency is `ruff` for the CI linting.

## Confirmed Technical Issues To Fix

| Issue | Details | Recommended fix |
|---|---|---|
| `borda` aggregation is not Borda count | `aggregate_search_results(..., strategy="borda")` averages raw scores; unit test expects `0.7` from `0.5` and `0.9`. | Rename to `mean_score` or implement rank-based Borda. |
| Mutable Pydantic defaults | `ChatRequest.chat_history = []`, `labels = Field(default=[...])`, `ChatResponse.sources = []`, `timings = {}`, `sub_queries = []`. | Use `Field(default_factory=list)` and `Field(default_factory=dict)`. |
| Unsafe CORS combination | `allow_origins=["*"]` with `allow_credentials=True` in `api.py`. | Read `ALLOWED_ORIGINS` from environment and avoid wildcard with credentials. |
| Blocking work inside async endpoint | `async def chat()` calls synchronous retrieval, reranker, LLM, and Neo4j work. | Make endpoint sync or move blocking pipeline to a thread pool/worker. |
| `/ready` missing | API exposes `/health` only. | Add `/ready` that validates real dependencies and returns non-200 when not ready. |
| Demo and real mode need clearer separation | Demo mode exists, but UI/API should make mode impossible to confuse. | Add explicit `mode` in API responses and UI badge. |
| Router uses string matching fallback | Router uses string parsing when output is not JSON | Add Pydantic structured output for LLM |

## Recommended Next Commits

1. `chore: audit differences between original and public repositories`
2. `security: harden gitignore and add secret scanning`
3. `fix: declare direct runtime dependencies`
4. `data: add sanitized public legal corpus`
5. `feat: add reproducible Neo4j import pipeline`
6. `feat: add database verification command`
7. `fix: correct retrieval aggregation strategies`
8. `fix: improve API models, CORS and async behavior`
9. `feat: enable real Graph RAG mode`
10. `test: add real retrieval integration tests`
11. `feat: add health and readiness endpoints + UI badge`
12. `infra: dockerize API and Streamlit UI`
13. `docs: update README for real end-to-end usage`
