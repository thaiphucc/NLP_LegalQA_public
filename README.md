<div align="center">

# NLP-LegalQA

### Vietnamese Legal Graph RAG & QA Chatbot

Hybrid legal retrieval over a Neo4j knowledge graph, amendment-aware context construction, Vietnamese reranking, and grounded answer generation.

[![CI](https://img.shields.io/github/actions/workflow/status/thaiphucc/NLP_LegalQA_public/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/thaiphucc/NLP_LegalQA_public/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?style=flat-square&logo=docker&logoColor=white)](docker-compose.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

<br />

![Python](https://img.shields.io/badge/PYTHON-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FASTAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/STREAMLIT-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Neo4j](https://img.shields.io/badge/NEO4J-4581C3?style=for-the-badge&logo=neo4j&logoColor=white)
![LangChain](https://img.shields.io/badge/LANGCHAIN-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![PyTorch](https://img.shields.io/badge/PYTORCH-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Docker](https://img.shields.io/badge/DOCKER-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![OpenRouter](https://img.shields.io/badge/OPENROUTER-6467F2?style=for-the-badge&logo=openai&logoColor=white)

</div>

---

NLP-LegalQA is a coursework team project for Vietnamese legal question answering. It converts hierarchical legal documents into a Neo4j graph, combines dense retrieval with Neo4j full-text/BM25 search, reranks the fused candidates, injects amendment relationships into context, and returns an answer with legal sources through FastAPI and Streamlit.

> A user question is not sent directly to an LLM. It first passes through intent routing, legal query rewriting or decomposition, hybrid retrieval, Reciprocal Rank Fusion, cross-encoder reranking, and amendment-aware context construction.

## Product Demo

<p align="center">
  <img src="assets/Demo.gif" alt="NLP-LegalQA real-mode Streamlit demo showing query decomposition, legal source cards, and pipeline timings" width="100%" />
</p>

The recording uses the real Neo4j and OpenRouter path with the cross-encoder on CUDA. It shows query decomposition, amendment-aware source metadata, and per-stage timings; demo mode is not used in the recording.

## System Snapshot

| Area | Current public runtime |
| --- | --- |
| Legal corpus | 12 parsed Vietnamese legal documents |
| Graph | 7,689 imported nodes and 440 stored `AMENDS` relationships |
| Retrieval nodes | 568 Articles, 2,763 Clauses, and 4,054 Points |
| Search | Vietnamese bi-encoder vector search + Neo4j BM25/full-text |
| Ranking | RRF aggregation + Vietnamese cross-encoder reranker |
| Generation | OpenRouter, OpenAI, or a local OpenAI-compatible model |
| Product surface | FastAPI, Streamlit, Neo4j Browser, Docker Compose |

## Key Capabilities

- **Hierarchical query routing** classifies intent and complexity before retrieval.
- **Legal query rewriting and decomposition** converts conversational Vietnamese into formal legal search queries.
- **Hybrid retrieval** runs dense semantic search and sparse Neo4j full-text search together.
- **Result fusion and reranking** combines candidates with RRF and applies a Vietnamese cross-encoder.
- **Amendment-aware context** expands graph relationships and penalizes stale legal provisions.
- **Legal source cards** expose document number, title, source URL, effective date, snapshot status, and amendment relationships.
- **Grounded generation** instructs the LLM to answer only from retrieved legal context.
- **Operational readiness** verifies configuration, Neo4j data, vector/full-text indexes, and the LLM endpoint.
- **Explicit demo isolation** prevents a broken full runtime from silently falling back to mock answers.

## Architecture

```mermaid
flowchart LR
    U["Vietnamese user query"] --> R["Intent and complexity router"]
    R --> Q["Rewrite or decompose"]
    Q --> V["Dense vector retrieval"]
    Q --> B["Neo4j BM25 retrieval"]
    V --> F["RRF aggregation"]
    B --> F
    F --> X["Vietnamese cross-encoder"]
    X --> A["Amendment-aware graph expansion"]
    A --> C["Grounded legal context"]
    C --> L["Hy3 / OpenAI-compatible LLM"]
    L --> API["FastAPI"]
    API --> UI["Streamlit chat"]
```

Legal documents preserve their native hierarchy:

```text
Document -> Chapter -> Section -> Article -> Clause -> Point
                           |                    |
                           +------ AMENDS ------+
```

## Evaluation Highlights

The sanitized evaluation snapshot contains 200 ground-truth QA examples. Full experiment details are available in [docs/evaluation.md](docs/evaluation.md).

| Retrieval configuration | Recall@5 | Recall@10 | MRR |
| --- | ---: | ---: | ---: |
| Basic RAG baseline | 0.489 | 0.574 | 0.463 |
| Best tested aggregation | 0.677 | 0.719 | 0.713 |

| Answer configuration | BLEU | ROUGE-L | METEOR | Judge overall |
| --- | ---: | ---: | ---: | ---: |
| Gemma 4 few-shot | 0.348 | 0.516 | 0.592 | 8.363 |
| Gemma 4 zero-shot | 0.293 | 0.481 | 0.558 | 8.488 |

These results are a sanitized coursework snapshot, not a claim of production legal accuracy. The application should not be treated as a substitute for professional legal advice.

## Quick Start

### Requirements

- Docker Desktop with at least 15 GB of free disk space
- An OpenRouter/OpenAI API key, or a running Ollama/vLLM endpoint
- `uv` only if running without Docker

### 1. Configure the runtime

```bash
git clone https://github.com/thaiphucc/NLP_LegalQA_public.git
cd NLP_LegalQA_public
cp .env.example .env
```

OpenRouter example:

```env
LEGALQA_DEMO=0
LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=your_key
OPENROUTER_MODEL=tencent/hy3:free
NEO4J_PASSWORD=choose_a_local_password
```

Model availability on free tiers can change. Replace the example with any currently available OpenRouter chat model when necessary.

### 2. Start the product

```bash
docker compose up --build
```

Optional NVIDIA GPU path for the cross-encoder reranker:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

The GPU override requires Docker Desktop GPU support and an NVIDIA driver. The base command remains CPU-compatible.

The first cold build may take **10-15 minutes** because the API image installs the PyTorch/transformer stack and downloads Vietnamese embedding/reranking models. Bootstrap then imports the graph and creates vector/full-text indexes. Docker and Hugging Face volumes make subsequent starts faster.

### 3. Verify full readiness

```bash
curl "http://localhost:8000/ready?check_llm=true"
```

A usable full deployment returns HTTP `200` with `"status": "ready"`.

| Service | URL |
| --- | --- |
| Streamlit product UI | http://localhost:8501 |
| FastAPI/OpenAPI docs | http://localhost:8000/docs |
| Neo4j Browser | http://localhost:7474 |

Useful commands:

```bash
docker compose logs -f bootstrap
docker compose logs -f api
docker compose exec -T api python scripts/verify_db.py
docker compose down
```

Use `docker compose down -v` only when intentionally deleting the imported graph and all cached model data.

## API Surface

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Lightweight process liveness and runtime mode |
| `GET` | `/ready?check_llm=true` | Database, indexes, data, configuration, and LLM readiness |
| `POST` | `/chat` | Full routing, retrieval, reranking, and answer generation |

Example:

```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{"query":"Xe may di vao lan BRT bi phat bao nhieu?","top_k":3}'
```

## Local Development

Start Neo4j and your selected LLM provider, configure `.env` with `neo4j://localhost:7687`, then run:

```bash
uv sync --extra dev --extra ui
uv run python scripts/bootstrap_neo4j.py --data-dir data
uv run legal-api
```

In another terminal:

```bash
uv run --extra ui streamlit run streamlit_ui/app.py
```

Explicit offline UI mode:

```bash
LEGALQA_DEMO=1 uv run legal-api
```

Demo mode performs no real retrieval or generation and is always labelled as demo.

## Data Provenance

[`data/manifest.csv`](data/manifest.csv) records one row per committed source document with its document number, title, exact source URL, retrieval timestamp, effective date, snapshot status, SHA-256 hashes, artifact paths, and available generation commands. See [`data/README.md`](data/README.md) for legacy-snapshot limitations and redistribution notes.

The repository stores extracted plain text and metadata JSON, not the source HTML body or referenced third-party PDF files. Public availability is not treated as blanket redistribution permission.

## Testing

```bash
# Offline unit suite
uv run --extra dev pytest

# Neo4j import/index integration
uv run --extra dev pytest -o addopts="" -m integration \
  tests/integration/test_sample_neo4j.py

# Real Neo4j + external LLM acceptance test
uv run --env-file .env pytest -o addopts="" -m integration \
  tests/integration/test_real_api.py
```

GitHub Actions runs secret scanning, Docker Compose validation, Ruff, the offline unit suite, and a clean Neo4j import/index integration test.

## Repository Layout

```text
src/legal_scraper/   Routing, retrieval, graph, reranking, generation, API
streamlit_ui/        Interactive product UI
scripts/             Data import, bootstrap, verification, evaluation
data/                Sanitized raw, parsed, amendment, and sample data
qa_dataset/          Sanitized QA evaluation data
tests/               Unit and integration coverage
docs/                Evaluation and repository audit notes
```

## Team Project and Credit

This repository is a sanitized public version of a coursework **team project**. It does not present the complete project as solo work.

**My primary contributions (Thai Hoang Phuc):**

- Query routing and query rewriting/decomposition
- Hybrid retrieval integration combining dense retrieval and Neo4j BM25/full-text search
- Reranking and evaluation pipeline integration
- Legal answer generation prompts and amendment-aware context construction
- FastAPI and Streamlit prototype integration

Other parts of the coursework system were developed collaboratively by the team. This public repository intentionally lists only my own responsibilities rather than assigning unconfirmed roles to other contributors.

## Public Release Note

The original development repository remains private. This portfolio release removes credentials, local databases, raw experiment outputs, and internal artifacts. Runtime secrets belong only in `.env`, which is excluded from Git.

## License

The software code is released under the [MIT License](LICENSE). That license does not relicense the collected legal corpus or third-party metadata; consult the recorded sources and their current terms before redistributing data. The original project was developed collaboratively for coursework, with attribution recorded above.
