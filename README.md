# NLP-LegalQA: Vietnamese Legal Graph RAG & QA Chatbot

[![CI](https://github.com/thaiphucc/NLP_LegalQA_public/actions/workflows/ci.yml/badge.svg)](https://github.com/thaiphucc/NLP_LegalQA_public/actions/workflows/ci.yml)

## Architecture Overview

Vietnamese legal document retrieval and QA chatbot built for an Intro to Statistical Linguistics coursework team project. The system parses legal documents into a Neo4j graph, retrieves relevant legal provisions with hybrid search, reranks candidates, constructs amendment-aware context, and serves answers through FastAPI and a Streamlit prototype.

### Data Pipeline

```mermaid
flowchart TD
    S["Legal Sources<br/>National Legal Portal / legal websites"]
    SCR["Scraper<br/>fetch metadata and HTML content"]
    PAR["Parser<br/>clean HTML and extract hierarchy"]
    KG[("Neo4j Graph DB")]
    VI[("Vector Index")]
    AR[("Amendment Relations")]

    S --> SCR --> PAR
    PAR --> KG
    PAR --> VI
    PAR --> AR
```

### QA Pipeline

```mermaid
flowchart TD
    U["User Query"]
    R["Intent Classification / Router"]
    Q["Query Rewriting and Decomposition"]
    H["Hybrid Retrieval"]

    V["Vector Search"]
    B["Neo4j Full-text / BM25 Search"]

    F["Result Fusion / Aggregation"]
    RR["Reranking"]
    A["Amendment-aware Filter"]
    C["Graph Context Builder"]
    L["LLM Answer Generation"]
    O["Answer with Legal Sources"]

    U --> R --> Q --> H
    H --> V --> F
    H --> B --> F
    F --> RR --> A --> C --> L --> O
```

## Project Note

This repository is a sanitized public version of a coursework team project. 
It does not claim the full project as solo work.

My main contributions:
- Query routing and query rewriting/decomposition
- Hybrid retrieval integration combining dense retrieval and sparse BM25/Neo4j full-text search
- Reranking and evaluation pipeline integration
- Legal answer generation prompts and context construction
- FastAPI and Streamlit prototype wiring

Other components, including parts of the data collection, parsing, annotation, evaluation dataset, and broader project reporting, were developed collaboratively by the team.

## Amendment-aware Legal Reasoning

The RAG pipeline is specifically designed to handle the complexity of Vietnamese legal documents, where provisions are frequently amended, supplemented, or replaced by subsequent laws. 
- **Graph-based Dependency Tracking**: Amendment relationships are stored natively in Neo4j.
- **Context Expansion**: When a specific Article or Clause is retrieved, the pipeline queries Neo4j for related amendments. 
- **Stale Context Penalization**: Outdated documents are penalized during the retrieval phase.
- **Hierarchical Construction**: The context contains both the original provision and its explicit amendments.

## Repository Structure

```text
README.md
LICENSE
.env.example
.gitignore
docker-compose.yml
Dockerfile.api
Dockerfile.ui
pyproject.toml
uv.lock
src/legal_scraper/       Core scraper, parser, Neo4j import, retrieval, reranking, API
streamlit_ui/            Streamlit chat prototype
scripts/                 Evaluation and Neo4j bootstrap scripts
data/                    Dataset directory
  raw/                   Raw HTML legal documents
  parsed/                Parsed JSON files
  amendments/            Extracted amendment relationships
  samples/               Small sample data for quick tests
qa_dataset/              Question Answering evaluation datasets
docs/evaluation.md       Sanitized evaluation summary
tests/                   Unit and Integration tests
```

## Setup

```bash
uv sync
```

Copy the environment template and fill in local values as needed:

```bash
cp .env.example .env
```

## Running the Application

The public repository supports two explicit modes. Full RAG is the product path; demo mode is an offline UI sample and is always labelled as demo.

### Full RAG with Docker Compose

Prerequisites: Docker Desktop, an OpenRouter/OpenAI API key or a running OpenAI-compatible local model server, and enough disk space for the Vietnamese embedding and reranker models.

1. Create the local environment file:

```bash
cp .env.example .env
```

2. Choose one LLM provider in `.env`.

OpenRouter:

```env
LEGALQA_DEMO=0
LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=your_key
OPENROUTER_MODEL=provider/model-id
```

OpenAI:

```env
LEGALQA_DEMO=0
LLM_PROVIDER=openai
OPENAI_API_KEY=your_key
OPENAI_MODEL=your-model-id
```

Local Ollama/vLLM/OpenAI-compatible endpoint:

```env
LEGALQA_DEMO=0
LLM_PROVIDER=local
LLM_BASE_URL=http://host.docker.internal:11434/v1
LLM_MODEL=your-local-model-id
LLM_API_KEY=not-needed
```

3. Build and start the complete stack:

```bash
docker compose up --build
```

On the first run, the `bootstrap` service waits for Neo4j, imports the legal documents and amendment edges, generates embeddings, creates BM25/vector indexes, and exits successfully before the API starts. Model downloads and embedding generation can take several minutes. Later runs reuse the Neo4j and Hugging Face cache volumes.

4. Verify the real runtime:

```bash
curl "http://localhost:8000/ready?check_llm=true"
```

A usable Full RAG deployment returns HTTP 200 with `"status": "ready"`. Then open:

- Streamlit UI: `http://localhost:8501`
- FastAPI docs: `http://localhost:8000/docs`
- Neo4j Browser: `http://localhost:7474`

Useful operational commands:

```bash
docker compose logs -f bootstrap
docker compose logs -f api
docker compose down
```

Use `docker compose down -v` only when you intentionally want to delete the imported Neo4j database and regenerate all embeddings.

### Full RAG without Docker

Start Neo4j and the selected LLM endpoint first, use `neo4j://localhost:7687` in `.env`, then run:

```bash
uv sync --extra ui
uv run python scripts/bootstrap_neo4j.py --data-dir data
uv run legal-api
```

In another terminal:

```bash
uv run --extra ui streamlit run streamlit_ui/app.py
```

### Offline Demo Mode

Demo mode performs no retrieval or LLM generation and is intended only for UI checks:

```bash
LEGALQA_DEMO=1 uv run legal-api
uv run --extra ui streamlit run streamlit_ui/app.py
```

## Testing

Run the default offline unit tests:
```bash
uv run --extra dev pytest
```

Run the Neo4j integration tests:

```bash
uv run --extra dev pytest -o addopts="" -m integration tests/integration/test_sample_neo4j.py
```

After bootstrap and LLM configuration, run the full API acceptance test:

```bash
uv run --extra dev pytest -o addopts="" -m integration tests/integration/test_real_api.py
```

CI runs the offline unit suite plus the Neo4j import/index integration test. The external-LLM acceptance test remains explicit because it requires a private API key or local model server.

## Evaluation Summary

A sanitized high-level summary of the evaluation is available in [`docs/evaluation.md`](docs/evaluation.md).
- Hybrid graph/vector retrieval improves over the basic RAG baseline.
- Reranking and multi-query aggregation improve retrieval quality.

## License and Attribution

This code is released under the MIT License. The original project was developed collaboratively for coursework; attribution and copyright details are preserved in [`LICENSE`](LICENSE).
