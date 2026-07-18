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
scripts/                 Evaluation and local Neo4j demo setup scripts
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

There are two ways to run the application: **Demo Mode** (offline, no database required) and **Full RAG Mode** (requires Neo4j and LLM provider).

### 1. Demo Mode (No Database Needed)
This mode returns deterministic sample responses and does not perform real retrieval or LLM generation. It's useful for testing the UI.

Using Python (uv):
```bash
# Terminal 1: API
LEGALQA_DEMO=1 uv run legal-api

# Terminal 2: UI
API_BASE=http://localhost:8000 uv run --extra ui streamlit run streamlit_ui/app.py
```

Using Docker:
```bash
# The docker-compose.yml is configured for demo mode by default
docker-compose up --build
```
Access the UI at `http://localhost:8501`.

### 2. Full RAG Mode

#### Step 2.1: Configure Environment
Edit `.env` (or configure your Docker environment variables) with your Neo4j and LLM provider credentials:
```env
# Disable demo mode
LEGALQA_DEMO=0

# Neo4j Settings
NEO4J_URI=neo4j://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password
NEO4J_DATABASE=neo4j

# LLM Settings (e.g. OpenAI, Ollama, OpenRouter)
LLM_PROVIDER=local
OPENAI_API_BASE=http://localhost:11434/v1
```

If using Docker, update `docker-compose.yml` to reflect these settings.

#### Step 2.2: Import Data to Neo4j
1. Ensure Neo4j is running.
2. Initialize Neo4j constraints:
```bash
uv run python scripts/init_neo4j.py
```
3. Import the dataset and generate embeddings:
```bash
# Import the full dataset
uv run python scripts/import_data.py --data-dir data
```
4. Verify the database:
```bash
uv run python scripts/verify_db.py
```

#### Step 2.3: Start Services
Using Python (uv):
```bash
# Terminal 1: API
uv run legal-api

# Terminal 2: UI
uv run --extra ui streamlit run streamlit_ui/app.py
```

Using Docker:
```bash
docker-compose up --build
```
Access the UI at `http://localhost:8501`.

## Testing

Run the default offline unit tests:
```bash
uv run --extra dev pytest
```

Run integration tests (requires configured Neo4j):
```bash
uv run --extra dev pytest -m integration
```

## Evaluation Summary

A sanitized high-level summary of the evaluation is available in [`docs/evaluation.md`](docs/evaluation.md).
- Hybrid graph/vector retrieval improves over the basic RAG baseline.
- Reranking and multi-query aggregation improve retrieval quality.

## License and Attribution

This code is released under the MIT License. The original project was developed collaboratively for coursework; attribution and copyright details are preserved in [`LICENSE`](LICENSE).
