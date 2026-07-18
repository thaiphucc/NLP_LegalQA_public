# Vietnamese Legal Corpus

This directory contains real Vietnamese legal documents scraped from public legal portals.

## Structure

* `raw/`: Original metadata JSON and raw text files scraped from the source.
* `parsed/`: Structured JSON files containing hierarchical legal documents (Chapters, Articles, Clauses, Points).
* `amendments/`: Extracted amendment relationships (THAY_THE, BO_SUNG, BAI_BO, etc.) linking documents and clauses.
* `samples/`: A synthetic small sample document for testing the UI without loading the full Neo4j dataset.

## Provenance

- **Source**: Public legal portals (e.g., phapluat.gov.vn, thuvienphapluat.vn)
- **Scraping logic**: See `src/legal_scraper/scraper.py`
- **Snapshot Date**: June/July 2026

## Notes
- `qa_dataset/` contains evaluation datasets for RAG benchmarking.
- The `data/` directory is partially ignored in Git to prevent large binaries from bloating the repository, but `raw/`, `parsed/`, `amendments/`, and `samples/` are included.
