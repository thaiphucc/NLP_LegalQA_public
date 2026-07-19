# Vietnamese Legal Corpus

This directory contains a coursework snapshot of Vietnamese legal documents used by the retrieval pipeline.

## Contents

- `raw/`: plain text extracted from the source response and metadata JSON. The source HTML body itself is not committed.
- `parsed/`: hierarchical JSON containing documents, chapters, articles, clauses, and points.
- `amendments/`: extracted `AMENDS` relationships for the graph.
- `samples/`: synthetic data used by offline and integration tests.
- `manifest.csv`: one provenance record per raw document, including source URL, retrieval time, legal metadata, file paths, and SHA-256 hashes.

## Source And Provenance

The committed corpus was fetched from the Ministry of Justice legal-document API at `https://phapluat.gov.vn/api/legal-documents`. Each document's exact detail URL and hashes are recorded in `manifest.csv`.

The legacy snapshot predates provenance capture in the scraper. Its preserved retrieval timestamp is recorded as `2026-06-05T20:15:52+07:00`; the original raw and amendment-generation commands were not recorded and are explicitly marked `not_recorded_legacy_snapshot` rather than reconstructed as historical facts. New downloads store `_provenance.source_url`, `_provenance.retrieved_at`, and `_provenance.generator_command` in their metadata JSON.

Regenerate the checked-in manifest deterministically:

```bash
uv run python scripts/build_data_manifest.py \
  --data-dir data \
  --legacy-retrieved-at 2026-06-05T20:15:52+07:00
```

Reproduce a parsed artifact with the per-document command recorded in the manifest, for example:

```bash
uv run legal-scraper parse -i data/raw -o data/parsed \
  --doc-id 02a0f6e0-05cd-2e00-fa7e-33b97d5c98e0
```

## Redistribution Note

Public accessibility does not by itself establish blanket permission to redistribute a portal's database, page layout, or third-party files. This repository does not commit the PDFs referenced by `docFiles`; their URLs are retained only as metadata. No claim is made that the repository's MIT license relicenses the legal corpus or third-party metadata.

Before reusing or redistributing the corpus, review the current terms of each source and re-fetch documents from the recorded source URLs when appropriate. The software code and the collected legal data should be treated as separate licensing surfaces.

## Evaluation Data

`qa_dataset/` is stored outside this directory and contains the sanitized QA pairs used for retrieval evaluation. Evaluation results describe a coursework snapshot and do not establish current legal accuracy.
