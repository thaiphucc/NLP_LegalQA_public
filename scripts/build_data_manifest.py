"""Build a deterministic provenance manifest for the committed legal corpus."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


FIELDNAMES = (
    "document_id",
    "document_number",
    "title",
    "source_url",
    "retrieved_at",
    "effective_date",
    "status",
    "sha256",
    "raw_text_path",
    "raw_metadata_path",
    "raw_metadata_sha256",
    "parsed_path",
    "parsed_sha256",
    "amendment_path",
    "amendment_sha256",
    "referenced_file_urls",
    "raw_generator_command",
    "parsed_reproduction_command",
    "amendment_generator_command",
)


def sha256_file(path: Path | None) -> str:
    if path is None or not path.is_file():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative_path(path: Path | None, root: Path) -> str:
    if path is None or not path.is_file():
        return ""
    return path.relative_to(root.parent).as_posix()


def build_rows(data_dir: Path, legacy_retrieved_at: str | None) -> list[dict[str, str]]:
    raw_dir = data_dir / "raw"
    rows: list[dict[str, str]] = []
    for metadata_path in sorted(raw_dir.glob("*.json")):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        document_id = metadata.get("docGUId") or metadata_path.stem
        text_path = raw_dir / f"{metadata_path.stem}.txt"
        parsed_path = data_dir / "parsed" / f"{metadata_path.stem}.json"
        amendment_candidate = data_dir / "amendments" / f"{metadata_path.stem}.json"
        amendment_path = amendment_candidate if amendment_candidate.is_file() else None
        provenance = metadata.get("_provenance") or {}
        retrieved_at = provenance.get("retrieved_at") or legacy_retrieved_at
        if not retrieved_at:
            raise ValueError(
                f"{metadata_path} has no recorded retrieval time; "
                "pass --legacy-retrieved-at for the legacy snapshot"
            )

        source_url = provenance.get("source_url") or (
            "https://phapluat.gov.vn/api/legal-documents/detail"
            f"?docGUId={document_id}&tabName=noidung"
        )
        referenced_urls = sorted(
            {
                item.get("filePath")
                for item in metadata.get("docFiles") or []
                if item.get("filePath")
            }
        )
        status = metadata.get("effectStatus") or {}
        rows.append(
            {
                "document_id": document_id,
                "document_number": metadata.get("docIdentity") or "",
                "title": metadata.get("docName") or "",
                "source_url": source_url,
                "retrieved_at": retrieved_at,
                "effective_date": (metadata.get("effectDate") or "")[:10],
                "status": status.get("effectStatusName") or "",
                "sha256": sha256_file(text_path),
                "raw_text_path": relative_path(text_path, data_dir),
                "raw_metadata_path": relative_path(metadata_path, data_dir),
                "raw_metadata_sha256": sha256_file(metadata_path),
                "parsed_path": relative_path(parsed_path, data_dir),
                "parsed_sha256": sha256_file(parsed_path),
                "amendment_path": relative_path(amendment_path, data_dir),
                "amendment_sha256": sha256_file(amendment_path),
                "referenced_file_urls": " | ".join(referenced_urls),
                "raw_generator_command": provenance.get("generator_command")
                or "not_recorded_legacy_snapshot",
                "parsed_reproduction_command": (
                    "uv run legal-scraper parse -i data/raw -o data/parsed "
                    f"--doc-id {metadata_path.stem}"
                ),
                "amendment_generator_command": (
                    "not_recorded_legacy_snapshot" if amendment_path else ""
                ),
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--legacy-retrieved-at",
        help="ISO-8601 timestamp to use only for files predating provenance metadata",
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.output or args.data_dir / "manifest.csv"
    rows = build_rows(args.data_dir, args.legacy_retrieved_at)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} records to {output}")


if __name__ == "__main__":
    main()
