"""Vietnamese legal hierarchy parsing with exact offsets in canonical text."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import asdict, dataclass
from datetime import date, datetime
from typing import Any

from legal_scraper.national.documents import (
    SourceDocument,
    _write_object_atomic,
    canonical_json_bytes,
)
from legal_scraper.national.source import revision_id_for
from legal_scraper.national.store import NationalStore


PARSER_VERSION = "vi-legal-parser-v3"

_RE_PART = re.compile(r"^Phần\s+(thứ\s+\S+|\d+|[IVXLC]+)\b[\.:]?\s*(.*)$", re.IGNORECASE)
_RE_CHAPTER = re.compile(r"^Chương\s+([IVXLC]+|\d+)\b[\.:]?\s*(.*)$", re.IGNORECASE)
_RE_SECTION = re.compile(r"^Mục\s+(\d+|[IVXLC]+)\b[\.:]?\s*(.*)$", re.IGNORECASE)
_RE_ARTICLE = re.compile(r"^Điều\s+(\d+[a-zđ]?)\b[\.:]?\s*(.*)$", re.IGNORECASE)
_RE_CLAUSE = re.compile(r"^(\d+[a-zđ]?)[\.\)]\s+(.*)$", re.IGNORECASE)
_RE_POINT = re.compile(r"^([a-zđ])[\)\.]\s+(.*)$", re.IGNORECASE)
_RE_ANNEX = re.compile(
    r"^PHỤ\s+LỤC(?:\s+(?:SỐ\s+)?(?:[IVXLC]+|\d+))?(?:\s*[\.:\-–—]\s*(.*))?$",
    re.IGNORECASE,
)
_RE_FORM = re.compile(
    r"^BIỂU\s+MẪU(?:\s+(?:SỐ\s+)?(?:[IVXLC]+|\d+))?(?:\s*[\.:\-–—]\s*(.*))?$",
    re.IGNORECASE,
)
_RE_ATTACHED = re.compile(
    r"^(QUY CHẾ|ĐIỀU LỆ|QUY ĐỊNH)(?:\s*[\.:\-–—]\s*(.*))?$",
    re.IGNORECASE,
)
_RE_NOTE_HEADING = re.compile(r"^Ghi\s+chú\s*:\s*$", re.IGNORECASE)
_RE_ANNEX_NOTE = re.compile(r"^(\d+[a-zđ]?)[\.\)]\s+(.*)$", re.IGNORECASE)
_RE_AMENDMENT_TARGET = re.compile(
    r"(điểm\s+[a-zđ]\s+khoản\s+\d+[a-zđ]?\s+điều\s+\d+[a-zđ]?"
    r"|khoản\s+\d+[a-zđ]?\s+điều\s+\d+[a-zđ]?"
    r"|điều\s+\d+[a-zđ]?)",
    re.IGNORECASE,
)
_RE_AMENDMENT_INTRO = re.compile(
    r"(sửa đổi|bổ sung|thay thế|bãi bỏ|bỏ).*(như sau|sau đây)\s*:?\s*$",
    re.IGNORECASE,
)
_RE_TABLE_TITLE = re.compile(r"^(Bảng|Biểu)\b", re.IGNORECASE)
_RE_PAGE_ARTIFACT = re.compile(r"^(\d+/\d+|Trang\s+\d+.*)$", re.IGNORECASE)
_UNIT_PATTERN = re.compile(
    r"(nghìn\s+đồng|triệu\s+đồng|đồng|vnđ|vnd|phần\s+trăm|%|ngày|tháng|năm|giờ|"
    r"người|lần|km/h|mét|m2|ha|kg|tấn|điểm)",
    re.IGNORECASE,
)
_QUOTE_PAIRS = {'"': '"', "“": "”", "‘": "’", "'": "'"}

_LEVELS = {"part": 0, "chapter": 1, "section": 2, "article": 4, "clause": 5, "point": 6}
_SIGNATURE_ROLES = {
    "CHỦ TỊCH",
    "PHÓ CHỦ TỊCH",
    "BỘ TRƯỞNG",
    "THỨ TRƯỞNG",
    "TỔNG CỤC TRƯỞNG",
    "CỤC TRƯỞNG",
    "GIÁM ĐỐC",
    "HIỆU TRƯỞNG",
    "VIỆN TRƯỞNG",
    "CHÁNH ÁN",
    "VIỆN KIỂM SÁT",
    "TỔNG KIỂM TOÁN",
    "CHỦ TỊCH QUỐC HỘI",
    "TỔNG BÍ THƯ",
    "THỦ TƯỚNG",
    "PHÓ THỦ TƯỚNG",
}


@dataclass(frozen=True)
class DocumentBlock:
    block_id: str
    kind: str
    text: str
    start: int
    end: int
    section_id: str
    structural_path: str | None = None
    span_id: str | None = None
    reason: str | None = None


@dataclass(frozen=True)
class ParsedSpan:
    span_id: str
    revision_id: str
    document_id: str | None
    section_id: str
    kind: str
    label: str | None
    structural_path: str
    occurrence: int
    text: str
    start: int
    end: int
    parent_span_id: str | None = None
    heading: str | None = None
    table_title: str | None = None
    table_units: tuple[str, ...] = ()
    amendment_target: str | None = None
    review_required: bool = False
    review_reason: str | None = None


@dataclass(frozen=True)
class ParsedTable:
    table_id: str
    span_id: str
    section_id: str
    structural_path: str
    title: str
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    units: tuple[str, ...]
    start: int
    end: int


@dataclass(frozen=True)
class DocumentSection:
    section_id: str
    kind: str
    title: str
    start: int
    end: int


@dataclass(frozen=True)
class ParsedDocument:
    revision_id: str
    document_id: str | None
    source: str
    source_id: str
    document_number: str | None
    title: str
    issuers: tuple[str, ...]
    issue_date: date | None
    effect_date: date | None
    expire_date: date | None
    content_text: str
    legal_content_hash: str
    source_url: str | None
    readable_url: str | None
    fetched_at: datetime | None
    parser_version: str
    sections: tuple[DocumentSection, ...]
    spans: tuple[ParsedSpan, ...]
    blocks: tuple[DocumentBlock, ...]
    tables: tuple[ParsedTable, ...]

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


@dataclass
class _Line:
    text: str
    start: int
    end: int


@dataclass
class _Node:
    kind: str
    label: str
    level: int
    start: int
    initial_end: int
    section_id: str
    structural_path: str
    occurrence: int
    span_id: str
    parent_span_id: str | None
    heading: str | None
    review_required: bool = False
    review_reason: str | None = None


def _split_lines(content: str) -> list[_Line]:
    lines: list[_Line] = []
    offset = 0
    for text in content.split("\n"):
        start = offset
        end = start + len(text)
        offset = end + 1
        if text.strip():
            lines.append(_Line(text=text, start=start, end=end))
    return lines


def _normalize_label(label: str) -> str:
    text = unicodedata.normalize("NFC", label).strip().casefold()
    return re.sub(r"\s+", "-", text)


def _structural_heading(text: str) -> tuple[str, str, int, str | None, str] | None:
    stripped = text.strip()
    match = _RE_PART.match(stripped)
    if match:
        return "part", _normalize_label(match.group(1)), 0, match.group(2).strip() or None, match.group(2).strip()
    match = _RE_CHAPTER.match(stripped)
    if match:
        return "chapter", _normalize_label(match.group(1)), 1, match.group(2).strip() or None, match.group(2).strip()
    match = _RE_SECTION.match(stripped)
    if match:
        return "section", _normalize_label(match.group(1)), 2, match.group(2).strip() or None, match.group(2).strip()
    match = _RE_ARTICLE.match(stripped)
    if match:
        return "article", _normalize_label(match.group(1)), 4, match.group(2).strip() or None, match.group(2).strip()
    return None


def _clause_heading(text: str) -> tuple[str, str] | None:
    match = _RE_CLAUSE.match(text.strip())
    if not match:
        return None
    return _normalize_label(match.group(1)), match.group(2)


def _point_heading(text: str) -> tuple[str, str] | None:
    match = _RE_POINT.match(text.strip())
    if not match:
        return None
    return _normalize_label(match.group(1)), match.group(2)


def _section_heading(text: str) -> tuple[str, str] | None:
    stripped = text.strip()
    if _RE_ANNEX.match(stripped):
        return "annex", stripped
    if _RE_FORM.match(stripped):
        return "form", stripped
    if _RE_ATTACHED.match(stripped):
        return "attached", stripped
    return None


def _is_table_line(text: str) -> bool:
    return " | " in text


def _is_table_title(text: str) -> bool:
    stripped = text.strip()
    if _structural_heading(stripped) or _section_heading(stripped):
        return False
    if _RE_TABLE_TITLE.match(stripped):
        return True
    return "(đơn vị" in stripped.casefold() and len(stripped) <= 240


def _is_signature_start(text: str) -> bool:
    upper = text.strip().upper()
    if upper.startswith(("NƠI NHẬN:", "TM.", "KT.", "TL.")):
        return True
    return len(text.strip()) <= 50 and upper in _SIGNATURE_ROLES


def _is_page_artifact(text: str) -> bool:
    return bool(_RE_PAGE_ARTIFACT.match(text.strip()))


def _is_layout_table_row(text: str) -> bool:
    upper = text.strip().upper()
    return upper.startswith(("NƠI NHẬN", "SỐ:")) or any(
        marker in upper
        for marker in (
            "CỘNG HÒA XÃ HỘI",
            "CỘNG HOÀ XÃ HỘI",
            "ĐỘC LẬP - TỰ DO",
            "ĐỘC LẬP – TỰ DO",
        )
    )


def _is_layout_fragment(text: str) -> bool:
    stripped = text.strip()
    if _is_layout_table_row(stripped):
        return True
    return stripped.endswith("|") and "----------" in stripped


def _is_note_heading(text: str) -> bool:
    return bool(_RE_NOTE_HEADING.match(text.strip()))


def _is_attached_note(text: str) -> bool:
    stripped = text.strip()
    return stripped.startswith("(") and "kèm theo" in stripped.casefold()


def _is_signature_table_row(text: str) -> bool:
    if not _is_table_line(text):
        return False
    return "người lập biểu" in text.casefold()


def _is_table_stop_line(text: str) -> bool:
    stripped = text.strip()
    if _is_layout_table_row(stripped) or _is_layout_fragment(stripped):
        return True
    if _is_signature_start(stripped) or _is_signature_table_row(stripped):
        return True
    if _is_note_heading(stripped):
        return True
    if _structural_heading(stripped) or _section_heading(stripped):
        return True
    if _is_page_artifact(stripped):
        return True
    return False


def _table_row_end(lines: list["_Line"], start_index: int) -> int:
    cursor = start_index
    while (
        cursor < len(lines)
        and _is_table_line(lines[cursor].text)
        and not _is_table_stop_line(lines[cursor].text)
    ):
        cursor += 1
    return cursor


_TABLE_HEADER_TOKENS = (
    "tt",
    "stt",
    "tên",
    "nội dung",
    "chỉ tiêu",
    "đơn vị",
    "ghi chú",
    "cơ quan",
    "tổ chức",
    "ngành",
    "lĩnh vực",
    "mức",
    "số lượng",
)


def _is_real_table_block(
    lines: list["_Line"],
    index: int,
    *,
    section_kind: str | None = None,
) -> bool:
    """Separate portal layout tables (letterhead, recipient box) from real tables."""
    if index >= len(lines) or not _is_table_line(lines[index].text):
        return False
    if _is_table_stop_line(lines[index].text):
        return False
    row_end = _table_row_end(lines, index)
    row_lines = [lines[cursor].text.strip() for cursor in range(index, row_end)]
    joined_upper = " ".join(row_lines).upper()
    if any(
        marker in joined_upper
        for marker in (
            "CỘNG HÒA XÃ HỘI",
            "CỘNG HOÀ XÃ HỘI",
            "ĐỘC LẬP - TỰ DO",
            "ĐỘC LẬP – TỰ DO",
        )
    ):
        return False
    if row_lines and row_lines[0].upper().startswith(("NƠI NHẬN", "SỐ:")):
        return False
    if len(row_lines) < 2:
        return False
    first_cells = [cell.strip() for cell in row_lines[0].split("|")]
    if sum(1 for cell in first_cells if cell) < 2:
        return False
    first_cells_folded = [cell.casefold() for cell in first_cells]
    has_header_token = any(
        token in cell for cell in first_cells_folded for token in _TABLE_HEADER_TOKENS
    )
    if section_kind in {"annex", "form"}:
        if not has_header_token:
            return False
        if index + 1 >= len(lines):
            return False
        if not _is_table_line(lines[index + 1].text):
            return False
        return not _is_table_stop_line(lines[index + 1].text)
    if len(row_lines) >= 3:
        return True
    return has_header_token


def _starts_quote(text: str) -> bool:
    return bool(text) and text[0] in _QUOTE_PAIRS


def _ends_quote(text: str) -> bool:
    stripped = text.strip()
    if not stripped or len(stripped) < 2:
        return False
    if re.search(r'["”’](?:[.,;:]?)$', stripped):
        return True
    return bool(re.search(r"'[,.;:]?$", stripped))


def _single_line_quoted(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < 2:
        return False
    if stripped[0] == '"' and _ends_quote(stripped):
        return stripped.count('"') >= 2
    if stripped[0] == "“" and _ends_quote(stripped):
        return "”" in stripped
    if stripped[0] == "‘" and _ends_quote(stripped):
        return "’" in stripped
    if stripped[0] == "'" and _ends_quote(stripped):
        return stripped.count("'") >= 2
    return False


def _extract_amendment_target(text: str) -> str | None:
    match = _RE_AMENDMENT_TARGET.search(text)
    if not match:
        return None
    return re.sub(r"\s+", " ", match.group(1)).strip()


def _is_amendment_intro(text: str) -> bool:
    return bool(_RE_AMENDMENT_INTRO.search(text.strip()))


def _extract_quoted_label(text: str) -> str | None:
    stripped = text.strip().lstrip('"“\'‘').strip()
    match = re.match(r"^(\d+[a-zđ]?)[\.\)]\s+", stripped, re.IGNORECASE)
    if match:
        return match.group(1).casefold()
    match = re.match(r"^([a-zđ])[\)\.]\s+", stripped, re.IGNORECASE)
    if match:
        return match.group(1).casefold()
    return None


def _extract_table_units(
    title: str,
    headers: tuple[str, ...],
    rows: tuple[tuple[str, ...], ...],
) -> tuple[str, ...]:
    texts = [title, *headers]
    for row in rows:
        texts.extend(row)
    units: list[str] = []
    seen: set[str] = set()

    def add(value: str) -> None:
        cleaned = re.sub(r"\s+", " ", value).strip(" .,:;-–—()")
        if not cleaned:
            return
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            units.append(cleaned)

    for raw in texts:
        for contents in re.findall(r"\(([^)]*)\)", raw):
            candidate = re.sub(
                r"(?i)^\s*đơn\s+vị(?:\s+tính)?\s*[:\-]?\s*",
                "",
                contents,
            ).strip()
            if candidate and _UNIT_PATTERN.search(candidate):
                add(candidate)
        for match in _UNIT_PATTERN.finditer(raw):
            add(match.group(1).casefold())
    for row in rows:
        if len(row) >= 2 and row[0].strip().casefold() in {"đơn vị", "đơn vị tính"}:
            add(row[1])
    return tuple(units)


def _make_span_id(
    revision_id: str,
    section_id: str,
    structural_path: str,
    occurrence: int,
) -> str:
    raw = f"{revision_id}|{section_id}|{structural_path}|{occurrence}"
    return "span_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class _ParserState:
    def __init__(
        self,
        *,
        record: SourceDocument,
        content: str,
        lines: list[_Line],
        document_id: str | None,
        revision_id: str,
    ) -> None:
        self.record = record
        self.content = content
        self.lines = lines
        self.document_id = document_id
        self.revision_id = revision_id
        self.spans: list[ParsedSpan] = []
        self.blocks: list[DocumentBlock] = []
        self.tables: list[ParsedTable] = []
        self.sections: list[dict[str, Any]] = [
            {
                "section_id": "main",
                "kind": "main",
                "title": record.title or "Văn bản chính",
                "start": lines[0].start if lines else 0,
                "end": lines[-1].end if lines else 0,
            }
        ]
        self.stack: list[_Node] = []
        self.path_counters: dict[tuple[str, str], int] = {}
        self.section_counter = 0
        self.table_counter = 0
        self.quote_counter = 0
        self.block_counter = 0
        self.last_line_end = lines[0].start if lines else 0
        self.last_included_end: int | None = None
        self.first_structural_in_section = False
        self.in_signature = False
        self.expect_amendment_quote = False
        self.amendment_target: str | None = None
        self.last_table_span: dict[str, Any] | None = None
        self.section_has_span = False

    @property
    def section(self) -> dict[str, Any]:
        return self.sections[-1]

    def add_block(
        self,
        *,
        kind: str,
        text: str,
        start: int,
        end: int,
        section_id: str,
        structural_path: str | None = None,
        span_id: str | None = None,
        reason: str | None = None,
    ) -> None:
        self.block_counter += 1
        self.blocks.append(
            DocumentBlock(
                block_id=f"block_{self.block_counter}",
                kind=kind,
                text=text,
                start=start,
                end=end,
                section_id=section_id,
                structural_path=structural_path,
                span_id=span_id,
                reason=reason,
            )
        )

    def _add_line_block(
        self,
        kind: str,
        line: _Line,
        *,
        path: str | None = None,
        span_id: str | None = None,
        reason: str | None = None,
    ) -> None:
        self.add_block(
            kind=kind,
            text=line.text,
            start=line.start,
            end=line.end,
            section_id=self.section["section_id"],
            structural_path=path,
            span_id=span_id,
            reason=reason,
        )

    def _finalize_node(self, node: _Node, end: int | None) -> None:
        final_end = max(node.initial_end, end or node.initial_end)
        final_end = min(final_end, len(self.content))
        text = self.content[node.start : final_end]
        self.spans.append(
            ParsedSpan(
                span_id=node.span_id,
                revision_id=self.revision_id,
                document_id=self.document_id,
                section_id=node.section_id,
                kind=node.kind,
                label=node.label,
                structural_path=node.structural_path,
                occurrence=node.occurrence,
                text=text,
                start=node.start,
                end=final_end,
                parent_span_id=node.parent_span_id,
                heading=node.heading,
                review_required=node.review_required,
                review_reason=node.review_reason,
            )
        )

    def close_nodes_for_level(self, level: int) -> None:
        while self.stack and self.stack[-1].level >= level:
            node = self.stack.pop()
            self._finalize_node(node, self.last_included_end)

    def close_all_nodes(self) -> None:
        while self.stack:
            node = self.stack.pop()
            self._finalize_node(node, self.last_included_end)

    def open_structural(self, heading: tuple[str, str, int, str | None, str], line: _Line) -> None:
        kind, label, level, title, _ = heading
        self.close_nodes_for_level(level)
        self.last_table_span = None
        parent = self.stack[-1] if self.stack and self.stack[-1].level < level else None
        review_required = False
        review_reason: str | None = None
        if kind == "clause" and (parent is None or parent.kind != "article"):
            review_required = True
            review_reason = "orphan_clause"
        elif kind == "point" and (parent is None or parent.kind not in {"article", "clause"}):
            review_required = True
            review_reason = "orphan_point"
        prefix = parent.structural_path if parent else self.section["section_id"]
        base_path = f"{prefix}/{kind}:{label}"
        key = (self.section["section_id"], base_path)
        occurrence = self.path_counters.get(key, 0) + 1
        self.path_counters[key] = occurrence
        structural_path = base_path if occurrence == 1 else f"{base_path}#{occurrence}"
        span_id = _make_span_id(
            self.revision_id,
            self.section["section_id"],
            structural_path,
            occurrence,
        )
        node = _Node(
            kind=kind,
            label=label,
            level=level,
            start=line.start,
            initial_end=line.end,
            section_id=self.section["section_id"],
            structural_path=structural_path,
            occurrence=occurrence,
            span_id=span_id,
            parent_span_id=parent.span_id if parent else None,
            heading=title,
            review_required=review_required,
            review_reason=review_reason,
        )
        self.stack.append(node)
        self.first_structural_in_section = True
        self.section_has_span = True
        self._add_line_block(kind, line, path=structural_path, span_id=span_id)
        self.last_included_end = line.end

    def start_new_section(self, kind: str, title: str, line: _Line) -> None:
        self.close_all_nodes()
        self.section["end"] = self.last_line_end
        self.section_counter += 1
        section_id = f"{kind}:{self.section_counter}"
        self.sections.append(
            {
                "section_id": section_id,
                "kind": kind,
                "title": title,
                "start": line.start,
                "end": line.end,
            }
        )
        self.stack.clear()
        self.last_included_end = None
        self.first_structural_in_section = False
        self.in_signature = False
        self.expect_amendment_quote = False
        self.amendment_target = None
        self.last_table_span = None
        self.section_has_span = False
        self._add_line_block("section_heading", line, reason="section_header")
        self.last_line_end = line.end

    def _annex_table_title(self, index: int) -> str:
        if self.section["kind"] not in {"annex", "form"}:
            return ""
        cursor = index - 1
        while cursor >= 0 and _is_attached_note(self.lines[cursor].text):
            cursor -= 1
        if cursor < 0:
            return ""
        candidate = self.lines[cursor].text.strip()
        if not candidate:
            return ""
        if _is_table_line(candidate):
            return ""
        if _is_signature_start(candidate) or _is_signature_table_row(candidate):
            return ""
        if _is_page_artifact(candidate) or _is_layout_fragment(candidate):
            return ""
        if _is_note_heading(candidate) or _structural_heading(candidate):
            return ""
        if _RE_ANNEX.match(candidate):
            return ""
        if _section_heading(candidate) and not _RE_FORM.match(candidate):
            return ""
        letters = [character for character in candidate if character.isalpha()]
        if not letters or candidate.upper() != candidate:
            return ""
        return candidate

    def consume_annex_notes(self, index: int) -> int:
        lines = self.lines
        header_line = lines[index]
        self._add_line_block(
            "annex_note_header",
            header_line,
            reason="annex_note_header",
        )
        self.last_line_end = header_line.end
        if self.in_signature:
            self.in_signature = False
            self.last_included_end = None
        parent = self.last_table_span
        if parent is not None and parent.get("section_id") != self.section["section_id"]:
            parent = None
        groups: list[dict[str, Any]] = []
        current: dict[str, Any] | None = None
        cursor = index + 1
        while cursor < len(lines):
            current_line = lines[cursor]
            stripped = current_line.text.strip()
            if _is_note_heading(stripped):
                break
            if _structural_heading(stripped) or _section_heading(stripped):
                break
            if _is_signature_start(stripped) or _is_signature_table_row(stripped):
                break
            if _is_layout_table_row(stripped) or _is_layout_fragment(stripped):
                break
            if _is_page_artifact(stripped):
                break
            if _is_table_line(stripped):
                break
            if (
                _is_table_title(stripped)
                and cursor + 1 < len(lines)
                and _is_table_line(lines[cursor + 1].text)
            ):
                break
            match = _RE_ANNEX_NOTE.match(stripped)
            if match:
                if current is not None:
                    groups.append(current)
                current = {
                    "label": _normalize_label(match.group(1)),
                    "lines": [current_line],
                }
            else:
                if current is None:
                    current = {
                        "label": str(len(groups) + 1),
                        "lines": [current_line],
                    }
                else:
                    current["lines"].append(current_line)
            cursor += 1
        if current is not None:
            groups.append(current)
        for group in groups:
            group_lines = group["lines"]
            start = group_lines[0].start
            end = group_lines[-1].end
            label = str(group["label"])
            prefix = (
                str(parent["structural_path"])
                if parent is not None
                else str(self.section["section_id"])
            )
            base_path = f"{prefix}/annex_note:{label}"
            key = (str(self.section["section_id"]), base_path)
            occurrence = self.path_counters.get(key, 0) + 1
            self.path_counters[key] = occurrence
            structural_path = base_path if occurrence == 1 else f"{base_path}#{occurrence}"
            span_id = _make_span_id(
                self.revision_id,
                str(self.section["section_id"]),
                structural_path,
                occurrence,
            )
            unbound = parent is None
            self.spans.append(
                ParsedSpan(
                    span_id=span_id,
                    revision_id=self.revision_id,
                    document_id=self.document_id,
                    section_id=str(self.section["section_id"]),
                    kind="annex_note",
                    label=label,
                    structural_path=structural_path,
                    occurrence=occurrence,
                    text=self.content[start:end],
                    start=start,
                    end=end,
                    parent_span_id=str(parent["span_id"]) if parent is not None else None,
                    heading=None,
                    review_required=unbound,
                    review_reason="unbound_annex_note" if unbound else None,
                )
            )
            for group_line in group_lines:
                self._add_line_block(
                    "annex_note",
                    group_line,
                    path=structural_path,
                    span_id=span_id,
                )
            if self.stack:
                self.last_included_end = end
            self.last_line_end = end
        return cursor

    def consume_table(self, index: int) -> int:
        lines = self.lines
        title_line: _Line | None = None
        title = ""
        if (
            _is_table_title(lines[index].text)
            and index + 1 < len(lines)
            and _is_table_line(lines[index + 1].text)
            and not _is_table_stop_line(lines[index + 1].text)
        ):
            title_line = lines[index]
            title = lines[index].text.strip()
            row_start = index + 1
        else:
            row_start = index
            title = self._annex_table_title(index)
        row_lines: list[_Line] = []
        cursor = row_start
        while (
            cursor < len(lines)
            and _is_table_line(lines[cursor].text)
            and not _is_table_stop_line(lines[cursor].text)
        ):
            row_lines.append(lines[cursor])
            cursor += 1
        if not row_lines:
            return index + 1
        start = title_line.start if title_line is not None else row_lines[0].start
        end = row_lines[-1].end
        parent = self.stack[-1] if self.stack else None
        prefix = parent.structural_path if parent else self.section["section_id"]
        self.table_counter += 1
        structural_path = f"{prefix}/table:{self.table_counter}"
        span_id = _make_span_id(
            self.revision_id,
            self.section["section_id"],
            structural_path,
            1,
        )
        cell_rows = [
            tuple(cell.strip() for cell in row.text.split("|"))
            for row in row_lines
        ]
        headers = cell_rows[0] if cell_rows else ()
        rows = tuple(cell_rows[1:]) if len(cell_rows) > 1 else ()
        units = _extract_table_units(title, headers, rows)
        review_reasons: list[str] = []
        if not title:
            review_reasons.append("table_missing_title")
        if not units:
            review_reasons.append("table_missing_unit")
        review_required = bool(review_reasons)
        review_reason = ",".join(review_reasons) if review_reasons else None
        text = self.content[start:end]
        self.spans.append(
            ParsedSpan(
                span_id=span_id,
                revision_id=self.revision_id,
                document_id=self.document_id,
                section_id=self.section["section_id"],
                kind="table",
                label=str(self.table_counter),
                structural_path=structural_path,
                occurrence=1,
                text=text,
                start=start,
                end=end,
                parent_span_id=parent.span_id if parent else None,
                heading=title or None,
                table_title=title or None,
                table_units=units,
                review_required=review_required,
                review_reason=review_reason,
            )
        )
        self.tables.append(
            ParsedTable(
                table_id=f"table-{self.table_counter}",
                span_id=span_id,
                section_id=self.section["section_id"],
                structural_path=structural_path,
                title=title,
                headers=headers,
                rows=rows,
                units=units,
                start=start,
                end=end,
            )
        )
        if title_line is not None:
            self._add_line_block(
                "table_title",
                title_line,
                path=structural_path,
                span_id=span_id,
            )
        for row_line in row_lines:
            self._add_line_block(
                "table",
                row_line,
                path=structural_path,
                span_id=span_id,
            )
        self.section_has_span = True
        self.last_table_span = {
            "span_id": span_id,
            "structural_path": structural_path,
            "section_id": str(self.section["section_id"]),
            "review_required": review_required,
            "review_reason": review_reason,
            "table_title": title,
            "table_units": units,
        }
        if parent is not None:
            self.last_included_end = end
        self.last_line_end = end
        return cursor

    def consume_quote(self, index: int, *, target: str | None) -> int:
        lines = self.lines
        self.last_table_span = None
        first_line = lines[index]
        stripped = first_line.text.strip()
        quote_lines: list[_Line] = []
        closed = False
        cursor = index
        if not _starts_quote(stripped):
            quote_lines.append(first_line)
            cursor = index + 1
            closed = True
        elif _single_line_quoted(stripped):
            quote_lines.append(first_line)
            cursor = index + 1
            closed = True
        else:
            closing_index: int | None = None
            for probe in range(index, len(lines)):
                if _ends_quote(lines[probe].text.strip()):
                    closing_index = probe
                    break
            if closing_index is not None:
                quote_lines = lines[index : closing_index + 1]
                cursor = closing_index + 1
                closed = True
            else:
                # Unclosed quote: stop before the next source heading rather than
                # swallowing the rest of the act, and require review.
                while cursor < len(lines):
                    current = lines[cursor]
                    current_stripped = current.text.strip()
                    if cursor > index and (
                        _section_heading(current_stripped)
                        or _structural_heading(current_stripped)
                    ):
                        break
                    quote_lines.append(current)
                    cursor += 1
                closed = False
        if not quote_lines:
            return index + 1
        start = quote_lines[0].start
        end = quote_lines[-1].end
        parent = self.stack[-1] if self.stack else None
        prefix = parent.structural_path if parent else self.section["section_id"]
        self.quote_counter += 1
        structural_path = f"{prefix}/quoted_amendment:{self.quote_counter}"
        span_id = _make_span_id(
            self.revision_id,
            self.section["section_id"],
            structural_path,
            1,
        )
        review_reasons: list[str] = []
        if not target:
            review_reasons.append("amendment_target_unknown")
        if parent is None:
            review_reasons.append("orphan_amendment")
        if not closed:
            review_reasons.append("unterminated_amendment_quote")
        self.spans.append(
            ParsedSpan(
                span_id=span_id,
                revision_id=self.revision_id,
                document_id=self.document_id,
                section_id=self.section["section_id"],
                kind="quoted_amendment",
                label=_extract_quoted_label(first_line.text),
                structural_path=structural_path,
                occurrence=1,
                text=self.content[start:end],
                start=start,
                end=end,
                parent_span_id=parent.span_id if parent else None,
                heading=None,
                amendment_target=target,
                review_required=bool(review_reasons),
                review_reason=",".join(review_reasons) if review_reasons else None,
            )
        )
        for quote_line in quote_lines:
            self._add_line_block(
                "quoted_amendment",
                quote_line,
                path=structural_path,
                span_id=span_id,
            )
        self.section_has_span = True
        if parent is not None:
            self.last_included_end = end
        self.last_line_end = end
        return cursor

    def parse(self) -> None:
        lines = self.lines
        index = 0
        while index < len(lines):
            line = lines[index]
            stripped = line.text.strip()
            section_match = _section_heading(stripped)
            if section_match is not None:
                kind, title = section_match
                if not (
                    kind == "form"
                    and self.section["kind"] == "annex"
                    and not self.section_has_span
                ):
                    self.start_new_section(kind, title, line)
                    index += 1
                    continue
            heading = _structural_heading(stripped)
            if heading is not None:
                if self.in_signature:
                    self.in_signature = False
                    self.last_included_end = None
                self.expect_amendment_quote = False
                self.amendment_target = None
                self.open_structural(heading, line)
                self.last_line_end = line.end
                index += 1
                continue
            if _is_signature_start(stripped):
                self.close_all_nodes()
                self.in_signature = True
                self.last_included_end = None
                self._add_line_block("signature_footer", line, reason="signature_footer")
                self.last_line_end = line.end
                index += 1
                continue
            if _is_signature_table_row(stripped):
                self.close_all_nodes()
                self.in_signature = True
                self.last_included_end = None
                self._add_line_block("signature_footer", line, reason="signature_footer")
                self.last_line_end = line.end
                index += 1
                continue
            is_real_table = (
                _is_table_line(stripped)
                and _is_real_table_block(
                    lines,
                    index,
                    section_kind=str(self.section["kind"]),
                )
            ) or (
                _is_table_title(stripped)
                and index + 1 < len(lines)
                and _is_table_line(lines[index + 1].text)
                and _is_real_table_block(
                    lines,
                    index + 1,
                    section_kind=str(self.section["kind"]),
                )
            )
            if is_real_table:
                if self.in_signature:
                    self.in_signature = False
                    self.last_included_end = None
                index = self.consume_table(index)
                continue
            starts_quote = _starts_quote(stripped)
            next_is_structural = bool(
                _structural_heading(stripped)
                or _clause_heading(stripped)
                or _point_heading(stripped)
                or _is_signature_start(stripped)
            )
            if starts_quote or (
                self.expect_amendment_quote and not next_is_structural
            ):
                if self.in_signature:
                    self.in_signature = False
                    self.last_included_end = None
                index = self.consume_quote(index, target=self.amendment_target)
                self.expect_amendment_quote = False
                self.amendment_target = None
                continue
            if _is_note_heading(stripped) and (
                self.section["kind"] in {"annex", "form"}
                or (self.last_table_span is not None and not self.in_signature)
            ):
                if self.in_signature:
                    self.in_signature = False
                    self.last_included_end = None
                index = self.consume_annex_notes(index)
                continue
            if self.in_signature:
                self._add_line_block("signature_footer", line, reason="signature_footer")
                self.last_line_end = line.end
                index += 1
                continue
            if _is_page_artifact(stripped):
                self._add_line_block("page_artifact", line, reason="page_artifact")
                self.last_line_end = line.end
                index += 1
                continue
            if _is_layout_fragment(stripped):
                layout_reason = (
                    "document_header"
                    if not self.first_structural_in_section
                    and self.section["kind"] == "main"
                    else "layout_table"
                )
                self._add_line_block("layout", line, reason=layout_reason)
                self.last_line_end = line.end
                index += 1
                continue
            if not self.first_structural_in_section:
                self.last_table_span = None
                if self.section["kind"] in {"attached", "annex"} and _is_attached_note(stripped):
                    self.section["title"] = f"{self.section['title']} {stripped}"
                reason = (
                    "document_header"
                    if self.section["kind"] == "main"
                    else "section_header"
                )
                self._add_line_block("header", line, reason=reason)
                self.last_line_end = line.end
                index += 1
                continue
            clause = _clause_heading(stripped)
            if clause is not None:
                label, body = clause
                self.open_structural(("clause", label, _LEVELS["clause"], None, body), line)
                if _is_amendment_intro(line.text):
                    self.expect_amendment_quote = True
                    self.amendment_target = _extract_amendment_target(line.text)
                self.last_line_end = line.end
                index += 1
                continue
            point = _point_heading(stripped)
            if point is not None:
                label, body = point
                self.open_structural(("point", label, _LEVELS["point"], None, body), line)
                if _is_amendment_intro(line.text):
                    self.expect_amendment_quote = True
                    self.amendment_target = _extract_amendment_target(line.text)
                self.last_line_end = line.end
                index += 1
                continue
            self.last_table_span = None
            if self.stack:
                top = self.stack[-1]
                self._add_line_block(
                    "text",
                    line,
                    path=top.structural_path,
                    span_id=top.span_id,
                )
                self.last_included_end = line.end
            else:
                self._add_line_block("preamble", line, reason="preamble")
            self.last_line_end = line.end
            index += 1

        self.close_all_nodes()
        self.section["end"] = self.last_line_end

    def build(self) -> ParsedDocument:
        self.parse()
        sections = tuple(
            DocumentSection(
                section_id=section["section_id"],
                kind=section["kind"],
                title=section["title"],
                start=int(section["start"]),
                end=int(section["end"]),
            )
            for section in self.sections
        )
        spans = tuple(sorted(self.spans, key=lambda item: (item.start, item.end, item.span_id)))
        return _parsed_document_from_parts(
            record=self.record,
            document_id=self.document_id,
            revision_id=self.revision_id,
            content=self.content,
            sections=sections,
            spans=spans,
            blocks=tuple(self.blocks),
            tables=tuple(self.tables),
        )


def _parsed_document_from_parts(
    *,
    record: SourceDocument,
    document_id: str | None,
    revision_id: str,
    content: str,
    sections: tuple[DocumentSection, ...],
    spans: tuple[ParsedSpan, ...],
    blocks: tuple[DocumentBlock, ...],
    tables: tuple[ParsedTable, ...],
) -> ParsedDocument:
    return ParsedDocument(
        revision_id=revision_id,
        document_id=document_id,
        source=record.source,
        source_id=record.source_id,
        document_number=record.document_number,
        title=record.title,
        issuers=tuple(record.organs),
        issue_date=record.issue_date,
        effect_date=record.effect_date,
        expire_date=record.expire_date,
        content_text=content,
        legal_content_hash=record.legal_content_hash,
        source_url=record.source_url,
        readable_url=record.readable_url,
        fetched_at=record.fetched_at,
        parser_version=PARSER_VERSION,
        sections=sections,
        spans=spans,
        blocks=blocks,
        tables=tables,
    )


def _parse_unstructured(
    *,
    record: SourceDocument,
    content: str,
    lines: list[_Line],
    document_id: str | None,
    revision_id: str,
) -> ParsedDocument:
    if not lines:
        return _parsed_document_from_parts(
            record=record,
            document_id=document_id,
            revision_id=revision_id,
            content=content,
            sections=(),
            spans=(),
            blocks=(),
            tables=(),
        )
    start = lines[0].start
    end = lines[-1].end
    structural_path = "main/text:1"
    span_id = _make_span_id(revision_id, "main", structural_path, 1)
    span = ParsedSpan(
        span_id=span_id,
        revision_id=revision_id,
        document_id=document_id,
        section_id="main",
        kind="text",
        label=None,
        structural_path=structural_path,
        occurrence=1,
        text=content[start:end],
        start=start,
        end=end,
        parent_span_id=None,
        review_required=True,
        review_reason="unstructured_document",
    )
    blocks = tuple(
        DocumentBlock(
            block_id=f"block_{index}",
            kind="text",
            text=line.text,
            start=line.start,
            end=line.end,
            section_id="main",
            structural_path=structural_path,
            span_id=span_id,
            reason=None,
        )
        for index, line in enumerate(lines, start=1)
    )
    return _parsed_document_from_parts(
        record=record,
        document_id=document_id,
        revision_id=revision_id,
        content=content,
        sections=(
            DocumentSection(
                section_id="main",
                kind="main",
                title=record.title or "Văn bản chính",
                start=start,
                end=end,
            ),
        ),
        spans=(span,),
        blocks=blocks,
        tables=(),
    )


def parse_document(
    record: SourceDocument,
    *,
    document_id: str | None = None,
    revision_id: str | None = None,
) -> ParsedDocument:
    content = record.content_text or ""
    lines = _split_lines(content)
    legal_hash = record.legal_content_hash
    if revision_id is None:
        binding = document_id or f"{record.source}|{record.source_id}"
        revision_id = revision_id_for(binding, legal_hash)
    has_structure = any(
        _structural_heading(line.text) is not None or _section_heading(line.text) is not None
        for line in lines
    )
    if not has_structure:
        return _parse_unstructured(
            record=record,
            content=content,
            lines=lines,
            document_id=document_id,
            revision_id=revision_id,
        )
    state = _ParserState(
        record=record,
        content=content,
        lines=lines,
        document_id=document_id,
        revision_id=revision_id,
    )
    parsed = state.build()
    if not parsed.spans and content.strip():
        return _parse_unstructured(
            record=record,
            content=content,
            lines=lines,
            document_id=document_id,
            revision_id=revision_id,
        )
    return parsed


def parse_revision_id_for(
    legal_revision_id: str,
    parser_version: str = PARSER_VERSION,
) -> str:
    if parser_version == "vi-legal-parser-v1":
        return legal_revision_id
    digest = hashlib.sha256(
        f"{legal_revision_id}|{parser_version}".encode("utf-8")
    ).hexdigest()[:24]
    return f"revp_{digest}"


def store_parsed_document(
    store: NationalStore,
    parsed: ParsedDocument,
    *,
    legal_revision_id: str | None = None,
    is_current: bool = True,
    now: datetime | None = None,
    retire_revision_id: str | None = None,
    invalidate_dependencies: dict[str, Any] | None = None,
    candidates: list[Any] | None = None,
) -> str:
    payload = canonical_json_bytes(parsed.to_dict())
    parsed_hash = hashlib.sha256(payload).hexdigest()
    relative_path = f"objects/parsed/{parsed.revision_id}.json"
    _write_object_atomic(store.data_dir / relative_path, payload, parsed_hash)
    store.register_object(
        kind="parsed",
        content_hash=parsed_hash,
        object_path=relative_path,
        byte_size=len(payload),
        now=now,
    )
    store.save_parsed_document(
        parsed,
        object_path=relative_path,
        parsed_hash=parsed_hash,
        legal_revision_id=legal_revision_id or parsed.revision_id,
        is_current=is_current,
        now=now,
        retire_revision_id=retire_revision_id,
        invalidate_dependencies=invalidate_dependencies,
        candidates=candidates,
    )
    store.update_stage_status(
        parsed.source,
        parsed.source_id,
        stage="parse",
        status="parsed" if parsed.spans else "empty",
        now=now,
    )
    return parsed_hash
