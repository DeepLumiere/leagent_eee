"""Recursive sheet/table walker for arbitrarily formed spreadsheets & tables."""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from typing import Any

from leagent_eee.models.base import ModelBackend

_COLUMN_SYNONYMS: dict[str, str] = {
    'model': 'model_name',
    'model name': 'model_name',
    'system': 'model_name',
    'model id': 'model_id',
    'developer': 'developer',
    'organization': 'developer',
    'org': 'developer',
    'provider': 'developer',
    'benchmark': 'evaluation_name',
    'task': 'evaluation_name',
    'score': 'score',
    'accuracy': 'score',
    'acc': 'score',
    'pass@1': 'score',
    'average': 'score',
    'avg': 'score',
}


@dataclass
class ExtractedTable:
    tab_name: str
    block_path: str
    headers: list[str]
    rows: list[dict[str, Any]]
    column_mapping: dict[str, str] = field(default_factory=dict)
    used_llm_fallback: bool = False


def _is_empty_cell(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, str) and not val.strip():
        return True
    return False


def _is_numeric_like(val: Any) -> bool:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return True
    if isinstance(val, str):
        cleaned = val.strip().rstrip('%')
        try:
            float(cleaned)
            return True
        except ValueError:
            return False
    return False


def _normalize_grid(grid: list[list[Any]]) -> list[list[Any]]:
    if not grid:
        return []
    max_cols = max((len(r) for r in grid), default=0)
    return [list(r) + [None] * (max_cols - len(r)) for r in grid]


def segment_blocks(grid: list[list[Any]]) -> list[list[list[Any]]]:
    """Split a 2D grid into contiguous non-empty rectangular blocks."""
    norm = _normalize_grid(grid)
    if not norm:
        return []

    # 1. Split horizontally by completely empty rows
    row_groups: list[list[list[Any]]] = []
    current: list[list[Any]] = []
    for row in norm:
        if all(_is_empty_cell(c) for c in row):
            if current:
                row_groups.append(current)
                current = []
        else:
            current.append(row)
    if current:
        row_groups.append(current)

    # 2. Within each row group, split vertically by completely empty columns
    blocks: list[list[list[Any]]] = []
    for rg in row_groups:
        num_cols = len(rg[0])
        col_start: int | None = None
        for c in range(num_cols):
            col_empty = all(_is_empty_cell(rg[r][c]) for r in range(len(rg)))
            if not col_empty and col_start is None:
                col_start = c
            elif col_empty and col_start is not None:
                blocks.append([r[col_start:c] for r in rg])
                col_start = None
        if col_start is not None:
            blocks.append([r[col_start:num_cols] for r in rg])

    return blocks


def _split_recursive(block: list[list[Any]], depth: int = 0) -> list[list[list[Any]]]:
    """Recursively split sub-tables separated by single-cell section banners."""
    if len(block) <= 2 or depth >= 4:
        return [block]

    num_cols = len(block[0])
    if num_cols >= 2:
        # Strip leading single-cell section banner row
        first_non_empty = [c for c in block[0] if not _is_empty_cell(c)]
        if len(first_non_empty) == 1:
            return _split_recursive(block[1:], depth + 1)

        for idx, row in enumerate(block):
            non_empty = [c for c in row if not _is_empty_cell(c)]
            if len(non_empty) == 1 and 0 < idx < len(block) - 1:
                top = block[:idx]
                bottom = block[idx + 1 :]
                res: list[list[list[Any]]] = []
                for sub in (top, bottom):
                    for seg in segment_blocks(sub):
                        res.extend(_split_recursive(seg, depth + 1))
                return res
    return [block]


def flatten_headers(header_rows: list[list[Any]]) -> list[str]:
    """Forward-fill merged/blank header cells and join multi-row headers with ' / '."""
    if not header_rows:
        return []
    num_cols = len(header_rows[0])
    filled_rows: list[list[str]] = []
    for row in header_rows:
        filled: list[str] = []
        last = ''
        for cell in row:
            txt = '' if _is_empty_cell(cell) else str(cell).strip()
            if txt:
                last = txt
                filled.append(txt)
            else:
                filled.append(last)
        filled_rows.append(filled)

    headers: list[str] = []
    for c in range(num_cols):
        parts: list[str] = []
        for r in range(len(filled_rows)):
            val = filled_rows[r][c]
            if val and (not parts or parts[-1] != val):
                parts.append(val)
        headers.append(' / '.join(parts) if parts else f'col_{c}')
    return headers


def map_columns_deterministic(headers: list[str]) -> dict[str, str]:
    """Map table headers to canonical EEE field names deterministically."""
    mapping: dict[str, str] = {}
    for h in headers:
        norm = re.sub(r'[^a-z0-9@]+', ' ', h.lower()).strip()
        if norm in _COLUMN_SYNONYMS:
            mapping[h] = _COLUMN_SYNONYMS[norm]
            continue
        for key, target in _COLUMN_SYNONYMS.items():
            if key in norm.split():
                mapping[h] = target
                break
    return mapping


def _detect_header_row_count(block: list[list[Any]], max_header_rows: int = 3) -> int:
    if len(block) <= 1:
        return len(block)
    header_rows = 1
    for idx in range(1, min(max_header_rows, len(block))):
        row = block[idx]
        # If row has numeric score cells, data has started
        if any(_is_numeric_like(c) for c in row[1:]):
            break
        header_rows += 1
    return header_rows


def walk_grid(
    grid: list[list[Any]],
    *,
    tab_name: str = 'Sheet1',
    backend: ModelBackend | None = None,
) -> list[ExtractedTable]:
    """Recursively walk an arbitrarily formed 2D grid into structured tables."""
    tables: list[ExtractedTable] = []
    top_blocks = segment_blocks(grid)
    for b_idx, top_block in enumerate(top_blocks):
        sub_blocks = _split_recursive(top_block)
        for s_idx, block in enumerate(sub_blocks):
            if len(block) < 2:
                continue
            hdr_count = _detect_header_row_count(block)
            headers = flatten_headers(block[:hdr_count])
            data_rows = block[hdr_count:]
            if not data_rows:
                continue

            row_dicts: list[dict[str, Any]] = []
            for r in data_rows:
                if all(_is_empty_cell(c) for c in r):
                    continue
                row_dicts.append(
                    {
                        headers[i]: (None if _is_empty_cell(r[i]) else r[i])
                        for i in range(len(headers))
                    }
                )
            if not row_dicts:
                continue

            mapping = map_columns_deterministic(headers)
            used_llm = False
            if backend is not None and (
                'model_name' not in mapping.values()
                or 'score' not in mapping.values()
            ):
                sample = row_dicts[:3]
                try:
                    resp = backend.generate(
                        'Map these table headers to EEE fields '
                        '(model_name, model_id, developer, evaluation_name, score) '
                        'as JSON {header: field}.\n'
                        f'Headers: {json.dumps(headers)}\n'
                        f'Sample rows: {json.dumps(sample)}',
                        json_schema={'type': 'object'},
                    )
                    if isinstance(resp.parsed, dict):
                        for k, v in resp.parsed.items():
                            if k in headers and isinstance(v, str):
                                mapping[k] = v
                        used_llm = True
                except Exception:
                    pass

            tables.append(
                ExtractedTable(
                    tab_name=tab_name,
                    block_path=f'{tab_name}#b{b_idx}.s{s_idx}',
                    headers=headers,
                    rows=row_dicts,
                    column_mapping=mapping,
                    used_llm_fallback=used_llm,
                )
            )
    return tables


def walk_workbook(
    tabs: dict[str, list[list[Any]]],
    *,
    backend: ModelBackend | None = None,
) -> list[ExtractedTable]:
    """Walk all tabs in a workbook."""
    all_tables: list[ExtractedTable] = []
    for tab_name, grid in tabs.items():
        all_tables.extend(walk_grid(grid, tab_name=tab_name, backend=backend))
    return all_tables


def walk_csv_text(
    csv_text: str,
    *,
    tab_name: str = 'Sheet1',
    delimiter: str = ',',
    backend: ModelBackend | None = None,
) -> list[ExtractedTable]:
    """Parse CSV/TSV text and run the recursive grid walker."""
    reader = csv.reader(io.StringIO(csv_text), delimiter=delimiter)
    grid: list[list[Any]] = [row for row in reader]
    return walk_grid(grid, tab_name=tab_name, backend=backend)
