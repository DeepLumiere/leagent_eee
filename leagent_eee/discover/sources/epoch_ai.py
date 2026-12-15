"""Epoch AI benchmark data CSV/ZIP reader (Zero AI)."""

from __future__ import annotations

import csv
import io
import re
import zipfile
from typing import Any

from leagent_eee.discover.core import (
    DiscoveredCandidate,
    ReaderOutput,
    coerce_timeout,
    fetch_bytes,
    register_reader,
)


def _slugify(name: str) -> str:
    return re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-')


def _extract_csv_from_zip(raw_bytes: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith('.csv')]
        if not names:
            return ''
        target = next(
            (n for n in names if n.rsplit('/', 1)[-1].lower() == 'benchmark_metadata.csv'),
            None,
        )
        if target is None:
            target = next((n for n in names if 'benchmark' in n.lower()), names[0])
        return zf.read(target).decode('utf-8-sig', errors='replace')


@register_reader('epoch_ai')
def read_epoch_ai(
    source_cfg: dict[str, Any],
    seen_state: dict[str, Any],
) -> ReaderOutput:
    """Parse Epoch AI benchmark metadata from ``benchmark_data.zip`` or CSV."""
    cfg = source_cfg.get('config') or {}
    fetcher = cfg.get('fetcher')
    timeout_s = coerce_timeout(source_cfg.get('timeout_seconds'), 30.0, cap=25.0)
    url = str(cfg.get('url') or 'https://epoch.ai/data/benchmark_data.zip')

    raw_bytes = fetch_bytes(url, fetcher=fetcher, timeout=timeout_s)
    if zipfile.is_zipfile(io.BytesIO(raw_bytes)):
        csv_text = _extract_csv_from_zip(raw_bytes)
    else:
        csv_text = raw_bytes.decode('utf-8-sig', errors='replace')

    if not csv_text.strip():
        return ReaderOutput(candidates=[])

    reader = csv.DictReader(io.StringIO(csv_text))
    candidates: list[DiscoveredCandidate] = []
    latest_date = str(seen_state.get('cursor') or '')

    for row in reader:
        if not isinstance(row, dict):
            continue
        name = str(
            row.get('benchmark')
            or row.get('Benchmark')
            or row.get('name')
            or ''
        ).strip()
        if not name:
            continue

        slug = _slugify(name) or name
        explicit_url = str(
            row.get('url')
            or row.get('source_url')
            or row.get('website')
            or row.get('homepage')
            or row.get('leaderboard_url')
            or row.get('paper_url')
            or ''
        ).strip()
        row_url = explicit_url or f'https://epoch.ai/data/benchmarks/{slug}'

        release_date = str(row.get('release_date') or row.get('date') or '').strip()
        if release_date and release_date > latest_date:
            latest_date = release_date

        desc_bits: list[str] = ['Epoch AI benchmark']
        if row.get('score_column'):
            desc_bits.append(f"metric={row['score_column'].strip()}")
        if row.get('source_file'):
            desc_bits.append(f"source_file={row['source_file'].strip()}")

        raw_meta = {k: v for k, v in row.items() if k is not None}
        if not explicit_url:
            raw_meta['synthetic_url'] = True

        candidates.append(
            DiscoveredCandidate(
                source_id='epoch_ai',
                external_id=slug,
                kind='benchmark',
                title=name,
                url=row_url,
                organization='Epoch AI',
                description='; '.join(desc_bits),
                published_at=release_date,
                raw_meta=raw_meta,
            )
        )

    return ReaderOutput(
        candidates=candidates,
        next_cursor=latest_date or None,
    )
