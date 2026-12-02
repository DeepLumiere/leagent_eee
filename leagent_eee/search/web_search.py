"""Guarded autonomous search with Gate 1 (blocklist/dedup) and Gate 2 (relevance)."""

from __future__ import annotations

import hashlib
import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

import httpx

from leagent_eee.models.base import ModelBackend
from leagent_eee.state.hf_sync import StateStore

_BENCHMARK_POSITIVE_TERMS: dict[str, float] = {
    'benchmark': 0.30,
    'evaluation': 0.25,
    'eval': 0.15,
    'leaderboard': 0.25,
    'dataset': 0.15,
    'accuracy': 0.15,
    'score': 0.10,
    'multimodal': 0.15,
    'mmlu': 0.20,
    'asr': 0.15,
    'tts': 0.15,
    'robotics': 0.15,
    'pass@1': 0.20,
    'human-eval': 0.15,
    'sota': 0.10,
    'llm': 0.10,
    'vlm': 0.15,
}

_STRUCTURED_URL_HINTS = (
    'huggingface.co/datasets/',
    'github.com/',
    '.json',
    '.jsonl',
    '.csv',
    '.parquet',
    '/api/',
)
_UNSTRUCTURED_URL_HINTS = (
    'arxiv.org/',
    '.pdf',
    'blog',
    'medium.com',
)


@dataclass(frozen=True)
class SearchCandidate:
    source_id: str
    url: str
    title: str
    snippet: str = ''
    provider: str = 'web'  # arxiv | huggingface_hub | github | curated_labs | web


@dataclass(frozen=True)
class SearchResultRecord:
    source_id: str
    url: str
    title: str
    provider: str
    status: str  # accepted | rejected
    gate: str  # gate1 | gate2
    score: float
    reason: str
    source_kind: str  # structured | unstructured
    timestamp: str


@dataclass
class PotentialSourceRecord:
    url: str
    source_id: str
    title: str = ''
    provider: str = 'web'
    source_kind: str = 'unstructured'
    first_seen: str = ''
    last_checked: str = ''
    shard_day: int = 0  # 0..6 deterministic weekly distribution (Mon=0..Sun=6)
    last_content_hash: str = ''
    status: str = 'active'  # active | changed | unchanged | error | paused


def normalize_url(url: str) -> str:
    return url.strip().rstrip('/').lower()


def compute_shard_day(url: str) -> int:
    """Assign a deterministic weekday shard (0..6) for weekly distributed checks."""
    digest = hashlib.sha256(normalize_url(url).encode('utf-8')).digest()
    return int.from_bytes(digest[:8], 'big') % 7


def compute_content_hash(content: str | bytes) -> str:
    """Compute SHA-256 hex digest of fetched source content."""
    raw = content if isinstance(content, bytes) else content.encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def classify_source_kind(url: str, title: str = '', snippet: str = '') -> str:
    """Classify a candidate as ``structured`` (API/repo/table) or ``unstructured`` (paper/blog)."""
    url_lower = url.lower()
    if any(hint in url_lower for hint in _UNSTRUCTURED_URL_HINTS):
        return 'unstructured'
    if any(hint in url_lower for hint in _STRUCTURED_URL_HINTS):
        return 'structured'
    return 'unstructured'


def gate1_filter(
    candidate: SearchCandidate,
    *,
    search_config: dict[str, Any],
    seen_urls: set[str],
    seen_ids: set[str],
) -> tuple[bool, str]:
    """Gate 1: domain/keyword blocklist + history deduplication."""
    norm_url = normalize_url(candidate.url)
    if norm_url in seen_urls or candidate.source_id in seen_ids:
        return (False, 'duplicate_in_history')

    host = urlparse(candidate.url).netloc.lower()
    for blocked in search_config.get('blocklist_domains', []):
        b = str(blocked).lower().strip()
        if b and (host == b or host.endswith(f'.{b}')):
            return (False, f'blocked_domain:{b}')

    text_blob = f'{candidate.title} {candidate.snippet} {candidate.url}'.lower()
    for kw in search_config.get('blocklist_keywords', []):
        k = str(kw).lower().strip()
        if k and re.search(rf'\b{re.escape(k)}\b', text_blob):
            return (False, f'blocked_keyword:{k}')

    return (True, 'ok')


def gate2_score_relevance(
    candidate: SearchCandidate,
    *,
    threshold: float = 0.70,
    backend: ModelBackend | None = None,
) -> tuple[bool, float, str]:
    """Gate 2: score benchmark/evaluation relevance (heuristic + optional LLM)."""
    text_blob = f'{candidate.title} {candidate.snippet} {candidate.url}'.lower()
    score = 0.0
    matched: list[str] = []
    for term, weight in _BENCHMARK_POSITIVE_TERMS.items():
        if term in text_blob:
            score += weight
            matched.append(term)

    if candidate.provider in {'arxiv', 'huggingface_hub', 'github'}:
        score += 0.15

    score = min(1.0, round(score, 4))

    if backend is not None and 0.40 <= score < threshold:
        try:
            resp = backend.generate(
                f'Rate 0.0-1.0 if this is an AI/ML benchmark or evaluation dataset/paper. '
                f'Reply JSON {{"score": float, "reason": str}}.\n'
                f'Title: {candidate.title}\nURL: {candidate.url}\nSnippet: {candidate.snippet}',
                json_schema={'type': 'object'},
            )
            if isinstance(resp.parsed, dict) and 'score' in resp.parsed:
                score = max(0.0, min(1.0, float(resp.parsed['score'])))
        except Exception:
            pass

    if score >= threshold:
        return (True, score, f'matched:{",".join(matched[:5])}')
    return (False, score, f'below_threshold:{score:.2f}<{threshold:.2f}')


def search_arxiv(query: str, *, max_results: int = 10) -> list[SearchCandidate]:
    """Query arXiv Atom API for recent benchmark/evaluation papers."""
    url = 'https://export.arxiv.org/api/query'
    params = {
        'search_query': f'all:{query}',
        'start': 0,
        'max_results': max_results,
        'sortBy': 'submittedDate',
        'sortOrder': 'descending',
    }
    resp = httpx.get(url, params=params, timeout=15.0)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    ns = {'atom': 'http://www.w3.org/2005/Atom'}
    results: list[SearchCandidate] = []
    for entry in root.findall('atom:entry', ns):
        entry_id = (entry.findtext('atom:id', default='', namespaces=ns) or '').strip()
        title = ' '.join((entry.findtext('atom:title', default='', namespaces=ns) or '').split())
        summary = ' '.join((entry.findtext('atom:summary', default='', namespaces=ns) or '').split())
        if entry_id and title:
            results.append(
                SearchCandidate(
                    source_id=f'arxiv:{entry_id.rsplit("/", 1)[-1]}',
                    url=entry_id,
                    title=title,
                    snippet=summary[:400],
                    provider='arxiv',
                )
            )
    return results


def search_hf_hub(query: str, *, max_results: int = 10) -> list[SearchCandidate]:
    """Query Hugging Face Hub datasets for benchmarks/leaderboards."""
    from huggingface_hub import HfApi

    api = HfApi()
    results: list[SearchCandidate] = []
    for ds in api.list_datasets(search=query, limit=max_results):
        ds_id = getattr(ds, 'id', None)
        if not ds_id:
            continue
        results.append(
            SearchCandidate(
                source_id=f'hf_dataset:{ds_id}',
                url=f'https://huggingface.co/datasets/{ds_id}',
                title=ds_id,
                snippet=' '.join(getattr(ds, 'tags', []) or []),
                provider='huggingface_hub',
            )
        )
    return results


def discover_candidates(
    state_store: StateStore,
    candidates: list[SearchCandidate],
    *,
    backend: ModelBackend | None = None,
) -> tuple[list[SearchResultRecord], list[SearchResultRecord]]:
    """Run Gate 1 & Gate 2 over candidates, logging all decisions to StateStore."""
    search_cfg = state_store.read_yaml('search/where_to_search.yaml', default={}) or {}
    threshold = float(search_cfg.get('relevance_threshold', 0.70))
    history = state_store.read_jsonl('search/searched_history.jsonl')
    seen_urls = {normalize_url(r['url']) for r in history if 'url' in r}
    seen_ids = {str(r['source_id']) for r in history if 'source_id' in r}

    now = datetime.now(timezone.utc).isoformat()
    accepted: list[SearchResultRecord] = []
    rejected: list[SearchResultRecord] = []

    for cand in candidates:
        ok1, reason1 = gate1_filter(
            cand,
            search_config=search_cfg,
            seen_urls=seen_urls,
            seen_ids=seen_ids,
        )
        kind = classify_source_kind(cand.url, cand.title, cand.snippet)
        if not ok1:
            rejected.append(
                SearchResultRecord(
                    source_id=cand.source_id,
                    url=cand.url,
                    title=cand.title,
                    provider=cand.provider,
                    status='rejected',
                    gate='gate1',
                    score=0.0,
                    reason=reason1,
                    source_kind=kind,
                    timestamp=now,
                )
            )
            continue

        seen_urls.add(normalize_url(cand.url))
        seen_ids.add(cand.source_id)

        ok2, score2, reason2 = gate2_score_relevance(
            cand,
            threshold=threshold,
            backend=backend,
        )
        rec = SearchResultRecord(
            source_id=cand.source_id,
            url=cand.url,
            title=cand.title,
            provider=cand.provider,
            status='accepted' if ok2 else 'rejected',
            gate='gate2',
            score=score2,
            reason=reason2,
            source_kind=kind,
            timestamp=now,
        )
        if ok2:
            accepted.append(rec)
        else:
            rejected.append(rec)

    all_records = [asdict(r) for r in (*accepted, *rejected)]
    if all_records:
        state_store.append_jsonl(
            'search/searched_history.jsonl',
            all_records,
            commit_message=f'Log {len(all_records)} search candidate(s)',
        )
    if accepted:
        state_store.append_jsonl(
            'queue/discovered_backlog.jsonl',
            [asdict(r) for r in accepted],
            commit_message=f'Enqueue {len(accepted)} accepted benchmark candidate(s)',
        )
        register_potential_sources(
            state_store,
            accepted,
            now=datetime.fromisoformat(now),
            initial_last_checked=now,
        )
    return (accepted, rejected)


def _parse_iso_utc(raw: str) -> datetime:
    cleaned = raw.strip()
    if cleaned.endswith('Z'):
        cleaned = f'{cleaned[:-1]}+00:00'
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def register_potential_sources(
    state_store: StateStore,
    records: list[SearchResultRecord | SearchCandidate | dict[str, Any]],
    *,
    now: datetime | None = None,
    initial_last_checked: str = '',
) -> list[PotentialSourceRecord]:
    """Add new URLs to ``search/potential_sources.jsonl`` with deterministic ``shard_day``."""
    current_now = now or datetime.now(timezone.utc)
    now_iso = current_now.isoformat()

    existing = state_store.read_jsonl('search/potential_sources.jsonl')
    seen_urls = {
        normalize_url(str(row['url']))
        for row in existing
        if row.get('url')
    }

    added: list[PotentialSourceRecord] = []
    for item in records:
        if isinstance(item, dict):
            url = str(item.get('url') or '').strip()
            source_id = str(item.get('source_id') or url)
            title = str(item.get('title') or '')
            provider = str(item.get('provider') or 'web')
            source_kind = str(
                item.get('source_kind') or classify_source_kind(url, title)
            )
        else:
            url = item.url.strip()
            source_id = item.source_id
            title = item.title
            provider = item.provider
            source_kind = (
                item.source_kind
                if isinstance(item, SearchResultRecord)
                else classify_source_kind(url, title, item.snippet)
            )

        norm = normalize_url(url)
        if not norm or norm in seen_urls:
            continue
        seen_urls.add(norm)
        added.append(
            PotentialSourceRecord(
                url=url,
                source_id=source_id,
                title=title,
                provider=provider,
                source_kind=source_kind,
                first_seen=now_iso,
                last_checked=initial_last_checked,
                shard_day=compute_shard_day(url),
                last_content_hash='',
                status='active',
            )
        )

    if added:
        state_store.append_jsonl(
            'search/potential_sources.jsonl',
            [asdict(r) for r in added],
            commit_message=f'Watch {len(added)} potential source URL(s)',
        )
    return added


def is_source_due_for_check(
    record: dict[str, Any],
    *,
    now: datetime | None = None,
    min_interval_days: int = 6,
) -> bool:
    """Return True if a watched URL is due on today's weekly shard."""
    status = str(record.get('status') or 'active').lower()
    if status in {'paused', 'disabled'}:
        return False

    url = str(record.get('url') or '').strip()
    if not url:
        return False

    current_now = now or datetime.now(timezone.utc)
    if current_now.tzinfo is None:
        current_now = current_now.replace(tzinfo=timezone.utc)

    raw_shard = record.get('shard_day')
    shard_day = (
        int(raw_shard) if raw_shard is not None else compute_shard_day(url)
    )
    if shard_day != current_now.weekday():
        return False

    last_checked = str(record.get('last_checked') or '').strip()
    if not last_checked:
        return True

    try:
        last_dt = _parse_iso_utc(last_checked)
    except ValueError:
        return True
    return (current_now - last_dt).total_seconds() >= min_interval_days * 86400


def select_due_potential_sources(
    state_store: StateStore,
    *,
    now: datetime | None = None,
    min_interval_days: int = 6,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Return watched URLs from ``search/potential_sources.jsonl`` due today."""
    rows = state_store.read_jsonl('search/potential_sources.jsonl')
    due = [
        row
        for row in rows
        if is_source_due_for_check(
            row, now=now, min_interval_days=min_interval_days
        )
    ]
    return due[:limit] if limit is not None else due


def default_fetch_url_content(url: str, *, timeout: float = 15.0) -> str:
    """Fetch raw text content for a watched URL."""
    resp = httpx.get(url, timeout=timeout, follow_redirects=True)
    resp.raise_for_status()
    return resp.text


def _write_potential_sources(
    state_store: StateStore,
    rows: list[dict[str, Any]],
    *,
    commit_message: str,
) -> None:
    content = (
        '\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n'
        if rows
        else ''
    )
    state_store.write_text(
        'search/potential_sources.jsonl',
        content,
        commit_message=commit_message,
    )


def check_due_potential_sources(
    state_store: StateStore,
    *,
    now: datetime | None = None,
    min_interval_days: int = 6,
    fetcher: Callable[[str], str] | None = None,
    limit: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Check today's weekly shard of watched URLs; emit only changed/new items.

    Updates ``last_checked``, ``last_content_hash``, and ``status`` in
    ``search/potential_sources.jsonl``. Returns ``(checked_records, changed_work_items)``.
    """
    current_now = now or datetime.now(timezone.utc)
    if current_now.tzinfo is None:
        current_now = current_now.replace(tzinfo=timezone.utc)
    now_iso = current_now.isoformat()

    rows = state_store.read_jsonl('search/potential_sources.jsonl')
    if not rows:
        return ([], [])

    fetch_fn = fetcher or default_fetch_url_content
    checked: list[dict[str, Any]] = []
    changed_items: list[dict[str, Any]] = []

    for row in rows:
        if limit is not None and len(checked) >= limit:
            break
        if not is_source_due_for_check(
            row, now=current_now, min_interval_days=min_interval_days
        ):
            continue

        url = str(row.get('url') or '').strip()
        try:
            content = fetch_fn(url)
            new_hash = compute_content_hash(content)
            prev_hash = str(row.get('last_content_hash') or '')
            changed = new_hash != prev_hash
            row['last_checked'] = now_iso
            row['last_content_hash'] = new_hash
            row['status'] = 'changed' if changed else 'unchanged'
            row.pop('last_error', None)

            if changed:
                kind = str(
                    row.get('source_kind')
                    or classify_source_kind(url, str(row.get('title') or ''))
                )
                work_item: dict[str, Any] = {
                    'source_id': row.get('source_id', url),
                    'url': url,
                    'title': row.get('title', ''),
                    'provider': row.get('provider', 'web'),
                    'source_kind': kind,
                    'content_hash': new_hash,
                    'from_watchlist': True,
                }
                if kind == 'structured' and (
                    url.lower().endswith('.csv') or ',' in content.splitlines()[0]
                    if content.strip()
                    else False
                ):
                    work_item['csv_text'] = content
                else:
                    work_item['snippet'] = content[:4000]
                changed_items.append(work_item)
        except Exception as exc:
            row['last_checked'] = now_iso
            row['status'] = 'error'
            row['last_error'] = str(exc)[:200]

        checked.append(dict(row))

    if checked:
        _write_potential_sources(
            state_store,
            rows,
            commit_message=(
                f'Checked {len(checked)} due potential source(s) '
                f'({len(changed_items)} changed)'
            ),
        )

    return (checked, changed_items)
