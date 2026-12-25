"""OpenReview Datasets & Benchmarks / eval track reader (Zero AI)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote_plus

from leagent_eee.discover.core import (
    DiscoveredCandidate,
    ReaderOutput,
    coerce_timeout,
    extract_project_urls,
    fetch_json,
    register_reader,
)

def _ms_to_iso(ms: Any) -> str:
    try:
        val = int(ms)
        if val <= 0:
            return ''
        return datetime.fromtimestamp(val / 1000.0, tz=timezone.utc).isoformat()
    except Exception:
        return ''


def _unwrap_value(field: Any) -> str:
    if isinstance(field, dict):
        return str(field.get('value') or '').strip()
    return str(field or '').strip()


@register_reader('openreview_benchmarks')
def read_openreview_benchmarks(
    source_cfg: dict[str, Any],
    seen_state: dict[str, Any],
) -> ReaderOutput:
    """Poll OpenReview APIv2 for Datasets & Benchmarks papers and project links."""
    cfg = source_cfg.get('config') or {}
    fetcher = cfg.get('fetcher')
    timeout_s = coerce_timeout(source_cfg.get('timeout_seconds'), 25.0, cap=25.0)
    invitations = list(cfg.get('invitations') or [])
    search_query = str(cfg.get('term') or cfg.get('query') or 'benchmark leaderboard evaluation').strip()
    limit = max(1, min(100, int(cfg.get('limit') or 30)))

    candidates: list[DiscoveredCandidate] = []
    seen_urls: set[str] = set()
    latest_cdate = str(seen_state.get('cursor') or '')

    endpoints: list[tuple[str, str]] = []
    if invitations:
        for inv in invitations:
            inv_str = str(inv or '').strip()
            if inv_str:
                endpoints.append(
                    (
                        inv_str,
                        f'https://api2.openreview.net/notes?invitation={quote_plus(inv_str)}&limit={limit}&sort=cdate:desc',
                    )
                )
    else:
        endpoints.append(
            (
                f'search:{search_query}',
                f'https://api2.openreview.net/notes/search?term={quote_plus(search_query)}&limit={limit}',
            )
        )

    for inv_str, url in endpoints:
        payload = fetch_json(url, fetcher=fetcher, timeout=timeout_s)
        if not isinstance(payload, dict):
            continue

        notes = payload.get('notes') or []
        if not isinstance(notes, list):
            continue

        for note in notes:
            if not isinstance(note, dict):
                continue
            note_id = str(note.get('forum') or note.get('id') or '').strip()
            content = note.get('content') or {}
            if not isinstance(content, dict) or not note_id:
                continue

            title = ' '.join(_unwrap_value(content.get('title')).split())
            abstract = ' '.join(_unwrap_value(content.get('abstract')).split())
            code_url = _unwrap_value(content.get('code'))
            if not title:
                continue

            published = _ms_to_iso(note.get('pdate') or note.get('cdate'))
            if published and published > latest_cdate:
                latest_cdate = published

            forum_url = f'https://openreview.net/forum?id={note_id}'
            project_urls, github_urls, hf_urls = extract_project_urls(f'{abstract} {code_url}')

            if forum_url not in seen_urls:
                seen_urls.add(forum_url)
                candidates.append(
                    DiscoveredCandidate(
                        source_id='openreview_benchmarks',
                        external_id=note_id,
                        kind='paper',
                        title=title,
                        url=forum_url,
                        organization='',
                        description=abstract,
                        published_at=published,
                        raw_meta={
                            'invitation': inv_str,
                            'project_urls': project_urls,
                            'github_urls': github_urls,
                            'hf_urls': hf_urls,
                        },
                    )
                )

            for proj_url in project_urls:
                if proj_url in seen_urls:
                    continue
                seen_urls.add(proj_url)
                candidates.append(
                    DiscoveredCandidate(
                        source_id='openreview_benchmarks',
                        external_id=f'{note_id}:project:{proj_url}',
                        kind='leaderboard' if 'leaderboard' in proj_url.lower() else 'benchmark',
                        title=f'{title} (Project)',
                        url=proj_url,
                        organization='',
                        description=abstract,
                        published_at=published,
                        raw_meta={
                            'openreview_id': note_id,
                            'openreview_url': forum_url,
                        },
                    )
                )

    return ReaderOutput(
        candidates=candidates,
        next_cursor=latest_cdate or None,
    )
