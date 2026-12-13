"""Hugging Face Daily Papers source reader (Zero AI)."""

from __future__ import annotations

from typing import Any

from leagent_eee.discover.core import (
    DiscoveredCandidate,
    ReaderOutput,
    coerce_timeout,
    extract_project_urls,
    fetch_json,
    register_reader,
)


@register_reader('hf_daily_papers')
def read_hf_daily_papers(
    source_cfg: dict[str, Any],
    seen_state: dict[str, Any],
) -> ReaderOutput:
    """Fetch recent papers from Hugging Face Daily Papers API."""
    cfg = source_cfg.get('config') or {}
    fetcher = cfg.get('fetcher')
    timeout_s = coerce_timeout(source_cfg.get('timeout_seconds'), 30.0, cap=25.0)
    url = str(cfg.get('url') or 'https://huggingface.co/api/daily_papers')

    payload = fetch_json(url, fetcher=fetcher, timeout=timeout_s)
    if isinstance(payload, dict):
        items = payload.get('papers') or payload.get('items') or []
    elif isinstance(payload, list):
        items = payload
    else:
        items = []

    candidates: list[DiscoveredCandidate] = []
    latest_date = str(seen_state.get('cursor') or '')

    for entry in items:
        if not isinstance(entry, dict):
            continue
        paper = entry.get('paper') if isinstance(entry.get('paper'), dict) else entry
        arxiv_id = str(paper.get('id') or entry.get('id') or '').strip()
        title = ' '.join(str(entry.get('title') or paper.get('title') or '').split())
        if not arxiv_id or not title:
            continue

        summary = ' '.join(
            str(entry.get('summary') or paper.get('summary') or '').split()
        )
        published_at = str(
            entry.get('publishedAt') or paper.get('publishedAt') or ''
        ).strip()
        if published_at and published_at[:10] > latest_date:
            latest_date = published_at[:10]

        upvotes = paper.get('upvotes')
        if upvotes is None:
            upvotes = entry.get('upvotes', 0)

        org = ''
        org_obj = paper.get('organization') or entry.get('organization')
        if isinstance(org_obj, dict):
            org = str(org_obj.get('fullname') or org_obj.get('name') or '').strip()
        elif isinstance(org_obj, str):
            org = org_obj.strip()

        raw_url = str(entry.get('url') or '').strip()
        paper_url = (
            raw_url
            if raw_url.startswith('http')
            else f'https://arxiv.org/abs/{arxiv_id}'
        )

        authors = [
            a.get('name', '')
            for a in (paper.get('authors') or [])
            if isinstance(a, dict) and a.get('name')
        ]

        extra_urls = [
            str(u).strip()
            for u in (
                paper.get('projectPage'),
                entry.get('projectPage'),
                paper.get('githubRepo'),
                entry.get('githubRepo'),
            )
            if isinstance(u, str) and u.strip()
        ]
        proj_urls, gh_urls, hf_urls = extract_project_urls(summary, extra_urls=extra_urls)

        candidates.append(
            DiscoveredCandidate(
                source_id='hf_daily_papers',
                external_id=arxiv_id,
                kind='paper',
                title=title,
                url=paper_url,
                organization=org,
                description=summary,
                published_at=published_at,
                raw_meta={
                    'arxiv_id': arxiv_id,
                    'upvotes': upvotes or 0,
                    'authors': authors,
                    'hf_url': f'https://huggingface.co/papers/{arxiv_id}',
                    **({'project_urls': proj_urls} if proj_urls else {}),
                    **({'github_urls': gh_urls} if gh_urls else {}),
                    **({'hf_urls': hf_urls} if hf_urls else {}),
                },
            )
        )
        for purl in proj_urls[:2]:
            candidates.append(
                DiscoveredCandidate(
                    source_id='hf_daily_papers',
                    external_id=f'{arxiv_id}:proj:{purl}',
                    kind='leaderboard' if ('leaderboard' in purl.lower() or 'leaderboard' in summary.lower()) else 'benchmark',
                    title=f'{title} (Project Site)',
                    url=purl,
                    organization=org,
                    description=summary,
                    published_at=published_at,
                    raw_meta={
                        'arxiv_id': arxiv_id,
                        'upvotes': upvotes or 0,
                        'from_paper': paper_url,
                    },
                )
            )

    return ReaderOutput(
        candidates=candidates,
        next_cursor=latest_date or None,
    )
