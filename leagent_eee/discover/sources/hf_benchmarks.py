"""Hugging Face Hub benchmark datasets and leaderboard spaces reader (Zero AI)."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote_plus

from leagent_eee.discover.core import (
    DiscoveredCandidate,
    ReaderOutput,
    coerce_timeout,
    fetch_json,
    register_reader,
)


@register_reader('hf_benchmarks')
def read_hf_benchmarks(
    source_cfg: dict[str, Any],
    seen_state: dict[str, Any],
) -> ReaderOutput:
    """Query Hugging Face Hub API for benchmark datasets and leaderboard spaces."""
    cfg = source_cfg.get('config') or {}
    fetcher = cfg.get('fetcher')
    timeout_s = coerce_timeout(source_cfg.get('timeout_seconds'), 30.0, cap=25.0)
    limit = int(cfg.get('limit') or source_cfg.get('max_items') or 50)
    tags = list(cfg.get('tags') or ['benchmark', 'evaluation', 'leaderboard'])
    include_spaces = bool(cfg.get('include_spaces', True))

    queries: list[tuple[str, str]] = []
    if cfg.get('url'):
        queries.append(('dataset', str(cfg['url'])))
    else:
        for tag in tags:
            q_tag = quote_plus(str(tag))
            queries.append(
                (
                    'dataset',
                    f'https://huggingface.co/api/datasets?tags={q_tag}'
                    f'&sort=lastModified&direction=-1&limit={limit}',
                )
            )
        if include_spaces:
            queries.append(
                (
                    'space',
                    f'https://huggingface.co/api/spaces?tags=leaderboard'
                    f'&sort=lastModified&direction=-1&limit={limit}',
                )
            )

    candidates: list[DiscoveredCandidate] = []
    seen_batch: set[tuple[str, str]] = set()
    latest_ts = str(seen_state.get('cursor') or '')

    for repo_kind, url in queries:
        payload = fetch_json(url, fetcher=fetcher, timeout=timeout_s)
        if isinstance(payload, dict):
            items = payload.get('items') or payload.get('datasets') or payload.get('spaces') or []
        elif isinstance(payload, list):
            items = payload
        else:
            items = []

        for item in items:
            if not isinstance(item, dict):
                continue
            repo_id = str(item.get('id') or '').strip()
            if not repo_id or (repo_kind, repo_id) in seen_batch:
                continue
            seen_batch.add((repo_kind, repo_id))

            item_tags = [str(t).lower() for t in (item.get('tags') or [])]
            is_leaderboard = (
                repo_kind == 'space'
                or 'leaderboard' in item_tags
                or 'leaderboard' in repo_id.lower()
            )
            kind = 'leaderboard' if is_leaderboard else 'benchmark'
            org = repo_id.split('/')[0] if '/' in repo_id else str(item.get('author') or '')
            title = repo_id.split('/')[-1] if '/' in repo_id else repo_id
            card_data = item.get('cardData') if isinstance(item.get('cardData'), dict) else {}
            pretty_name = str(card_data.get('pretty_name') or '').strip()
            if pretty_name:
                title = pretty_name

            desc = str(item.get('description') or '').strip()
            if not desc:
                desc = f'Hugging Face {repo_kind} ({", ".join(item_tags[:5])})'

            last_mod = str(item.get('lastModified') or item.get('createdAt') or '').strip()
            if last_mod and last_mod > latest_ts:
                latest_ts = last_mod

            web_prefix = 'spaces' if repo_kind == 'space' else 'datasets'
            candidates.append(
                DiscoveredCandidate(
                    source_id='hf_benchmarks',
                    external_id=f'{repo_kind}:{repo_id}',
                    kind=kind,
                    title=title,
                    url=f'https://huggingface.co/{web_prefix}/{repo_id}',
                    organization=org,
                    description=desc,
                    published_at=last_mod,
                    raw_meta={
                        'hf_repo': repo_id,
                        'repo_type': repo_kind,
                        'tags': item_tags,
                        'likes': item.get('likes', 0),
                        'downloads': item.get('downloads', 0),
                    },
                )
            )

    return ReaderOutput(
        candidates=candidates,
        next_cursor=latest_ts or None,
    )
