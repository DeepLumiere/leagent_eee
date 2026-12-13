"""GitHub benchmark & evaluation repository reader (Zero AI)."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote_plus, urlsplit

from leagent_eee.discover.core import (
    DiscoveredCandidate,
    ReaderOutput,
    canonicalize_url,
    coerce_timeout,
    fetch_json,
    register_reader,
)

_SKIP_HOMEPAGE_HOSTS = frozenset(
    {'github.com', 'arxiv.org', 'pypi.org', 'npmjs.com', 'twitter.com', 'x.com'}
)


@register_reader('github_benchmarks')
def read_github_benchmarks(
    source_cfg: dict[str, Any],
    seen_state: dict[str, Any],
) -> ReaderOutput:
    """Query GitHub Search API for high-signal AI benchmark/evaluation repositories."""
    cfg = source_cfg.get('config') or {}
    fetcher = cfg.get('fetcher')
    timeout_s = coerce_timeout(source_cfg.get('timeout_seconds'), 25.0, cap=25.0)
    min_stars = int(cfg.get('min_stars') or 50)
    limit = int(cfg.get('max_results') or source_cfg.get('max_items') or 25)

    if cfg.get('url'):
        urls = [str(cfg['url'])]
    else:
        topics = list(cfg.get('topics') or ['llm-evaluation', 'benchmark', 'leaderboard'])
        topic_q = ' OR '.join(f'topic:{t}' for t in topics)
        q = f'({topic_q}) stars:>={min_stars} archived:false'
        urls = [
            f'https://api.github.com/search/repositories?q={quote_plus(q)}'
            f'&sort=updated&order=desc&per_page={min(limit, 50)}'
        ]

    candidates: list[DiscoveredCandidate] = []
    seen_urls: set[str] = set()
    latest_ts = str(seen_state.get('cursor') or '')

    for url in urls:
        payload = fetch_json(
            url,
            fetcher=fetcher,
            timeout=timeout_s,
            headers={'Accept': 'application/vnd.github+json'},
        )
        items = payload.get('items') if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
        for repo in items:
            if not isinstance(repo, dict):
                continue
            full_name = str(repo.get('full_name') or '').strip()
            html_url = str(repo.get('html_url') or '').strip()
            if not full_name or not html_url:
                continue

            stars = int(repo.get('stargazers_count') or 0)
            if stars < min_stars:
                continue

            desc = str(repo.get('description') or '').strip()
            topics_list = [str(t).lower() for t in (repo.get('topics') or [])]
            updated_at = str(repo.get('updated_at') or repo.get('pushed_at') or '').strip()
            if updated_at and updated_at > latest_ts:
                latest_ts = updated_at

            owner = full_name.split('/', 1)[0] if '/' in full_name else ''
            name = full_name.split('/', 1)[-1]
            combined = f'{full_name} {desc} {" ".join(topics_list)}'.lower()
            kind = 'leaderboard' if ('leaderboard' in combined or 'arena' in combined) else 'benchmark'

            canon_repo = canonicalize_url(html_url)
            if canon_repo and canon_repo not in seen_urls:
                seen_urls.add(canon_repo)
                candidates.append(
                    DiscoveredCandidate(
                        source_id='github_benchmarks',
                        external_id=full_name,
                        kind=kind,
                        title=name,
                        url=html_url,
                        organization=owner,
                        description=desc or f'GitHub AI {kind} repository ({full_name})',
                        published_at=updated_at,
                        raw_meta={
                            'repo': full_name,
                            'stars': stars,
                            'topics': topics_list,
                        },
                    )
                )

            homepage = str(repo.get('homepage') or '').strip()
            if homepage.startswith('http'):
                canon_home = canonicalize_url(homepage)
                home_host = urlsplit(canon_home).netloc.lower()
                if (
                    canon_home
                    and canon_home not in seen_urls
                    and not any(home_host == h or home_host.endswith(f'.{h}') for h in _SKIP_HOMEPAGE_HOSTS)
                ):
                    seen_urls.add(canon_home)
                    candidates.append(
                        DiscoveredCandidate(
                            source_id='github_benchmarks',
                            external_id=f'{full_name}:homepage',
                            kind='leaderboard',
                            title=f'{name} Leaderboard',
                            url=homepage,
                            organization=owner,
                            description=desc or f'Live website/leaderboard for {full_name}',
                            published_at=updated_at,
                            raw_meta={
                                'repo': full_name,
                                'stars': stars,
                                'from_homepage': True,
                            },
                        )
                    )

    return ReaderOutput(candidates=candidates, next_cursor=latest_ts or None)
