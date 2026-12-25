"""Freshness-windowed, rotating web search discovery reader (Tavily-first)."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlsplit

from leagent_eee.agent.tools.search import web_search
from leagent_eee.discover.core import (
    DiscoveredCandidate,
    ReaderOutput,
    canonicalize_url,
    extract_project_urls,
    is_covered_by_builtin_adapter,
    register_reader,
)

# Social/noisy domains excluded from direct discovery (LinkedIn explicitly kept aside).
DEFAULT_EXCLUDED_DOMAINS: tuple[str, ...] = (
    'linkedin.com',
    'x.com',
    'twitter.com',
    'reddit.com',
    'youtube.com',
    'facebook.com',
    'instagram.com',
    'tiktok.com',
    'medium.com',
    'pinterest.com',
)

DEFAULT_QUERY_PACKS: tuple[dict[str, Any], ...] = (
    {
        'pack_id': 'fresh_leaderboards',
        'kind': 'leaderboard',
        'time_range': 'week',
        'queries': [
            '"introducing" ("leaderboard" OR "benchmark suite") ("LLM" OR "agent" OR "VLM" OR "multimodal")',
            '"new benchmark" ("leaderboard" OR "evaluation results") AI models',
        ],
    },
    {
        'pack_id': 'kaggle_collabs',
        'kind': 'leaderboard',
        'time_range': 'month',
        'include_domains': ['kaggle.com'],
        'queries': [
            'AI benchmark leaderboard evaluation collaboration',
            'LLM agent reasoning benchmark challenge',
        ],
    },
    {
        'pack_id': 'lab_benchmark_launches',
        'kind': 'leaderboard',
        'time_range': 'week',
        'queries': [
            '("we release" OR "announcing") ("eval" OR "benchmark") ("leaderboard" OR "scores") model',
            '("open-source benchmark" OR "public leaderboard") "frontier models" OR "foundation models"',
        ],
    },
    {
        'pack_id': 'new_org_eval_hubs',
        'kind': 'benchmark',
        'time_range': 'month',
        'queries': [
            'inurl:benchmarks ("leaderboard" OR "evaluation") ("LLM" OR "agent")',
            'inurl:leaderboard ("model scores" OR "eval") ("AI" OR "multimodal")',
        ],
    },
)


def _infer_org_from_url(url: str) -> str:
    host = urlsplit(url).netloc.lower()
    if host.startswith('www.'):
        host = host[4:]
    return host


def _suggest_org_hub(url: str) -> str:
    parts = urlsplit(url)
    host = parts.netloc.lower()
    if not host or any(d in host for d in ('kaggle.com', 'github.com', 'huggingface.co', 'arxiv.org')):
        return ''
    path = parts.path.lower()
    for marker in ('/benchmarks', '/benchmark', '/leaderboards', '/leaderboard', '/evals', '/evaluations', '/research'):
        idx = path.find(marker)
        if idx != -1:
            return f'https://{host}{parts.path[: idx + len(marker)]}'
    return ''


def _has_search_key() -> bool:
    return any(
        bool(os.environ.get(k, '').strip())
        for k in ('TAVILY_API_KEY', 'SERPER_API_KEY', 'BRAVE_API_KEY')
    ) or (
        bool(os.environ.get('GOOGLE_CSE_API_KEY', '').strip())
        and bool(os.environ.get('GOOGLE_CSE_CX', '').strip())
    )


@register_reader('web_search')
def read_web_search_discovery(
    source_cfg: dict[str, Any],
    seen_state: dict[str, Any],
) -> ReaderOutput:
    """Discover NEW leaderboards, Kaggle collabs, lab launches, and org hubs via rotating fresh web search."""
    cfg = source_cfg.get('config') or {}
    provider_override = cfg.get('provider_override')
    if provider_override is None and not _has_search_key():
        return ReaderOutput(candidates=[], next_cursor=str(seen_state.get('cursor') or ''))

    packs = list(cfg.get('query_packs') or DEFAULT_QUERY_PACKS)
    if not packs:
        return ReaderOutput(candidates=[])

    max_queries = max(1, int(cfg.get('max_queries_per_run') or 4))
    max_results_per_query = max(1, min(15, int(cfg.get('max_results_per_query') or 6)))
    search_depth = str(cfg.get('search_depth') or 'basic').strip().lower()
    extra_excludes = [str(d).strip().lower() for d in (cfg.get('exclude_domains') or []) if str(d).strip()]
    base_excludes = list(dict.fromkeys([*DEFAULT_EXCLUDED_DOMAINS, *extra_excludes]))

    # Rotate starting query pack across runs using cursor (never repeats the same static pack every run).
    try:
        start_idx = int(seen_state.get('cursor') or 0) % len(packs)
    except (TypeError, ValueError):
        start_idx = 0

    candidates: list[DiscoveredCandidate] = []
    seen_urls: set[str] = set()
    queries_run = 0
    now_date = datetime.now(timezone.utc).strftime('%Y-%m-%d')

    for offset in range(len(packs)):
        if queries_run >= max_queries:
            break
        pack = packs[(start_idx + offset) % len(packs)]
        if not isinstance(pack, dict):
            continue
        pack_id = str(pack.get('pack_id') or f'pack_{offset}')
        kind = str(pack.get('kind') or 'leaderboard').strip().lower()
        time_range = str(pack.get('time_range') or 'week').strip().lower()
        include_domains = pack.get('include_domains') or None
        pack_excludes = None if include_domains else base_excludes

        for query in pack.get('queries') or []:
            if queries_run >= max_queries:
                break
            q_str = str(query or '').strip()
            if not q_str:
                continue
            queries_run += 1
            try:
                hits = web_search(
                    q_str,
                    max_results=max_results_per_query,
                    time_range=time_range,
                    search_depth=search_depth,
                    include_domains=include_domains,
                    exclude_domains=pack_excludes,
                    provider_override=provider_override,
                )
            except Exception as exc:
                msg = str(exc).lower()
                # Circuit-breaker: stop immediately on rate limit / quota exhaustion.
                if any(tok in msg for tok in ('429', '402', 'resource_exhausted', 'quota', 'too many requests')):
                    next_idx = (start_idx + offset + 1) % len(packs)
                    return ReaderOutput(candidates=candidates, next_cursor=str(next_idx))
                continue

            for hit in hits:
                canon = canonicalize_url(hit.url)
                if not canon or canon in seen_urls:
                    continue
                if is_covered_by_builtin_adapter(canon):
                    continue
                host = urlsplit(canon).netloc.lower()
                if any(host == d or host.endswith(f'.{d}') for d in DEFAULT_EXCLUDED_DOMAINS):
                    continue
                seen_urls.add(canon)

                proj_urls, gh_urls, hf_urls = extract_project_urls(hit.snippet)
                suggested_hub = _suggest_org_hub(canon)
                org = _infer_org_from_url(canon)
                raw_meta: dict[str, Any] = {
                    'query_pack': pack_id,
                    'query': q_str,
                    'search_provider': hit.source,
                    'time_range': time_range,
                    'discovered_date': now_date,
                }
                if suggested_hub:
                    raw_meta['suggested_org_hub'] = suggested_hub
                if proj_urls:
                    raw_meta['project_urls'] = proj_urls
                if gh_urls:
                    raw_meta['github_urls'] = gh_urls
                if hf_urls:
                    raw_meta['hf_urls'] = hf_urls

                candidates.append(
                    DiscoveredCandidate(
                        source_id='web_search',
                        external_id=canon,
                        kind=kind,
                        title=(hit.title or canon)[:200],
                        url=canon,
                        organization=org,
                        description=hit.snippet[:600],
                        published_at=now_date,
                        raw_meta=raw_meta,
                    )
                )

    next_cursor = str((start_idx + 1) % len(packs))
    return ReaderOutput(candidates=candidates, next_cursor=next_cursor)
