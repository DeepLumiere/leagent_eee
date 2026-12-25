"""Pluggable web, GitHub, Hugging Face, and arXiv search tools for agentic discovery."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote_plus

import httpx

DEFAULT_SEARCH_TIMEOUT = 15.0
DEFAULT_UA = 'leagent-eee-agent/0.2 (+https://github.com/deeplumiere/leagent_eee)'


@dataclass(frozen=True)
class SearchResult:
    """Normalized search result across web, GitHub, HF Hub, and arXiv."""

    title: str
    url: str
    snippet: str = ''
    source: str = 'web'

    def to_dict(self) -> dict[str, str]:
        return {
            'title': self.title,
            'url': self.url,
            'snippet': self.snippet,
            'source': self.source,
        }


def _http_get_json(url: str, *, headers: dict[str, str] | None = None, timeout: float = DEFAULT_SEARCH_TIMEOUT) -> Any:
    req_headers = {'User-Agent': DEFAULT_UA, 'Accept': 'application/json'}
    if headers:
        req_headers.update(headers)
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        resp = client.get(url, headers=req_headers)
        resp.raise_for_status()
        return resp.json()


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout: float = DEFAULT_SEARCH_TIMEOUT,
) -> Any:
    req_headers = {'User-Agent': DEFAULT_UA, 'Content-Type': 'application/json'}
    if headers:
        req_headers.update(headers)
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        resp = client.post(url, json=payload, headers=req_headers)
        resp.raise_for_status()
        return resp.json()


def web_search(
    query: str,
    *,
    max_results: int = 8,
    time_range: str | None = None,
    search_depth: str = 'basic',
    include_domains: list[str] | None = None,
    exclude_domains: list[str] | None = None,
    topic: str = 'general',
    provider_override: Callable[[str, int], list[SearchResult]] | None = None,
) -> list[SearchResult]:
    """Run a web search using whichever configured provider env var is available.

    Supported providers (checked in order):
    - ``TAVILY_API_KEY`` (Tavily — supports ``time_range``, ``search_depth``, ``include_domains``, ``exclude_domains``)
    - ``SERPER_API_KEY`` (Google Serper)
    - ``BRAVE_API_KEY`` (Brave Search)
    - ``GOOGLE_CSE_API_KEY`` + ``GOOGLE_CSE_CX`` (Google Programmable Search)
    Returns ``[]`` if no web search provider is configured.
    """
    q = (query or '').strip()
    if not q:
        return []
    limit = max(1, min(20, int(max_results)))
    if provider_override is not None:
        return provider_override(q, limit)

    tavily_key = os.environ.get('TAVILY_API_KEY', '').strip()
    if tavily_key:
        payload: dict[str, Any] = {
            'api_key': tavily_key,
            'query': q,
            'max_results': limit,
            'search_depth': search_depth if search_depth in {'basic', 'advanced'} else 'basic',
            'topic': topic if topic in {'general', 'news'} else 'general',
        }
        if time_range in {'day', 'week', 'month', 'year'}:
            payload['time_range'] = time_range
        if include_domains:
            payload['include_domains'] = list(include_domains)
        if exclude_domains:
            payload['exclude_domains'] = list(exclude_domains)
        data = _http_post_json('https://api.tavily.com/search', payload)
        return [
            SearchResult(
                title=str(item.get('title') or ''),
                url=str(item.get('url') or ''),
                snippet=str(item.get('content') or '')[:400],
                source='tavily',
            )
            for item in (data.get('results') or [])[:limit]
            if isinstance(item, dict) and item.get('url')
        ]

    serper_key = os.environ.get('SERPER_API_KEY', '').strip()
    if serper_key:
        serper_payload: dict[str, Any] = {'q': q, 'num': limit}
        tbs_map = {'day': 'qdr:d', 'week': 'qdr:w', 'month': 'qdr:m', 'year': 'qdr:y'}
        if time_range in tbs_map:
            serper_payload['tbs'] = tbs_map[time_range]
        data = _http_post_json(
            'https://google.serper.dev/search',
            serper_payload,
            headers={'X-API-KEY': serper_key},
        )
        return [
            SearchResult(
                title=str(item.get('title') or ''),
                url=str(item.get('link') or ''),
                snippet=str(item.get('snippet') or ''),
                source='google_serper',
            )
            for item in (data.get('organic') or [])[:limit]
            if isinstance(item, dict) and item.get('link')
        ]

    brave_key = os.environ.get('BRAVE_API_KEY', '').strip()
    if brave_key:
        data = _http_get_json(
            f'https://api.search.brave.com/res/v1/web/search?q={quote_plus(q)}&count={limit}',
            headers={'X-Subscription-Token': brave_key},
        )
        web_items = ((data.get('web') or {}).get('results') or []) if isinstance(data, dict) else []
        return [
            SearchResult(
                title=str(item.get('title') or ''),
                url=str(item.get('url') or ''),
                snippet=str(item.get('description') or ''),
                source='brave',
            )
            for item in web_items[:limit]
            if isinstance(item, dict) and item.get('url')
        ]

    gcse_key = os.environ.get('GOOGLE_CSE_API_KEY', '').strip()
    gcse_cx = os.environ.get('GOOGLE_CSE_CX', '').strip()
    if gcse_key and gcse_cx:
        data = _http_get_json(
            f'https://www.googleapis.com/customsearch/v1?key={quote_plus(gcse_key)}'
            f'&cx={quote_plus(gcse_cx)}&q={quote_plus(q)}&num={min(limit, 10)}'
        )
        return [
            SearchResult(
                title=str(item.get('title') or ''),
                url=str(item.get('link') or ''),
                snippet=str(item.get('snippet') or ''),
                source='google_cse',
            )
            for item in (data.get('items') or [])[:limit]
            if isinstance(item, dict) and item.get('link')
        ]

    return []


def github_search_repos(
    query: str,
    *,
    max_results: int = 8,
    fetcher: Callable[[str], Any] | None = None,
) -> list[SearchResult]:
    """Search GitHub repositories (no API key required for public search)."""
    q = (query or '').strip()
    if not q:
        return []
    limit = max(1, min(20, int(max_results)))
    url = f'https://api.github.com/search/repositories?q={quote_plus(q)}&sort=stars&order=desc&per_page={limit}'
    headers: dict[str, str] = {}
    gh_token = os.environ.get('GITHUB_TOKEN', '').strip()
    if gh_token:
        headers['Authorization'] = f'Bearer {gh_token}'
    data = fetcher(url) if fetcher is not None else _http_get_json(url, headers=headers)
    items = data.get('items') or [] if isinstance(data, dict) else []
    return [
        SearchResult(
            title=str(it.get('full_name') or ''),
            url=str(it.get('html_url') or ''),
            snippet=f"stars={it.get('stargazers_count', 0)} | {str(it.get('description') or '')[:200]}",
            source='github',
        )
        for it in items[:limit]
        if isinstance(it, dict) and it.get('html_url')
    ]


def hf_search_resources(
    query: str,
    *,
    kind: str = 'datasets',
    max_results: int = 8,
    fetcher: Callable[[str], Any] | None = None,
) -> list[SearchResult]:
    """Search Hugging Face Hub ``datasets``, ``spaces``, or ``models``."""
    q = (query or '').strip()
    if not q:
        return []
    norm_kind = kind if kind in {'datasets', 'spaces', 'models'} else 'datasets'
    limit = max(1, min(25, int(max_results)))
    url = (
        f'https://huggingface.co/api/{norm_kind}'
        f'?search={quote_plus(q)}&sort=downloads&direction=-1&limit={limit}'
    )
    items = fetcher(url) if fetcher is not None else _http_get_json(url)
    if not isinstance(items, list):
        return []
    prefix = '' if norm_kind == 'models' else f'{norm_kind}/'
    out: list[SearchResult] = []
    for it in items[:limit]:
        if not isinstance(it, dict):
            continue
        rid = str(it.get('id') or it.get('modelId') or '').strip()
        if not rid:
            continue
        tags = ', '.join(str(t) for t in (it.get('tags') or [])[:6])
        out.append(
            SearchResult(
                title=rid,
                url=f'https://huggingface.co/{prefix}{rid}',
                snippet=f"likes={it.get('likes', 0)} downloads={it.get('downloads', 0)} tags=[{tags}]",
                source=f'hf_{norm_kind}',
            )
        )
    return out


def find_companion_leaderboard(
    title: str,
    *,
    benchmark_hint: str = '',
    web_searcher: Callable[[str, int], list[SearchResult]] | None = None,
    gh_fetcher: Callable[[str], Any] | None = None,
    hf_fetcher: Callable[[str], Any] | None = None,
) -> dict[str, list[dict[str, str]]]:
    """Search web + GitHub + HF Spaces/Datasets for a live leaderboard/repo companion to a paper."""
    query_core = (benchmark_hint or title or '').strip()
    if not query_core:
        return {'web': [], 'github': [], 'hf_spaces': [], 'hf_datasets': []}

    out: dict[str, list[dict[str, str]]] = {
        'web': [],
        'github': [],
        'hf_spaces': [],
        'hf_datasets': [],
    }
    try:
        web_hits = web_search(f'{query_core} benchmark leaderboard results', max_results=6, provider_override=web_searcher)
        out['web'] = [r.to_dict() for r in web_hits]
    except Exception:
        pass
    try:
        gh_hits = github_search_repos(f'{query_core} benchmark OR leaderboard OR eval', max_results=5, fetcher=gh_fetcher)
        out['github'] = [r.to_dict() for r in gh_hits]
    except Exception:
        pass
    try:
        sp_hits = hf_search_resources(query_core, kind='spaces', max_results=5, fetcher=hf_fetcher)
        out['hf_spaces'] = [r.to_dict() for r in sp_hits]
    except Exception:
        pass
    try:
        ds_hits = hf_search_resources(query_core, kind='datasets', max_results=5, fetcher=hf_fetcher)
        out['hf_datasets'] = [r.to_dict() for r in ds_hits]
    except Exception:
        pass
    return out
