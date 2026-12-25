"""Discover an organization's GitHub/HF profiles and surface new benchmark/leaderboard sources."""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote_plus, urlsplit

import httpx

_UA = 'leagent-eee-org-discovery/0.2 (+https://github.com/deeplumiere/leagent_eee)'
_EVAL_KEYWORDS = (
    'bench',
    'eval',
    'leaderboard',
    'arena',
    'score',
    'harness',
    'suite',
    'mmlu',
)


@dataclass
class OrgBenchmarkLead:
    """A candidate benchmark/leaderboard discovered directly on an organization's profile."""

    org: str
    platform: str  # github | hf_dataset | hf_space
    name: str
    url: str
    description: str = ''
    signal: str = ''


@dataclass
class OrgDiscoveryResult:
    """All discovered profiles and new benchmark/leaderboard leads for an organization."""

    org: str
    github_handle: str = ''
    hf_handle: str = ''
    leads: list[OrgBenchmarkLead] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _get_json(url: str, *, headers: dict[str, str] | None = None, timeout: float = 15.0) -> Any:
    hdrs = {'User-Agent': _UA, 'Accept': 'application/json'}
    if headers:
        hdrs.update(headers)
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        resp = client.get(url, headers=hdrs)
        resp.raise_for_status()
        return resp.json()


def _looks_like_eval_item(name: str, description: str = '', tags: list[str] | None = None) -> bool:
    blob = f'{name} {description} {" ".join(tags or [])}'.lower()
    return any(kw in blob for kw in _EVAL_KEYWORDS)


def extract_org_handles(org_name: str = '', url: str = '') -> list[str]:
    """Infer clean candidate GitHub/HF org slugs from an org name or source URL."""
    handles: list[str] = []
    if url:
        parts = urlsplit(url)
        host = parts.netloc.lower()
        seg = [p for p in parts.path.strip('/').split('/') if p]
        if host in {'github.com', 'www.github.com'} and seg:
            handles.append(seg[0])
        elif host in {'huggingface.co', 'www.huggingface.co'}:
            if len(seg) >= 2 and seg[0] in {'datasets', 'spaces'}:
                handles.append(seg[1])
            elif seg:
                handles.append(seg[0])
        elif host and not any(g in host for g in ('arxiv.org', 'kaggle.com')):
            base = host.removeprefix('www.').split('.')[0]
            if len(base) >= 3:
                handles.append(base)
    if org_name:
        cleaned = re.sub(r'[^a-zA-Z0-9_-]+', '', org_name.strip())
        if len(cleaned) >= 2:
            handles.append(cleaned)
    return list(dict.fromkeys(h for h in handles if h))


def discover_org_profiles_and_benchmarks(
    org: str,
    *,
    source_url: str = '',
    known_urls: set[str] | None = None,
    max_per_platform: int = 10,
    fetcher: Callable[[str], Any] | None = None,
) -> OrgDiscoveryResult:
    """Probe an org's GitHub repos and HF datasets/spaces for NEW benchmark/leaderboard sources."""
    known = {u.rstrip('/').lower() for u in (known_urls or set()) if u}
    handles = extract_org_handles(org, source_url)
    result = OrgDiscoveryResult(org=org or (handles[0] if handles else ''))
    if not handles:
        return result

    gh_headers: dict[str, str] = {}
    gh_token = os.environ.get('GITHUB_TOKEN', '').strip()
    if gh_token:
        gh_headers['Authorization'] = f'Bearer {gh_token}'
    get_gh = fetcher or (lambda u: _get_json(u, headers=gh_headers))
    get_hf = fetcher or _get_json

    seen_urls: set[str] = set()

    for handle in handles[:2]:
        # 1. GitHub org/user repos (sorted by most recently updated)
        try:
            repos = get_gh(
                f'https://api.github.com/users/{quote_plus(handle)}/repos?sort=updated&per_page=30'
            )
            if isinstance(repos, list) and repos:
                result.github_handle = result.github_handle or handle
                count = 0
                for repo in repos:
                    if not isinstance(repo, dict) or count >= max_per_platform:
                        continue
                    r_name = str(repo.get('name') or '')
                    r_desc = str(repo.get('description') or '')
                    r_url = str(repo.get('html_url') or '').strip()
                    topics = [str(t) for t in (repo.get('topics') or []) if isinstance(t, str)]
                    if not r_url or not _looks_like_eval_item(r_name, r_desc, topics):
                        continue
                    norm_u = r_url.rstrip('/').lower()
                    if norm_u in known or norm_u in seen_urls:
                        continue
                    seen_urls.add(norm_u)
                    result.leads.append(
                        OrgBenchmarkLead(
                            org=org or handle,
                            platform='github',
                            name=str(repo.get('full_name') or r_name),
                            url=r_url,
                            description=r_desc[:240],
                            signal=f"stars={repo.get('stargazers_count', 0)}",
                        )
                    )
                    count += 1
        except Exception as exc:
            result.errors.append(f'github[{handle}]: {exc}')

        # 2. Hugging Face Spaces (leaderboards) & Datasets (evals/benchmarks)
        for kind, web_prefix in (('spaces', 'spaces'), ('datasets', 'datasets')):
            try:
                items = get_hf(
                    f'https://huggingface.co/api/{kind}?author={quote_plus(handle)}'
                    f'&sort=lastModified&direction=-1&limit=30'
                )
                if isinstance(items, list) and items:
                    result.hf_handle = result.hf_handle or handle
                    count = 0
                    for item in items:
                        if not isinstance(item, dict) or count >= max_per_platform:
                            continue
                        rid = str(item.get('id') or '').strip()
                        if not rid:
                            continue
                        tags = [str(t) for t in (item.get('tags') or []) if isinstance(t, str)]
                        if not _looks_like_eval_item(rid, '', tags):
                            continue
                        url = f'https://huggingface.co/{web_prefix}/{rid}'
                        norm_u = url.rstrip('/').lower()
                        if norm_u in known or norm_u in seen_urls:
                            continue
                        seen_urls.add(norm_u)
                        result.leads.append(
                            OrgBenchmarkLead(
                                org=org or handle,
                                platform=f'hf_{kind[:-1]}',
                                name=rid,
                                url=url,
                                description=f"tags={', '.join(tags[:6])}",
                                signal=f"likes={item.get('likes', 0)} downloads={item.get('downloads', 0)}",
                            )
                        )
                        count += 1
            except Exception as exc:
                result.errors.append(f'hf_{kind}[{handle}]: {exc}')

    return result
