"""Evaluation framework task registry reader (Zero AI)."""

from __future__ import annotations

from typing import Any

from leagent_eee.discover.core import (
    DiscoveredCandidate,
    ReaderOutput,
    coerce_timeout,
    fetch_json,
    register_reader,
)

@register_reader('eval_frameworks')
def read_eval_frameworks(
    source_cfg: dict[str, Any],
    seen_state: dict[str, Any],
) -> ReaderOutput:
    """List benchmark task modules across open evaluation framework repositories."""
    cfg = source_cfg.get('config') or {}
    fetcher = cfg.get('fetcher')
    timeout_s = coerce_timeout(source_cfg.get('timeout_seconds'), 25.0, cap=25.0)
    repos = list(cfg.get('repos') or [])
    if not repos:
        return ReaderOutput(candidates=[])
    max_per_repo = max(1, int(cfg.get('max_per_repo') or 40))

    candidates: list[DiscoveredCandidate] = []
    seen_urls: set[str] = set()

    for entry in repos:
        if not isinstance(entry, dict):
            continue
        repo = str(entry.get('repo') or '').strip()
        path = str(entry.get('path') or '').strip().strip('/')
        org = str(entry.get('org') or (repo.split('/')[0] if '/' in repo else '')).strip()
        if not repo or not path:
            continue

        api_url = f'https://api.github.com/repos/{repo}/contents/{path}'
        payload = fetch_json(api_url, fetcher=fetcher, timeout=timeout_s)
        if not isinstance(payload, list):
            continue

        added = 0
        for item in payload:
            if not isinstance(item, dict):
                continue
            name = str(item.get('name') or '').strip()
            if not name or name.startswith(('.', '_')) or name in {'__init__.py', 'README.md'}:
                continue
            item_path = str(item.get('path') or f'{path}/{name}').strip()
            html_url = str(item.get('html_url') or f'https://github.com/{repo}/tree/main/{item_path}').strip()
            if not html_url or html_url in seen_urls:
                continue
            seen_urls.add(html_url)
            stem = name.rsplit('.', 1)[0]
            candidates.append(
                DiscoveredCandidate(
                    source_id='eval_frameworks',
                    external_id=f'{repo}:{item_path}',
                    kind='harness_task',
                    title=f'{repo.split("/")[-1]}: {stem}',
                    url=html_url,
                    organization=org,
                    description=f'Evaluation task {stem} in {repo} ({item_path}).',
                    raw_meta={
                        'repo': repo,
                        'path': item_path,
                        'type': item.get('type', ''),
                    },
                )
            )
            added += 1
            if added >= max_per_repo:
                break

    return ReaderOutput(candidates=candidates)
