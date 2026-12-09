"""EleutherAI lm-evaluation-harness task directory reader (Zero AI)."""

from __future__ import annotations

from typing import Any

from leagent_eee.discover.core import (
    DiscoveredCandidate,
    ReaderOutput,
    coerce_timeout,
    fetch_json,
    register_reader,
)


@register_reader('lm_evaluation_harness')
def read_lm_eval_harness(
    source_cfg: dict[str, Any],
    seen_state: dict[str, Any],
) -> ReaderOutput:
    """List task suites under ``EleutherAI/lm-evaluation-harness``."""
    cfg = source_cfg.get('config') or {}
    fetcher = cfg.get('fetcher')
    timeout_s = coerce_timeout(source_cfg.get('timeout_seconds'), 30.0, cap=25.0)
    repo = str(cfg.get('repo') or 'EleutherAI/lm-evaluation-harness').strip('/')
    path = str(cfg.get('path') or 'lm_eval/tasks').strip('/')
    url = str(cfg.get('url') or f'https://api.github.com/repos/{repo}/contents/{path}')

    headers = {'Accept': 'application/vnd.github+json'}
    token = cfg.get('github_token')
    if token:
        headers['Authorization'] = f'Bearer {token}'

    payload = fetch_json(url, fetcher=fetcher, timeout=timeout_s, headers=headers)
    org = repo.split('/')[0] if '/' in repo else 'EleutherAI'

    entries: list[dict[str, Any]] = []
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict) and item.get('type') == 'dir':
                name = str(item.get('name') or '').strip()
                if name and not name.startswith(('.', '_')):
                    entries.append(
                        {
                            'name': name,
                            'path': str(item.get('path') or f'{path}/{name}'),
                            'html_url': str(
                                item.get('html_url')
                                or f'https://github.com/{repo}/tree/main/{path}/{name}'
                            ),
                            'sha': str(item.get('sha') or ''),
                        }
                    )
    elif isinstance(payload, dict) and isinstance(payload.get('tree'), list):
        prefix = f'{path}/'
        for item in payload['tree']:
            if not isinstance(item, dict) or item.get('type') != 'tree':
                continue
            item_path = str(item.get('path') or '')
            if not item_path.startswith(prefix):
                continue
            rel = item_path[len(prefix) :]
            if '/' in rel or not rel or rel.startswith(('.', '_')):
                continue
            entries.append(
                {
                    'name': rel,
                    'path': item_path,
                    'html_url': f'https://github.com/{repo}/tree/main/{item_path}',
                    'sha': str(item.get('sha') or ''),
                }
            )

    candidates = [
        DiscoveredCandidate(
            source_id='lm_evaluation_harness',
            external_id=f"{repo}:{entry['name']}",
            kind='harness_task',
            title=entry['name'],
            url=entry['html_url'],
            organization=org,
            description=f'lm-evaluation-harness benchmark task: {entry["name"]}',
            raw_meta={
                'repo': repo,
                'path': entry['path'],
                'sha': entry['sha'],
                'harness': 'lm_eval',
            },
        )
        for entry in entries
    ]
    return ReaderOutput(candidates=candidates)
