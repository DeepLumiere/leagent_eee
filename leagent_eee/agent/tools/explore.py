"""Depth-aware exploration tools for HF Hub repos, GitHub repos, and EEE schemas."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any
from urllib.parse import quote_plus

import httpx

from leagent_eee.schema_access import (
    describe_schema_section,
    describe_schema_summary,
    get_schema_version,
)

_UA = 'leagent-eee-agent/0.2 (+https://github.com/deeplumiere/leagent_eee)'


def _get_json(url: str, *, headers: dict[str, str] | None = None, timeout: float = 15.0) -> Any:
    hdrs = {'User-Agent': _UA, 'Accept': 'application/json'}
    if headers:
        hdrs.update(headers)
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        resp = client.get(url, headers=hdrs)
        resp.raise_for_status()
        return resp.json()


def hf_inspect_repo(
    repo_id: str,
    *,
    repo_type: str = 'datasets',
    sample_rows: int = 5,
    fetcher: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Inspect an HF dataset/space/model: files, card metadata, gated/private, and sample rows."""
    rid = (repo_id or '').strip().strip('/')
    rtype = repo_type if repo_type in {'datasets', 'spaces', 'models'} else 'datasets'
    get = fetcher or _get_json
    meta = get(f'https://huggingface.co/api/{rtype}/{rid}')
    if not isinstance(meta, dict):
        return {'error': f'Unexpected HF response for {rtype}/{rid}'}
    siblings = [
        str(s.get('rfilename') or '')
        for s in (meta.get('siblings') or [])
        if isinstance(s, dict) and s.get('rfilename')
    ]
    out: dict[str, Any] = {
        'repo_id': rid,
        'repo_type': rtype,
        'gated': meta.get('gated', False),
        'private': bool(meta.get('private', False)),
        'tags': list(meta.get('tags') or [])[:20],
        'card_data': meta.get('cardData') if isinstance(meta.get('cardData'), dict) else {},
        'files_count': len(siblings),
        'files_sample': siblings[:60],
        'data_files': [
            f for f in siblings
            if f.lower().endswith(('.csv', '.tsv', '.json', '.jsonl', '.parquet'))
        ][:40],
    }
    if rtype == 'datasets' and sample_rows > 0:
        try:
            splits_resp = get(f'https://datasets-server.huggingface.co/splits?dataset={quote_plus(rid)}')
            splits = (splits_resp.get('splits') or []) if isinstance(splits_resp, dict) else []
            if splits and isinstance(splits[0], dict):
                cfg = splits[0].get('config') or 'default'
                sp = splits[0].get('split') or 'train'
                rows_resp = get(
                    f'https://datasets-server.huggingface.co/rows?dataset={quote_plus(rid)}'
                    f'&config={quote_plus(str(cfg))}&split={quote_plus(str(sp))}&offset=0&limit={min(sample_rows, 10)}'
                )
                if isinstance(rows_resp, dict):
                    out['sample_split'] = {'config': cfg, 'split': sp}
                    out['sample_rows'] = [
                        r.get('row') for r in (rows_resp.get('rows') or []) if isinstance(r, dict)
                    ][:sample_rows]
        except Exception:
            pass
    return out


def github_inspect_repo(
    owner_repo: str,
    *,
    max_files: int = 80,
    fetcher: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Inspect a GitHub repo's metadata and file tree for leaderboard/eval result files."""
    slug = (owner_repo or '').strip().strip('/')
    if slug.startswith('https://github.com/'):
        slug = slug[len('https://github.com/'):].strip('/')
    parts = [p for p in slug.split('/') if p]
    if len(parts) < 2:
        return {'error': f'Expected owner/repo, got {owner_repo!r}'}
    repo_slug = f'{parts[0]}/{parts[1].removesuffix(".git")}'
    headers: dict[str, str] = {}
    gh_token = os.environ.get('GITHUB_TOKEN', '').strip()
    if gh_token:
        headers['Authorization'] = f'Bearer {gh_token}'
    get = fetcher or (lambda u: _get_json(u, headers=headers))

    info = get(f'https://api.github.com/repos/{repo_slug}')
    default_branch = str((info or {}).get('default_branch') or 'main') if isinstance(info, dict) else 'main'
    tree_resp = get(f'https://api.github.com/repos/{repo_slug}/git/trees/{default_branch}?recursive=1')
    entries = [
        str(e.get('path') or '')
        for e in ((tree_resp or {}).get('tree') or [])
        if isinstance(e, dict) and e.get('type') == 'blob' and e.get('path')
    ]
    eval_files = [
        p for p in entries
        if any(k in p.lower() for k in ('result', 'leaderboard', 'score', 'eval', 'benchmark', 'metric'))
        and p.lower().endswith(('.json', '.jsonl', '.csv', '.tsv', '.yaml', '.yml', '.md'))
    ]
    return {
        'repo': repo_slug,
        'default_branch': default_branch,
        'description': (info or {}).get('description') if isinstance(info, dict) else '',
        'stars': (info or {}).get('stargazers_count', 0) if isinstance(info, dict) else 0,
        'total_files': len(entries),
        'eval_candidate_files': eval_files[:max_files],
        'files_sample': entries[:max_files],
    }


def schema_tool_summary() -> dict[str, Any]:
    """Return live summary of ``every_eval_ever/schemas/eval.schema.json``."""
    return describe_schema_summary('eval.schema.json')


def schema_tool_section(section: str) -> dict[str, Any]:
    """Return resolved spec for a section of ``every_eval_ever/schemas/eval.schema.json``."""
    return describe_schema_section(section, name='eval.schema.json')


def schema_tool_version() -> str:
    """Return the live schema version declared in ``eval.schema.json``."""
    return get_schema_version()
