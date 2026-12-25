"""HF-backed discovery source and settings manager (no static source sprawl)."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

from leagent_eee.config import LeagentConfig
from leagent_eee.discover.core import (
    DEFAULT_DISCOVER_SOURCES,
    canonicalize_url,
)
from leagent_eee.discover.task_classifier import VALID_DISALLOWED_TASK_POLICIES
from leagent_eee.registry.catalog_store import CatalogStore
from leagent_eee.state.hf_sync import StateStore

SOURCES_DOC_PATH = 'discover/sources.json'

SUPPORTED_SOURCE_TYPES: tuple[str, ...] = (
    'rss_feed',
    'web_hub',
    'sitemap',
    'openreview_invitation',
    'github_repo',
    'awesome_list',
    'eval_framework',
    'spreadsheet',
    'hf_dataset',
    'organization',
    'leaderboard',
    'paper',
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _slugify(value: str, fallback: str = 'source') -> str:
    cleaned = re.sub(r'[^a-z0-9._-]+', '_', value.strip().lower()).strip('._-')
    return cleaned or fallback


@dataclass
class AddSourceResult:
    """Outcome of adding or updating a source in HF ``discover/sources.json``."""

    success: bool
    source_type: str
    target: str
    parent_source_id: str
    added: bool = True
    updated: bool = False
    registered_in_source_registry: bool = False
    message: str = ''
    settings: dict[str, Any] = field(default_factory=dict)


def load_sources_doc(store: StateStore, *, persist_if_missing: bool = False) -> dict[str, Any]:
    """Load ``discover/sources.json`` from HF StateStore, normalizing structure."""
    raw = store.read_json(SOURCES_DOC_PATH, default=None)
    missing = not isinstance(raw, dict) or not isinstance(raw.get('sources'), list)
    doc = copy.deepcopy(DEFAULT_DISCOVER_SOURCES) if missing else copy.deepcopy(raw)

    doc.setdefault('version', 1)
    default_settings = copy.deepcopy(DEFAULT_DISCOVER_SOURCES.get('settings', {}))
    settings = doc.setdefault('settings', {})
    if not isinstance(settings, dict):
        settings = {}
        doc['settings'] = settings
    for k, v in default_settings.items():
        settings.setdefault(k, copy.deepcopy(v))

    merged_builtin = False
    if not isinstance(doc.get('sources'), list):
        doc['sources'] = copy.deepcopy(DEFAULT_DISCOVER_SOURCES['sources'])
        merged_builtin = True
    else:
        # Ensure built-in readers (e.g. web_search) are auto-available and persisted to HF.
        existing_ids = {str(s.get('source_id') or '').strip() for s in doc['sources'] if isinstance(s, dict)}
        for default_src in DEFAULT_DISCOVER_SOURCES['sources']:
            dsid = str(default_src.get('source_id') or '').strip()
            if dsid and dsid not in existing_ids:
                doc['sources'].append(copy.deepcopy(default_src))
                existing_ids.add(dsid)
                merged_builtin = True

    if (missing or merged_builtin) and persist_if_missing:
        doc['updated_at'] = _now_iso()
        store.write_json(
            SOURCES_DOC_PATH,
            doc,
            commit_message='Sync built-in discovery sources in HF StateStore',
        )
    return doc


def _find_or_create_source_entry(
    doc: dict[str, Any],
    source_id: str,
    *,
    default_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    for entry in doc.get('sources', []):
        if isinstance(entry, dict) and entry.get('source_id') == source_id:
            entry['enabled'] = True
            if not isinstance(entry.get('config'), dict):
                entry['config'] = copy.deepcopy(default_config or {})
            return entry

    new_entry: dict[str, Any] = {
        'source_id': source_id,
        'enabled': True,
        'tier': 1,
        'timeout_seconds': 30,
        'max_items': 50,
        'config': copy.deepcopy(default_config or {}),
    }
    doc.setdefault('sources', []).append(new_entry)
    return new_entry


def _upsert_dict_item(
    items: list[dict[str, Any]],
    new_item: dict[str, Any],
    *,
    match_key: str,
    match_value: str,
) -> tuple[bool, bool]:
    """Upsert a dict in ``items`` by ``match_key``; returns ``(added, updated)``."""
    norm_target = match_value.strip().lower()
    for idx, existing in enumerate(items):
        if not isinstance(existing, dict):
            continue
        if str(existing.get(match_key) or '').strip().lower() == norm_target:
            merged = {**existing, **new_item}
            items[idx] = merged
            return False, True
    items.append(new_item)
    return True, False


def _upsert_str_item(items: list[str], value: str) -> tuple[bool, bool]:
    norm = value.strip()
    if norm in items:
        return False, False
    items.append(norm)
    return True, False


def add_discovery_source(
    source_type: str,
    target: str,
    *,
    organization: str = '',
    name: str = '',
    task: str = 'llm',
    mode: str = '',
    repo_path: str = '',
    config: LeagentConfig | None = None,
    store: StateStore | None = None,
) -> AddSourceResult:
    """Add or update a discovery/ingestion source in HF ``discover/sources.json``."""
    stype = (source_type or '').strip().lower()
    if stype not in SUPPORTED_SOURCE_TYPES:
        raise ValueError(
            f'Unsupported source_type={source_type!r}; expected one of {SUPPORTED_SOURCE_TYPES}'
        )

    cleaned_target = (target or '').strip()
    if not cleaned_target:
        raise ValueError('target must be a non-empty URL, repo, or invitation ID')

    cfg = config or LeagentConfig.from_env()
    eff_store = store or StateStore(cfg, require_auth=not cfg.dry_run)
    eff_store.init_repo_layout()

    doc = load_sources_doc(eff_store, persist_if_missing=False)
    now_iso = _now_iso()
    eff_task = (task or 'llm').strip().lower() or 'llm'
    eff_org = organization.strip()
    eff_name = name.strip()
    canon_url = canonicalize_url(cleaned_target) if '://' in cleaned_target else cleaned_target

    added = False
    updated = False
    parent_source_id = ''
    reg_in_source_registry = False

    if stype == 'rss_feed':
        parent_source_id = 'rss_newsletters'
        entry = _find_or_create_source_entry(doc, parent_source_id, default_config={'feeds': []})
        feeds = entry['config'].setdefault('feeds', [])
        item = {
            'url': canon_url,
            'org': eff_org or urlparse(canon_url).netloc,
            'name': eff_name or eff_org or urlparse(canon_url).netloc,
            'task': eff_task,
            'added_at': now_iso,
        }
        added, updated = _upsert_dict_item(feeds, item, match_key='url', match_value=canon_url)

    elif stype in {'web_hub', 'sitemap'}:
        parent_source_id = 'curated_web_hubs'
        entry = _find_or_create_source_entry(doc, parent_source_id, default_config={'hubs': []})
        hubs = entry['config'].setdefault('hubs', [])
        hub_mode = (mode or ('sitemap' if stype == 'sitemap' else 'hub')).strip().lower()
        item = {
            'url': canon_url,
            'org': eff_org or urlparse(canon_url).netloc,
            'title': eff_name or eff_org or urlparse(canon_url).netloc,
            'mode': hub_mode,
            'kind': 'leaderboard',
            'task': eff_task,
            'added_at': now_iso,
        }
        added, updated = _upsert_dict_item(hubs, item, match_key='url', match_value=canon_url)

    elif stype == 'openreview_invitation':
        parent_source_id = 'openreview_benchmarks'
        entry = _find_or_create_source_entry(
            doc,
            parent_source_id,
            default_config={'limit': 50, 'invitations': []},
        )
        invitations = entry['config'].setdefault('invitations', [])
        added, updated = _upsert_str_item(invitations, cleaned_target)

    elif stype == 'awesome_list':
        parent_source_id = 'awesome_eval_lists'
        entry = _find_or_create_source_entry(
            doc,
            parent_source_id,
            default_config={'max_per_list': 25, 'lists': []},
        )
        lists = entry['config'].setdefault('lists', [])
        item = {
            'url': canon_url,
            'org': eff_org or urlparse(canon_url).netloc,
            'name': eff_name or cleaned_target,
            'task': eff_task,
            'added_at': now_iso,
        }
        added, updated = _upsert_dict_item(lists, item, match_key='url', match_value=canon_url)

    elif stype == 'eval_framework':
        parent_source_id = 'eval_frameworks'
        entry = _find_or_create_source_entry(
            doc,
            parent_source_id,
            default_config={'max_per_repo': 40, 'repos': []},
        )
        repos = entry['config'].setdefault('repos', [])
        repo_slug = cleaned_target
        if repo_slug.startswith('http'):
            parts = [p for p in urlparse(repo_slug).path.strip('/').split('/') if p]
            if len(parts) >= 2:
                repo_slug = f'{parts[0]}/{parts[1]}'
        item = {
            'repo': repo_slug,
            'path': repo_path.strip('/') or 'tasks',
            'org': eff_org or (repo_slug.split('/', 1)[0] if '/' in repo_slug else ''),
            'task': eff_task,
            'added_at': now_iso,
        }
        added, updated = _upsert_dict_item(repos, item, match_key='repo', match_value=repo_slug)

    elif stype == 'github_repo':
        parent_source_id = 'github_benchmarks'
        entry = _find_or_create_source_entry(
            doc,
            parent_source_id,
            default_config={'min_stars': 50, 'pinned_repos': []},
        )
        pinned = entry['config'].setdefault('pinned_repos', [])
        added, updated = _upsert_str_item(pinned, canon_url)

    elif stype == 'hf_dataset':
        parent_source_id = 'hf_benchmarks'
        entry = _find_or_create_source_entry(
            doc,
            parent_source_id,
            default_config={'tags': ['benchmark', 'evaluation', 'leaderboard'], 'pinned_datasets': []},
        )
        pinned = entry['config'].setdefault('pinned_datasets', [])
        added, updated = _upsert_str_item(pinned, cleaned_target)

    elif stype in {'spreadsheet', 'organization', 'leaderboard', 'paper'}:
        # Direct/tracked intake sources: stored both in discover/sources.json (custom_sources)
        # and registered in registry/source_registry.json so discover/onboard/sync track them.
        parent_source_id = 'curated_web_hubs'
        entry = _find_or_create_source_entry(doc, parent_source_id, default_config={'hubs': []})
        hubs = entry['config'].setdefault('hubs', [])
        hub_mode = mode.strip().lower() or ('hub' if stype == 'organization' else 'direct')
        item = {
            'url': canon_url,
            'org': eff_org or urlparse(canon_url).netloc or 'unspecified',
            'title': eff_name or eff_org or canon_url,
            'mode': hub_mode,
            'kind': 'org_index' if stype == 'organization' else ('paper' if stype == 'paper' else 'leaderboard'),
            'task': eff_task,
            'source_type': stype,
            'added_at': now_iso,
        }
        added, updated = _upsert_dict_item(hubs, item, match_key='url', match_value=canon_url)

        catalog = CatalogStore(eff_store)
        sources = copy.deepcopy(catalog.load_sources())
        src_id = _slugify(eff_name or eff_org or urlparse(canon_url).netloc or stype) + f'_{stype}'
        src_entry = {
            'source_id': src_id,
            'organization': eff_org or urlparse(canon_url).netloc or 'unspecified',
            'url': canon_url,
            'source_kind': 'org_index' if stype == 'organization' else stype,
            'status': 'discovery_only' if stype == 'organization' else 'pending_onboarding',
            'adapter_key': None,
            'adapter_origin': None,
            'benchmark_id': None,
            'task': eff_task,
            'last_checked': '',
            'last_content_hash': '',
            'known_eval_urls': [],
            'notes': f'Added via add-source ({stype})',
        }
        _upsert_dict_item(sources, src_entry, match_key='url', match_value=canon_url)
        catalog.save_sources(sources)
        reg_in_source_registry = True

    doc['updated_at'] = now_iso
    eff_store.write_json(
        SOURCES_DOC_PATH,
        doc,
        commit_message=f'Add/update {stype} source {cleaned_target} in {SOURCES_DOC_PATH}',
    )

    action = 'Added' if added else ('Updated' if updated else 'Already present')
    return AddSourceResult(
        success=True,
        source_type=stype,
        target=canon_url,
        parent_source_id=parent_source_id,
        added=added,
        updated=updated,
        registered_in_source_registry=reg_in_source_registry,
        message=f'{action} {stype} target in {SOURCES_DOC_PATH} ({parent_source_id})',
        settings=copy.deepcopy(doc.get('settings', {})),
    )


def update_discovery_settings(
    *,
    allowed_tasks: list[str] | None = None,
    on_disallowed_task: str | None = None,
    paper_limit: int | None = None,
    leaderboard_limit: int | None = None,
    add_trusted_host: str | None = None,
    add_blocked_domain: str | None = None,
    config: LeagentConfig | None = None,
    store: StateStore | None = None,
) -> dict[str, Any]:
    """Update configurable discovery/onboarding settings in HF ``discover/sources.json``."""
    cfg = config or LeagentConfig.from_env()
    eff_store = store or StateStore(cfg, require_auth=not cfg.dry_run)
    eff_store.init_repo_layout()

    doc = load_sources_doc(eff_store, persist_if_missing=False)
    settings = doc.setdefault('settings', {})

    if allowed_tasks is not None:
        cleaned = [t.strip().lower() for t in allowed_tasks if t and t.strip()]
        settings['allowed_tasks'] = cleaned or ['llm']

    if on_disallowed_task is not None:
        policy = on_disallowed_task.strip().lower()
        if policy not in VALID_DISALLOWED_TASK_POLICIES:
            raise ValueError(
                f'Unsupported on_disallowed_task={on_disallowed_task!r}; '
                f'expected one of {sorted(VALID_DISALLOWED_TASK_POLICIES)}'
            )
        settings['on_disallowed_task'] = policy

    limits = settings.setdefault('daily_limits', {'paper': 10, 'leaderboard': 5})
    if paper_limit is not None:
        limits['paper'] = max(0, int(paper_limit))
    if leaderboard_limit is not None:
        limits['leaderboard'] = max(0, int(leaderboard_limit))

    if add_trusted_host:
        hosts = settings.setdefault('trusted_eval_hosts', [])
        _upsert_str_item(hosts, add_trusted_host.strip().lower())

    if add_blocked_domain:
        blocked = settings.setdefault('blocked_domains', [])
        _upsert_str_item(blocked, add_blocked_domain.strip().lower())

    doc['updated_at'] = _now_iso()
    eff_store.write_json(
        SOURCES_DOC_PATH,
        doc,
        commit_message='Update discovery settings in discover/sources.json',
    )
    return copy.deepcopy(settings)


def list_discovery_sources(
    *,
    config: LeagentConfig | None = None,
    store: StateStore | None = None,
) -> dict[str, Any]:
    """Return current ``discover/sources.json`` document from HF StateStore."""
    cfg = config or LeagentConfig.from_env()
    eff_store = store or StateStore(cfg, require_auth=not cfg.dry_run)
    return load_sources_doc(eff_store, persist_if_missing=False)
