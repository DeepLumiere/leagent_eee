"""Organization & evaluation source registry with cheap presence recheck."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx

from leagent_eee.search.web_search import (
    classify_source_kind,
    compute_content_hash,
    normalize_url,
    register_potential_sources,
)
from leagent_eee.state.hf_sync import StateStore

REGISTRY_PATH = 'registry/source_registry.json'

_HREF_RE = re.compile(r'href=["\']([^"\'#]+)["\']', re.IGNORECASE)
_PLAIN_URL_RE = re.compile(r'https?://[^\s"\'<>()]+', re.IGNORECASE)
_EVAL_LINK_HINTS = (
    'benchmark',
    'eval',
    'leaderboard',
    'huggingface.co/datasets/',
    'github.com/',
    'arxiv.org/',
    'docs.google.com/spreadsheets/',
    '.csv',
    '.tsv',
    '.json',
    '.jsonl',
)


@dataclass
class SourceRegistryEntry:
    source_id: str
    organization: str
    url: str
    source_kind: str = 'org_index'  # org_index | leaderboard | sheet | structured | unstructured
    status: str = 'active'  # active | done | paused | error
    adapter_key: str | None = None
    last_checked: str = ''
    last_content_hash: str = ''
    known_eval_urls: list[str] = field(default_factory=list)
    notes: str = ''

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SourceRegistryEntry:
        return cls(
            source_id=str(data.get('source_id') or '').strip(),
            organization=str(data.get('organization') or 'unspecified').strip(),
            url=str(data.get('url') or '').strip(),
            source_kind=str(data.get('source_kind') or 'org_index').strip(),
            status=str(data.get('status') or 'active').strip(),
            adapter_key=data.get('adapter_key') or None,
            last_checked=str(data.get('last_checked') or ''),
            last_content_hash=str(data.get('last_content_hash') or ''),
            known_eval_urls=list(data.get('known_eval_urls') or []),
            notes=str(data.get('notes') or ''),
        )


@dataclass
class ExploreResult:
    checked: int = 0
    skipped_done: int = 0
    unchanged: int = 0
    changed: int = 0
    new_potential_urls: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _slugify(text: str) -> str:
    cleaned = re.sub(r'[^a-z0-9]+', '_', text.lower()).strip('_')
    return cleaned or 'source'


def extract_candidate_links(html_or_text: str, base_url: str) -> list[str]:
    """Extract likely benchmark/eval/dataset/sheet links from a page without AI."""
    raw_links: list[str] = []
    for match in _HREF_RE.findall(html_or_text):
        raw_links.append(urljoin(base_url, match.strip()))
    for match in _PLAIN_URL_RE.findall(html_or_text):
        raw_links.append(match.rstrip('.,;:)'))

    base_norm = normalize_url(base_url)
    seen: set[str] = set()
    kept: list[str] = []
    for link in raw_links:
        parsed = urlparse(link)
        if parsed.scheme not in {'http', 'https'} or not parsed.netloc:
            continue
        norm = normalize_url(link)
        if norm == base_norm or norm in seen:
            continue
        lower = link.lower()
        if any(hint in lower for hint in _EVAL_LINK_HINTS):
            seen.add(norm)
            kept.append(link)
    return kept


class SourceRegistry:
    """Persistent registry of organizations, eval sites, and input sheets."""

    def __init__(self, state_store: StateStore) -> None:
        self.store = state_store

    def _load(self) -> list[SourceRegistryEntry]:
        data = self.store.read_json(REGISTRY_PATH, default={'version': 1, 'sources': []})
        if not isinstance(data, dict):
            return []
        return [
            SourceRegistryEntry.from_dict(item)
            for item in data.get('sources', [])
            if isinstance(item, dict) and item.get('url')
        ]

    def _save(self, entries: list[SourceRegistryEntry], *, commit_message: str) -> None:
        payload = {
            'version': 1,
            'sources': [asdict(e) for e in entries],
        }
        self.store.write_json(REGISTRY_PATH, payload, commit_message=commit_message)

    def list_sources(
        self,
        *,
        target_orgs: list[str] | None = None,
        target_sources: list[str] | None = None,
        include_done: bool = False,
    ) -> list[SourceRegistryEntry]:
        """Return matching registry entries, skipping ``done``/``paused`` by default."""
        org_filters = {o.strip().lower() for o in (target_orgs or []) if o.strip()}
        src_filters = {s.strip().lower() for s in (target_sources or []) if s.strip()}

        selected: list[SourceRegistryEntry] = []
        for entry in self._load():
            status = entry.status.lower()
            if status == 'paused':
                continue
            if status == 'done' and not include_done:
                continue
            if org_filters and entry.organization.lower() not in org_filters:
                continue
            if src_filters:
                if (
                    entry.source_id.lower() not in src_filters
                    and normalize_url(entry.url) not in src_filters
                ):
                    continue
            selected.append(entry)
        return selected

    def upsert_source(
        self,
        *,
        url: str,
        organization: str = 'unspecified',
        source_id: str | None = None,
        source_kind: str | None = None,
        status: str = 'active',
        adapter_key: str | None = None,
        notes: str = '',
    ) -> SourceRegistryEntry:
        """Insert or update an organization/source/sheet in the registry."""
        entries = self._load()
        norm = normalize_url(url)
        resolved_kind = source_kind or classify_source_kind(url, organization)
        if not source_id:
            digest = hashlib.sha256(norm.encode('utf-8')).hexdigest()[:8]
            source_id = f'{_slugify(organization)}_{digest}'

        for idx, existing in enumerate(entries):
            if normalize_url(existing.url) == norm or existing.source_id == source_id:
                updated = SourceRegistryEntry(
                    source_id=existing.source_id,
                    organization=organization or existing.organization,
                    url=url.strip(),
                    source_kind=source_kind or existing.source_kind,
                    status=status or existing.status,
                    adapter_key=adapter_key if adapter_key is not None else existing.adapter_key,
                    last_checked=existing.last_checked,
                    last_content_hash=existing.last_content_hash,
                    known_eval_urls=existing.known_eval_urls,
                    notes=notes or existing.notes,
                )
                entries[idx] = updated
                self._save(entries, commit_message=f'Update source registry entry {updated.source_id}')
                return updated

        new_entry = SourceRegistryEntry(
            source_id=source_id,
            organization=organization,
            url=url.strip(),
            source_kind=resolved_kind,
            status=status,
            adapter_key=adapter_key,
            notes=notes,
        )
        entries.append(new_entry)
        self._save(entries, commit_message=f'Register source {new_entry.source_id}')
        return new_entry

    def mark_done(
        self,
        source_id_or_url: str,
        *,
        adapter_key: str | None = None,
        status: str = 'done',
    ) -> bool:
        """Mark a registry source as ``done`` (or another status) and link adapter if built."""
        entries = self._load()
        target_norm = normalize_url(source_id_or_url)
        changed = False
        for entry in entries:
            if entry.source_id == source_id_or_url or normalize_url(entry.url) == target_norm:
                entry.status = status
                if adapter_key:
                    entry.adapter_key = adapter_key
                changed = True
        if changed:
            self._save(entries, commit_message=f'Mark source {source_id_or_url} as {status}')
        return changed

    def recheck_and_explore(
        self,
        *,
        target_orgs: list[str] | None = None,
        target_sources: list[str] | None = None,
        include_done: bool = False,
        fetcher: Callable[[str], str] | None = None,
        now: datetime | None = None,
    ) -> ExploreResult:
        """Recheck targeted sources cheaply (HTTP hash + link diff) before any AI runs.

        New/changed sites are pushed to ``search/potential_sources.jsonl`` on HF.
        """
        current_now = now or datetime.now(timezone.utc)
        if current_now.tzinfo is None:
            current_now = current_now.replace(tzinfo=timezone.utc)
        now_iso = current_now.isoformat()

        all_entries = self._load()
        selected_ids = {
            e.source_id
            for e in self.list_sources(
                target_orgs=target_orgs,
                target_sources=target_sources,
                include_done=include_done,
            )
        }
        skipped_done = sum(
            1
            for e in all_entries
            if e.status.lower() == 'done' and e.source_id not in selected_ids
        )

        def _default_fetch(u: str) -> str:
            resp = httpx.get(u, timeout=20.0, follow_redirects=True)
            resp.raise_for_status()
            return resp.text

        fetch_fn = fetcher or _default_fetch
        result = ExploreResult(skipped_done=skipped_done)
        to_register: list[dict[str, Any]] = []

        for entry in all_entries:
            if entry.source_id not in selected_ids:
                continue
            result.checked += 1
            try:
                content = fetch_fn(entry.url)
            except Exception as exc:
                entry.last_checked = now_iso
                entry.status = 'error'
                result.errors.append(f'{entry.source_id}: {exc}')
                continue

            new_hash = compute_content_hash(content)
            entry.last_checked = now_iso
            if new_hash == entry.last_content_hash:
                result.unchanged += 1
                continue

            entry.last_content_hash = new_hash
            result.changed += 1

            if entry.source_kind == 'org_index':
                known = {normalize_url(u) for u in entry.known_eval_urls}
                discovered = extract_candidate_links(content, entry.url)
                new_links = [u for u in discovered if normalize_url(u) not in known]
                for link in new_links:
                    entry.known_eval_urls.append(link)
                    result.new_potential_urls.append(link)
                    to_register.append(
                        {
                            'source_id': f'{entry.source_id}:{hashlib.sha256(link.encode()).hexdigest()[:8]}',
                            'url': link,
                            'title': f'{entry.organization} eval source',
                            'provider': 'source_registry',
                            'source_kind': classify_source_kind(link),
                            'organization': entry.organization,
                        }
                    )
            else:
                result.new_potential_urls.append(entry.url)
                to_register.append(
                    {
                        'source_id': entry.source_id,
                        'url': entry.url,
                        'title': f'{entry.organization} ({entry.source_kind})',
                        'provider': 'source_registry',
                        'source_kind': entry.source_kind,
                        'organization': entry.organization,
                    }
                )

        if result.checked > 0:
            self._save(
                all_entries,
                commit_message=f'Explore recheck: {result.checked} checked, {result.changed} changed',
            )

        if to_register:
            register_potential_sources(
                self.store,
                to_register,
                now=current_now,
                initial_last_checked='',
            )

        return result
