"""Live benchmark update checker and automatic quarantine rematch trigger."""

from __future__ import annotations

import copy
import hashlib
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import httpx

from leagent_eee.config import LeagentConfig
from leagent_eee.extract.eee_normalizer import RematchReport, rematch_quarantine
from leagent_eee.registry.catalog_store import CatalogStore
from leagent_eee.runner import (
    DEFAULT_USER_AGENT,
    probe_adapter_source_version,
    register_local_adapters,
    resolve_adapter_target,
)
from leagent_eee.state.hf_sync import DatastoreSync, StateStore

_CHECK_STATE_PATH = 'runs/check_updates_state.json'
_SKIP_STATUSES = frozenset({'static', 'paused', 'archived', 'pending_review'})


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts or not isinstance(ts, str):
        return None
    cleaned = ts.strip()
    if not cleaned:
        return None
    if cleaned.endswith('Z'):
        cleaned = cleaned[:-1] + '+00:00'
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _is_newer(candidate_ts: str | None, baseline_ts: str | None) -> bool:
    cand_dt = _parse_iso(candidate_ts)
    if cand_dt is None:
        return False
    base_dt = _parse_iso(baseline_ts)
    if base_dt is None:
        return True
    return cand_dt > base_dt


def _fetch_content_hash(
    url: str,
    *,
    fetcher: Callable[[str], bytes | str] | None = None,
    timeout: float = 20.0,
) -> str:
    if fetcher is not None:
        raw = fetcher(url)
        raw_bytes = raw.encode('utf-8') if isinstance(raw, str) else bytes(raw)
    else:
        resp = httpx.get(
            url,
            headers={'User-Agent': DEFAULT_USER_AGENT},
            follow_redirects=True,
            timeout=timeout,
        )
        resp.raise_for_status()
        raw_bytes = resp.content
    return 'sha256:' + hashlib.sha256(raw_bytes).hexdigest()


@dataclass
class CheckUpdatesReport:
    """Summary of live update checks and optional quarantine rematch."""

    checked_sources: int = 0
    skipped_static: int = 0
    skipped_inactive: int = 0
    skipped_unmapped: int = 0
    changed_sources: list[str] = field(default_factory=list)
    unchanged_sources: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    rematch_report: RematchReport | None = None


def check_updates(
    config: LeagentConfig | None = None,
    *,
    store: StateStore | None = None,
    catalog: CatalogStore | None = None,
    datastore: DatastoreSync | None = None,
    rematch: bool = False,
    emit_source_version: bool = False,
    fetcher: Callable[[str], bytes | str] | None = None,
    publish_rematched: bool = True,
    local_adapters_dir: Any = None,
    subproc_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> CheckUpdatesReport:
    """Check active sources & non-static benchmarks for changes without overwriting last_* hashes."""
    cfg = config or LeagentConfig.from_env()
    eff_store = store or StateStore(cfg, require_auth=not cfg.dry_run)
    eff_store.init_repo_layout()
    eff_catalog = catalog or CatalogStore(eff_store)
    register_local_adapters(eff_catalog, local_adapters_dir=local_adapters_dir)
    eff_datastore = datastore or DatastoreSync(cfg)

    sources = copy.deepcopy(eff_catalog.load_sources())
    for s in sources:
        if isinstance(s, dict) and s.get('url') == 'https://allenai.org/benchmarks':
            s['url'] = 'https://huggingface.co/allenai'
    benchmarks = eff_catalog.load_benchmarks()
    report = CheckUpdatesReport()
    now_iso = _now_iso()

    sources_dirty = False
    benchmarks_dirty = False
    covered_bench_ids: set[str] = set()

    def _find_linked_bench(src: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None]:
        bid = str(src.get('benchmark_id') or '').strip()
        if bid and bid in benchmarks:
            return bid, benchmarks[bid]
        sid = str(src.get('source_id') or '').strip()
        akey = str(src.get('adapter_key') or '').strip()
        for k, bcard in benchmarks.items():
            if not isinstance(bcard, dict):
                continue
            if sid and str(bcard.get('source_id') or '').strip() == sid:
                return k, bcard
            if akey and str(bcard.get('adapter_key') or '').strip() == akey:
                return k, bcard
        return None, None

    # 1. Check source_registry.json entries
    for src in sources:
        if not isinstance(src, dict):
            continue
        sid = str(src.get('source_id') or '').strip()
        akey = str(src.get('adapter_key') or '').strip()
        status = str(src.get('status') or 'active').strip()

        linked_bid, linked_bench = _find_linked_bench(src)
        if linked_bid:
            covered_bench_ids.add(linked_bid)

        # Strictly skip static="paper" and inactive statuses
        if (linked_bench and linked_bench.get('static') == 'paper') or src.get('source_kind') == 'paper' or status == 'static':
            report.skipped_static += 1
            continue

        if status in _SKIP_STATUSES:
            report.skipped_inactive += 1
            continue

        # Handle unmapped / runnable=False every_eval_ever adapter keys gracefully
        target = None
        if akey:
            target = resolve_adapter_target(
                akey,
                eff_store,
                source_status=status,
                local_adapters_dir=local_adapters_dir,
            )
            if target is None or not target.runnable:
                reason = (
                    target.skip_reason
                    if target is not None and target.skip_reason
                    else f'unmapped or unrunnable adapter_key={akey!r}'
                )
                report.skipped_unmapped += 1
                report.warnings.append(f'{sid}: skipped ({reason})')
                continue

        changed = False
        checked = False

        # Probe --emit-source-version if enabled and adapter target is available
        if emit_source_version and target is not None:
            new_ver = probe_adapter_source_version(target, subproc_runner=subproc_runner)
            if new_ver is not None:
                checked = True
                last_ver = str(
                    src.get('last_source_version')
                    or (linked_bench or {}).get('last_source_version')
                    or ''
                ).strip()
                if new_ver != last_ver:
                    src['pending_source_version'] = new_ver
                    src['needs_sync'] = True
                    changed = True
                    if linked_bench is not None:
                        linked_bench['pending_source_version'] = new_ver
                        linked_bench['needs_sync'] = True

        # Fall back or additionally check URL content hash when URL is present and not already flagged via version
        src_url = str(src.get('url') or '').strip()
        if not checked and src_url:
            try:
                new_hash = _fetch_content_hash(src_url, fetcher=fetcher)
                checked = True
                last_hash = str(
                    src.get('last_content_hash')
                    or (linked_bench or {}).get('last_content_hash')
                    or ''
                ).strip()
                if new_hash != last_hash:
                    src['pending_content_hash'] = new_hash
                    src['needs_sync'] = True
                    changed = True
                    if linked_bench is not None:
                        linked_bench['pending_content_hash'] = new_hash
                        linked_bench['needs_sync'] = True
            except Exception as exc:
                report.errors.append(f'{sid}: fetch error ({exc})')

        src['last_checked'] = now_iso
        sources_dirty = True
        if linked_bench is not None:
            linked_bench['last_checked'] = now_iso
            eff_catalog.upsert_benchmark(linked_bench, commit=False)
            benchmarks_dirty = True

        if checked:
            report.checked_sources += 1
            if changed:
                report.changed_sources.append(sid)
            else:
                report.unchanged_sources.append(sid)

    # 2. Check standalone benchmarks in registry/benchmarks.json not linked to source_registry.json
    for bid, bcard in list(benchmarks.items()):
        if bid in covered_bench_ids or not isinstance(bcard, dict):
            continue
        if bcard.get('static') == 'paper':
            report.skipped_static += 1
            continue

        akey = str(bcard.get('adapter_key') or '').strip()
        target = None
        if akey:
            target = resolve_adapter_target(
                akey,
                eff_store,
                source_status='active',
                local_adapters_dir=local_adapters_dir,
            )
            if target is None or not target.runnable:
                reason = (
                    target.skip_reason
                    if target is not None and target.skip_reason
                    else f'unmapped or unrunnable adapter_key={akey!r}'
                )
                report.skipped_unmapped += 1
                report.warnings.append(f'{bid}: skipped ({reason})')
                continue

        changed = False
        checked = False

        if emit_source_version and target is not None:
            new_ver = probe_adapter_source_version(target, subproc_runner=subproc_runner)
            if new_ver is not None:
                checked = True
                last_ver = str(bcard.get('last_source_version') or '').strip()
                if new_ver != last_ver:
                    bcard['pending_source_version'] = new_ver
                    bcard['needs_sync'] = True
                    changed = True

        links = bcard.get('links') if isinstance(bcard.get('links'), dict) else {}
        sd = bcard.get('source_data') if isinstance(bcard.get('source_data'), dict) else {}
        sd_urls = sd.get('url') if isinstance(sd.get('url'), list) else []
        bench_url = str(links.get('leaderboard_url') or (sd_urls[0] if sd_urls else '') or '').strip()
        if not checked and bench_url:
            try:
                new_hash = _fetch_content_hash(bench_url, fetcher=fetcher)
                checked = True
                last_hash = str(bcard.get('last_content_hash') or '').strip()
                if new_hash != last_hash:
                    bcard['pending_content_hash'] = new_hash
                    bcard['needs_sync'] = True
                    changed = True
            except Exception as exc:
                report.errors.append(f'{bid}: fetch error ({exc})')

        bcard['last_checked'] = now_iso
        eff_catalog.upsert_benchmark(bcard, commit=False)
        benchmarks_dirty = True

        if checked:
            report.checked_sources += 1
            if changed:
                report.changed_sources.append(bid)
            else:
                report.unchanged_sources.append(bid)

    if sources_dirty:
        eff_catalog.save_sources(sources)
    if benchmarks_dirty:
        eff_catalog.save_all()

    # 3. Trigger rematch_quarantine if requested OR models.json / benchmarks.json updated
    check_state = eff_store.read_json(_CHECK_STATE_PATH, default={'last_rematch_at': ''})
    if not isinstance(check_state, dict):
        check_state = {'last_rematch_at': ''}
    last_rematch_at = str(check_state.get('last_rematch_at') or '')

    models_doc = eff_store.read_json('registry/models.json', default={}) or {}
    bench_doc = eff_store.read_json('registry/benchmarks.json', default={}) or {}
    models_updated = str(models_doc.get('updated_at') or '')
    bench_updated = str(bench_doc.get('updated_at') or '')

    should_rematch = (
        rematch
        or _is_newer(models_updated, last_rematch_at)
        or _is_newer(bench_updated, last_rematch_at)
    )
    if should_rematch:
        rematch_rep = rematch_quarantine(
            eff_store,
            eff_catalog,
            eff_datastore,
            publish=publish_rematched and not cfg.dry_run,
            validate=True,
        )
        report.rematch_report = rematch_rep
        check_state['last_rematch_at'] = _now_iso()
        eff_store.write_json(
            _CHECK_STATE_PATH,
            check_state,
            commit_message='Update last_rematch_at timestamp',
        )

    return report
