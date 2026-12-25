"""Pluggable adapter resolution and deterministic EEE sync runner."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import httpx

from every_eval_ever.adapters.catalog import BY_KEY, AdapterSpec
from every_eval_ever.helpers.eval_card_registry import Registry
from every_eval_ever.validator.check_duplicate_entries import normalized_hash
from every_eval_ever.validator.validation_core import validate_aggregate
from leagent_eee.config import LeagentConfig
from leagent_eee.extract.eee_normalizer import (
    ModelResolver,
    canonicalize_with_entity_registry,
    extract_record_list,
    hydrate_thin_score,
    normalize_extracted_record,
    quarantine_score,
    stage_path_for_record,
    validate_benchmark_name,
)
from leagent_eee.registry.catalog_store import CatalogStore
from leagent_eee.registry.overlay import RegistryOverlay
from leagent_eee.state.hf_sync import DatastoreSync, StateStore

PUBLICATION_ENV_VARS = frozenset(
    {
        'HF_TOKEN',
        'HF_HUB_TOKEN',
        'HUGGING_FACE_HUB_TOKEN',
        'HUGGINGFACEHUB_API_TOKEN',
    }
)
DEFAULT_USER_AGENT = 'leagent-eee-runner/0.1 (+https://github.com/deeplumiere/leagent_eee)'
_DEDUP_LEDGER_PATH = 'runs/dedup_ledger.json'
_TICKETS_PATH = 'audits/improvement_tickets.jsonl'


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sanitized_subprocess_env(
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Return subprocess env with HF publication tokens stripped and repo_root on PYTHONPATH."""
    env = dict(os.environ if base_env is None else base_env)
    for var in PUBLICATION_ENV_VARS:
        env.pop(var, None)
    repo_root = str(Path(__file__).resolve().parent.parent)
    existing_pp = env.get('PYTHONPATH', '')
    env['PYTHONPATH'] = (
        f'{repo_root}{os.pathsep}{existing_pp}' if existing_pp else repo_root
    )
    env['PYTHONIOENCODING'] = 'utf-8'
    return env


@dataclass(frozen=True)
class AdapterTarget:
    """Resolved runnable (or explicitly unrunnable) adapter target."""

    adapter_key: str
    origin: Literal['every_eval_ever', 'leagent_eee', 'state']
    runnable: bool
    argv_prefix: list[str]
    output_scope: Literal['collection', 'data_root'] = 'data_root'
    collections: tuple[str, ...] = ()
    extra_args: tuple[str, ...] = ()
    output_arg: str = '--output-dir'
    timeout_seconds: int = 1200
    skip_reason: str | None = None
    script_path: Path | None = None
    spec: AdapterSpec | None = None

    def build_run_argv(self, data_root: Path) -> list[str]:
        if self.spec is not None:
            return [*self.argv_prefix, *self.spec.argv(data_root)]
        return [*self.argv_prefix, self.output_arg, str(data_root), *self.extra_args]

    def build_probe_argv(self) -> list[str]:
        return [*self.argv_prefix, '--emit-source-version']


def resolve_adapter_target(
    adapter_key: str,
    store: StateStore,
    *,
    source_status: str = 'active',
    local_adapters_dir: Path | None = None,
) -> AdapterTarget | None:
    """Resolve ``adapter_key`` across every_eval_ever (read-only), leagent_eee/adapters, and StateStore.

    Refuses StateStore-cached adapters whenever ``source_status != 'active'``.
    """
    key = (adapter_key or '').strip()
    if not key:
        return None

    # 1. Read-only every_eval_ever adapter catalog
    if key in BY_KEY:
        spec = BY_KEY[key]
        return AdapterTarget(
            adapter_key=key,
            origin='every_eval_ever',
            runnable=spec.runnable,
            argv_prefix=[sys.executable, '-m', spec.module],
            output_scope=spec.output_scope,
            collections=spec.collections,
            extra_args=spec.extra_args,
            output_arg=spec.output_arg,
            timeout_seconds=spec.timeout_minutes * 60,
            skip_reason=spec.unrunnable_reason,
            spec=spec,
        )

    # 2. Git-tracked leagent_eee/adapters/
    candidate_dirs: list[Path] = []
    if local_adapters_dir is not None:
        candidate_dirs.append(local_adapters_dir)
    elif os.environ.get('LEAGENT_ADAPTERS_DIR'):
        candidate_dirs.append(Path(os.environ['LEAGENT_ADAPTERS_DIR']))
    else:
        candidate_dirs.append(Path('leagent_eee/adapters'))
        pkg_adapters = Path(__file__).resolve().parent / 'adapters'
        if pkg_adapters not in candidate_dirs:
            candidate_dirs.append(pkg_adapters)

    for root_dir in candidate_dirs:
        flat_script = root_dir / f'{key}_adapter.py'
        nested_script = root_dir / key / 'adapter.py'
        for script in (flat_script, nested_script):
            if script.is_file():
                return AdapterTarget(
                    adapter_key=key,
                    origin='leagent_eee',
                    runnable=True,
                    argv_prefix=[sys.executable, str(script.resolve())],
                    script_path=script.resolve(),
                )

    # 3. StateStore-cached adapter (strictly gated on source_status == 'active')
    if source_status != 'active':
        return None

    manifest = store.read_json(
        'adapters/manifest.json',
        default={'version': 1, 'adapters': {}},
    )
    adapters_map = manifest.get('adapters') if isinstance(manifest, dict) else {}
    rel_script = f'adapters/{key}/adapter.py'
    if isinstance(adapters_map, dict) and key in adapters_map:
        entry = adapters_map[key]
        if isinstance(entry, dict) and entry.get('script_path'):
            rel_script = str(entry['script_path'])

    try:
        code_text = store.read_text(rel_script)
    except FileNotFoundError:
        code_text = ''

    if code_text.strip():
        local_script = store._local_path(rel_script)
        if not local_script.exists():
            local_script.write_text(code_text, encoding='utf-8')
        return AdapterTarget(
            adapter_key=key,
            origin='state',
            runnable=True,
            argv_prefix=[sys.executable, str(local_script.resolve())],
            script_path=local_script.resolve(),
        )

    return None


def probe_adapter_source_version(
    target: AdapterTarget,
    *,
    timeout_seconds: int = 30,
    subproc_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> str | None:
    """Invoke ``--emit-source-version`` on an adapter target; returns version string or ``None``."""
    if not target.runnable:
        return None
    runner_fn = subproc_runner or subprocess.run
    try:
        proc = runner_fn(
            target.build_probe_argv(),
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            env=sanitized_subprocess_env(),
            timeout=timeout_seconds,
            check=False,
        )
    except Exception:
        return None
    if getattr(proc, 'returncode', 1) != 0:
        return None
    lines = [ln.strip() for ln in (proc.stdout or '').splitlines() if ln.strip()]
    return lines[-1] if lines else None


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


def _record_fingerprint(payload: dict[str, Any]) -> str:
    detailed = payload.get('detailed_evaluation_results')
    if not isinstance(detailed, dict) or 'file_path' not in detailed:
        return normalized_hash(payload)
    return normalized_hash(
        {
            **payload,
            'detailed_evaluation_results': {
                k: v for k, v in detailed.items() if k != 'file_path'
            },
        }
    )


def _normalize_output_rel_path(jf: Path, data_root: Path) -> str:
    rel = jf.relative_to(data_root).as_posix()
    while rel.startswith('data/'):
        rel = rel[len('data/') :]
    return f'data/{rel}'


@dataclass
class SyncOutcome:
    """Per-source execution summary from :func:`sync_sources`."""

    source_id: str
    adapter_key: str
    status: str
    records_emitted: int = 0
    valid_count: int = 0
    failed_validation: int = 0
    quarantined_count: int = 0
    published_count: int = 0
    skipped_duplicate: int = 0
    error: str = ''


@dataclass
class SyncRunReport:
    """Aggregate report for a :func:`sync_sources` invocation."""

    total_sources: int = 0
    synced: int = 0
    skipped: int = 0
    blocked_drop_guard: int = 0
    failed: int = 0
    static_benchmarks_skipped: int = 0
    published_records: int = 0
    quarantined_records: int = 0
    outcomes: list[SyncOutcome] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _find_linked_benchmark(
    benchmarks: dict[str, dict[str, Any]],
    src: dict[str, Any],
) -> tuple[str | None, dict[str, Any] | None]:
    bid = str(src.get('benchmark_id') or '').strip()
    if bid and bid in benchmarks:
        return bid, benchmarks[bid]
    sid = str(src.get('source_id') or '').strip()
    akey = str(src.get('adapter_key') or '').strip()
    for k, card in benchmarks.items():
        if not isinstance(card, dict):
            continue
        if sid and str(card.get('source_id') or '').strip() == sid:
            return k, card
        if akey and str(card.get('adapter_key') or '').strip() == akey:
            return k, card
    return None, None


def register_local_adapters(
    catalog: CatalogStore,
    *,
    local_adapters_dir: Path | None = None,
) -> int:
    """Register git-tracked ``*_benchmark.json`` + ``*_adapter.py`` pairs into ``CatalogStore``.

    Promotes ``pending_review`` source entries to ``active`` once their adapter files
    are committed on the active branch (e.g. after merging an onboarding PR).
    """
    candidate_dirs: list[Path] = []
    if local_adapters_dir is not None:
        candidate_dirs.append(local_adapters_dir)
    elif os.environ.get('LEAGENT_ADAPTERS_DIR'):
        candidate_dirs.append(Path(os.environ['LEAGENT_ADAPTERS_DIR']))
    else:
        candidate_dirs.append(Path('leagent_eee/adapters'))
        pkg_adapters = Path(__file__).resolve().parent / 'adapters'
        if pkg_adapters not in candidate_dirs:
            candidate_dirs.append(pkg_adapters)

    sources = copy.deepcopy(catalog.load_sources())
    benchmarks = catalog.load_benchmarks()
    sources_dirty = False
    benchmarks_dirty = False
    registered = 0
    seen_keys: set[str] = set()

    for root_dir in candidate_dirs:
        if not root_dir.is_dir():
            continue
        # Canonical nested layout (<key>/benchmark.json + <key>/adapter.py) first,
        # then legacy flat layout (<key>_benchmark.json + <key>_adapter.py).
        discovered_pairs: list[tuple[str, Path, Path]] = []
        for card_path in sorted(root_dir.glob('*/benchmark.json')):
            stem = card_path.parent.name
            adapter_path = card_path.parent / 'adapter.py'
            if stem and adapter_path.is_file():
                discovered_pairs.append((stem, card_path, adapter_path))
        for card_path in sorted(root_dir.glob('*_benchmark.json')):
            stem = card_path.name[: -len('_benchmark.json')]
            adapter_path = root_dir / f'{stem}_adapter.py'
            if stem and adapter_path.is_file():
                discovered_pairs.append((stem, card_path, adapter_path))
        for stem, card_path, adapter_path in discovered_pairs:
            if not stem or stem in seen_keys:
                continue
            seen_keys.add(stem)
            try:
                card = json.loads(card_path.read_text(encoding='utf-8'))
            except Exception:
                continue
            if not isinstance(card, dict):
                continue

            bid = str(card.get('benchmark_id') or stem).strip()
            akey = str(card.get('adapter_key') or stem).strip()
            sid = str(card.get('source_id') or f'{akey}_leaderboard').strip()
            if bid and bid not in benchmarks:
                card.setdefault('benchmark_id', bid)
                card.setdefault('adapter_key', akey)
                card.setdefault('source_id', sid)
                card['needs_sync'] = True
                catalog.upsert_benchmark(card, commit=False)
                benchmarks_dirty = True
                registered += 1

            matched_src = None
            for src in sources:
                if not isinstance(src, dict):
                    continue
                if str(src.get('adapter_key') or '').strip() == akey or (sid and str(src.get('source_id') or '').strip() == sid):
                    matched_src = src
                    break

            if matched_src is None:
                sm = card.get('source_metadata') if isinstance(card.get('source_metadata'), dict) else {}
                links = card.get('links') if isinstance(card.get('links'), dict) else {}
                sd = card.get('source_data') if isinstance(card.get('source_data'), dict) else {}
                sd_urls = sd.get('url') if isinstance(sd.get('url'), list) else []
                url = str(links.get('leaderboard_url') or (sd_urls[0] if sd_urls else '') or '').strip()
                sources.append(
                    {
                        'source_id': sid,
                        'organization': str(sm.get('source_organization_name') or 'unspecified'),
                        'url': url,
                        'source_kind': 'leaderboard',
                        'status': 'active',
                        'adapter_key': akey,
                        'benchmark_id': bid,
                        'last_checked': str(card.get('last_checked') or ''),
                        'last_content_hash': str(card.get('last_content_hash') or ''),
                        'last_source_version': str(card.get('last_source_version') or ''),
                        'needs_sync': True,
                        'known_eval_urls': [url] if url else [],
                        'notes': f'Auto-registered from {card_path.name}',
                    }
                )
                sources_dirty = True
                registered += 1
            elif str(matched_src.get('status') or '').strip() == 'pending_review':
                matched_src['status'] = 'active'
                matched_src['needs_sync'] = True
                sources_dirty = True
                registered += 1

    if benchmarks_dirty:
        catalog.save_all()
    if sources_dirty:
        catalog.save_sources(sources)
    return registered


_TOKEN_GATED_BUILTIN_ENVS: dict[str, str] = {
    'paperswithcode': 'PAPERSWITHCODE_HF_TOKEN',
    'openeval': 'OPENEVAL_HF_TOKEN',
    'artificial_analysis': 'ARTIFICIAL_ANALYSIS_API_KEY',
}


def register_builtin_adapters(catalog: CatalogStore) -> int:
    """Register public runnable ``every_eval_ever`` adapters and clean legacy seed entries."""
    sources = catalog.load_sources()
    existing_keys = {str(s.get('adapter_key') or '').strip() for s in sources if isinstance(s, dict)}
    changed = 0

    for src in sources:
        if not isinstance(src, dict):
            continue
        sid = str(src.get('source_id') or '').strip()
        if sid in {'allenai_evals', 'eleutherai_lm_eval'} and src.get('status') == 'active' and not src.get('adapter_key'):
            src['status'] = 'discovery_only'
            changed += 1
        elif sid == 'stanford_crfm_helm' and src.get('status') == 'active' and src.get('adapter_key') == 'helm':
            src['status'] = 'paused'
            changed += 1

    for spec in BY_KEY.values():
        if not spec.runnable:
            continue
        req_env = _TOKEN_GATED_BUILTIN_ENVS.get(spec.key)
        if req_env and not os.environ.get(req_env):
            continue
        if spec.key in existing_keys:
            continue
        sources.append(
            {
                'source_id': f'{spec.key}_builtin',
                'organization': spec.key,
                'url': '',
                'source_kind': 'leaderboard',
                'status': 'active',
                'adapter_key': spec.key,
                'last_checked': '',
                'last_content_hash': '',
                'last_source_version': '',
                'needs_sync': True,
                'known_eval_urls': [],
                'notes': f'Built-in every_eval_ever adapter ({spec.key})',
            }
        )
        existing_keys.add(spec.key)
        changed += 1

    if changed:
        catalog.save_sources(sources)
    return changed


def _resolve_or_quarantine_full_record(
    raw_item: dict[str, Any],
    *,
    bid: str | None,
    src_bid: Any,
    default_bench_name: str,
    src_url: str,
    akey: str,
    eff_catalog: CatalogStore,
    resolver: ModelResolver,
    eff_store: StateStore,
) -> tuple[list[dict[str, Any]], int]:
    """Attempt to resolve an unknown-developer record via ``hydrate_thin_score``, or quarantine it."""
    mi = raw_item.get('model_info') or {}
    m_raw = str(mi.get('name') or mi.get('id') or '').strip()
    d_raw = mi.get('developer')
    if d_raw and str(d_raw).strip().lower() in {'unknown', 'invalid', 'unspecified', 'none', 'n/a'}:
        d_raw = None
    sm = raw_item.get('source_metadata') or {}
    el = raw_item.get('eval_library') or {}
    recovered: list[dict[str, Any]] = []
    quarantined = 0
    for er in raw_item.get('evaluation_results') or []:
        if not isinstance(er, dict):
            continue
        mc = er.get('metric_config') or {}
        sc = er.get('score_details') or {}
        thin_q = {
            'benchmark_id': bid or src_bid or str(er.get('evaluation_name') or default_bench_name),
            'evaluation_name': str(er.get('evaluation_name') or default_bench_name),
            'model_raw': m_raw,
            'developer_raw': d_raw,
            'score': sc.get('score'),
            'metric_id': str(mc.get('metric_id') or mc.get('metric_name') or 'score'),
            'metric_name': str(mc.get('metric_name') or mc.get('metric_id') or 'Score'),
            'harness': str(el.get('name') or 'unknown'),
            'retrieved_timestamp': raw_item.get('retrieved_timestamp'),
            'source_metadata_overrides': sm,
        }
        h_q = hydrate_thin_score(
            thin_q,
            catalog=eff_catalog,
            resolver=resolver,
            source_url=src_url,
            adapter_key=akey,
        )
        if h_q.hydrated and h_q.record is not None:
            recovered.append(h_q.record)
        elif h_q.quarantine_entry is not None:
            quarantine_score(eff_store, h_q.quarantine_entry)
            quarantined += 1
    return recovered, quarantined


def sync_sources(
    config: LeagentConfig | None = None,
    *,
    store: StateStore | None = None,
    catalog: CatalogStore | None = None,
    datastore: DatastoreSync | None = None,
    only_source: str | None = None,
    only_adapter: str | None = None,
    force: bool = False,
    publish: bool = True,
    strict_model_registry: bool = False,
    register_builtins: bool = False,
    local_adapters_dir: Path | None = None,
    fetcher: Callable[[str], bytes | str] | None = None,
    subproc_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> SyncRunReport:
    """Deterministically sync active sources/adapters with drop-guard, hydration, validation, and dedup."""
    cfg = config or LeagentConfig.from_env()
    eff_store = store or StateStore(cfg, require_auth=not cfg.dry_run)
    eff_store.init_repo_layout()
    eff_catalog = catalog or CatalogStore(eff_store)
    register_local_adapters(eff_catalog, local_adapters_dir=local_adapters_dir)
    if register_builtins:
        register_builtin_adapters(eff_catalog)
    eff_datastore = datastore or DatastoreSync(cfg)
    overlay = RegistryOverlay(eff_store)
    resolver = ModelResolver(eff_catalog)
    entity_registry = Registry(enabled=True, live=not cfg.dry_run)

    sources = copy.deepcopy(eff_catalog.load_sources())
    benchmarks = eff_catalog.load_benchmarks()

    # Build worklist from source_registry.json plus any standalone live benchmarks with adapter_key
    work_items: list[tuple[str, dict[str, Any], str | None, dict[str, Any] | None]] = []
    covered_bench_ids: set[str] = set()
    for src in sources:
        if not isinstance(src, dict):
            continue
        sid = str(src.get('source_id') or '').strip()
        akey = str(src.get('adapter_key') or '').strip()
        if only_source and sid != only_source:
            continue
        if only_adapter and akey != only_adapter:
            continue
        bid, bcard = _find_linked_benchmark(benchmarks, src)
        if bid:
            covered_bench_ids.add(bid)
        work_items.append(('source', src, bid, bcard))

    static_benchmarks_skipped = 0
    for bid, bcard in benchmarks.items():
        if bid in covered_bench_ids or not isinstance(bcard, dict):
            continue
        akey = str(bcard.get('adapter_key') or '').strip()
        sid = str(bcard.get('source_id') or bid).strip()
        if only_source and sid != only_source:
            continue
        if only_adapter and akey != only_adapter:
            continue
        if not akey and bcard.get('static') != 'paper':
            continue
        if bcard.get('static') == 'paper' and register_builtins and not only_source and not only_adapter:
            static_benchmarks_skipped += 1
            continue
        pseudo_src = {
            'source_id': sid,
            'adapter_key': akey or None,
            'benchmark_id': bid,
            'status': 'static' if bcard.get('static') == 'paper' else 'active',
            'url': (bcard.get('links') or {}).get('leaderboard_url') or '',
            'last_content_hash': bcard.get('last_content_hash', ''),
            'pending_content_hash': bcard.get('pending_content_hash', ''),
            'last_source_version': bcard.get('last_source_version', ''),
            'pending_source_version': bcard.get('pending_source_version', ''),
            'needs_sync': bool(bcard.get('needs_sync', False)),
            'last_row_count': bcard.get('last_row_count'),
        }
        work_items.append(('benchmark', pseudo_src, bid, bcard))

    dedup_doc = eff_store.read_json(_DEDUP_LEDGER_PATH, default={'version': 1, 'hashes': []})
    if not isinstance(dedup_doc, dict):
        dedup_doc = {'version': 1, 'hashes': []}
    known_hashes: set[str] = set(str(h) for h in (dedup_doc.get('hashes') or []) if h)

    report = SyncRunReport(
        total_sources=len(work_items),
        skipped=static_benchmarks_skipped,
        static_benchmarks_skipped=static_benchmarks_skipped,
    )
    runner_fn = subproc_runner or subprocess.run
    sources_dirty = False
    benchmarks_dirty = False
    models_dirty = False
    ledger_dirty = False
    known_models = eff_catalog.load_models()
    now_iso = _now_iso()

    for item_kind, src, bid, bcard in work_items:
        sid = str(src.get('source_id') or bid or 'unknown').strip()
        akey = str(src.get('adapter_key') or '').strip()
        src_status = str(src.get('status') or 'active').strip()

        # 1. Strictly skip static="paper" and non-active statuses (including pending_review)
        if (bcard and bcard.get('static') == 'paper') or src.get('source_kind') == 'paper' or src_status == 'static':
            report.skipped += 1
            report.outcomes.append(
                SyncOutcome(source_id=sid, adapter_key=akey, status='skipped_static')
            )
            continue

        if src_status != 'active':
            report.skipped += 1
            report.outcomes.append(
                SyncOutcome(
                    source_id=sid,
                    adapter_key=akey,
                    status='skipped_inactive',
                    error=f'status={src_status}',
                )
            )
            continue

        if not akey:
            report.skipped += 1
            report.outcomes.append(
                SyncOutcome(
                    source_id=sid,
                    adapter_key='',
                    status='skipped_unmapped',
                    error='no adapter_key configured',
                )
            )
            continue

        # 2. Resolve adapter target
        target = resolve_adapter_target(
            akey,
            eff_store,
            source_status=src_status,
            local_adapters_dir=local_adapters_dir,
        )
        if target is None or not target.runnable:
            reason = (
                target.skip_reason
                if target is not None and target.skip_reason
                else f'unmapped or unrunnable adapter_key={akey!r}'
            )
            report.skipped += 1
            report.outcomes.append(
                SyncOutcome(
                    source_id=sid,
                    adapter_key=akey,
                    status='skipped_unmapped',
                    error=reason,
                )
            )
            continue

        # 3. Unchanged check unless force=True or needs_sync=True
        last_ver = str(src.get('last_source_version') or (bcard or {}).get('last_source_version') or '').strip()
        last_hash = str(src.get('last_content_hash') or (bcard or {}).get('last_content_hash') or '').strip()
        needs_sync = bool(src.get('needs_sync') or (bcard or {}).get('needs_sync'))
        probed_ver = probe_adapter_source_version(target, subproc_runner=subproc_runner)
        probed_hash = ''

        if not force and not needs_sync:
            if probed_ver is not None and last_ver and probed_ver == last_ver:
                report.skipped += 1
                report.outcomes.append(
                    SyncOutcome(source_id=sid, adapter_key=akey, status='skipped_unchanged')
                )
                continue
            src_url = str(src.get('url') or '').strip()
            if probed_ver is None and last_hash and src_url and (fetcher is not None or src_url.startswith(('http://', 'https://'))):
                try:
                    probed_hash = _fetch_content_hash(src_url, fetcher=fetcher)
                except Exception:
                    probed_hash = ''
                if probed_hash and probed_hash == last_hash:
                    report.skipped += 1
                    report.outcomes.append(
                        SyncOutcome(source_id=sid, adapter_key=akey, status='skipped_unchanged')
                    )
                    continue

        # 4. Run adapter subprocess inside isolated TemporaryDirectory
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_root = tmp_path / 'data'
            data_root.mkdir(parents=True, exist_ok=True)
            argv = target.build_run_argv(data_root)
            env = sanitized_subprocess_env()

            try:
                proc = runner_fn(
                    argv,
                    capture_output=True,
                    text=True,
                    encoding='utf-8',
                    errors='replace',
                    env=env,
                    timeout=target.timeout_seconds,
                    check=False,
                )
            except Exception as exc:
                err_msg = f'{sid}: adapter subprocess error: {exc}'
                report.failed += 1
                report.errors.append(err_msg)
                report.outcomes.append(
                    SyncOutcome(source_id=sid, adapter_key=akey, status='failed', error=err_msg)
                )
                continue

            partial_exit_note = ''
            if getattr(proc, 'returncode', 1) != 0:
                tail = ((proc.stderr or '') + '\n' + (proc.stdout or '')).strip()[-500:]
                if not any(data_root.rglob('*.json')):
                    err_msg = f'{sid}: adapter exited with code {proc.returncode}: {tail}'
                    report.failed += 1
                    report.errors.append(err_msg)
                    report.outcomes.append(
                        SyncOutcome(source_id=sid, adapter_key=akey, status='failed', error=err_msg)
                    )
                    continue
                partial_exit_note = f'partial_exit_code_{proc.returncode}: {tail}'

            # Glob ONLY (tmp_path / 'data').rglob('*.json') — never adapter_reports/
            json_files = sorted(data_root.rglob('*.json'))
            raw_items: list[tuple[Path, dict[str, Any]]] = []
            parse_error = ''
            for jf in json_files:
                try:
                    parsed = json.loads(jf.read_text(encoding='utf-8'))
                except Exception as exc:
                    parse_error = f'{sid}: invalid JSON in {jf.name}: {exc}'
                    break
                for item in extract_record_list(parsed):
                    raw_items.append((jf, item))

            if parse_error:
                report.failed += 1
                report.errors.append(parse_error)
                report.outcomes.append(
                    SyncOutcome(source_id=sid, adapter_key=akey, status='failed', error=parse_error)
                )
                continue

            new_count = len(raw_items)

            # Empty-output guard
            if new_count == 0:
                err_msg = f'{sid}: adapter produced 0 records (empty-output guard)'
                report.failed += 1
                report.errors.append(err_msg)
                report.outcomes.append(
                    SyncOutcome(source_id=sid, adapter_key=akey, status='failed', error=err_msg)
                )
                continue

            # < 50% row-count drop-guard
            prev_count = int((bcard or {}).get('last_row_count') or src.get('last_row_count') or 0)
            if prev_count > 0 and new_count < 0.5 * prev_count and not force:
                err_msg = (
                    f'{sid}: row count dropped from {prev_count} to {new_count} '
                    f'(< 50% drop-guard)'
                )
                eff_store.append_jsonl(
                    _TICKETS_PATH,
                    [
                        {
                            'ticket_id': f'drop_guard_{sid}_{int(time.time())}',
                            'kind': 'row_count_drop_guard',
                            'source_id': sid,
                            'adapter_key': akey,
                            'prev_row_count': prev_count,
                            'new_row_count': new_count,
                            'created_at': now_iso,
                            'message': err_msg,
                        }
                    ],
                    commit_message=f'Log drop-guard ticket for {sid}',
                )
                report.blocked_drop_guard += 1
                report.errors.append(err_msg)
                report.outcomes.append(
                    SyncOutcome(
                        source_id=sid,
                        adapter_key=akey,
                        status='blocked_drop_guard',
                        records_emitted=new_count,
                        error=err_msg,
                    )
                )
                continue

            # Hydrate / normalize / quarantine / deduplicate / validate
            valid_files: list[tuple[str, Path]] = []
            new_hashes: list[str] = []
            batch_hashes: set[str] = set()
            failed_validation = 0
            quarantined_count = 0
            skipped_duplicate = 0
            item_errors: list[str] = []
            src_url = str(src.get('url') or '').strip()
            default_bench_name = str(
                (bcard or {}).get('evaluation_name')
                or (bcard or {}).get('benchmark_id')
                or src.get('benchmark_id')
                or akey
            ).strip()

            for jf, raw_item in raw_items:
                is_full_eee = (
                    isinstance(raw_item, dict)
                    and 'evaluation_results' in raw_item
                    and 'model_info' in raw_item
                )

                rec: dict[str, Any] | None = None
                if not is_full_eee:
                    thin = copy.deepcopy(raw_item)
                    if not thin.get('benchmark_id') and not thin.get('evaluation_name'):
                        thin['benchmark_id'] = bid or src.get('benchmark_id') or default_bench_name
                        thin['evaluation_name'] = default_bench_name
                    h_res = hydrate_thin_score(
                        thin,
                        catalog=eff_catalog,
                        resolver=resolver,
                        source_url=src_url,
                        adapter_key=akey,
                    )
                    if not h_res.hydrated or h_res.record is None:
                        if h_res.quarantine_entry is not None:
                            quarantine_score(eff_store, h_res.quarantine_entry)
                            quarantined_count += 1
                        else:
                            failed_validation += 1
                            item_errors.append(f'{sid}: hydration failed ({h_res.reason})')
                        continue
                    rec = h_res.record
                else:
                    if strict_model_registry:
                        mi = raw_item.get('model_info') or {}
                        m_raw = str(mi.get('id') or mi.get('name') or '').strip()
                        d_raw = mi.get('developer')
                        m_res = resolver.resolve(m_raw, str(d_raw) if d_raw else None)
                        if not m_res.resolved:
                            _, q_added = _resolve_or_quarantine_full_record(
                                raw_item,
                                bid=bid,
                                src_bid=src.get('benchmark_id'),
                                default_bench_name=default_bench_name,
                                src_url=src_url,
                                akey=akey,
                                eff_catalog=eff_catalog,
                                resolver=resolver,
                                eff_store=eff_store,
                            )
                            quarantined_count += q_added
                            continue

                    rec = normalize_extracted_record(
                        raw_item,
                        source_url=src_url,
                        item_meta={'benchmark_name': default_bench_name},
                    )
                    canonicalize_with_entity_registry(rec, registry=entity_registry)

                rec_fp = _record_fingerprint(rec)
                if rec_fp in known_hashes or rec_fp in batch_hashes:
                    skipped_duplicate += 1
                    continue
                batch_hashes.add(rec_fp)

                # Normalize path without data/data/ duplication and stage at canonical UUID path
                _ = _normalize_output_rel_path(jf, data_root)
                bad_bnames = [
                    validate_benchmark_name(er.get('evaluation_name'))
                    for er in (rec.get('evaluation_results') or [])
                    if isinstance(er, dict) and validate_benchmark_name(er.get('evaluation_name'))
                ]
                if bad_bnames:
                    failed_validation += 1
                    item_errors.append(f'{sid}: invalid_benchmark_name: {bad_bnames[0]}')
                    continue

                repo_path, path_err = stage_path_for_record(
                    rec,
                    default_collection=default_bench_name or akey,
                )
                if path_err:
                    failed_validation += 1
                    item_errors.append(f'{sid}[{repo_path}]: {path_err}')
                    continue
                try:
                    staged_path = eff_datastore.stage_record(repo_path, rec)
                except (ValueError, OSError) as exc:
                    failed_validation += 1
                    item_errors.append(f'{sid}[{repo_path[:80]}]: stage_error: {exc}')
                    continue
                vrep = validate_aggregate(
                    staged_path,
                    repo_path=repo_path,
                    available_files={repo_path},
                    run_semantic_checks=True,
                    registry_check=True,
                    registry_overlay=overlay,
                    stage_unknown_registry=False,
                )
                if path_err or not vrep.valid:
                    staged_path.unlink(missing_ok=True)
                    err_txt = path_err or '; '.join(
                        f"{e.get('loc', '')}: {e.get('msg', '')}".strip(': ')
                        for e in vrep.errors[:3]
                    )
                    if 'model developer must be known' in err_txt.lower():
                        rec_list, q_added = _resolve_or_quarantine_full_record(
                            raw_item,
                            bid=bid,
                            src_bid=src.get('benchmark_id'),
                            default_bench_name=default_bench_name,
                            src_url=src_url,
                            akey=akey,
                            eff_catalog=eff_catalog,
                            resolver=resolver,
                            eff_store=eff_store,
                        )
                        if rec_list:
                            for rec_fixed in rec_list:
                                fp_fixed = _record_fingerprint(rec_fixed)
                                if fp_fixed in known_hashes or fp_fixed in batch_hashes:
                                    skipped_duplicate += 1
                                    continue
                                batch_hashes.add(fp_fixed)
                                rp_fixed, pe_fixed = stage_path_for_record(
                                    rec_fixed,
                                    default_collection=default_bench_name or akey,
                                )
                                if pe_fixed:
                                    failed_validation += 1
                                    item_errors.append(f'{sid}[{rp_fixed}]: {pe_fixed}')
                                    continue
                                try:
                                    sp_fixed = eff_datastore.stage_record(rp_fixed, rec_fixed)
                                except (ValueError, OSError) as exc:
                                    failed_validation += 1
                                    item_errors.append(f'{sid}[{rp_fixed[:80]}]: stage_error: {exc}')
                                    continue
                                vr_fixed = validate_aggregate(
                                    sp_fixed,
                                    repo_path=rp_fixed,
                                    available_files={rp_fixed},
                                    run_semantic_checks=True,
                                    registry_check=True,
                                    registry_overlay=overlay,
                                    stage_unknown_registry=False,
                                )
                                if not pe_fixed and vr_fixed.valid:
                                    valid_files.append((rp_fixed, sp_fixed))
                                    new_hashes.append(fp_fixed)
                                else:
                                    sp_fixed.unlink(missing_ok=True)
                                    failed_validation += 1
                                    item_errors.append(f'{sid}[{rp_fixed}]: {pe_fixed or vr_fixed.errors[:1]}')
                            quarantined_count += q_added
                            continue
                        if q_added > 0:
                            quarantined_count += q_added
                            continue
                    failed_validation += 1
                    item_errors.append(f'{sid}[{repo_path}]: {err_txt}')
                    continue

                valid_files.append((repo_path, staged_path))
                new_hashes.append(rec_fp)
                mi = rec.get('model_info')
                if isinstance(mi, dict):
                    mid = str(mi.get('id') or '').strip()
                    mname = str(mi.get('name') or mid).strip()
                    mdev = str(mi.get('developer') or '').strip()
                    if mid and mdev and mid not in known_models:
                        mdetails = mi.get('additional_details') if isinstance(mi.get('additional_details'), dict) else {}
                        mcard = {
                            'id': mid,
                            'name': mname,
                            'developer': mdev,
                            'aliases': [mname] if mname and mname != mid else [],
                            'additional_details': {
                                'deployment_type': str(mdetails.get('deployment_type') or 'unknown'),
                                'model_availability': str(mdetails.get('model_availability') or 'unknown'),
                            },
                        }
                        eff_catalog.upsert_model(mcard, commit=False)
                        known_models[mid] = mcard
                        models_dirty = True

            if failed_validation > 0:
                err_msg = '; '.join(item_errors[:3]) or f'{sid}: validation failed for {failed_validation} record(s)'
                report.failed += 1
                report.quarantined_records += quarantined_count
                report.errors.append(err_msg)
                report.outcomes.append(
                    SyncOutcome(
                        source_id=sid,
                        adapter_key=akey,
                        status='failed',
                        records_emitted=new_count,
                        valid_count=len(valid_files),
                        failed_validation=failed_validation,
                        quarantined_count=quarantined_count,
                        skipped_duplicate=skipped_duplicate,
                        error=err_msg,
                    )
                )
                continue

            published_count = 0
            if publish and not cfg.dry_run and valid_files:
                try:
                    published_count = eff_datastore.publish_records(
                        valid_files,
                        commit_message=f'Sync {sid} ({akey}): {len(valid_files)} record(s)',
                    )
                except Exception as exc:
                    err_msg = f'{sid}: datastore publish failed: {exc}'
                    report.failed += 1
                    report.quarantined_records += quarantined_count
                    report.errors.append(err_msg)
                    report.outcomes.append(
                        SyncOutcome(
                            source_id=sid,
                            adapter_key=akey,
                            status='failed',
                            records_emitted=new_count,
                            valid_count=len(valid_files),
                            quarantined_count=quarantined_count,
                            skipped_duplicate=skipped_duplicate,
                            error=err_msg,
                        )
                    )
                    continue

            if new_hashes and not cfg.dry_run and (not publish or published_count > 0):
                known_hashes.update(new_hashes)
                ledger_dirty = True

            # Advance hashes/counts ONLY on clean success
            next_hash = str(src.get('pending_content_hash') or probed_hash or src.get('last_content_hash') or '')
            next_ver = str(src.get('pending_source_version') or probed_ver or src.get('last_source_version') or '')

            if item_kind == 'source':
                src['last_synced'] = now_iso
                src['last_row_count'] = new_count
                src['last_content_hash'] = next_hash
                src['last_source_version'] = next_ver
                src['pending_content_hash'] = ''
                src['pending_source_version'] = ''
                src['needs_sync'] = False
                sources_dirty = True

            if bcard is not None:
                bcard['last_synced'] = now_iso
                bcard['last_row_count'] = new_count
                bcard['last_content_hash'] = next_hash or str(bcard.get('last_content_hash') or '')
                bcard['last_source_version'] = next_ver or str(bcard.get('last_source_version') or '')
                bcard['pending_content_hash'] = ''
                bcard['pending_source_version'] = ''
                bcard['needs_sync'] = False
                eff_catalog.upsert_benchmark(bcard, commit=False)
                benchmarks_dirty = True

            report.synced += 1
            report.published_records += published_count
            report.quarantined_records += quarantined_count
            report.outcomes.append(
                SyncOutcome(
                    source_id=sid,
                    adapter_key=akey,
                    status='synced_partial' if partial_exit_note else 'synced',
                    records_emitted=new_count,
                    valid_count=len(valid_files),
                    quarantined_count=quarantined_count,
                    published_count=published_count,
                    skipped_duplicate=skipped_duplicate,
                    error=partial_exit_note,
                )
            )

    if ledger_dirty:
        dedup_doc['hashes'] = sorted(known_hashes)
        eff_store.write_json(
            _DEDUP_LEDGER_PATH,
            dedup_doc,
            commit_message=f'Update dedup ledger ({len(known_hashes)} hashes)',
        )
    if sources_dirty:
        eff_catalog.save_sources(sources)
    if benchmarks_dirty or models_dirty:
        eff_catalog.save_all()

    return report
