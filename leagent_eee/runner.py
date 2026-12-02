"""Orchestrator for leagent_eee: explore, build adapters, scrape only if needed, validate & commit."""

from __future__ import annotations

import argparse
import json
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from every_eval_ever.validator.validation_core import validate_aggregate
from leagent_eee.adapters_gen.builder import (
    build_and_save_adapter,
    find_matching_adapter,
    run_saved_adapter,
)
from leagent_eee.audit.adapter_auditor import audit_adapter_catalog
from leagent_eee.config import LeagentConfig
from leagent_eee.extract import (
    extract_record_list,
    normalize_extracted_record,
    probe_source_url,
    stage_path_for_record,
    structured_json_to_eee_records,
    tables_to_eee_records,
    walk_csv_text,
)
from leagent_eee.extract.source_probe import parse_structured_json_records
from leagent_eee.models import (
    ModelBackend,
    build_default_harness_context,
    get_backend,
)
from leagent_eee.registry.overlay import RegistryOverlay
from leagent_eee.registry.source_registry import ExploreResult, SourceRegistry
from leagent_eee.search.web_search import (
    SearchCandidate,
    check_due_potential_sources,
    discover_candidates,
    search_arxiv,
    search_hf_hub,
)
from leagent_eee.state.hf_sync import DatastoreSync, StateStore


@dataclass
class RunSummary:
    run_date: str
    started_at: str
    finished_at: str
    dry_run: bool
    state_repo_id: str
    datastore_repo_id: str
    mode: str = 'daily'
    adapters_total: int = 0
    adapters_runnable: int = 0
    registry_checked: int = 0
    registry_unchanged: int = 0
    registry_changed: int = 0
    discovered_accepted: int = 0
    discovered_rejected: int = 0
    watched_sources_checked: int = 0
    watched_sources_changed: int = 0
    adapters_built: int = 0
    acquired_records: int = 0
    published_records: int = 0
    blocked_records: int = 0
    errors: list[str] = field(default_factory=list)


def _resolve_backend(
    cfg: LeagentConfig,
    backend_name: str,
    backend: ModelBackend | None,
) -> ModelBackend | None:
    if backend is not None:
        return backend
    if cfg.dry_run:
        return None
    if backend_name == 'gemini' and cfg.gemini_api_key:
        return get_backend('gemini', cfg)
    if backend_name in {'hf_zerogpu', 'inkling'}:
        return get_backend('hf_zerogpu', cfg)
    return None


def _stage_and_validate_records(
    records: list[dict[str, Any]],
    *,
    datastore: DatastoreSync,
    store: StateStore,
    overlay: RegistryOverlay,
    run_date: str,
    default_collection: str,
    errors: list[str],
) -> tuple[list[tuple[str, Path]], int, int]:
    staged: list[tuple[str, Path]] = []
    for idx, rec in enumerate(records):
        rel_path, path_err = stage_path_for_record(
            rec,
            default_collection=default_collection,
        )
        if path_err:
            errors.append(f'path_error[{idx}]: {path_err}')
        local_path = datastore.stage_record(rel_path, rec)
        staged.append((rel_path, local_path))

    valid_files: list[tuple[str, Path]] = []
    blocked_count = 0
    available_files = frozenset(rel for rel, _ in staged)
    for rel_path, local_path in staged:
        report = validate_aggregate(
            local_path,
            repo_path=rel_path,
            available_files=available_files,
            run_semantic_checks=True,
            registry_check=True,
            registry_overlay=overlay,
            stage_unknown_registry=True,
        )
        store.write_json(
            f'runs/{run_date}/validation_reports/{local_path.stem}.json',
            {
                'repo_path': rel_path,
                'valid': report.valid,
                'file_type': report.file_type,
                'errors': report.errors,
                'warnings': report.warnings,
            },
            commit_message=f'Record validation report for {rel_path}',
        )
        if report.valid:
            valid_files.append((rel_path, local_path))
        else:
            blocked_count += 1
            errors.append(
                f'validation_blocked[{rel_path}]: {len(report.errors)} error(s)'
            )
    return valid_files, len(staged), blocked_count


def _acquire_item_records(
    item: dict[str, Any],
    *,
    store: StateStore,
    overlay: RegistryOverlay,
    active_backend: ModelBackend | None,
    harness: Any,
    retrieved_ts: str,
    url_fetcher: Callable[[str], str] | None,
    build_adapters: bool,
    errors: list[str],
) -> tuple[list[dict[str, Any]], int]:
    """Acquire EEE records from an item: saved adapter -> structured probe -> AI adapter/extract."""
    source_url = str(item.get('url') or '').strip()
    source_kind = str(item.get('source_kind') or 'unstructured')
    default_bench = str(item.get('benchmark_name') or item.get('title') or 'leagent_eee')
    org_name = str(item.get('organization') or item.get('source_organization_name') or 'unspecified')
    adapters_built = 0

    # 1. Inline CSV text (already fetched or provided directly)
    if source_kind == 'structured' and 'csv_text' in item:
        tables = walk_csv_text(item['csv_text'], backend=active_backend)
        return (
            tables_to_eee_records(
                tables,
                source_url=source_url,
                item_meta=item,
                retrieved_timestamp=retrieved_ts,
                schema_version=harness.schema_version,
            ),
            adapters_built,
        )

    # 2. Reuse saved adapter if one matches this URL
    if source_url:
        matched = find_matching_adapter(store, source_url=source_url)
        if matched and matched[0] == 'saved':
            with tempfile.TemporaryDirectory() as tmp:
                raw_recs, run_err = run_saved_adapter(
                    store, matched[1], output_dir=Path(tmp)
                )
            if raw_recs and not run_err:
                return (
                    [
                        normalize_extracted_record(
                            r,
                            source_url=source_url,
                            item_meta=item,
                            retrieved_timestamp=retrieved_ts,
                            schema_version=harness.schema_version,
                        )
                        for r in raw_recs
                    ],
                    adapters_built,
                )

    # 3. Probe URL for structured data first (CSV/TSV/JSON/JSONL/Google Sheet/linked data)
    probed_text = str(item.get('snippet') or item.get('title') or source_url)
    if source_url and (url_fetcher is not None or source_url.startswith(('http://', 'https://'))):
        try:
            probed = probe_source_url(source_url, fetcher=url_fetcher)
            if probed.kind in {'csv', 'tsv'}:
                delim = '\t' if probed.kind == 'tsv' else ','
                tables = walk_csv_text(probed.content, delimiter=delim, backend=active_backend)
                recs = tables_to_eee_records(
                    tables,
                    source_url=probed.resolved_url,
                    item_meta=item,
                    retrieved_timestamp=retrieved_ts,
                    schema_version=harness.schema_version,
                )
                if recs:
                    return (recs, adapters_built)
            elif probed.kind in {'json', 'jsonl'}:
                raw_rows = parse_structured_json_records(probed.content)
                recs = structured_json_to_eee_records(
                    raw_rows,
                    source_url=probed.resolved_url,
                    item_meta=item,
                    retrieved_timestamp=retrieved_ts,
                    schema_version=harness.schema_version,
                )
                if recs:
                    return (recs, adapters_built)
            if probed.content.strip():
                probed_text = probed.content[:8000]
        except Exception as exc:
            if not item.get('snippet'):
                errors.append(f'probe_error[{source_url}]: {exc}')

    # 4. Build & save reusable adapter (or scrape/extract via AI only if needed)
    if active_backend is not None:
        if build_adapters and source_url:
            build_res = build_and_save_adapter(
                store,
                source_url=source_url,
                source_content=probed_text,
                benchmark_name=default_bench,
                organization=org_name,
                backend=active_backend,
                overlay=overlay,
            )
            if build_res.success and build_res.produced_records:
                adapters_built += 1
                SourceRegistry(store).mark_done(
                    source_url, adapter_key=build_res.adapter_key, status='done'
                )
                return ([rec for _, rec in build_res.produced_records], adapters_built)

        resp = active_backend.extract_to_schema(
            probed_text,
            source_url=source_url,
            harness=harness,
            is_new_unstructured=True,
        )
        raw_records = extract_record_list(resp.parsed)
        return (
            [
                normalize_extracted_record(
                    r,
                    source_url=source_url,
                    item_meta=item,
                    retrieved_timestamp=retrieved_ts,
                    schema_version=harness.schema_version,
                )
                for r in raw_records
            ],
            adapters_built,
        )

    return ([], adapters_built)


def _rewrite_queue_status(
    store: StateStore,
    rel_path: str,
    processed_urls: set[str],
) -> None:
    rows = store.read_jsonl(rel_path)
    if not rows or not processed_urls:
        return
    changed = False
    for row in rows:
        url = str(row.get('url') or '').strip()
        if url in processed_urls and row.get('status') != 'done':
            row['status'] = 'done'
            changed = True
    if changed:
        content = '\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n'
        store.write_text(
            rel_path,
            content,
            commit_message=f'Mark {len(processed_urls)} item(s) done in {rel_path}',
        )


def run_explore_workflow(
    config: LeagentConfig | None = None,
    *,
    target_orgs: list[str] | None = None,
    target_sources: list[str] | None = None,
    include_done: bool = False,
    live_search: bool = False,
    candidates: list[SearchCandidate] | None = None,
    backend: ModelBackend | None = None,
    url_fetcher: Callable[[str], str] | None = None,
    now: datetime | None = None,
) -> ExploreResult:
    """Explore targeted orgs/sources (cheap hash/presence check first) and push potential sites to HF."""
    cfg = config or LeagentConfig.from_env()
    store = StateStore(cfg)
    store.init_repo_layout()
    registry = SourceRegistry(store)
    explore_res = registry.recheck_and_explore(
        target_orgs=target_orgs,
        target_sources=target_sources,
        include_done=include_done,
        fetcher=url_fetcher,
        now=now,
    )

    all_candidates = list(candidates or [])
    if live_search and not cfg.dry_run:
        try:
            all_candidates.extend(search_arxiv('LLM benchmark evaluation', max_results=10))
        except Exception as exc:
            explore_res.errors.append(f'arxiv_search: {exc}')
        try:
            all_candidates.extend(search_hf_hub('benchmark', max_results=10))
        except Exception as exc:
            explore_res.errors.append(f'hf_search: {exc}')

    if all_candidates:
        accepted, _ = discover_candidates(store, all_candidates, backend=backend)
        explore_res.new_potential_urls.extend(r.url for r in accepted)

    return explore_res


def run_specific_link(
    url: str,
    config: LeagentConfig | None = None,
    *,
    organization: str = 'unspecified',
    benchmark_name: str = '',
    backend_name: str = 'gemini',
    backend: ModelBackend | None = None,
    build_adapter: bool = False,
    save_to_registry: bool = False,
    url_fetcher: Callable[[str], str] | None = None,
    now: datetime | None = None,
) -> RunSummary:
    """Run acquisition on a single link: structured-first -> saved/built adapter -> AI only if needed."""
    cfg = config or LeagentConfig.from_env()
    current_now = now or datetime.now(timezone.utc)
    if current_now.tzinfo is None:
        current_now = current_now.replace(tzinfo=timezone.utc)
    run_date = current_now.strftime('%Y-%m-%d')
    started_at = current_now.isoformat()
    errors: list[str] = []

    store = StateStore(cfg)
    store.init_repo_layout()
    datastore = DatastoreSync(cfg)
    overlay = RegistryOverlay(store)
    if save_to_registry:
        SourceRegistry(store).upsert_source(
            url=url,
            organization=organization,
            notes=f'Added via run_specific_link ({benchmark_name or "auto"})',
        )

    active_backend = _resolve_backend(cfg, backend_name, backend)
    harness = build_default_harness_context(
        state_repo_id=cfg.state_repo_id,
        datastore_repo_id=cfg.datastore_repo_id,
    )
    item = {
        'url': url.strip(),
        'organization': organization,
        'benchmark_name': benchmark_name,
        'source_kind': 'unstructured',
    }
    records, built_count = _acquire_item_records(
        item,
        store=store,
        overlay=overlay,
        active_backend=active_backend,
        harness=harness,
        retrieved_ts=str(int(current_now.timestamp())),
        url_fetcher=url_fetcher,
        build_adapters=build_adapter,
        errors=errors,
    )
    valid_files, acq_count, blocked_count = _stage_and_validate_records(
        records,
        datastore=datastore,
        store=store,
        overlay=overlay,
        run_date=run_date,
        default_collection=benchmark_name or 'leagent_eee',
        errors=errors,
    )
    published_count = (
        datastore.publish_records(
            valid_files,
            commit_message=f'leagent_eee link run {run_date}: {len(valid_files)} record(s)',
        )
        if valid_files
        else 0
    )
    return RunSummary(
        run_date=run_date,
        started_at=started_at,
        finished_at=datetime.now(timezone.utc).isoformat(),
        dry_run=cfg.dry_run,
        state_repo_id=cfg.state_repo_id,
        datastore_repo_id=cfg.datastore_repo_id,
        mode='run-link',
        adapters_built=built_count,
        acquired_records=acq_count,
        published_records=published_count,
        blocked_records=blocked_count,
        errors=errors,
    )


def ingest_sheet(
    sheet_url_or_path: str,
    config: LeagentConfig | None = None,
    *,
    organization: str = 'unspecified',
    benchmark_name: str = '',
    save_to_registry: bool = True,
    backend: ModelBackend | None = None,
    url_fetcher: Callable[[str], str] | None = None,
    now: datetime | None = None,
) -> RunSummary:
    """Ingest a Google Sheet / CSV / TSV URL or local file, validate EEE records, and save to registry."""
    cfg = config or LeagentConfig.from_env()
    current_now = now or datetime.now(timezone.utc)
    if current_now.tzinfo is None:
        current_now = current_now.replace(tzinfo=timezone.utc)
    run_date = current_now.strftime('%Y-%m-%d')
    started_at = current_now.isoformat()
    errors: list[str] = []

    store = StateStore(cfg)
    store.init_repo_layout()
    datastore = DatastoreSync(cfg)
    overlay = RegistryOverlay(store)
    harness = build_default_harness_context(
        state_repo_id=cfg.state_repo_id,
        datastore_repo_id=cfg.datastore_repo_id,
    )

    target = sheet_url_or_path.strip()
    local_file = Path(target)
    source_url = ''
    csv_text = ''
    delim = '\t' if target.lower().endswith('.tsv') else ','

    if local_file.exists() and local_file.is_file():
        csv_text = local_file.read_text(encoding='utf-8')
        source_url = ''
    else:
        source_url = target
        if save_to_registry:
            SourceRegistry(store).upsert_source(
                url=target,
                organization=organization,
                source_kind='sheet',
                notes=f'Sheet input ({benchmark_name or "auto"})',
            )
        try:
            probed = probe_source_url(target, fetcher=url_fetcher, follow_structured_links=False)
            csv_text = probed.content
            if probed.kind == 'tsv':
                delim = '\t'
        except Exception as exc:
            errors.append(f'sheet_fetch_error: {exc}')

    records: list[dict[str, Any]] = []
    if csv_text.strip():
        tables = walk_csv_text(csv_text, delimiter=delim, backend=backend)
        records = tables_to_eee_records(
            tables,
            source_url=source_url,
            item_meta={
                'benchmark_name': benchmark_name,
                'source_organization_name': organization,
            },
            retrieved_timestamp=str(int(current_now.timestamp())),
            schema_version=harness.schema_version,
        )

    valid_files, acq_count, blocked_count = _stage_and_validate_records(
        records,
        datastore=datastore,
        store=store,
        overlay=overlay,
        run_date=run_date,
        default_collection=benchmark_name or 'sheet_ingest',
        errors=errors,
    )
    published_count = (
        datastore.publish_records(
            valid_files,
            commit_message=f'leagent_eee sheet ingest {run_date}: {len(valid_files)} record(s)',
        )
        if valid_files
        else 0
    )
    return RunSummary(
        run_date=run_date,
        started_at=started_at,
        finished_at=datetime.now(timezone.utc).isoformat(),
        dry_run=cfg.dry_run,
        state_repo_id=cfg.state_repo_id,
        datastore_repo_id=cfg.datastore_repo_id,
        mode='ingest-sheet',
        acquired_records=acq_count,
        published_records=published_count,
        blocked_records=blocked_count,
        errors=errors,
    )


def run_daily_pipeline(
    config: LeagentConfig | None = None,
    *,
    mode: str = 'daily',
    backend_name: str = 'gemini',
    backend: ModelBackend | None = None,
    candidates: list[SearchCandidate] | None = None,
    probe_adapters: bool = False,
    now: datetime | None = None,
    url_fetcher: Callable[[str], str] | None = None,
    check_watchlist: bool = True,
    target_orgs: list[str] | None = None,
    target_sources: list[str] | None = None,
    include_done: bool = False,
    build_adapters: bool = False,
    live_search: bool = False,
) -> RunSummary:
    """Execute the leagent_eee pipeline: Sync -> Audit -> Explore -> Acquire -> Validate & Commit."""
    cfg = config or LeagentConfig.from_env()
    current_now = now or datetime.now(timezone.utc)
    if current_now.tzinfo is None:
        current_now = current_now.replace(tzinfo=timezone.utc)
    run_date = current_now.strftime('%Y-%m-%d')
    started_at = current_now.isoformat()
    errors: list[str] = []

    # Stage 1: Sync
    store = StateStore(cfg)
    store.init_repo_layout()
    datastore = DatastoreSync(cfg)

    # Stage 2: Audit
    audit_report = audit_adapter_catalog(
        probe_source_version=probe_adapters and not cfg.dry_run,
        state_store=store,
    )

    active_backend = _resolve_backend(cfg, backend_name, backend)

    # Stage 3: Explore (targeted orgs/sources with cheap presence recheck + optional search)
    registry_checked = 0
    registry_unchanged = 0
    registry_changed = 0
    accepted_count = 0
    rejected_count = 0

    if mode in {'daily', 'explore'}:
        if target_orgs or target_sources or not cfg.dry_run or url_fetcher is not None:
            exp_res = SourceRegistry(store).recheck_and_explore(
                target_orgs=target_orgs,
                target_sources=target_sources,
                include_done=include_done,
                fetcher=url_fetcher,
                now=current_now,
            )
            registry_checked = exp_res.checked
            registry_unchanged = exp_res.unchanged
            registry_changed = exp_res.changed
            errors.extend(exp_res.errors)

        all_candidates = list(candidates or [])
        if live_search and not cfg.dry_run:
            try:
                all_candidates.extend(search_arxiv('LLM benchmark evaluation', max_results=10))
            except Exception as exc:
                errors.append(f'arxiv_search: {exc}')
            try:
                all_candidates.extend(search_hf_hub('benchmark', max_results=10))
            except Exception as exc:
                errors.append(f'hf_search: {exc}')

        if all_candidates:
            accepted, rejected = discover_candidates(store, all_candidates, backend=active_backend)
            accepted_count = len(accepted)
            rejected_count = len(rejected)

    watched_checked_count = 0
    watched_changed_count = 0
    changed_watchlist_items: list[dict[str, Any]] = []
    if mode in {'daily', 'acquire'} and check_watchlist and (url_fetcher is not None or not cfg.dry_run):
        checked_sources, changed_watchlist_items = check_due_potential_sources(
            store,
            now=current_now,
            fetcher=url_fetcher,
        )
        watched_checked_count = len(checked_sources)
        watched_changed_count = len(changed_watchlist_items)

    # Stage 4: Acquire (only pending items, structured/adapter-first, AI only if needed)
    acquired_count = 0
    published_count = 0
    blocked_count = 0
    adapters_built = 0

    if mode in {'daily', 'acquire'}:
        priority_items = [
            r for r in store.read_jsonl('queue/priority_intake.jsonl') if r.get('status') != 'done'
        ]
        backlog_items = [
            r for r in store.read_jsonl('queue/discovered_backlog.jsonl') if r.get('status') != 'done'
        ]
        work_items = [*priority_items, *backlog_items, *changed_watchlist_items]

        harness = build_default_harness_context(
            state_repo_id=cfg.state_repo_id,
            datastore_repo_id=cfg.datastore_repo_id,
        )
        overlay = RegistryOverlay(store)
        retrieved_ts = str(int(current_now.timestamp()))
        all_records: list[dict[str, Any]] = []
        processed_urls: set[str] = set()

        for idx, item in enumerate(work_items):
            try:
                recs, built = _acquire_item_records(
                    item,
                    store=store,
                    overlay=overlay,
                    active_backend=active_backend,
                    harness=harness,
                    retrieved_ts=retrieved_ts,
                    url_fetcher=url_fetcher,
                    build_adapters=build_adapters,
                    errors=errors,
                )
                adapters_built += built
                if recs:
                    all_records.extend(recs)
                    if item.get('url'):
                        processed_urls.add(str(item['url']).strip())
            except Exception as exc:
                errors.append(f'acquire_error[{idx}]: {exc}')

        valid_files, acquired_count, blocked_count = _stage_and_validate_records(
            all_records,
            datastore=datastore,
            store=store,
            overlay=overlay,
            run_date=run_date,
            default_collection='leagent_eee',
            errors=errors,
        )
        if valid_files:
            published_count = datastore.publish_records(
                valid_files,
                commit_message=f'leagent_eee daily run {run_date}: {len(valid_files)} record(s)',
            )
        if processed_urls:
            _rewrite_queue_status(store, 'queue/priority_intake.jsonl', processed_urls)
            _rewrite_queue_status(store, 'queue/discovered_backlog.jsonl', processed_urls)

    finished_at = datetime.now(timezone.utc).isoformat()
    summary = RunSummary(
        run_date=run_date,
        started_at=started_at,
        finished_at=finished_at,
        dry_run=cfg.dry_run,
        state_repo_id=cfg.state_repo_id,
        datastore_repo_id=cfg.datastore_repo_id,
        mode=mode,
        adapters_total=audit_report.total_adapters,
        adapters_runnable=audit_report.runnable_count,
        registry_checked=registry_checked,
        registry_unchanged=registry_unchanged,
        registry_changed=registry_changed,
        discovered_accepted=accepted_count,
        discovered_rejected=rejected_count,
        watched_sources_checked=watched_checked_count,
        watched_sources_changed=watched_changed_count,
        adapters_built=adapters_built,
        acquired_records=acquired_count,
        published_records=published_count,
        blocked_records=blocked_count,
        errors=errors,
    )
    store.write_json(
        f'runs/{run_date}/run_summary.json',
        asdict(summary),
        commit_message=f'Record {mode} run summary for {run_date}',
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='leagent_eee orchestrator')
    parser.add_argument(
        '--mode',
        default='daily',
        choices=['daily', 'explore', 'acquire', 'run-link', 'ingest-sheet'],
        help='Workflow mode to run',
    )
    parser.add_argument('--dry-run', action='store_true', help='Do not push to HF Hub')
    parser.add_argument(
        '--backend',
        default='gemini',
        choices=['gemini', 'hf_zerogpu', 'inkling'],
        help='Model backend for AI adapter building or unstructured extraction',
    )
    parser.add_argument(
        '--probe-adapters',
        action='store_true',
        help='Probe adapter --emit-source-version commands',
    )
    parser.add_argument(
        '--target-org',
        action='append',
        default=[],
        help='Target specific organization(s) in the source registry',
    )
    parser.add_argument(
        '--target-source',
        action='append',
        default=[],
        help='Target specific source_id(s) or URL(s) in the source registry',
    )
    parser.add_argument(
        '--include-done',
        action='store_true',
        help='Include sources already marked done',
    )
    parser.add_argument(
        '--build-adapters',
        action='store_true',
        help='Use AI to build and auto-save reusable adapters for new sources',
    )
    parser.add_argument(
        '--live-search',
        action='store_true',
        help='Query arXiv and HF Hub during explore',
    )
    parser.add_argument('--url', default='', help='Specific link for --mode run-link')
    parser.add_argument('--sheet', default='', help='Sheet URL or file path for --mode ingest-sheet')
    parser.add_argument('--org', default='unspecified', help='Organization name for link/sheet')
    parser.add_argument('--benchmark', default='', help='Benchmark name for link/sheet')

    args = parser.parse_args(argv)
    cfg = LeagentConfig.from_env(dry_run=args.dry_run)

    if args.mode == 'run-link':
        if not args.url:
            parser.error('--url is required with --mode run-link')
        summary = run_specific_link(
            args.url,
            cfg,
            organization=args.org,
            benchmark_name=args.benchmark,
            backend_name=args.backend,
            build_adapter=args.build_adapters,
            save_to_registry=True,
        )
    elif args.mode == 'ingest-sheet':
        if not args.sheet:
            parser.error('--sheet is required with --mode ingest-sheet')
        summary = ingest_sheet(
            args.sheet,
            cfg,
            organization=args.org,
            benchmark_name=args.benchmark,
            save_to_registry=True,
        )
    else:
        summary = run_daily_pipeline(
            cfg,
            mode=args.mode,
            backend_name=args.backend,
            probe_adapters=args.probe_adapters,
            target_orgs=args.target_org or None,
            target_sources=args.target_source or None,
            include_done=args.include_done,
            build_adapters=args.build_adapters,
            live_search=args.live_search,
        )

    print(
        f'leagent_eee [{summary.mode}] {summary.run_date} complete: '
        f'adapters={summary.adapters_runnable}/{summary.adapters_total}, '
        f'built={summary.adapters_built}, '
        f'acquired={summary.acquired_records}, published={summary.published_records}'
    )
    return 0
