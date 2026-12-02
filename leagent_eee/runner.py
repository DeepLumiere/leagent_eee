"""5-stage daily orchestrator for leagent_eee."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from every_eval_ever.validator.validation_core import validate_aggregate
from leagent_eee.audit.adapter_auditor import audit_adapter_catalog
from leagent_eee.config import LeagentConfig
from leagent_eee.extract import (
    extract_record_list,
    normalize_extracted_record,
    stage_path_for_record,
    tables_to_eee_records,
    walk_csv_text,
)
from leagent_eee.models import (
    ModelBackend,
    build_default_harness_context,
    get_backend,
)
from leagent_eee.registry.overlay import RegistryOverlay
from leagent_eee.search.web_search import (
    SearchCandidate,
    check_due_potential_sources,
    discover_candidates,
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
    adapters_total: int = 0
    adapters_runnable: int = 0
    discovered_accepted: int = 0
    discovered_rejected: int = 0
    watched_sources_checked: int = 0
    watched_sources_changed: int = 0
    acquired_records: int = 0
    published_records: int = 0
    blocked_records: int = 0
    errors: list[str] = field(default_factory=list)


def run_daily_pipeline(
    config: LeagentConfig | None = None,
    *,
    backend_name: str = 'gemini',
    backend: ModelBackend | None = None,
    candidates: list[SearchCandidate] | None = None,
    probe_adapters: bool = False,
    now: datetime | None = None,
    url_fetcher: Callable[[str], str] | None = None,
    check_watchlist: bool = True,
) -> RunSummary:
    """Execute the 5-stage daily loop: Sync -> Audit -> Discover -> Acquire -> Commit."""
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

    # Stage 3: Discover
    accepted_count = 0
    rejected_count = 0
    if candidates:
        accepted, rejected = discover_candidates(store, candidates, backend=backend)
        accepted_count = len(accepted)
        rejected_count = len(rejected)

    watched_checked_count = 0
    watched_changed_count = 0
    changed_watchlist_items: list[dict[str, Any]] = []
    if check_watchlist and (url_fetcher is not None or not cfg.dry_run):
        checked_sources, changed_watchlist_items = check_due_potential_sources(
            store,
            now=current_now,
            fetcher=url_fetcher,
        )
        watched_checked_count = len(checked_sources)
        watched_changed_count = len(changed_watchlist_items)

    # Stage 4: Source-First Acquire
    priority_items = store.read_jsonl('queue/priority_intake.jsonl')
    backlog_items = store.read_jsonl('queue/discovered_backlog.jsonl')
    work_items = [*priority_items, *backlog_items, *changed_watchlist_items]

    harness = build_default_harness_context(
        state_repo_id=cfg.state_repo_id,
        datastore_repo_id=cfg.datastore_repo_id,
    )
    active_backend = backend
    if active_backend is None and not cfg.dry_run:
        if backend_name == 'gemini' and cfg.gemini_api_key:
            active_backend = get_backend('gemini', cfg)
        elif backend_name in {'hf_zerogpu', 'inkling'}:
            active_backend = get_backend('hf_zerogpu', cfg)

    staged_files: list[tuple[str, Path]] = []
    acquired_count = 0
    retrieved_ts = str(int(current_now.timestamp()))

    for idx, item in enumerate(work_items):
        source_kind = item.get('source_kind', 'unstructured')
        source_url = str(item.get('url') or '')
        if source_kind == 'structured' and 'csv_text' in item:
            tables = walk_csv_text(item['csv_text'], backend=active_backend)
            records = tables_to_eee_records(
                tables,
                source_url=source_url,
                item_meta=item,
                retrieved_timestamp=retrieved_ts,
                schema_version=harness.schema_version,
            )
            for rec in records:
                rel_path, path_err = stage_path_for_record(
                    rec,
                    default_collection=str(item.get('benchmark_name') or 'leagent_eee'),
                )
                if path_err:
                    errors.append(f'path_error[{idx}]: {path_err}')
                local_path = datastore.stage_record(rel_path, rec)
                staged_files.append((rel_path, local_path))
                acquired_count += 1
        elif source_kind == 'unstructured' and active_backend is not None:
            source_text = item.get('snippet') or item.get('title') or source_url
            try:
                resp = active_backend.extract_to_schema(
                    source_text,
                    source_url=source_url,
                    harness=harness,
                    is_new_unstructured=True,
                )
                raw_records = extract_record_list(resp.parsed)
                for raw_rec in raw_records:
                    rec = normalize_extracted_record(
                        raw_rec,
                        source_url=source_url,
                        item_meta=item,
                        retrieved_timestamp=retrieved_ts,
                        schema_version=harness.schema_version,
                    )
                    rel_path, path_err = stage_path_for_record(
                        rec,
                        default_collection=str(item.get('benchmark_name') or 'leagent_eee'),
                    )
                    if path_err:
                        errors.append(f'path_error[{idx}]: {path_err}')
                    local_path = datastore.stage_record(rel_path, rec)
                    staged_files.append((rel_path, local_path))
                    acquired_count += 1
            except Exception as exc:
                errors.append(f'acquire_error[{idx}]: {exc}')

    # Stage 5: Validate & Commit
    published_count = 0
    blocked_count = 0
    valid_files: list[tuple[str, Path]] = []
    if staged_files:
        overlay = RegistryOverlay(store)
        available_files = frozenset(rel for rel, _ in staged_files)
        for rel_path, local_path in staged_files:
            report = validate_aggregate(
                local_path,
                repo_path=rel_path,
                available_files=available_files,
                run_semantic_checks=True,
                registry_check=True,
                registry_overlay=overlay,
                stage_unknown_registry=True,
            )
            report_payload = {
                'repo_path': rel_path,
                'valid': report.valid,
                'file_type': report.file_type,
                'errors': report.errors,
                'warnings': report.warnings,
            }
            store.write_json(
                f'runs/{run_date}/validation_reports/{local_path.stem}.json',
                report_payload,
                commit_message=f'Record validation report for {rel_path}',
            )
            if report.valid:
                valid_files.append((rel_path, local_path))
            else:
                blocked_count += 1
                errors.append(
                    f'validation_blocked[{rel_path}]: {len(report.errors)} error(s)'
                )

    if valid_files:
        published_count = datastore.publish_records(
            valid_files,
            commit_message=f'leagent_eee daily run {run_date}: {len(valid_files)} record(s)',
        )

    finished_at = datetime.now(timezone.utc).isoformat()
    summary = RunSummary(
        run_date=run_date,
        started_at=started_at,
        finished_at=finished_at,
        dry_run=cfg.dry_run,
        state_repo_id=cfg.state_repo_id,
        datastore_repo_id=cfg.datastore_repo_id,
        adapters_total=audit_report.total_adapters,
        adapters_runnable=audit_report.runnable_count,
        discovered_accepted=accepted_count,
        discovered_rejected=rejected_count,
        watched_sources_checked=watched_checked_count,
        watched_sources_changed=watched_changed_count,
        acquired_records=acquired_count,
        published_records=published_count,
        blocked_records=blocked_count,
        errors=errors,
    )
    store.write_json(
        f'runs/{run_date}/run_summary.json',
        asdict(summary),
        commit_message=f'Record daily run summary for {run_date}',
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='leagent_eee daily runner')
    parser.add_argument('--dry-run', action='store_true', help='Do not push to HF Hub')
    parser.add_argument(
        '--backend',
        default='gemini',
        choices=['gemini', 'hf_zerogpu', 'inkling'],
        help='Model backend for unstructured extraction',
    )
    parser.add_argument(
        '--probe-adapters',
        action='store_true',
        help='Probe adapter --emit-source-version commands',
    )
    args = parser.parse_args(argv)
    cfg = LeagentConfig.from_env(dry_run=args.dry_run)
    summary = run_daily_pipeline(
        cfg,
        backend_name=args.backend,
        probe_adapters=args.probe_adapters,
    )
    print(
        f'leagent_eee run {summary.run_date} complete: '
        f'adapters={summary.adapters_runnable}/{summary.adapters_total}, '
        f'acquired={summary.acquired_records}, published={summary.published_records}'
    )
    return 0
