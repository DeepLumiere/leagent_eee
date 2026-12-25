"""Unified CLI entry point for ``python -m leagent_eee``."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from leagent_eee.adapter_builder import build_adapter_from_structured_source
from leagent_eee.check_updates import check_updates
from leagent_eee.config import LeagentConfig
from leagent_eee.discover.core import run_discovery
from leagent_eee.discover.source_manager import (
    SUPPORTED_SOURCE_TYPES,
    add_discovery_source,
    list_discovery_sources,
    update_discovery_settings,
)
from leagent_eee.extract.eee_normalizer import rematch_quarantine
from leagent_eee.onboard import (
    onboard_discovered_queue,
    onboard_leaderboard,
    onboard_organization,
    onboard_paper,
)
from leagent_eee.pdf_scraper import scrape_pdf_to_eee
from leagent_eee.registry.catalog_store import CatalogStore
from leagent_eee.runner import sync_sources
from leagent_eee.state.hf_sync import DatastoreSync, StateStore


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    return str(obj)


def _dump_json(payload: Any) -> str:
    return json.dumps(
        payload,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
        default=_json_default,
    )


def _derive_source_name(source: str) -> str:
    parsed = urlparse(source.strip())
    if parsed.scheme:
        stem = Path(parsed.path).stem
        if stem and stem not in {'', '/'}:
            return stem
        if parsed.netloc:
            return parsed.netloc.split(':')[0].replace('.', '_')
    stem = Path(source.strip()).stem
    return stem or 'leaderboard'


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='leagent_eee',
        description='leagent_eee: 4-workflow benchmark discovery, update-checking, onboarding, and sync CLI',
    )
    sub = parser.add_subparsers(dest='command', required=True)

    # 1. discover
    p_disc = sub.add_parser(
        'discover',
        help='Run pluggable Stage A -> Stage B benchmark discovery',
    )
    p_disc.add_argument(
        '--sources',
        default='',
        help='Comma-separated source_ids to run (default: all enabled)',
    )
    p_disc.add_argument(
        '--check-liveness',
        action='store_true',
        help='Verify HTTP liveness and content-type of new high-scoring URLs before queuing',
    )
    p_disc.add_argument('--dry-run', action='store_true', help='Do not push to HF Hub')
    p_disc.add_argument('--json', action='store_true', help='Emit machine-readable JSON output')

    # 2. check-updates
    p_chk = sub.add_parser(
        'check-updates',
        help='Check live sources/benchmarks for updates and optionally rematch quarantine',
    )
    p_chk.add_argument(
        '--rematch',
        action='store_true',
        help='Run rematch_quarantine over scores/quarantine.jsonl',
    )
    p_chk.add_argument(
        '--emit-source-version',
        action='store_true',
        help='Probe adapters with --emit-source-version where supported',
    )
    p_chk.add_argument('--dry-run', action='store_true', help='Do not push to HF Hub')
    p_chk.add_argument('--json', action='store_true', help='Emit machine-readable JSON output')

    # 3. onboard
    p_onb = sub.add_parser(
        'onboard',
        help='AI-assisted onboarding for paper, leaderboard, or organization sources',
    )
    p_onb.add_argument(
        'kind',
        choices=['paper', 'leaderboard', 'organization'],
        help='Kind of source to onboard',
    )
    p_onb.add_argument(
        'source',
        help='Paper PDF/arXiv URL, leaderboard URL/file, or organization URL',
    )
    p_onb.add_argument('--source-name', default='', help='Benchmark or collection name')
    p_onb.add_argument('--org', default='unspecified', help='Source organization name')
    p_onb.add_argument('--benchmark', default='', help='Benchmark name hint (for paper onboarding)')
    p_onb.add_argument(
        '--adapter-dir',
        default='leagent_eee/adapters',
        help='Local directory for generated leaderboard adapter and benchmark card',
    )
    p_onb.add_argument(
        '--no-pr-gate',
        action='store_true',
        help='Activate leaderboard adapter immediately instead of marking pending_review',
    )
    p_onb.add_argument(
        '--auto-register-models',
        action='store_true',
        help='Automatically register unknown models during paper onboarding instead of quarantining',
    )
    p_onb.add_argument('--dry-run', action='store_true', help='Do not push to HF Hub')
    p_onb.add_argument('--json', action='store_true', help='Emit machine-readable JSON output')

    # 3b. onboard-queue
    p_oq = sub.add_parser(
        'onboard-queue',
        help='Batch-onboard top unreviewed candidates from discover/discovered.json',
    )
    p_oq.add_argument(
        '--limit',
        type=int,
        default=10,
        help='Maximum number of candidates to onboard per run (default: 10)',
    )
    p_oq.add_argument(
        '--paper-limit',
        type=int,
        default=None,
        help='Maximum papers to onboard when kind=all (default: from discover/sources.json, 10)',
    )
    p_oq.add_argument(
        '--leaderboard-limit',
        type=int,
        default=None,
        help='Maximum leaderboards to onboard when kind=all (default: from discover/sources.json, 5)',
    )
    p_oq.add_argument(
        '--max-seconds',
        type=int,
        default=2100,
        help='Soft wall-clock budget in seconds before stopping early and committing progress (default: 2100, 0=unlimited)',
    )
    p_oq.add_argument(
        '--per-item-timeout',
        type=int,
        default=240,
        help='Maximum seconds per candidate before timing out and moving on (default: 240, 0=unlimited)',
    )
    p_oq.add_argument(
        '--kind',
        choices=['paper', 'leaderboard', 'all'],
        default='paper',
        help='Candidate kind to onboard from the catalog queue',
    )
    p_oq.add_argument(
        '--adapter-dir',
        default='leagent_eee/adapters',
        help='Local directory for generated leaderboard adapters',
    )
    p_oq.add_argument(
        '--auto-register-models',
        action='store_true',
        help='Automatically register unknown models during paper onboarding instead of quarantining',
    )
    p_oq.add_argument(
        '--triage',
        action='store_true',
        help='Run pre-build TriageAgent (search + repo inspection) before onboarding each candidate',
    )
    p_oq.add_argument('--dry-run', action='store_true', help='Do not push to HF Hub')
    p_oq.add_argument('--json', action='store_true', help='Emit machine-readable JSON output')

    # 4. sync
    p_sync = sub.add_parser(
        'sync',
        help='Deterministically sync active adapters and publish validated EEE v0.3.0 records',
    )
    p_sync.add_argument('--source', default='', help='Sync only this source_id')
    p_sync.add_argument('--adapter', default='', help='Sync only this adapter_key')
    p_sync.add_argument(
        '--force',
        action='store_true',
        help='Bypass unchanged hash skip and <50%% row-count drop-guard',
    )
    p_sync.add_argument(
        '--strict-model-registry',
        action='store_true',
        help='Quarantine full EEE records whose model is not in registry/models.json',
    )
    p_sync.add_argument(
        '--register-builtins',
        action='store_true',
        help='Auto-register public runnable every_eval_ever adapters into source_registry.json',
    )
    p_sync.add_argument('--dry-run', action='store_true', help='Do not push to HF Hub')
    p_sync.add_argument('--json', action='store_true', help='Emit machine-readable JSON output')

    # 5. rematch
    p_rem = sub.add_parser(
        'rematch',
        help='Re-hydrate scores/quarantine.jsonl against updated registry cards',
    )
    p_rem.add_argument('--dry-run', action='store_true', help='Do not push to HF Hub')
    p_rem.add_argument('--json', action='store_true', help='Emit machine-readable JSON output')

    # 6. pdf (preserved Step 1 CLI)
    p_pdf = sub.add_parser(
        'pdf',
        help='Scrape evaluation results from a PDF into validated EEE JSON',
    )
    p_pdf.add_argument('source', help='PDF URL or local file path')
    p_pdf.add_argument('--org', default='', help='Organization hint')
    p_pdf.add_argument('--benchmark', default='', help='Benchmark hint')
    p_pdf.add_argument('--dry-run', action='store_true', help='Do not push to HF Hub')
    p_pdf.add_argument('--json', action='store_true', help='Emit machine-readable JSON output')

    # 7. build-adapter (preserved Step 1 CLI)
    p_adp = sub.add_parser(
        'build-adapter',
        help='Build & validate an every_eval_ever adapter from structured data',
    )
    p_adp.add_argument('source', help='CSV/TSV/JSON/Google Sheet URL or local file path')
    p_adp.add_argument('source_name', help='Source / collection name (e.g. my_benchmark)')
    p_adp.add_argument('organization', nargs='?', default='unspecified', help='Source organization name')
    p_adp.add_argument('--adapter-dir', default='', help='Optional local directory to save adapter.py')
    p_adp.add_argument('--dry-run', action='store_true', help='Do not push to HF Hub')
    p_adp.add_argument('--json', action='store_true', help='Emit machine-readable JSON output')

    # 8. add-source
    p_add = sub.add_parser(
        'add-source',
        help='Add or update a discovery/ingestion source in HF discover/sources.json',
    )
    p_add.add_argument(
        'source_type',
        choices=list(SUPPORTED_SOURCE_TYPES),
        help='Source type to register',
    )
    p_add.add_argument(
        'target',
        help='Source URL, GitHub repo, OpenReview invitation, or HF dataset ID',
    )
    p_add.add_argument('--org', default='', help='Organization name')
    p_add.add_argument('--name', default='', help='Human-readable source name or title')
    p_add.add_argument('--task', default='llm', help='Task/modality tag (default: llm)')
    p_add.add_argument('--mode', default='', help='Optional crawl mode (hub, sitemap, direct)')
    p_add.add_argument('--repo-path', default='', help='Subpath for eval_framework repos')
    p_add.add_argument('--dry-run', action='store_true', help='Do not push to HF Hub')
    p_add.add_argument('--json', action='store_true', help='Emit machine-readable JSON output')

    # 9. list-sources
    p_ls = sub.add_parser(
        'list-sources',
        help='List configured discovery sources and settings from HF discover/sources.json',
    )
    p_ls.add_argument('--dry-run', action='store_true', help='Do not push to HF Hub')
    p_ls.add_argument('--json', action='store_true', help='Emit machine-readable JSON output')

    # 10. set-discovery-settings
    p_set = sub.add_parser(
        'set-discovery-settings',
        help='Update task/limit settings in HF discover/sources.json',
    )
    p_set.add_argument(
        '--allowed-tasks',
        default='',
        help='Comma-separated allowed task tags (e.g. "llm" or "llm,multimodal" or "all")',
    )
    p_set.add_argument(
        '--on-disallowed-task',
        choices=['defer', 'tag_and_ingest'],
        default=None,
        help='Policy for non-allowed tasks: defer (hold in watch) or tag_and_ingest (tag additional_details.task)',
    )
    p_set.add_argument('--paper-limit', type=int, default=None, help='Daily paper onboarding limit')
    p_set.add_argument('--leaderboard-limit', type=int, default=None, help='Daily leaderboard onboarding limit')
    p_set.add_argument('--add-trusted-host', default='', help='Add a trusted eval host to HF policy')
    p_set.add_argument('--add-blocked-domain', default='', help='Add a blocked domain to HF policy')
    p_set.add_argument('--dry-run', action='store_true', help='Do not push to HF Hub')
    p_set.add_argument('--json', action='store_true', help='Emit machine-readable JSON output')

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = LeagentConfig.from_env(dry_run=args.dry_run)
    store = StateStore(cfg, require_auth=not args.dry_run)
    if not args.dry_run:
        store._get_api()

    if args.command == 'discover':
        only = [s.strip() for s in args.sources.split(',') if s.strip()] if args.sources else None
        summary = run_discovery(
            cfg,
            store=store,
            only_sources=only,
            check_liveness=args.check_liveness,
        )
        print(_dump_json(asdict(summary)))
        return 0 if summary.sources_failed == 0 else 1

    if args.command == 'check-updates':
        report = check_updates(
            cfg,
            store=store,
            rematch=args.rematch,
            emit_source_version=args.emit_source_version,
            publish_rematched=not args.dry_run,
        )
        print(_dump_json(asdict(report)))
        return 0 if (report.checked_sources > 0 or not report.errors) else 1

    if args.command == 'onboard':
        publish = not args.dry_run
        if args.kind == 'paper':
            res_p = onboard_paper(
                args.source,
                organization=args.org if args.org != 'unspecified' else '',
                benchmark_hint=args.benchmark or args.source_name,
                config=cfg,
                publish=publish,
                auto_register_models=args.auto_register_models,
                store=store,
            )
            print(_dump_json(asdict(res_p)))
            return 0 if res_p.success else 1

        if args.kind == 'leaderboard':
            sname = args.source_name.strip() or _derive_source_name(args.source)
            res_l = onboard_leaderboard(
                args.source,
                source_name=sname,
                organization=args.org or 'unspecified',
                adapter_dir=Path(args.adapter_dir) if args.adapter_dir else None,
                config=cfg,
                publish=publish,
                pr_gate=not args.no_pr_gate,
                store=store,
            )
            print(_dump_json(asdict(res_l)))
            return 0 if res_l.success else 1

        if args.kind == 'organization':
            res_o = onboard_organization(
                args.source,
                organization=args.org if args.org != 'unspecified' else '',
                config=cfg,
                store=store,
            )
            print(_dump_json(asdict(res_o)))
            return 0 if res_o.success else 1

    if args.command == 'onboard-queue':
        rep_q = onboard_discovered_queue(
            cfg,
            limit=args.limit,
            paper_limit=args.paper_limit,
            leaderboard_limit=args.leaderboard_limit,
            max_seconds=args.max_seconds if args.max_seconds > 0 else None,
            per_item_timeout_seconds=args.per_item_timeout if args.per_item_timeout > 0 else None,
            kind=args.kind,
            adapter_dir=Path(args.adapter_dir) if args.adapter_dir else None,
            publish=not args.dry_run,
            auto_register_models=args.auto_register_models,
            enable_triage=bool(getattr(args, 'triage', False)),
            store=store,
        )
        print(_dump_json(asdict(rep_q)))
        return 0 if (rep_q.succeeded > 0 or rep_q.processed == 0 or not rep_q.errors) else 1

    if args.command == 'sync':
        report = sync_sources(
            cfg,
            store=store,
            only_source=args.source.strip() or None,
            only_adapter=args.adapter.strip() or None,
            force=args.force,
            publish=not args.dry_run,
            strict_model_registry=args.strict_model_registry,
            register_builtins=args.register_builtins,
        )
        print(_dump_json(asdict(report)))
        return 0 if (report.failed == 0 and report.blocked_drop_guard == 0) else 1

    if args.command == 'rematch':
        store.init_repo_layout()
        catalog = CatalogStore(store)
        datastore = DatastoreSync(cfg)
        rep = rematch_quarantine(
            store,
            catalog,
            datastore,
            publish=not args.dry_run,
            validate=True,
        )
        print(_dump_json(asdict(rep)))
        return 0 if rep.failed_count == 0 else 1

    if args.command == 'pdf':
        res_pdf = scrape_pdf_to_eee(
            args.source,
            organization=args.org,
            benchmark_hint=args.benchmark,
            config=cfg,
            publish=not args.dry_run,
        )
        print(
            _dump_json(
                {
                    'source': res_pdf.source,
                    'pages_read': res_pdf.pages_read,
                    'valid_records': len(res_pdf.valid_files),
                    'published_to_hf': res_pdf.published_count,
                    'datastore_repo_id': cfg.datastore_repo_id,
                    'validation_reports': res_pdf.validation_reports,
                    'errors': res_pdf.errors,
                    'records': res_pdf.records,
                }
            )
        )
        return 0 if res_pdf.valid_files and not res_pdf.errors else 1

    if args.command == 'build-adapter':
        res_adp = build_adapter_from_structured_source(
            args.source,
            collection=args.source_name,
            organization=args.organization,
            config=cfg,
            save_to_state=not args.dry_run,
            publish_records=not args.dry_run,
            local_adapter_dir=Path(args.adapter_dir) if args.adapter_dir else None,
        )
        print(
            _dump_json(
                {
                    'success': res_adp.success,
                    'adapter_key': res_adp.adapter_key,
                    'exploration_steps': res_adp.exploration_steps,
                    'records_count': res_adp.records_count,
                    'valid_records': len(res_adp.valid_files),
                    'state_repo_path': res_adp.state_repo_path,
                    'validation_reports': res_adp.validation_reports,
                    'errors': res_adp.errors,
                }
            )
        )
        return 0 if res_adp.success else 1

    if args.command == 'add-source':
        res_add = add_discovery_source(
            args.source_type,
            args.target,
            organization=args.org,
            name=args.name,
            task=args.task,
            mode=args.mode,
            repo_path=args.repo_path,
            config=cfg,
            store=store,
        )
        print(_dump_json(asdict(res_add)))
        return 0 if res_add.success else 1

    if args.command == 'list-sources':
        doc = list_discovery_sources(config=cfg, store=store)
        print(_dump_json(doc))
        return 0

    if args.command == 'set-discovery-settings':
        allowed = (
            [t.strip() for t in args.allowed_tasks.split(',') if t.strip()]
            if args.allowed_tasks
            else None
        )
        updated_settings = update_discovery_settings(
            allowed_tasks=allowed,
            on_disallowed_task=args.on_disallowed_task,
            paper_limit=args.paper_limit,
            leaderboard_limit=args.leaderboard_limit,
            add_trusted_host=args.add_trusted_host or None,
            add_blocked_domain=args.add_blocked_domain or None,
            config=cfg,
            store=store,
        )
        print(_dump_json(updated_settings))
        return 0

    return 1


if __name__ == '__main__':
    raise SystemExit(main())
