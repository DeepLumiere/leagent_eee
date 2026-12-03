"""Minimal CLI entry point for leagent_eee Step 1 pipelines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from leagent_eee.adapter_builder import build_adapter_from_structured_source
from leagent_eee.config import LeagentConfig
from leagent_eee.pdf_scraper import scrape_pdf_to_eee


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='leagent_eee Step 1: PDF -> JSON & Structured -> Adapter')
    sub = parser.add_subparsers(dest='command', required=True)

    p_pdf = sub.add_parser('pdf', help='Scrape evaluation results from a PDF into validated EEE JSON')
    p_pdf.add_argument('source', help='PDF URL or local file path')
    p_pdf.add_argument('--org', default='', help='Organization hint')
    p_pdf.add_argument('--benchmark', default='', help='Benchmark hint')
    p_pdf.add_argument('--dry-run', action='store_true', help='Do not push to HF Hub')

    p_adp = sub.add_parser('build-adapter', help='Build & validate an every_eval_ever adapter from structured data')
    p_adp.add_argument('source', help='CSV/TSV/JSON/Google Sheet URL or local file path')
    p_adp.add_argument('source_name', help='Source / collection name (e.g. my_benchmark)')
    p_adp.add_argument('organization', nargs='?', default='unspecified', help='Source organization name')
    p_adp.add_argument('--adapter-dir', default='', help='Optional local directory to save adapter.py')
    p_adp.add_argument('--dry-run', action='store_true', help='Do not push to HF Hub')

    args = parser.parse_args(argv)
    cfg = LeagentConfig.from_env(dry_run=args.dry_run)

    if args.command == 'pdf':
        res = scrape_pdf_to_eee(
            args.source,
            organization=args.org,
            benchmark_hint=args.benchmark,
            config=cfg,
            publish=not args.dry_run,
        )
        print(
            json.dumps(
                {
                    'source': res.source,
                    'pages_read': res.pages_read,
                    'valid_records': len(res.valid_files),
                    'published_to_hf': res.published_count,
                    'datastore_repo_id': cfg.datastore_repo_id,
                    'validation_reports': res.validation_reports,
                    'errors': res.errors,
                    'records': res.records,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0 if res.valid_files and not res.errors else 1

    if args.command == 'build-adapter':
        res = build_adapter_from_structured_source(
            args.source,
            collection=args.source_name,
            organization=args.organization,
            config=cfg,
            save_to_state=not args.dry_run,
            publish_records=not args.dry_run,
            local_adapter_dir=Path(args.adapter_dir) if args.adapter_dir else None,
        )
        print(
            json.dumps(
                {
                    'success': res.success,
                    'adapter_key': res.adapter_key,
                    'exploration_steps': res.exploration_steps,
                    'records_count': res.records_count,
                    'valid_records': len(res.valid_files),
                    'state_repo_path': res.state_repo_path,
                    'validation_reports': res.validation_reports,
                    'errors': res.errors,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0 if res.success else 1

    return 1
