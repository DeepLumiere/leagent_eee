"""Tests for org/source registry, structured-first link probing, auto-built adapters, and sheet ingestion."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from every_eval_ever.schema import get_schema_version
from every_eval_ever.validator.validation_core import validate_aggregate
from leagent_eee.adapters_gen import (
    build_and_save_adapter,
    find_matching_adapter,
)
from leagent_eee.config import LeagentConfig
from leagent_eee.extract import normalize_extracted_record, resolve_google_sheet_csv_url
from leagent_eee.models import GeminiBackend
from leagent_eee.registry import RegistryOverlay, SourceRegistry
from leagent_eee.runner import ingest_sheet, run_daily_pipeline, run_specific_link
from leagent_eee.state import StateStore


def test_source_registry_targeting_done_skip_and_presence_recheck(tmp_path: Path) -> None:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()
    reg = SourceRegistry(store)

    reg.upsert_source(
        url='https://org-a.example/evals',
        organization='OrgA',
        source_id='orga_evals',
        source_kind='org_index',
    )
    reg.upsert_source(
        url='https://org-b.example/evals',
        organization='OrgB',
        source_id='orgb_evals',
        source_kind='org_index',
        status='done',
    )

    # Targeting OrgA skips OrgB (and OrgB is done anyway)
    html_v1 = '<a href="https://org-a.example/bench1.csv">Bench 1</a><a href="https://org-a.example/about">About</a>'
    res1 = reg.recheck_and_explore(
        target_orgs=['OrgA'],
        fetcher=lambda _u: html_v1,
    )
    assert res1.checked == 1
    assert res1.changed == 1
    assert res1.new_potential_urls == ['https://org-a.example/bench1.csv']

    potential = store.read_jsonl('search/potential_sources.jsonl')
    assert len(potential) == 1
    assert potential[0]['url'] == 'https://org-a.example/bench1.csv'

    # Second recheck with unchanged HTML -> 0 changed, 0 new potential URLs
    res2 = reg.recheck_and_explore(
        target_orgs=['OrgA'],
        fetcher=lambda _u: html_v1,
    )
    assert res2.checked == 1
    assert res2.unchanged == 1
    assert res2.changed == 0
    assert res2.new_potential_urls == []


def test_run_specific_link_pulls_linked_structured_data_without_ai(tmp_path: Path) -> None:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    pages = {
        'https://example.com/blog/new-eval': (
            '<html><body>We released results: '
            '<a href="https://example.com/data/scores.csv">Download CSV</a>'
            '</body></html>'
        ),
        'https://example.com/data/scores.csv': 'Model,Developer,Score\nGPT-4o,openai,91.5\n',
    }
    summary = run_specific_link(
        'https://example.com/blog/new-eval',
        cfg,
        organization='ExampleOrg',
        benchmark_name='BlogEval',
        backend=None,  # Proves zero AI was needed
        url_fetcher=lambda u: pages[u],
    )
    assert summary.acquired_records == 1
    assert summary.published_records == 1
    assert summary.blocked_records == 0


def test_ingest_google_sheet_and_save_to_registry(tmp_path: Path) -> None:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    gsheet_url = 'https://docs.google.com/spreadsheets/d/1AbCdEfGhIjK/edit?gid=42#gid=42'
    expected_export = resolve_google_sheet_csv_url(gsheet_url)
    assert expected_export == 'https://docs.google.com/spreadsheets/d/1AbCdEfGhIjK/export?format=csv&gid=42'

    csv_body = 'Model,Developer,Accuracy\nClaude-3.5,anthropic,89.2\n'
    summary = ingest_sheet(
        gsheet_url,
        cfg,
        organization='SheetOrg',
        benchmark_name='SheetBench',
        save_to_registry=True,
        url_fetcher=lambda u: csv_body if u == expected_export else '',
    )
    assert summary.acquired_records == 1
    assert summary.published_records == 1

    store = StateStore(cfg)
    reg_entries = SourceRegistry(store).list_sources(target_orgs=['SheetOrg'])
    assert len(reg_entries) == 1
    assert reg_entries[0].source_kind == 'sheet'
    assert reg_entries[0].url == gsheet_url


def test_build_and_save_adapter_then_reuse_without_ai(tmp_path: Path) -> None:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()

    adapter_code = '''
import argparse, json, uuid
from pathlib import Path

def emit_source_version():
    return "1.0"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", required=True)
    p.add_argument("--emit-source-version", action="store_true")
    a = p.parse_args()
    if a.emit_source_version:
        print(emit_source_version())
        return
    out = Path(a.output_dir) / "openai" / "gpt-4o"
    out.mkdir(parents=True, exist_ok=True)
    rec = {
        "evaluation_id": "MyBench/openai/gpt-4o/1700000000",
        "model_info": {"name": "gpt-4o", "id": "openai/gpt-4o", "developer": "openai"},
        "evaluation_results": [{
            "evaluation_name": "MyBench",
            "metric_config": {"lower_is_better": False, "score_type": "continuous", "min_score": 0, "max_score": 100},
            "score_details": {"score": 92.5},
        }],
    }
    (out / f"{uuid.uuid4()}.json").write_text(json.dumps(rec), encoding="utf-8")

if __name__ == "__main__":
    main()
'''
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(text=adapter_code)
    backend = GeminiBackend(cfg, client=mock_client)

    url = 'https://custom-eval.example/leaderboard'
    res = build_and_save_adapter(
        store,
        source_url=url,
        source_content='GPT-4o scored 92.5 on MyBench',
        benchmark_name='MyBench',
        organization='CustomOrg',
        backend=backend,
    )
    assert res.success is True, res.errors
    assert len(res.produced_records) == 1
    assert find_matching_adapter(store, source_url=url) == ('saved', res.adapter_key)

    # Now queue the same URL and run_daily_pipeline WITHOUT any AI backend -> reuses saved adapter!
    store.append_jsonl(
        'queue/priority_intake.jsonl',
        [{'url': url, 'source_kind': 'unstructured', 'benchmark_name': 'MyBench'}],
    )
    summary = run_daily_pipeline(cfg, backend=None, check_watchlist=False)
    assert summary.acquired_records == 1
    assert summary.published_records == 1

    # Re-running daily pipeline skips the already-done queue item
    summary2 = run_daily_pipeline(cfg, backend=None, check_watchlist=False)
    assert summary2.acquired_records == 0


def test_normalize_extracted_record_repairs_partial_record_to_schema(tmp_path: Path) -> None:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()
    overlay = RegistryOverlay(store)

    partial = {
        'extra_forbidden_key': 123,
        'model_info': {'name': 'Llama-3', 'additional_details': {'custom_num': 42}},
        'evaluation_results': [
            {
                'evaluation_name': 'MMLU',
                'score_details': {'score': '85.5%'},
            }
        ],
    }
    norm = normalize_extracted_record(
        partial,
        source_url='https://huggingface.co/datasets/cais/mmlu',
        schema_version=get_schema_version(),
    )
    assert 'extra_forbidden_key' not in norm
    assert norm['evaluation_results'][0]['source_data']['source_type'] == 'hf_dataset'
    assert norm['evaluation_results'][0]['score_details']['score'] == 85.5

    out_file = tmp_path / 'rec.json'
    out_file.write_text(json.dumps(norm), encoding='utf-8')
    rel = f'data/MMLU/meta-llama/Llama-3/{norm["retrieved_timestamp"]}.json'
    # Use canonical UUID filename for validator
    import uuid

    rel = f'data/MMLU/meta-llama/Llama-3/{uuid.uuid4()}.json'
    report = validate_aggregate(
        out_file,
        repo_path=rel,
        available_files={rel},
        run_semantic_checks=True,
        registry_check=True,
        registry_overlay=overlay,
        stage_unknown_registry=True,
    )
    assert report.valid is True, report.errors
