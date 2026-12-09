"""Tests for Step 1 pipelines: PDF -> EEE JSON and Structured Data -> AI Adapter -> EEE JSON."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from every_eval_ever.schema import get_schema_version
from leagent_eee.adapter_builder import (
    build_adapter_from_structured_source,
    resolve_structured_source_url,
)
from leagent_eee.config import LeagentConfig
from leagent_eee.leaderboard_crawler import discover_leaderboard_structure
from leagent_eee.models import GeminiBackend
from leagent_eee.pdf_scraper import scrape_pdf_to_eee, split_record_by_benchmark


def test_pdf_scraper_produces_validated_eee_json_and_rejects_placeholders(tmp_path: Path) -> None:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)

    real_record = {
        'schema_version': get_schema_version(),
        'evaluation_id': 'MMLU-Pro/google/gemini-4-neon/1764660000',
        'retrieved_timestamp': '1764660000',
        'source_metadata': {
            'source_name': 'Gemini 4 Neon Model Card',
            'source_type': 'documentation',
            'source_organization_name': 'Google DeepMind',
            'evaluator_relationship': 'first_party',
            'additional_details': {},
        },
        'eval_library': {'name': 'google_eval', 'version': '1.0'},
        'model_info': {
            'name': 'Gemini 4 Neon',
            'id': 'google/gemini-4-neon',
            'developer': 'google',
            'additional_details': {
                'deployment_type': 'externally_managed',
                'model_availability': 'closed_weights',
            },
        },
        'evaluation_results': [
            {
                'evaluation_name': 'MMLU-Pro',
                'source_data': {
                    'dataset_name': 'MMLU-Pro',
                    'source_type': 'url',
                    'url': ['https://storage.googleapis.com/deepmind-media/Model-Cards/Gemini-4-Neon-Model-Card.pdf'],
                },
                'metric_config': {
                    'metric_id': 'accuracy',
                    'metric_name': 'Accuracy',
                    'lower_is_better': False,
                    'score_type': 'continuous',
                    'min_score': 0.0,
                    'max_score': 100.0,
                },
                'score_details': {'score': 86.4},
            }
        ],
    }
    filler_record = {
        'schema_version': get_schema_version(),
        'evaluation_id': '<benchmark>/<developer/model>/1',
        'model_info': {'name': '<model_name>', 'id': 'x/y', 'developer': 'x'},
        'evaluation_results': [],
    }

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps({'records': [real_record, filler_record]})
    )
    backend = GeminiBackend(cfg, client=mock_client)

    with patch('leagent_eee.pdf_scraper.extract_pdf_text', return_value=('Gemini 4 Neon scored 86.4 on MMLU-Pro', 3)):
        res = scrape_pdf_to_eee(
            'https://storage.googleapis.com/deepmind-media/Model-Cards/Gemini-4-Neon-Model-Card.pdf',
            organization='Google DeepMind',
            config=cfg,
            backend=backend,
        )

    assert res.pages_read == 3
    assert len(res.valid_files) == 1
    assert len(res.records) == 1
    assert res.records[0]['model_info']['id'] == 'google/gemini-4-neon'
    assert res.validation_reports[0]['valid'] is True
    assert any('placeholders' in e for e in res.errors)


def test_structured_source_to_ai_adapter_builds_runs_and_validates(tmp_path: Path) -> None:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)

    csv_file = tmp_path / 'leaderboard.csv'
    csv_file.write_text(
        'Model,Developer,Score\nGemini-4-Neon,google,86.4\nGPT-5,openai,85.1\n',
        encoding='utf-8',
    )

    generated_adapter = f'''
import argparse, csv, json, uuid
from pathlib import Path
from every_eval_ever.schema import get_schema_version

SOURCE = {str(csv_file.resolve())!r}

def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="")
    p.add_argument("--emit-source-version", action="store_true")
    return p.parse_args(argv)

def main(argv=None):
    args = parse_args(argv)
    if args.emit_source_version:
        print("v1.0")
        return 0
    out_root = Path(args.output_dir)
    with open(SOURCE, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            dev = row["Developer"]
            model = row["Model"]
            rec = {{
                "schema_version": get_schema_version(),
                "evaluation_id": f"bench/{{dev}}/{{model}}/1764660000",
                "retrieved_timestamp": "1764660000",
                "source_metadata": {{
                    "source_type": "documentation",
                    "source_organization_name": "TestOrg",
                    "evaluator_relationship": "third_party",
                    "additional_details": {{}},
                }},
                "eval_library": {{"name": "test_adapter", "version": "1.0"}},
                "model_info": {{
                    "name": model,
                    "id": f"{{dev}}/{{model}}",
                    "developer": dev,
                    "additional_details": {{
                        "deployment_type": "externally_managed",
                        "model_availability": "closed_weights",
                    }},
                }},
                "evaluation_results": [{{
                    "evaluation_name": "Bench",
                    "source_data": {{"dataset_name": "Bench", "source_type": "other"}},
                    "metric_config": {{
                        "metric_id": "accuracy",
                        "lower_is_better": False,
                        "score_type": "continuous",
                        "min_score": 0.0,
                        "max_score": 100.0,
                    }},
                    "score_details": {{"score": float(row["Score"])}},
                }}],
            }}
            dest = out_root / "bench" / dev / model / f"{{uuid.uuid4()}}.json"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(rec), encoding="utf-8")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(text=generated_adapter)
    backend = GeminiBackend(cfg, client=mock_client)

    res = build_adapter_from_structured_source(
        str(csv_file),
        collection='bench',
        organization='TestOrg',
        config=cfg,
        backend=backend,
        local_adapter_dir=tmp_path / 'saved_adapters',
    )

    assert res.success is True, res.errors
    assert res.records_count == 2
    assert len(res.valid_files) == 2
    assert res.saved_adapter_path is not None and res.saved_adapter_path.exists()
    assert all(r['valid'] is True for r in res.validation_reports)


def test_resolve_google_sheet_url() -> None:
    url = 'https://docs.google.com/spreadsheets/d/1AbCdEf/edit?gid=99#gid=99'
    assert resolve_structured_source_url(url) == 'https://docs.google.com/spreadsheets/d/1AbCdEf/export?format=csv&gid=99'


def test_split_record_by_benchmark_puts_each_benchmark_in_canonical_path() -> None:
    rec = {
        'schema_version': get_schema_version(),
        'evaluation_id': 'MMLU-Pro/google/gemini-4-neon/1764660000',
        'retrieved_timestamp': '1764660000',
        'model_info': {'name': 'Gemini 4 Neon', 'id': 'google/gemini-4-neon', 'developer': 'google'},
        'evaluation_results': [
            {'evaluation_name': 'MMLU-Pro', 'score_details': {'score': 86.4}},
            {'evaluation_name': 'GPQA-Diamond', 'score_details': {'score': 74.2}},
        ],
    }
    split = split_record_by_benchmark(rec)
    assert len(split) == 2
    assert split[0]['evaluation_results'][0]['evaluation_name'] == 'MMLU-Pro'
    assert split[1]['evaluation_results'][0]['evaluation_name'] == 'GPQA-Diamond'
    assert split[1]['evaluation_id'].startswith('GPQA-Diamond/google/gemini-4-neon/')


def test_leaderboard_crawler_discovers_pagination_tables_and_api_urls() -> None:
    pages = {
        'https://lb.example/board': (
            '<html><body>'
            '<table><tr><th>Model</th><th>Score</th></tr><tr><td>M1</td><td>90.1</td></tr></table>'
            '<a href="/board?page=2">Next</a>'
            '<script>fetch("/api/leaderboard.json")</script>'
            '</body></html>'
        ),
        'https://lb.example/board?page=2': (
            '<html><body>'
            '<table><tr><th>Model</th><th>Score</th></tr><tr><td>M2</td><td>88.5</td></tr></table>'
            '</body></html>'
        ),
    }
    disc = discover_leaderboard_structure(
        'https://lb.example/board',
        max_pages=5,
        fetcher=lambda u: pages[u],
    )
    assert disc.source_kind == 'html_leaderboard'
    assert len(disc.pages_crawled) == 2
    assert len(disc.html_tables) == 2
    assert 'https://lb.example/api/leaderboard.json' in disc.data_urls


def test_leaderboard_crawler_inventories_all_tables_and_supports_inspection() -> None:
    html = (
        '<html><body>'
        '<h2>Taxonomy</h2><table><tr><th>Cat</th><th>Share</th></tr><tr><td>A</td><td>50%</td></tr></table>'
        '<h2>Summary</h2><table><tr><th>Model</th><th>Mean</th></tr><tr><td>M1</td><td>0.8</td></tr></table>'
        '<h2>Paired</h2><table><tr><th>Comp</th><th>Diff</th></tr><tr><td>A vs B</td><td>0.1</td></tr></table>'
        '<h2>Skills</h2><table><tr><th>Model</th><th>Extraction</th></tr><tr><td>M1</td><td>95%</td></tr></table>'
        '<a href="/benchmark/other-bench">Other Bench</a>'
        '</body></html>'
    )
    disc = discover_leaderboard_structure('https://lb.example/bench', fetcher=lambda u: html)
    assert len(disc.tables_info) == 4
    assert [t.heading for t in disc.tables_info] == ['Taxonomy', 'Summary', 'Paired', 'Skills']
    prompt_view = disc.format_for_prompt()
    assert '[Table 3]' in prompt_view
    assert "heading='Skills'" in prompt_view
    assert 'https://lb.example/benchmark/other-bench' in prompt_view
    inspected = disc.inspect_table(3)
    assert 'Extraction' in inspected and '95%' in inspected


def test_adapter_builder_supports_multi_step_exploration(tmp_path: Path) -> None:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    csv_file = tmp_path / 'leaderboard.csv'
    csv_file.write_text('Model,Developer,Score\nGemini-4-Neon,google,86.4\n', encoding='utf-8')

    adapter_code = f'''
import argparse, csv, json, uuid
from pathlib import Path
from every_eval_ever.schema import get_schema_version

SOURCE = {str(csv_file.resolve())!r}

def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="")
    p.add_argument("--emit-source-version", action="store_true")
    return p.parse_args(argv)

def main(argv=None):
    args = parse_args(argv)
    if args.emit_source_version:
        print("v1.0")
        return 0
    out_root = Path(args.output_dir)
    with open(SOURCE, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            dev, model = row["Developer"], row["Model"]
            rec = {{
                "schema_version": get_schema_version(),
                "evaluation_id": f"bench/{{dev}}/{{model}}/1764660000",
                "retrieved_timestamp": "1764660000",
                "source_metadata": {{
                    "source_type": "documentation",
                    "source_organization_name": "TestOrg",
                    "evaluator_relationship": "third_party",
                    "additional_details": {{}},
                }},
                "eval_library": {{"name": "test_adapter", "version": "1.0"}},
                "model_info": {{
                    "name": model,
                    "id": f"{{dev}}/{{model}}",
                    "developer": dev,
                    "additional_details": {{"deployment_type": "externally_managed", "model_availability": "closed_weights"}},
                }},
                "evaluation_results": [{{
                    "evaluation_name": "Bench",
                    "source_data": {{"dataset_name": "Bench", "source_type": "other"}},
                    "metric_config": {{"metric_id": "accuracy", "lower_is_better": False, "score_type": "continuous", "min_score": 0.0, "max_score": 100.0}},
                    "score_details": {{"score": float(row["Score"])}},
                }}],
            }}
            dest = out_root / "bench" / dev / model / f"{{uuid.uuid4()}}.json"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(rec), encoding="utf-8")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        SimpleNamespace(text=json.dumps({'action': 'get_html_snippet', 'offset': 0, 'limit': 500})),
        SimpleNamespace(text=json.dumps({'action': 'write_adapter', 'code': adapter_code})),
    ]
    backend = GeminiBackend(cfg, client=mock_client)

    res = build_adapter_from_structured_source(
        str(csv_file),
        collection='bench',
        organization='TestOrg',
        config=cfg,
        backend=backend,
    )
    assert res.success is True, res.errors
    assert res.exploration_steps == 1
    assert res.records_count == 1


def test_normalizer_infers_model_availability_and_deployment_enums() -> None:
    from leagent_eee.extract.eee_normalizer import canonicalize_with_entity_registry

    claude_rec = {
        'model_info': {
            'name': 'Claude Sonnet 4.5',
            'id': 'anthropic/claude-sonnet-4-5',
            'developer': 'anthropic',
            'additional_details': {'deployment_type': 'unknown', 'model_availability': 'unknown'},
        }
    }
    canonicalize_with_entity_registry(claude_rec)
    assert claude_rec['model_info']['additional_details']['model_availability'] == 'closed_weights'
    assert claude_rec['model_info']['additional_details']['deployment_type'] == 'externally_managed'

    llama_rec = {
        'model_info': {
            'name': 'Llama-3.3-70B-Instruct',
            'id': 'meta-llama/Llama-3.3-70B-Instruct',
            'developer': 'meta-llama',
            'additional_details': {'deployment_type': 'unknown', 'model_availability': 'unknown'},
        }
    }
    canonicalize_with_entity_registry(llama_rec)
    assert llama_rec['model_info']['additional_details']['model_availability'] == 'open_weights'
    assert llama_rec['model_info']['additional_details']['deployment_type'] == 'self_deployed'

