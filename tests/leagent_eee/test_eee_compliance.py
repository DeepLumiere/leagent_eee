"""Tests for full EEE v0.3.0 schema & validator compliance in runner.py, space/app.py, and RegistryOverlay."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from every_eval_ever.schema import get_schema_version
from every_eval_ever.validator.validation_core import (
    check_registry_compliance,
    validate_aggregate,
)
from leagent_eee.config import LeagentConfig
from leagent_eee.models import GeminiBackend
from leagent_eee.registry.overlay import RegistryOverlay
from leagent_eee.runner import run_daily_pipeline
from leagent_eee.state.hf_sync import DatastoreSync, StateStore

_CANONICAL_PATH_RE = re.compile(
    r'^data/[^/]+/[^/]+/[^/]+/[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\.json$'
)


def _valid_v030_record(
    *,
    eval_name: str = 'AlpacaEval 2.0',
    model_name: str = 'gpt-4o',
    model_id: str = 'openai/gpt-4o',
    developer: str = 'openai',
    harness: str = 'leagent_eee',
    score: float = 55.0,
) -> dict:
    return {
        'schema_version': get_schema_version(),
        'evaluation_id': f'{eval_name}/{model_id}/1700000000',
        'retrieved_timestamp': '1700000000',
        'source_metadata': {
            'source_type': 'documentation',
            'source_organization_name': 'EvalEval',
            'evaluator_relationship': 'third_party',
            'additional_details': {},
        },
        'eval_library': {'name': harness, 'version': '0.1.0'},
        'model_info': {
            'name': model_name,
            'id': model_id,
            'developer': developer,
            'additional_details': {
                'deployment_type': 'externally_managed',
                'model_availability': 'closed_weights',
            },
        },
        'evaluation_results': [
            {
                'evaluation_name': eval_name,
                'source_data': {'dataset_name': eval_name, 'source_type': 'other'},
                'metric_config': {
                    'metric_id': 'win_rate',
                    'lower_is_better': False,
                    'score_type': 'continuous',
                    'min_score': 0.0,
                    'max_score': 100.0,
                },
                'score_details': {'score': score},
            }
        ],
    }


def test_registry_overlay_seeds_leagent_eee_harness(tmp_path: Path) -> None:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()
    overlay = RegistryOverlay(store)

    assert overlay.resolve_similar_name('harnesses', 'leagent_eee') == 'leagent_eee'
    assert overlay.resolve_similar_name('harnesses', 'leagent-eee') == 'leagent_eee'

    rec = _valid_v030_record(harness='leagent_eee')
    findings = check_registry_compliance(rec, overlay=overlay, stage_unknown=True)
    assert not any('leagent_eee' in f for f in findings)
    assert not any('eval_library.name' in f for f in findings)


def test_runner_structured_and_unstructured_full_eee_compliance(tmp_path: Path) -> None:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()
    store.append_jsonl(
        'queue/priority_intake.jsonl',
        [
            {
                'source_kind': 'structured',
                'url': 'https://example.com/mmlu.csv',
                'benchmark_name': 'MMLU',
                'csv_text': 'Model,Developer,Score\nGPT-4o,openai,88.7\nClaude-3.5,anthropic,88.3\n',
            },
            {
                'source_kind': 'unstructured',
                'url': 'https://arxiv.org/abs/2601.0001',
                'snippet': 'Batch extraction',
            },
        ],
    )

    batch_payload = {
        'records': [
            _valid_v030_record(
                eval_name='AlpacaEval 2.0',
                model_name='gpt-4o',
                model_id='openai/gpt-4o',
                developer='openai',
                score=57.5,
            )
        ]
    }
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(batch_payload)
    )
    backend = GeminiBackend(cfg, client=mock_client)

    summary = run_daily_pipeline(cfg, backend=backend, check_watchlist=False)
    assert summary.acquired_records == 3
    assert summary.published_records == 3
    assert summary.blocked_records == 0

    ds_root = cfg.local_cache_dir / cfg.datastore_repo_id.replace('/', '__')
    assert not (ds_root / 'data' / 'staged').exists()

    json_files = list((ds_root / 'data').rglob('*.json'))
    assert len(json_files) == 3

    overlay = RegistryOverlay(store)
    for jf in json_files:
        rel = jf.relative_to(ds_root).as_posix()
        assert _CANONICAL_PATH_RE.match(rel), f'Non-canonical path: {rel}'
        rep = validate_aggregate(
            jf,
            repo_path=rel,
            available_files={rel},
            run_semantic_checks=True,
            registry_check=True,
            registry_overlay=overlay,
            stage_unknown_registry=False,
        )
        assert rep.valid is True, rep.errors

    state_root = cfg.local_cache_dir / cfg.state_repo_id.replace('/', '__')
    reports = list((state_root / 'runs' / summary.run_date / 'validation_reports').glob('*.json'))
    assert len(reports) == 3
    assert all(json.loads(r.read_text(encoding='utf-8'))['valid'] is True for r in reports)


def test_runner_blocks_invalid_records_before_publish(tmp_path: Path) -> None:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()
    store.append_jsonl(
        'queue/priority_intake.jsonl',
        [
            {
                'source_kind': 'unstructured',
                'url': 'https://example.com/bad',
                'snippet': 'Broken record',
            }
        ],
    )

    invalid_rec = _valid_v030_record(score=999.0)  # outside [0, 100] continuous bounds -> semantic error
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(invalid_rec)
    )
    backend = GeminiBackend(cfg, client=mock_client)

    with patch.object(DatastoreSync, 'publish_records', return_value=0) as mock_pub:
        summary = run_daily_pipeline(cfg, backend=backend, check_watchlist=False)
        mock_pub.assert_not_called()

    assert summary.acquired_records == 1
    assert summary.published_records == 0
    assert summary.blocked_records == 1

    state_root = cfg.local_cache_dir / cfg.state_repo_id.replace('/', '__')
    reports = list((state_root / 'runs' / summary.run_date / 'validation_reports').glob('*.json'))
    assert len(reports) == 1
    report_data = json.loads(reports[0].read_text(encoding='utf-8'))
    assert report_data['valid'] is False
    assert len(report_data['errors']) >= 1


def test_space_app_validates_and_commits_single_and_multi_records(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv('LEAGENT_CACHE_DIR', str(tmp_path))
    import space.app as space_app

    space_app.CONFIG = LeagentConfig.from_env(dry_run=True)
    req = SimpleNamespace(username='researcher_hf')

    # 1. Valid single record -> commits to canonical path, submitter_id in source_metadata.additional_details
    valid_rec = _valid_v030_record()
    fake_pipe_single = lambda prompt, **kwargs: [
        {'generated_text': prompt + json.dumps(valid_rec)}
    ]
    with patch.object(space_app, '_get_inkling_pipeline', return_value=fake_pipe_single):
        out_single = space_app.run_inkling_extraction(
            'Benchmark text',
            commit_to_datastore=True,
            request=req,
        )
    parsed_single = json.loads(out_single)
    assert parsed_single['validation']['valid'] is True
    assert parsed_single['validation']['committed'] is True
    assert _CANONICAL_PATH_RE.match(parsed_single['validation']['repo_path'])
    assert parsed_single['source_metadata']['additional_details']['submitter_id'].startswith('sub_')
    assert 'submitter_id' not in parsed_single
    assert 'researcher_hf' not in out_single

    # 2. {"records": [...]} with 1 valid + 1 invalid -> only valid record committed
    multi_payload = {
        'records': [
            _valid_v030_record(model_name='gpt-4o-mini', model_id='openai/gpt-4o-mini', score=51.0),
            _valid_v030_record(model_name='broken', model_id='openai/broken', score=999.0),
        ]
    }
    fake_pipe_multi = lambda prompt, **kwargs: [
        {'generated_text': prompt + json.dumps(multi_payload)}
    ]
    with patch.object(space_app, '_get_inkling_pipeline', return_value=fake_pipe_multi):
        out_multi = space_app.run_inkling_extraction(
            'Multi benchmark text',
            commit_to_datastore=True,
            request=req,
        )
    parsed_multi = json.loads(out_multi)
    assert len(parsed_multi['records']) == 2
    assert len(parsed_multi['committed_paths']) == 1
    assert parsed_multi['validation_reports'][0]['valid'] is True
    assert parsed_multi['validation_reports'][0]['committed'] is True
    assert parsed_multi['validation_reports'][1]['valid'] is False
    assert parsed_multi['validation_reports'][1]['committed'] is False

    # 3. commit_to_datastore=False -> validates without committing
    with patch.object(space_app, '_get_inkling_pipeline', return_value=fake_pipe_single):
        out_dry = space_app.run_inkling_extraction(
            'Benchmark text',
            commit_to_datastore=False,
            request=req,
        )
    parsed_dry = json.loads(out_dry)
    assert parsed_dry['validation']['valid'] is True
    assert parsed_dry['validation']['committed'] is False
