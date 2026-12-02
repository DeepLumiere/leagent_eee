"""Unit tests for Stage 3.3: validator ``--registry-check`` semantic validation."""

from __future__ import annotations

import json
from pathlib import Path

from every_eval_ever.schema import get_schema_version
from every_eval_ever.validator.cli import main as cli_main
from every_eval_ever.validator.validation_core import (
    check_registry_compliance,
    validate_aggregate,
)
from leagent_eee.config import LeagentConfig
from leagent_eee.registry.overlay import OrganizationEntry, RegistryOverlay
from leagent_eee.state.hf_sync import StateStore

UUID = '550e8400-e29b-41d4-a716-446655440000'
SCHEMA_VERSION = get_schema_version()


def _make_record(
    *,
    developer: str | None = 'openai',
    harness: str = 'alpaca_eval',
    evaluation_name: str = 'AlpacaEval 2.0',
    metric_id: str | None = 'win_rate',
    task_id: str | None = None,
) -> dict:
    model_info: dict = {
        'name': 'gpt-4o',
        'id': 'openai/gpt-4o',
        'additional_details': {
            'deployment_type': 'externally_managed',
            'model_availability': 'closed_weights',
        },
    }
    if developer is not None:
        model_info['developer'] = developer

    metric_config: dict = {
        'lower_is_better': False,
        'score_type': 'continuous',
        'min_score': 0.0,
        'max_score': 100.0,
    }
    if metric_id is not None:
        metric_config['metric_id'] = metric_id

    result_entry: dict = {
        'evaluation_name': evaluation_name,
        'source_data': {'dataset_name': evaluation_name, 'source_type': 'other'},
        'metric_config': metric_config,
        'score_details': {'score': 55.0},
    }
    if task_id is not None:
        result_entry['additional_details'] = {'task_id': task_id}

    return {
        'schema_version': SCHEMA_VERSION,
        'evaluation_id': f'{evaluation_name}/openai_gpt-4o/1700000000',
        'retrieved_timestamp': '1700000000',
        'source_metadata': {
            'source_type': 'evaluation_run',
            'source_organization_name': 'EvalEval',
            'evaluator_relationship': 'third_party',
        },
        'eval_library': {'name': harness, 'version': '0.1.0'},
        'model_info': model_info,
        'evaluation_results': [result_entry],
    }


def _write_canonical_file(tmp_path: Path, record: dict, bench: str = 'alpacaeval') -> Path:
    path = tmp_path / 'data' / bench / 'openai' / 'gpt-4o' / f'{UUID}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding='utf-8')
    return path


def _make_overlay(tmp_path: Path) -> RegistryOverlay:
    cfg = LeagentConfig(local_cache_dir=tmp_path / 'cache', dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()
    return RegistryOverlay(store)


def test_registry_check_clean_pass_with_snapshot_entries(tmp_path: Path) -> None:
    overlay = _make_overlay(tmp_path)
    # eval_card_registry.json has harnesses={'alpaca_eval': None} (snapshot gap),
    # so register it in overlay similar_names while org/benchmark/metric come from snapshot.
    similar = overlay.store.read_json('registry_overlay/similar_names.json', default={}) or {}
    similar['harnesses'] = {'alpaca_eval': []}
    overlay.store.write_json('registry_overlay/similar_names.json', similar)

    record = _make_record()
    file_path = _write_canonical_file(tmp_path, record)

    report = validate_aggregate(
        file_path,
        repo_path=f'data/alpacaeval/openai/gpt-4o/{UUID}.json',
        available_files={f'data/alpacaeval/openai/gpt-4o/{UUID}.json'},
        run_semantic_checks=True,
        registry_check=True,
        registry_overlay=overlay,
        stage_unknown_registry=True,
    )
    assert report.valid is True
    assert report.errors == []
    assert report.warnings == []
    assert overlay.store.read_jsonl('registry_overlay/pending_approvals.jsonl') == []


def test_registry_check_resolves_similar_names_in_overlay(tmp_path: Path) -> None:
    overlay = _make_overlay(tmp_path)
    overlay.approve_organization(
        'apr_1',
        OrganizationEntry(
            canonical_name='DeepLumiere',
            aliases=('deep-lumiere',),
        ),
    )
    similar = overlay.store.read_json('registry_overlay/similar_names.json', default={}) or {}
    similar['harnesses'] = {'inspect_ai': ['inspect']}
    similar['benchmarks'] = {'MMMU': ['mmmu_val']}
    similar['metrics'] = {'accuracy': ['acc']}
    similar['tasks'] = {'visual_qa': ['vqa']}
    overlay.store.write_json('registry_overlay/similar_names.json', similar)

    record = _make_record(
        developer='deep-lumiere',
        harness='inspect',
        evaluation_name='mmmu_val',
        metric_id='acc',
        task_id='vqa',
    )
    findings = check_registry_compliance(record, overlay=overlay, stage_unknown=True)
    assert findings == []
    assert overlay.store.read_jsonl('registry_overlay/pending_approvals.jsonl') == []


def test_registry_check_flags_and_stages_unknown_entities_deduped(tmp_path: Path) -> None:
    overlay = _make_overlay(tmp_path)
    record = _make_record(
        developer='MysteryLab',
        harness='custom_harness',
        evaluation_name='MysteryBench',
        metric_id='mystery_score',
        task_id='mystery_task',
    )
    file_path = _write_canonical_file(tmp_path, record, bench='mystery')

    report1 = validate_aggregate(
        file_path,
        repo_path=f'data/mystery/openai/gpt-4o/{UUID}.json',
        available_files={f'data/mystery/openai/gpt-4o/{UUID}.json'},
        run_semantic_checks=True,
        registry_check=True,
        registry_overlay=overlay,
        stage_unknown_registry=True,
    )
    assert report1.valid is True
    assert len(report1.warnings) == 5
    msgs = [w['msg'] for w in report1.warnings]
    assert any('MysteryLab' in m for m in msgs)
    assert any('custom_harness' in m for m in msgs)
    assert any('MysteryBench' in m for m in msgs)
    assert any('mystery_score' in m for m in msgs)
    assert any('mystery_task' in m for m in msgs)

    staged = overlay.store.read_jsonl('registry_overlay/pending_approvals.jsonl')
    assert len(staged) == 5
    assert {row['entity_type'] for row in staged} == {
        'organization',
        'harness',
        'benchmark',
        'metric',
        'task',
    }

    # Re-running does not duplicate pending approvals
    validate_aggregate(
        file_path,
        repo_path=f'data/mystery/openai/gpt-4o/{UUID}.json',
        available_files={f'data/mystery/openai/gpt-4o/{UUID}.json'},
        run_semantic_checks=True,
        registry_check=True,
        registry_overlay=overlay,
        stage_unknown_registry=True,
    )
    staged_after = overlay.store.read_jsonl('registry_overlay/pending_approvals.jsonl')
    assert len(staged_after) == 5


def test_registry_check_missing_developer_and_unknown_harness_not_staged(tmp_path: Path) -> None:
    overlay = _make_overlay(tmp_path)
    record = _make_record(developer=None, harness='unknown', metric_id=None)
    findings = check_registry_compliance(record, overlay=overlay, stage_unknown=True)
    assert len(findings) == 3
    assert any('missing or empty organization/developer' in f for f in findings)
    assert any("harness is 'unknown'" in f for f in findings)
    assert any('missing metric_id/metric_name' in f for f in findings)
    assert overlay.store.read_jsonl('registry_overlay/pending_approvals.jsonl') == []


def test_registry_check_does_not_break_instance_jsonl_validation(tmp_path: Path) -> None:
    sample_path = tmp_path / 'data' / 'alpacaeval' / 'openai' / 'gpt-4o' / f'{UUID}_samples.jsonl'
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    sample_row = {
        'schema_version': SCHEMA_VERSION,
        'evaluation_id': 'AlpacaEval 2.0/openai_gpt-4o/1700000000',
        'model_id': 'openai/gpt-4o',
        'evaluation_name': 'AlpacaEval 2.0',
        'sample_id': 'sample_1',
        'interaction_type': 'single_turn',
        'input': {'raw': 'hello', 'reference': ['world']},
        'output': {'raw': ['world']},
        'answer_attribution': [
            {
                'turn_idx': 0,
                'source': 'output.raw',
                'extracted_value': 'world',
                'extraction_method': 'exact_match',
                'is_terminal': True,
            }
        ],
        'evaluation': {'score': 1.0, 'is_correct': True},
    }
    sample_path.write_text(json.dumps(sample_row) + '\n', encoding='utf-8')
    from every_eval_ever.validator.validation_core import validate_file

    report = validate_file(
        sample_path,
        repo_path=f'data/alpacaeval/openai/gpt-4o/{UUID}_samples.jsonl',
        available_files={f'data/alpacaeval/openai/gpt-4o/{UUID}_samples.jsonl'},
        run_semantic_checks=False,
        registry_check=True,
    )
    assert report.valid is True
    assert report.file_type == 'instance'


def test_cli_registry_check_flag_exit_codes(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv('LEAGENT_CACHE_DIR', str(tmp_path / 'cache'))
    cfg = LeagentConfig(local_cache_dir=tmp_path / 'cache', dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()
    similar = store.read_json('registry_overlay/similar_names.json', default={}) or {}
    similar['harnesses'] = {'alpaca_eval': []}
    store.write_json('registry_overlay/similar_names.json', similar)

    clean_file = _write_canonical_file(tmp_path, _make_record(), bench='clean')
    rc_clean = cli_main(['--registry-check', '--format', 'json', str(clean_file)])
    assert rc_clean == 0

    warn_file = _write_canonical_file(
        tmp_path,
        _make_record(developer='UnlistedOrg', evaluation_name='UnlistedBench'),
        bench='warn',
    )
    # Without --registry-check -> clean pass (0)
    rc_no_reg = cli_main(['--format', 'json', str(warn_file)])
    assert rc_no_reg == 0

    # With --registry-check -> warnings-only (2) and staged in local cache
    rc_reg = cli_main(['--registry-check', '--format', 'json', str(warn_file)])
    assert rc_reg == 2
