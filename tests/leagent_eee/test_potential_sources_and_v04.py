"""Unit tests for weekly distributed URL watchlist, HAL metric_id/source-version, and v0.4.0-alpha opt-in schema."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from every_eval_ever.adapters.hal import adapter as hal_adapter
from every_eval_ever.schema import get_schema_version
from every_eval_ever.schema_v0_4_alpha import (
    validate_v0_4_alpha_aggregate,
    validate_v0_4_alpha_instance,
)
from leagent_eee.config import LeagentConfig
from leagent_eee.models import GeminiBackend
from leagent_eee.runner import run_daily_pipeline
from leagent_eee.search import (
    SearchCandidate,
    check_due_potential_sources,
    compute_shard_day,
    discover_candidates,
    is_source_due_for_check,
    register_potential_sources,
    select_due_potential_sources,
)
from leagent_eee.state import StateStore


def _find_weekday_dt(target_weekday: int, *, base_monday: datetime | None = None) -> datetime:
    monday = base_monday or datetime(2026, 8, 10, 2, 0, tzinfo=timezone.utc)
    return monday + timedelta(days=target_weekday)


def test_compute_shard_day_deterministic_and_distributed() -> None:
    urls = [f'https://example.com/bench/{i}' for i in range(100)]
    shards = [compute_shard_day(u) for u in urls]
    assert all(0 <= s <= 6 for s in shards)
    assert set(shards) == {0, 1, 2, 3, 4, 5, 6}
    # Deterministic for same URL regardless of trailing slash / case
    assert compute_shard_day('https://Example.com/bench/1/') == compute_shard_day(
        'https://example.com/bench/1'
    )


def test_discover_registers_accepted_urls_and_dedups(tmp_path: Path) -> None:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()

    candidates = [
        SearchCandidate(
            source_id='arxiv:2601.1111',
            url='https://arxiv.org/abs/2601.1111',
            title='Multimodal Benchmark Leaderboard 2026',
            snippet='Evaluation benchmark and accuracy scores.',
            provider='arxiv',
        ),
        SearchCandidate(
            source_id='low:1',
            url='https://example.com/cooking',
            title='Soup recipe',
            provider='web',
        ),
    ]
    accepted, rejected = discover_candidates(store, candidates)
    assert len(accepted) == 1
    assert len(rejected) == 1

    watched = store.read_jsonl('search/potential_sources.jsonl')
    assert len(watched) == 1
    assert watched[0]['url'] == 'https://arxiv.org/abs/2601.1111'
    assert watched[0]['shard_day'] == compute_shard_day('https://arxiv.org/abs/2601.1111')
    assert watched[0]['last_checked'] != ''
    assert watched[0]['status'] == 'active'

    # Registering same URL with trailing slash / different case is a no-op
    added = register_potential_sources(
        store,
        [
            SearchCandidate(
                source_id='arxiv:2601.1111',
                url='HTTPS://ARXIV.ORG/abs/2601.1111/',
                title='Duplicate',
                provider='arxiv',
            )
        ],
    )
    assert added == []
    assert len(store.read_jsonl('search/potential_sources.jsonl')) == 1


def test_weekly_distributed_check_skips_unchanged_and_rechecks_next_week(
    tmp_path: Path,
) -> None:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()

    url = 'https://example.com/leaderboard.csv'
    shard = compute_shard_day(url)
    other_day = (shard + 1) % 7

    register_potential_sources(
        store,
        [
            SearchCandidate(
                source_id='web:lb1',
                url=url,
                title='Example Leaderboard',
                provider='web',
            )
        ],
        now=_find_weekday_dt(shard),
        initial_last_checked='',
    )

    # Not due on a different weekday
    assert (
        select_due_potential_sources(store, now=_find_weekday_dt(other_day)) == []
    )

    # Due on its shard day
    due = select_due_potential_sources(store, now=_find_weekday_dt(shard))
    assert len(due) == 1

    # First check: content is new -> emits changed item
    page_body = 'Model,Score\nGPT-4,90.0\n'
    checked1, changed1 = check_due_potential_sources(
        store,
        now=_find_weekday_dt(shard),
        fetcher=lambda _u: page_body,
    )
    assert len(checked1) == 1
    assert checked1[0]['status'] == 'changed'
    assert len(changed1) == 1
    assert changed1[0]['csv_text'] == page_body

    # Same day re-run: NOT due again
    assert is_source_due_for_check(
        store.read_jsonl('search/potential_sources.jsonl')[0],
        now=_find_weekday_dt(shard) + timedelta(hours=2),
    ) is False

    # Next week on shard day with SAME content: checked, but unchanged -> 0 changed items
    next_week = _find_weekday_dt(shard) + timedelta(days=7)
    checked2, changed2 = check_due_potential_sources(
        store,
        now=next_week,
        fetcher=lambda _u: page_body,
    )
    assert len(checked2) == 1
    assert checked2[0]['status'] == 'unchanged'
    assert changed2 == []

    # Week after with UPDATED content -> emits changed item
    week3 = next_week + timedelta(days=7)
    checked3, changed3 = check_due_potential_sources(
        store,
        now=week3,
        fetcher=lambda _u: 'Model,Score\nGPT-4,90.0\nClaude-4,92.5\n',
    )
    assert len(checked3) == 1
    assert checked3[0]['status'] == 'changed'
    assert len(changed3) == 1


def test_check_due_potential_sources_handles_fetch_errors_and_paused(
    tmp_path: Path,
) -> None:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()

    url = 'https://example.com/broken'
    shard = compute_shard_day(url)
    register_potential_sources(
        store,
        [SearchCandidate(source_id='broken:1', url=url, title='Broken')],
        now=_find_weekday_dt(shard),
    )

    def _fail(_u: str) -> str:
        raise RuntimeError('connection timeout')

    checked, changed = check_due_potential_sources(
        store, now=_find_weekday_dt(shard), fetcher=_fail
    )
    assert len(checked) == 1
    assert checked[0]['status'] == 'error'
    assert changed == []

    # Paused sources are never due
    rows = store.read_jsonl('search/potential_sources.jsonl')
    rows[0]['status'] = 'paused'
    rows[0]['last_checked'] = ''
    store.write_text(
        'search/potential_sources.jsonl',
        json.dumps(rows[0]) + '\n',
    )
    assert select_due_potential_sources(store, now=_find_weekday_dt(shard)) == []


def test_runner_only_extracts_when_watched_url_changes(tmp_path: Path) -> None:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()

    url = 'https://arxiv.org/abs/2601.7777'
    shard = compute_shard_day(url)
    register_potential_sources(
        store,
        [
            SearchCandidate(
                source_id='arxiv:2601.7777',
                url=url,
                title='RoboLab-120 Benchmark',
            )
        ],
        now=_find_weekday_dt(shard),
    )

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps({'evaluation_id': 'robolab/m1/2026', 'score': 88.0})
    )
    backend = GeminiBackend(cfg, client=mock_client)

    # Run 1 (new content): triggers extraction
    summary1 = run_daily_pipeline(
        cfg,
        backend=backend,
        now=_find_weekday_dt(shard),
        url_fetcher=lambda _u: 'RoboLab-120 paper v1',
    )
    assert summary1.watched_sources_checked == 1
    assert summary1.watched_sources_changed == 1
    assert summary1.acquired_records == 1
    assert mock_client.models.generate_content.call_count == 1

    # Run 2 (7 days later, unchanged content): does NOT trigger extraction
    summary2 = run_daily_pipeline(
        cfg,
        backend=backend,
        now=_find_weekday_dt(shard) + timedelta(days=7),
        url_fetcher=lambda _u: 'RoboLab-120 paper v1',
    )
    assert summary2.watched_sources_checked == 1
    assert summary2.watched_sources_changed == 0
    assert summary2.acquired_records == 0
    assert mock_client.models.generate_content.call_count == 1


def test_hal_adapter_emits_metric_id_metric_name_and_source_version(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    benchmark = hal_adapter.BENCHMARK_BY_SLUG['gaia']
    row = hal_adapter.LeaderboardRow(
        rank=1,
        agent_name='Example Agent',
        model_raw='GPT-4.1 (April 2025)',
        verified=True,
        is_pareto=False,
        accuracy=0.5,
        accuracy_ci=None,
        cost_usd=None,
        cost_ci=None,
        runs=1,
        extra_scores={'level1': 0.75},
    )
    record, _, _ = hal_adapter.build_eee_record(benchmark, row, '1.0')
    primary_mc = record['evaluation_results'][0]['metric_config']
    assert primary_mc['metric_id'] == 'accuracy'
    assert primary_mc['metric_name'] == 'Accuracy'
    extra_mc = record['evaluation_results'][1]['metric_config']
    assert extra_mc['metric_id'] == 'hal.gaia.level1'
    assert extra_mc['metric_name'] == 'GAIA Level 1'

    monkeypatch.setattr(hal_adapter, '_fetch_page', lambda url: f'<html>{url}</html>')
    hal_adapter.main(['--benchmark', 'gaia', '--emit-source-version'])
    out = capsys.readouterr().out.strip()
    assert len(out) == 64


def test_v0_4_0_alpha_opt_in_schema_preserves_v0_3_0() -> None:
    agg = {
        'schema_version': get_schema_version(),
        'evaluation_id': 'robolab_120/org_bot/1700000000',
        'retrieved_timestamp': '1700000000',
        'source_metadata': {
            'source_type': 'evaluation_run',
            'source_organization_name': 'RoboLab',
            'evaluator_relationship': 'third_party',
        },
        'eval_library': {'name': 'robolab', 'version': '0.1.0'},
        'model_info': {
            'name': 'RoboVLA-7B',
            'id': 'org/robovla-7b',
            'parameter_count': 7000000000,
            'model_family': 'robovla',
            'training_setup': 'sft+rl',
        },
        'modality_spec': {
            'input_modalities': ['image', 'text'],
            'output_modalities': ['action', 'table'],
        },
        'task_spec': {
            'task_id': 'pick_and_place',
            'task_domain': 'manipulation',
            'learning_regime': 'few_shot',
            'adaptation_shots': 5,
        },
        'embodiment': {
            'hardware_platform': 'Franka Panda',
            'environment_sim': 'IsaacSim',
            'control_frequency_hz': 20.0,
        },
        'evaluation_results': [
            {
                'evaluation_name': 'RoboLab-120',
                'source_data': {'dataset_name': 'RoboLab-120', 'source_type': 'other'},
                'metric_config': {
                    'metric_id': 'success_rate',
                    'lower_is_better': False,
                    'score_type': 'continuous',
                    'min_score': 0.0,
                    'max_score': 1.0,
                },
                'score_details': {'score': 0.82},
            }
        ],
    }
    parsed = validate_v0_4_alpha_aggregate(agg)
    assert parsed.modality_spec is not None
    assert 'action' in parsed.modality_spec.output_modalities
    assert parsed.embodiment is not None
    assert parsed.embodiment.hardware_platform == 'Franka Panda'

    inst = {
        'schema_version': get_schema_version(),
        'evaluation_id': 'robolab_120/org_bot/1700000000',
        'model_id': 'org/robovla-7b',
        'evaluation_name': 'RoboLab-120',
        'sample_id': 'ep_001',
        'interaction_type': 'single_turn',
        'input': {
            'raw': 'Pick up the red block.',
            'reference': ['success'],
            'media_ref': [
                {
                    'media_type': 'image',
                    'uri': 's3://bucket/ep_001.png',
                    'mime_type': 'image/png',
                }
            ],
        },
        'output': {
            'raw': ['grasp(red_block)'],
            'media_ref': [
                {
                    'media_type': 'trajectory',
                    'uri': 's3://bucket/ep_001_traj.json',
                }
            ],
        },
        'answer_attribution': [
            {
                'turn_idx': 0,
                'source': 'output.raw',
                'extracted_value': 'grasp(red_block)',
                'extraction_method': 'exact_match',
                'is_terminal': True,
            }
        ],
        'evaluation': {
            'score': 1.0,
            'is_correct': None,
            'pairwise_outcome': 'win',
        },
    }
    parsed_inst = validate_v0_4_alpha_instance(inst)
    assert parsed_inst.evaluation.is_correct is None
    assert parsed_inst.evaluation.pairwise_outcome == 'win'
    assert parsed_inst.input.media_ref is not None
    assert parsed_inst.input.media_ref[0].media_type == 'image'
