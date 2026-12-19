"""Tests for HF-backed source_manager, task_classifier, and discovery/onboarding settings."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from leagent_eee.__main__ import main
from leagent_eee.config import LeagentConfig
from leagent_eee.discover.core import (
    DEFAULT_DISCOVERED_STATE,
    DEFAULT_REVIEWED_STATE,
    DiscoveredCandidate,
    run_discovery,
    stageB,
)
from leagent_eee.discover.source_manager import (
    SOURCES_DOC_PATH,
    add_discovery_source,
    list_discovery_sources,
    load_sources_doc,
    update_discovery_settings,
)
from leagent_eee.discover.task_classifier import (
    classify_eval_task,
    is_task_allowed,
    stamp_task_additional_details,
)
from leagent_eee.onboard import onboard_discovered_queue
from leagent_eee.registry.catalog_store import CatalogStore
from leagent_eee.state.hf_sync import StateStore


def _make_store(tmp_path: Path) -> StateStore:
    cfg = LeagentConfig(hf_token='hf_dummy', local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg, api=MagicMock())
    store.init_repo_layout()
    return store


def test_task_classifier_and_stamping() -> None:
    assert classify_eval_task('MMLU-Pro Reasoning Benchmark', 'Evaluates LLMs on reasoning') == 'llm'
    assert classify_eval_task('Video-MME', 'Multimodal VLM video understanding benchmark') == 'multimodal'
    assert classify_eval_task('RoboBench', 'Sim-to-real manipulation for robotics') == 'robotics'
    assert classify_eval_task('Generic Paper', 'Benchmark', categories=['cs.RO']) == 'robotics'
    assert is_task_allowed('llm', ['llm']) is True
    assert is_task_allowed('multimodal', ['llm']) is False
    assert is_task_allowed('multimodal', ['all']) is True

    rec = {
        'source_metadata': {'source_type': 'documentation', 'additional_details': {}},
        'evaluation_results': [
            {'evaluation_name': 'Video-MME', 'source_data': {'dataset_name': 'Video-MME', 'additional_details': {}}}
        ],
    }
    stamp_task_additional_details(rec, 'multimodal')
    assert rec['source_metadata']['additional_details']['task'] == 'multimodal'
    assert rec['evaluation_results'][0]['source_data']['additional_details']['task'] == 'multimodal'


def test_add_source_persists_and_deduplicates_in_hf_state(tmp_path: Path) -> None:
    cfg = LeagentConfig(hf_token='hf_dummy', local_cache_dir=tmp_path, dry_run=True)
    store = _make_store(tmp_path)

    res1 = add_discovery_source(
        'rss_feed',
        'https://www.anthropic.com/rss.xml',
        organization='Anthropic',
        name='Anthropic News',
        task='llm',
        config=cfg,
        store=store,
    )
    assert res1.success and res1.added
    assert res1.parent_source_id == 'rss_newsletters'

    # Re-adding same URL updates in-place without duplication
    res2 = add_discovery_source(
        'rss_feed',
        'https://www.anthropic.com/rss.xml',
        organization='Anthropic',
        name='Anthropic Engineering',
        task='llm',
        config=cfg,
        store=store,
    )
    assert res2.success and res2.updated and not res2.added

    doc = load_sources_doc(store)
    rss_src = next(s for s in doc['sources'] if s['source_id'] == 'rss_newsletters')
    assert len(rss_src['config']['feeds']) == 1
    assert rss_src['config']['feeds'][0]['name'] == 'Anthropic Engineering'

    # Add OpenReview invitation + spreadsheet
    res_or = add_discovery_source(
        'openreview_invitation',
        'NeurIPS.cc/2025/Track/Datasets_and_Benchmarks/-/Submission',
        config=cfg,
        store=store,
    )
    assert res_or.added

    res_ss = add_discovery_source(
        'spreadsheet',
        'https://docs.google.com/spreadsheets/d/abc123/edit',
        organization='EvalOrg',
        name='Custom Sheet',
        task='llm',
        config=cfg,
        store=store,
    )
    assert res_ss.registered_in_source_registry
    catalog = CatalogStore(store)
    assert any('abc123' in str(s.get('url', '')) for s in catalog.load_sources())


def test_discovery_task_limit_and_tag_and_ingest_policy(tmp_path: Path) -> None:
    cfg = LeagentConfig(hf_token='hf_dummy', local_cache_dir=tmp_path, dry_run=True)
    store = _make_store(tmp_path)
    catalog = CatalogStore(store)

    cands = [
        DiscoveredCandidate(
            source_id='arxiv',
            external_id='2501.00001',
            kind='paper',
            title='CodeReason: A New LLM Coding Benchmark',
            url='https://arxiv.org/abs/2501.00001',
            description='We introduce a new benchmark for language model coding evaluation.',
        ),
        DiscoveredCandidate(
            source_id='arxiv',
            external_id='2501.00002',
            kind='paper',
            title='RoboGraspBench: Real Robot Manipulation Benchmark',
            url='https://arxiv.org/abs/2501.00002',
            description='We introduce a robotics manipulation benchmark for sim-to-real.',
        ),
    ]

    # 1. Default policy: allowed_tasks=['llm'], on_disallowed_task='defer'
    disc_state = dict(DEFAULT_DISCOVERED_STATE)
    disc_state.update({'catalog': [], 'watch': [], 'papers': [], 'seen': {}})
    summary = stageB(
        cands,
        catalog=catalog,
        discovered_state=disc_state,
        reviewed_state=dict(DEFAULT_REVIEWED_STATE),
        settings={'allowed_tasks': ['llm'], 'on_disallowed_task': 'defer'},
    )
    assert summary.new_papers == 1
    assert summary.deferred_task == 1
    assert disc_state['papers'][0]['raw_meta']['task'] == 'llm'
    assert disc_state['watch'][0]['status'] == 'deferred_task'
    assert disc_state['watch'][0]['raw_meta']['task'] == 'robotics'

    # 2. Let others leak with additional_details task tag: on_disallowed_task='tag_and_ingest'
    disc_state2 = {'version': 1, 'updated_at': '', 'seen': {}, 'catalog': [], 'watch': [], 'papers': []}
    summary2 = stageB(
        cands,
        catalog=catalog,
        discovered_state=disc_state2,
        reviewed_state=dict(DEFAULT_REVIEWED_STATE),
        settings={'allowed_tasks': ['llm'], 'on_disallowed_task': 'tag_and_ingest'},
    )
    assert summary2.new_papers == 2
    assert summary2.deferred_task == 0
    tasks = {p['external_id']: p['raw_meta']['task'] for p in disc_state2['papers']}
    assert tasks == {'2501.00001': 'llm', '2501.00002': 'robotics'}


def test_run_discovery_bootstraps_sources_json_into_hf(tmp_path: Path) -> None:
    cfg = LeagentConfig(hf_token='hf_dummy', local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg, api=MagicMock())
    # Note: do NOT call init_repo_layout(); run_discovery should populate discover/sources.json
    summary = run_discovery(
        cfg,
        store=store,
        only_sources=['rss_newsletters'],
        reader_overrides={'rss_newsletters': lambda s, seen: []},
    )
    assert summary.sources_run == 1
    doc = store.read_json(SOURCES_DOC_PATH, default=None)
    assert isinstance(doc, dict)
    assert doc['settings']['allowed_tasks'] == ['llm']
    assert doc['settings']['on_disallowed_task'] == 'tag_and_ingest'
    assert doc['settings']['daily_limits'] == {'paper': 10, 'leaderboard': 5}


def test_cli_add_source_list_and_settings(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv('LEAGENT_CACHE_DIR', str(tmp_path))
    rc1 = main([
        'add-source', 'web_hub', 'https://openai.com/news/',
        '--org', 'OpenAI', '--name', 'OpenAI News', '--task', 'llm', '--dry-run', '--json',
    ])
    assert rc1 == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1['success'] is True

    rc2 = main([
        'set-discovery-settings',
        '--allowed-tasks', 'llm,multimodal',
        '--on-disallowed-task', 'tag_and_ingest',
        '--paper-limit', '10',
        '--leaderboard-limit', '5',
        '--dry-run', '--json',
    ])
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2['allowed_tasks'] == ['llm', 'multimodal']
    assert out2['on_disallowed_task'] == 'tag_and_ingest'
    assert out2['daily_limits'] == {'paper': 10, 'leaderboard': 5}

    rc3 = main(['list-sources', '--dry-run', '--json'])
    assert rc3 == 0
    out3 = json.loads(capsys.readouterr().out)
    assert out3['settings']['on_disallowed_task'] == 'tag_and_ingest'


def test_onboard_queue_respects_separate_paper_and_leaderboard_limits(tmp_path: Path, monkeypatch) -> None:
    cfg = LeagentConfig(hf_token='hf_dummy', local_cache_dir=tmp_path, dry_run=True)
    store = _make_store(tmp_path)

    discovered = {
        'version': 1,
        'updated_at': '',
        'seen': {},
        'watch': [],
        'papers': [
            {
                'candidate_id': f'p{i}',
                'kind': 'paper',
                'title': f'LLM Reasoning Paper {i}',
                'url': f'https://arxiv.org/abs/2501.0001{i}',
                'score': 0.9 - i * 0.01,
                'raw_meta': {'task': 'llm'},
            }
            for i in range(4)
        ],
        'catalog': [
            {
                'candidate_id': f'l{i}',
                'kind': 'leaderboard',
                'title': f'LLM Leaderboard {i}',
                'url': f'https://lb{i}.example.com/leaderboard',
                'score': 0.95 - i * 0.01,
                'raw_meta': {'task': 'llm'},
            }
            for i in range(3)
        ],
    }
    store.write_json('discover/discovered.json', discovered)

    seen_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        'leagent_eee.onboard.onboard_paper',
        lambda url, **kw: (
            seen_calls.append(('paper', kw.get('task', '')))
            or MagicMock(success=True, published_count=1, quarantined_count=0, benchmark_id='b', errors=[])
        ),
    )
    monkeypatch.setattr(
        'leagent_eee.onboard.onboard_leaderboard',
        lambda url, **kw: (
            seen_calls.append(('leaderboard', kw.get('task', '')))
            or MagicMock(success=True, published_count=1, benchmark_id='b', adapter_key='k', errors=[])
        ),
    )

    rep = onboard_discovered_queue(
        cfg,
        kind='all',
        paper_limit=2,
        leaderboard_limit=1,
        publish=False,
        store=store,
    )
    assert rep.processed == 3
    assert [c[0] for c in seen_calls].count('paper') == 2
    assert [c[0] for c in seen_calls].count('leaderboard') == 1
    assert all(c[1] == 'llm' for c in seen_calls)
