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


def test_onboard_queue_per_item_timeout_and_partial_progress(tmp_path: Path, monkeypatch) -> None:
    import time

    cfg = LeagentConfig(hf_token='hf_dummy', local_cache_dir=tmp_path, dry_run=True)
    store = _make_store(tmp_path)
    discovered = {
        'version': 1,
        'updated_at': '',
        'seen': {},
        'watch': [],
        'papers': [
            {
                'candidate_id': 'p_slow',
                'kind': 'paper',
                'title': 'Slow LLM Paper',
                'url': 'https://arxiv.org/abs/2501.99991',
                'score': 0.99,
                'raw_meta': {'task': 'llm'},
            },
            {
                'candidate_id': 'p_fast',
                'kind': 'paper',
                'title': 'Fast LLM Paper',
                'url': 'https://arxiv.org/abs/2501.99992',
                'score': 0.90,
                'raw_meta': {'task': 'llm'},
            },
        ],
        'catalog': [],
    }
    store.write_json('discover/discovered.json', discovered)

    def _fake_onboard_paper(url: str, **kw):
        if '99991' in url:
            time.sleep(2.0)
        return MagicMock(success=True, published_count=1, quarantined_count=0, benchmark_id='b', errors=[])

    monkeypatch.setattr('leagent_eee.onboard.onboard_paper', _fake_onboard_paper)

    rep = onboard_discovered_queue(
        cfg,
        kind='paper',
        limit=5,
        per_item_timeout_seconds=1,
        publish=False,
        store=store,
    )
    assert rep.processed == 2
    assert rep.failed == 1
    assert rep.succeeded == 1
    assert any('per_item_timeout_exceeded' in e for e in rep.errors)
    # Slow item timed out (transient -> retry_pending, kept in discovered.json), fast item succeeded
    assert rep.remaining_catalog == 1
    reviewed = store.read_json('discover/reviewed.json')
    assert reviewed['items']['p_slow']['decision'] == 'retry_pending'
    rem_ids = [p['candidate_id'] for p in store.read_json('discover/discovered.json')['papers']]
    assert rem_ids == ['p_slow']


def test_onboard_discovered_queue_checkpoints_hf_per_item_and_isolates_failures(
    tmp_path: Path, monkeypatch
) -> None:
    cfg = LeagentConfig(hf_token='hf_dummy', local_cache_dir=tmp_path, dry_run=True)
    store = _make_store(tmp_path)

    discovered = {
        'version': 1,
        'updated_at': '',
        'papers': [],
        'catalog': [
            {
                'candidate_id': 'lb_1',
                'kind': 'leaderboard',
                'url': 'https://example.org/lb1',
                'title': 'LB One',
                'stageB_score': 0.9,
                'raw_meta': {'task': 'llm'},
            },
            {
                'candidate_id': 'lb_2',
                'kind': 'leaderboard',
                'url': 'https://example.org/lb2',
                'title': 'LB Two',
                'stageB_score': 0.8,
                'raw_meta': {'task': 'llm'},
            },
        ],
    }
    store.write_json('discover/discovered.json', discovered)

    snapshots_during_lb2: list[int] = []

    def _fake_onboard_lb(url: str, **kw):
        if 'lb1' in url:
            return MagicMock(
                success=True,
                published_count=5,
                benchmark_id='lb_one',
                adapter_key='lb_one',
                errors=[],
            )
        # By the time lb2 starts, lb1 must already be checkpointed out of discovered.json
        cur = store.read_json('discover/discovered.json')
        snapshots_during_lb2.append(len(cur.get('catalog') or []))
        raise RuntimeError('boom on lb2')

    monkeypatch.setattr('leagent_eee.onboard.onboard_leaderboard', _fake_onboard_lb)

    rep = onboard_discovered_queue(
        cfg,
        kind='leaderboard',
        limit=5,
        publish=False,
        store=store,
    )
    assert rep.processed == 2
    assert rep.succeeded == 1
    assert rep.failed == 1
    assert snapshots_during_lb2 == [1]
    assert rep.remaining_catalog == 0


def test_adapter_builder_prompt_and_contract_follow_every_eval_ever_helpers() -> None:
    from leagent_eee.adapter_builder import (
        _build_initial_prompt,
        _check_adapter_code_contract,
    )

    prompt = _build_initial_prompt(
        resolved_source='https://example.org/lb',
        collection='demo',
        organization='DemoOrg',
        schema_ver='0.3.0',
        preview='preview',
    )
    assert 'every_eval_ever.helpers' in prompt
    assert 'SourceConversionResult' in prompt
    assert 'save_evaluation_logs' in prompt
    assert 'raw_capture' in prompt
    assert 'NEVER invent static fallback rows' in prompt

    assert 'banned_dependency' in _check_adapter_code_contract(
        'import pandas\ndef parse_args(argv=None): pass\n# --output-dir --emit-source-version'
    )
    assert 'missing top-level parse_args' in _check_adapter_code_contract(
        'print("hi") # --output-dir --emit-source-version'
    )
    assert 'missing_eee_helpers' in _check_adapter_code_contract(
        'def parse_args(argv=None):\n    return ("--output-dir", "--emit-source-version")\n'
    )
    assert (
        _check_adapter_code_contract(
            'from every_eval_ever.helpers import SCHEMA_VERSION\n'
            'def parse_args(argv=None):\n    return ("--output-dir", "--emit-source-version")\n'
        )
        == ''
    )


def test_adapter_builder_and_pdf_scraper_reject_non_eval_sources(
    tmp_path: Path, monkeypatch
) -> None:
    from types import SimpleNamespace
    from leagent_eee.adapter_builder import build_adapter_from_structured_source
    from leagent_eee.discover.core import is_off_topic_or_blocked
    from leagent_eee.pdf_scraper import scrape_pdf_to_eee

    # 1. Deterministic product-pitch URL/phrase filter
    assert (
        is_off_topic_or_blocked('https://acme.ai/pricing', 'Acme AI Platform', 'Book a demo today')
        == 'product_pitch_or_marketing'
    )
    assert is_off_topic_or_blocked('https://acme.ai/benchmark', 'Acme Eval Benchmark', 'MMLU scores') == ''

    # 2. Adapter builder rejects non-eval via reject_source action without running subprocess
    cfg = LeagentConfig(hf_token='hf_dummy', local_cache_dir=tmp_path, dry_run=True)
    store = _make_store(tmp_path)
    html_file = tmp_path / 'pitch.html'
    html_file.write_text('<html><body><h1>Acme AI Platform</h1><p>Book a demo</p></body></html>', encoding='utf-8')

    fake_backend = MagicMock()
    fake_backend.generate.return_value = SimpleNamespace(
        text=json.dumps({'action': 'reject_source', 'reason': 'product_pitch: marketing landing page'})
    )
    res_b = build_adapter_from_structured_source(
        str(html_file),
        collection='acme_pitch',
        organization='Acme',
        config=cfg,
        backend=fake_backend,
        local_adapter_dir=tmp_path / 'adapters',
        save_to_state=False,
        store=store,
    )
    assert res_b.success is False
    assert res_b.rejected_reason == 'product_pitch: marketing landing page'
    assert res_b.saved_adapter_path is None
    assert any('rejected_non_eval' in e for e in res_b.errors)

    # 3. PDF scraper rejects product pitch / non-eval cleanly
    monkeypatch.setattr('leagent_eee.pdf_scraper.extract_pdf_text', lambda p: ('Book a demo today!', 2))
    fake_pdf_backend = MagicMock()
    fake_pdf_backend.generate.return_value = SimpleNamespace(
        text='{"rejected_reason": "product_pitch: sales brochure", "benchmark": {}, "rows": []}',
        parsed={'rejected_reason': 'product_pitch: sales brochure', 'benchmark': {}, 'rows': []},
    )
    res_p = scrape_pdf_to_eee(
        str(tmp_path / 'brochure.pdf'),
        config=cfg,
        backend=fake_pdf_backend,
    )
    assert res_p.valid_files == []
    assert any('rejected_non_eval: product_pitch: sales brochure' in e for e in res_p.errors)





