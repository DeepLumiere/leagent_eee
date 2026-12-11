"""Tests for HF Hub model resolution, partial-exit sync recovery, builtin registration, and group scale reconciliation."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from leagent_eee.config import LeagentConfig
from leagent_eee.extract.eee_normalizer import ModelResolver, strip_model_qualifiers
from leagent_eee.models.gemini import GeminiBackend
from leagent_eee.onboard import onboard_paper
from leagent_eee.pdf_scraper import _expand_compact_extraction
from leagent_eee.registry.catalog_store import CatalogStore
from leagent_eee.runner import register_builtin_adapters, sync_sources
from leagent_eee.state.hf_sync import DatastoreSync, StateStore


def test_strip_model_qualifiers_and_hf_hub_resolution(tmp_path: Path) -> None:
    base, qual = strip_model_qualifiers('Ouro-2.6B (Frozen, Depth 1)')
    assert base == 'Ouro-2.6B'
    assert qual == 'Frozen, Depth 1'

    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()
    catalog = CatalogStore(store)

    def fake_hf(url: str):
        if 'Ouro-2.6B' in url:
            return [{'id': 'ByteDance/Ouro-2.6B', 'downloads': 12000}]
        if 'HRM-Text-1B' in url:
            return [{'id': 'SapientInc/HRM-Text-1B', 'downloads': 5000}]
        return []

    resolver = ModelResolver(catalog, hf_fetcher=fake_hf)
    r1 = resolver.resolve('Ouro-2.6B (Frozen, Depth 1)', 'Amazon')
    assert r1.resolved is True
    assert r1.strategy == 'hf_hub'
    assert r1.model_id == 'ByteDance/Ouro-2.6B'
    assert r1.model_card['developer'] == 'ByteDance'

    r2 = resolver.resolve('HRM-Text-1B (Ours, Depth 4)', 'Amazon')
    assert r2.resolved is True
    assert r2.strategy == 'hf_hub'
    assert r2.model_id == 'SapientInc/HRM-Text-1B'
    assert r2.model_card['developer'] == 'SapientInc'


def test_onboard_paper_overrides_wrong_llm_dev_via_hf_hub(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.delenv('PYTEST_CURRENT_TEST', raising=False)
    monkeypatch.delenv('LEAGENT_DISABLE_HF_LOOKUP', raising=False)

    mock_state_api = MagicMock()
    mock_ds_api = MagicMock()
    cfg = LeagentConfig(hf_token='hf_dummy', local_cache_dir=tmp_path, dry_run=False)
    store = StateStore(cfg, api=mock_state_api)
    store.init_repo_layout()
    datastore = DatastoreSync(cfg, api=mock_ds_api)
    catalog = CatalogStore(store)

    compact_payload = {
        'benchmark': {
            'evaluation_name': 'MixLoop',
            'source_organization_name': 'MixLoop Authors',
            'evaluator_relationship': 'third_party',
        },
        'rows': [
            {
                'model': 'Ouro-2.6B (Frozen, Depth 1)',
                'developer': 'Amazon',
                'scores': {'Accuracy': 48.7},
            },
            {
                'model': 'HRM-Text-1B (Ours, Depth 4)',
                'developer': 'Amazon',
                'scores': {'Accuracy': 52.1},
            },
        ],
    }
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(compact_payload)
    )
    backend = GeminiBackend(cfg, client=mock_client)

    def fake_hf_search(url: str, timeout: float = 5.0):
        if 'Ouro-2.6B' in url:
            return [{'id': 'ByteDance/Ouro-2.6B', 'downloads': 12000}]
        if 'HRM-Text-1B' in url:
            return [{'id': 'SapientInc/HRM-Text-1B', 'downloads': 5000}]
        return []

    with (
        patch('leagent_eee.pdf_scraper.extract_pdf_text', return_value=('MixLoop table', 3)),
        patch('leagent_eee.extract.eee_normalizer._default_hf_model_search', side_effect=fake_hf_search),
    ):
        res = onboard_paper(
            'https://arxiv.org/abs/2612.99999',
            organization='MixLoop',
            benchmark_hint='MixLoop',
            config=cfg,
            backend=backend,
            publish=True,
            auto_register_models=True,
            store=store,
            catalog=catalog,
            datastore=datastore,
        )

    assert res.success is True, res.errors
    assert res.published_count == 2
    models = catalog.load_models()
    assert 'ByteDance/Ouro-2.6B' in models
    assert 'SapientInc/HRM-Text-1B' in models
    assert 'Amazon/Ouro-2.6B' not in models


def test_sync_sources_partial_exit_recovery(tmp_path: Path) -> None:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()
    CatalogStore(store).save_sources(
        [
            {
                'source_id': 'livebench_leaderboard',
                'organization': 'LiveBench',
                'url': 'https://livebench.ai/',
                'source_kind': 'leaderboard',
                'status': 'active',
                'adapter_key': 'livebench',
                'last_checked': '',
                'last_content_hash': '',
                'last_source_version': '',
                'needs_sync': True,
            }
        ]
    )

    valid_rec = {
        'schema_version': '0.3.0',
        'evaluation_id': 'livebench/openai/gpt-4o/1765195200',
        'retrieved_timestamp': '1765195200',
        'source_metadata': {
            'source_name': 'LiveBench',
            'source_type': 'documentation',
            'source_organization_name': 'LiveBench',
            'evaluator_relationship': 'third_party',
            'additional_details': {},
        },
        'eval_library': {'name': 'unknown', 'version': 'unknown', 'additional_details': {}},
        'model_info': {
            'name': 'gpt-4o',
            'id': 'openai/gpt-4o',
            'developer': 'openai',
            'additional_details': {
                'deployment_type': 'externally_managed',
                'model_availability': 'closed_weights',
            },
        },
        'evaluation_results': [
            {
                'evaluation_name': 'LiveBench',
                'source_data': {
                    'source_type': 'url',
                    'dataset_name': 'LiveBench',
                    'url': ['https://livebench.ai/'],
                },
                'metric_config': {
                    'evaluation_description': 'LiveBench overall',
                    'lower_is_better': False,
                    'score_type': 'continuous',
                    'min_score': 0.0,
                    'max_score': 100.0,
                },
                'score_details': {'score': 74.2},
            }
        ],
    }

    def fake_subproc(argv, **kwargs):
        out_dir = Path(argv[argv.index('--output-dir') + 1])
        out_file = out_dir / 'livebench' / 'openai' / 'gpt-4o' / 'rec.json'
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(valid_rec), encoding='utf-8')
        return subprocess.CompletedProcess(
            args=argv,
            returncode=1,
            stdout='',
            stderr='7 row(s) not converted: /tmp/livebench_failures.json',
        )

    rep = sync_sources(
        cfg,
        store=store,
        publish=False,
        local_adapters_dir=tmp_path / 'no_adapters',
        subproc_runner=fake_subproc,
    )
    assert rep.failed == 0
    assert rep.synced == 1
    assert rep.outcomes[0].status == 'synced_partial'
    assert rep.outcomes[0].valid_count == 1
    assert 'partial_exit_code_1' in rep.outcomes[0].error


def test_register_builtin_adapters_and_static_skip_summary(tmp_path: Path) -> None:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()
    catalog = CatalogStore(store)
    catalog.upsert_benchmark(
        {
            'id': 'some-paper-bench',
            'evaluation_name': 'Some Paper Bench',
            'static': 'paper',
        }
    )

    added = register_builtin_adapters(catalog)
    assert added > 0
    sources = {s['source_id']: s for s in catalog.load_sources()}
    assert sources['allenai_evals']['status'] == 'discovery_only'
    assert sources['eleutherai_lm_eval']['status'] == 'discovery_only'
    assert sources['stanford_crfm_helm']['status'] == 'paused'
    assert 'hle_builtin' in sources
    assert 'paperswithcode_builtin' not in sources

    # Verify register_builtins=True summarizes static benchmarks without flooding outcomes
    rep = sync_sources(
        cfg,
        store=store,
        catalog=catalog,
        only_source='allenai_evals',
        register_builtins=True,
        publish=False,
    )
    assert rep.outcomes[0].status == 'skipped_inactive'


def test_expand_compact_extraction_group_scale_reconciliation() -> None:
    parsed = {
        'benchmark': {'evaluation_name': 'RSI-Exam 1.0'},
        'rows': [
            {
                'model': 'GPT-6.2 Astra',
                'developer': 'openai',
                'harness': 'Codex',
                'effort': 'max',
                'scores': {'All': 48.7},
            },
            {
                'model': 'Weak-Baseline',
                'developer': 'openai',
                'scores': {'All': 0.8},
            },
        ],
    }
    recs = _expand_compact_extraction(
        parsed,
        organization='Example',
        benchmark_hint='RSI-Exam 1.0',
        source_url='https://arxiv.org/abs/2612.00001',
        schema_ver='0.3.0',
        ts='1765195200',
    )
    assert len(recs) == 2
    assert recs[0]['eval_library']['name'] == 'Codex'
    assert recs[0]['evaluation_results'][0]['generation_config']['additional_details']['reasoning_effort'] == 'max'
    # Both rows in the 'All' group must share [0, 100] percent bounds
    assert recs[0]['evaluation_results'][0]['metric_config']['max_score'] == 100.0
    assert recs[1]['evaluation_results'][0]['metric_config']['max_score'] == 100.0
    assert recs[1]['evaluation_results'][0]['metric_config']['metric_unit'] == 'percent'


def test_onboard_discovered_queue_leaderboard_no_datastore_kwarg(tmp_path: Path) -> None:
    from leagent_eee.onboard import OnboardLeaderboardResult, onboard_discovered_queue

    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()
    store.write_json(
        'discover/discovered.json',
        {
            'version': 1,
            'catalog': [
                {
                    'candidate_id': 'a32a9bb37c11c7c8',
                    'kind': 'leaderboard',
                    'url': 'https://huggingface.co/datasets/qvsc-bench/qvsc',
                    'title': 'qvsc',
                    'organization': 'qvsc-bench',
                    'score': 0.9,
                }
            ],
            'papers': [],
        },
    )

    with patch(
        'leagent_eee.onboard.onboard_leaderboard',
        return_value=OnboardLeaderboardResult(
            success=True,
            source='https://huggingface.co/datasets/qvsc-bench/qvsc',
            benchmark_id='qvsc',
            adapter_key='qvsc_a32a9bb3',
            status='pending_review',
        ),
    ) as mock_lb:
        rep = onboard_discovered_queue(
            limit=1,
            kind='leaderboard',
            config=cfg,
            publish=False,
            store=store,
        )

    assert rep.processed == 1
    assert rep.succeeded == 1
    assert 'datastore' not in mock_lb.call_args.kwargs


def test_state_store_batch_commits_once(tmp_path: Path) -> None:
    mock_api = MagicMock()
    cfg = LeagentConfig(hf_token='hf_dummy', local_cache_dir=tmp_path, dry_run=False)
    store = StateStore(cfg, api=mock_api)
    store.init_repo_layout()
    mock_api.reset_mock()

    with store.batch('Atomic batch update'):
        store.write_json('discover/reviewed.json', {'version': 1, 'items': {'a': 1}})
        store.append_jsonl('scores/quarantine.jsonl', [{'id': 'q1'}])
        store.append_jsonl('scores/quarantine.jsonl', [{'id': 'q2'}])
        with store.batch('Nested batch'):
            store.write_json('discover/discovered.json', {'version': 1, 'catalog': []})

    assert mock_api.upload_file.call_count == 0
    mock_api.create_commit.assert_called_once()
    ops = mock_api.create_commit.call_args.kwargs['operations']
    paths = sorted(op.path_in_repo for op in ops)
    assert paths == [
        'discover/discovered.json',
        'discover/reviewed.json',
        'scores/quarantine.jsonl',
    ]
