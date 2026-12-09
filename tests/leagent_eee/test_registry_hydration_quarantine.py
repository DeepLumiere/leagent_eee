"""Unit tests for M1: normalized registry state, CatalogStore, hydration, and quarantine rematch."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from every_eval_ever.eval_types import EvaluationLog
from every_eval_ever.schema import get_schema_version
from every_eval_ever.validator.validation_core import validate_aggregate
from leagent_eee.config import LeagentConfig, ProductionRepoBlockedError
from leagent_eee.extract import (
    HydrationResult,
    ModelResolution,
    ModelResolver,
    RematchReport,
    hydrate_thin_score,
    quarantine_score,
    rematch_quarantine,
)
from leagent_eee.registry import (
    CatalogStore,
    OrganizationEntry,
    RegistryOverlay,
)
from leagent_eee.state import DEFAULT_SEED_FILES, DatastoreSync, StateStore


def _make_store(tmp_path: Path, *, dry_run: bool = True, require_auth: bool = False) -> StateStore:
    cfg = LeagentConfig(local_cache_dir=tmp_path / 'cache', dry_run=dry_run)
    store = StateStore(cfg, require_auth=require_auth)
    store.init_repo_layout()
    return store


def _sample_benchmark_card(*, static: str | None = None) -> dict:
    return {
        'benchmark_id': 'mmlu-pro',
        'evaluation_name': 'MMLU-Pro',
        'aliases': ['MMLU Pro', 'mmlu_pro'],
        'static': static,
        'adapter_key': 'mmlu_pro',
        'source_id': 'mmlu_pro_leaderboard',
        'source_metadata': {
            'source_name': 'MMLU-Pro Leaderboard',
            'source_type': 'documentation',
            'source_organization_name': 'TIGER-Lab',
            'source_organization_url': 'https://huggingface.co/spaces/TIGER-Lab/MMLU-Pro',
            'evaluator_relationship': 'third_party',
            'additional_details': {'tier': 1},
        },
        'source_data': {
            'dataset_name': 'MMLU-Pro',
            'source_type': 'hf_dataset',
            'hf_repo': 'TIGER-Lab/MMLU-Pro',
            'hf_split': 'test',
        },
        'metric_config': {
            'evaluation_description': 'Overall accuracy across 10-choice MMLU-Pro questions',
            'metric_id': 'accuracy',
            'metric_name': 'Accuracy',
            'metric_kind': 'accuracy',
            'metric_unit': 'percent',
            'lower_is_better': False,
            'score_type': 'continuous',
            'min_score': 0.0,
            'max_score': 100.0,
        },
        'metrics': {
            'accuracy': {
                'metric_id': 'accuracy',
                'metric_name': 'Accuracy',
                'lower_is_better': False,
                'score_type': 'continuous',
                'min_score': 0.0,
                'max_score': 100.0,
            },
            'exact_match': {
                'metric_id': 'exact_match',
                'metric_name': 'Exact Match',
                'lower_is_better': False,
                'score_type': 'continuous',
                'min_score': 0.0,
                'max_score': 1.0,
            },
        },
        'eval_library': {
            'name': 'leagent_eee',
            'version': '0.1.0',
        },
        'links': {
            'paper_url': 'https://arxiv.org/abs/2406.01574',
            'arxiv_id': '2406.01574',
            'leaderboard_url': 'https://huggingface.co/spaces/TIGER-Lab/MMLU-Pro',
            'code_url': 'https://github.com/TIGER-AI-Lab/MMLU-Pro',
            'dataset_url': 'https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro',
        },
        'last_content_hash': 'sha256:abc123',
        'pending_content_hash': '',
        'last_source_version': '',
        'pending_source_version': '',
        'needs_sync': False,
        'last_checked': '2026-12-08T00:00:00+00:00',
        'last_synced': '2026-12-08T00:00:00+00:00',
        'last_row_count': 42,
    }


def _sample_model_card() -> dict:
    return {
        'id': 'openai/gpt-4o',
        'name': 'GPT-4o',
        'developer': 'OpenAI',
        'released': '2024-05-13',
        'aliases': ['gpt-4o-2024-05-13', 'GPT-4o-May'],
        'settingAliases': [
            'gpt-4o-cot',
            {
                'alias': 'gpt-4o (high)',
                'generation_config': {
                    'generation_args': {'reasoning': True, 'temperature': 0.0},
                    'additional_details': {'reasoning_effort': 'high'},
                },
            },
        ],
        'deployment_type': 'externally_managed',
        'model_availability': 'closed_weights',
        'inference_platform': 'OpenAI API',
        'inference_engine': None,
        'additional_details': {'family': 'gpt-4'},
    }


# ---------------------------------------------------------------------------
# 1. StateStore: Seed Files, Auth Modes, Strict JSON & Guardrails
# ---------------------------------------------------------------------------


def test_state_store_seed_files_and_require_auth(tmp_path: Path) -> None:
    expected_new_keys = {
        'registry/benchmarks.json',
        'registry/models.json',
        'registry/harnesses.json',
        'scores/quarantine.jsonl',
        'discover/sources.json',
        'discover/discovered.json',
        'discover/reviewed.json',
    }
    assert expected_new_keys.issubset(set(DEFAULT_SEED_FILES))

    store = _make_store(tmp_path, dry_run=True)
    assert store.read_json('registry/benchmarks.json')['benchmarks'] == {}
    assert store.read_json('registry/models.json')['models'] == {}
    assert 'leagent_eee' in store.read_json('registry/harnesses.json')['harnesses']
    assert store.read_jsonl('scores/quarantine.jsonl') == []
    assert len(store.read_json('discover/sources.json')['sources']) == 7
    assert store.read_json('discover/discovered.json')['catalog'] == []
    assert store.read_json('discover/reviewed.json')['items'] == {}

    # require_auth=False operates locally even when dry_run=False and no HF token exists
    cfg_live_optional = LeagentConfig(local_cache_dir=tmp_path / 'offline_cache', dry_run=False)
    with patch('huggingface_hub.get_token', return_value=None):
        offline_store = StateStore(cfg_live_optional, require_auth=False)
        assert offline_store._get_api() is None
        offline_store.write_json('registry/models.json', {'version': 1, 'updated_at': '', 'models': {}})

        # require_auth=True fails loudly when dry_run=False and no token exists
        strict_store = StateStore(cfg_live_optional, require_auth=True)
        with pytest.raises(RuntimeError, match='HF_TOKEN'):
            strict_store._get_api()

    # dry_run=True still returns None even with require_auth=True
    cfg_dry = LeagentConfig(local_cache_dir=tmp_path / 'dry_cache', dry_run=True)
    assert StateStore(cfg_dry, require_auth=True)._get_api() is None


def test_state_store_strict_json_and_guardrails(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    with pytest.raises(ValueError):
        store.write_json('registry/models.json', {'bad': float('nan')})
    with pytest.raises(ValueError):
        store.append_jsonl('scores/quarantine.jsonl', [{'bad': float('inf')}])

    with pytest.raises(ProductionRepoBlockedError):
        LeagentConfig(state_repo_id='evaleval/EEE_raw', local_cache_dir=tmp_path)
    with pytest.raises(ProductionRepoBlockedError):
        LeagentConfig(datastore_repo_id='evaleval/EEE_datastore', local_cache_dir=tmp_path)


# ---------------------------------------------------------------------------
# 2. CatalogStore: Layered Read/Write over eval_card_registry
# ---------------------------------------------------------------------------


def test_catalog_store_benchmarks_models_harnesses_orgs_and_sources(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    catalog = CatalogStore(store)

    # Benchmark upsert (deferred commit + save_all)
    b_card = _sample_benchmark_card()
    bid = catalog.upsert_benchmark(b_card, commit=False)
    assert bid == 'mmlu-pro'
    assert store.read_json('registry/benchmarks.json')['benchmarks'] == {}
    catalog.save_all()
    assert 'mmlu-pro' in store.read_json('registry/benchmarks.json')['benchmarks']

    # Benchmark lookup tiers
    assert catalog.get_benchmark('mmlu-pro')['evaluation_name'] == 'MMLU-Pro'
    assert catalog.get_benchmark('mmlu-pro') is not None
    assert catalog.get_benchmark('MMLU Pro')['benchmark_id'] == 'mmlu-pro'
    assert catalog.get_benchmark('2406.01574')['benchmark_id'] == 'mmlu-pro'
    assert catalog.get_benchmark('https://huggingface.co/spaces/TIGER-Lab/MMLU-Pro')['benchmark_id'] == 'mmlu-pro'

    # URL canonicalization (arXiv /pdf/ -> /abs/, trailing slash, UTM query)
    assert catalog.find_benchmark_by_url('http://arxiv.org/pdf/2406.01574.pdf?utm_source=x')['benchmark_id'] == 'mmlu-pro'
    assert catalog.find_benchmark_by_url('https://github.com/TIGER-AI-Lab/MMLU-Pro.git/')['benchmark_id'] == 'mmlu-pro'
    assert catalog.find_benchmark_by_url('https://example.com/unrelated') is None

    # Name collision lookup
    assert len(catalog.find_benchmarks_by_name('MMLU-Pro')) == 1
    assert len(catalog.find_benchmarks_by_name('mmlu_pro')) == 1

    # Read-only fallback to vendored eval_card_registry
    fallback_bench = catalog.get_benchmark('AlpacaEval 2.0')
    assert fallback_bench is not None
    assert fallback_bench['benchmark_id'] == 'alpacaeval-2-0'

    # Invalid static rejected
    with pytest.raises(ValueError):
        catalog.upsert_benchmark({'benchmark_id': 'bad', 'static': 'invalid'})

    # Model upsert + canonicalized developer + get_model
    mid = catalog.upsert_model(_sample_model_card())
    assert mid == 'openai/gpt-4o'
    saved_model = catalog.get_model('openai/gpt-4o')
    assert saved_model is not None
    assert saved_model['developer'] == 'openai'
    assert catalog.get_model('GPT-4o-May')['id'] == 'openai/gpt-4o'
    assert catalog.get_model('gpt-4o (high)')['id'] == 'openai/gpt-4o'

    # Harness upsert & overlay layering
    hname = catalog.upsert_harness(
        {
            'name': 'inspect_ai',
            'version': '0.3.50',
            'kind': 'reference',
            'aliases': ['inspect', 'inspect-ai'],
        }
    )
    assert hname == 'inspect_ai'
    assert catalog.get_harness('inspect')['eval_library']['name'] == 'inspect_ai'
    assert catalog.get_harness('leagent-eee')['eval_library']['name'] == 'leagent_eee'
    with pytest.raises(ValueError):
        catalog.upsert_harness({'name': 'unknown', 'kind': 'reference'})

    # Organization resolution: snapshot + overlay
    assert catalog.resolve_organization('Meta') == 'meta'
    overlay = RegistryOverlay(store)
    overlay.approve_organization(
        'apr_1',
        OrganizationEntry(canonical_name='CustomLab', aliases=('custom-lab',)),
    )
    catalog.reload()
    assert catalog.resolve_organization('custom-lab') == 'CustomLab'

    # Source registry roundtrip
    sources = catalog.load_sources()
    assert len(sources) >= 1
    sources.append({'source_id': 'new_src', 'url': 'https://example.org', 'status': 'active'})
    catalog.save_sources(sources)
    catalog.reload()
    assert any(s['source_id'] == 'new_src' for s in catalog.load_sources())


# ---------------------------------------------------------------------------
# 3. ModelResolver
# ---------------------------------------------------------------------------


def test_model_resolver_strategies_and_no_silent_fabrication(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    catalog = CatalogStore(store)
    catalog.upsert_model(_sample_model_card())

    resolver = ModelResolver(catalog)

    r_exact = resolver.resolve('openai/gpt-4o')
    assert r_exact.resolved is True
    assert r_exact.strategy == 'exact_id'
    assert r_exact.model_id == 'openai/gpt-4o'

    r_norm_id = resolver.resolve('OPENAI/GPT-4O')
    assert r_norm_id.resolved is True
    assert r_norm_id.strategy == 'normalized_id'

    r_norm_dev = resolver.resolve('gpt-4o', developer_raw='OpenAI')
    assert r_norm_dev.resolved is True
    assert r_norm_dev.strategy == 'normalized_id'
    assert r_norm_dev.model_id == 'openai/gpt-4o'

    r_alias = resolver.resolve('gpt-4o-2024-05-13')
    assert r_alias.resolved is True
    assert r_alias.strategy == 'alias'
    assert r_alias.model_id == 'openai/gpt-4o'

    r_setting_str = resolver.resolve('gpt-4o-cot')
    assert r_setting_str.resolved is True
    assert r_setting_str.strategy == 'setting_alias'
    assert r_setting_str.setting_alias == 'gpt-4o-cot'
    assert r_setting_str.generation_overrides == {}

    r_setting_dict = resolver.resolve('GPT-4o (High)')
    assert r_setting_dict.resolved is True
    assert r_setting_dict.strategy == 'setting_alias'
    assert r_setting_dict.setting_alias == 'gpt-4o (high)'
    assert r_setting_dict.generation_overrides['additional_details']['reasoning_effort'] == 'high'

    r_unknown = resolver.resolve('MysteryModel-9000', developer_raw='MysteryOrg')
    assert r_unknown == ModelResolution(
        resolved=False,
        model_id=None,
        model_card=None,
        strategy='unresolved',
    )
    assert 'MysteryModel-9000' not in catalog.load_models()


# ---------------------------------------------------------------------------
# 4. Hydration & Strict EEE v0.3.0 Validation
# ---------------------------------------------------------------------------


def test_hydrate_thin_score_strict_v030_and_quarantine_reasons(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    catalog = CatalogStore(store)
    catalog.upsert_benchmark(_sample_benchmark_card())
    catalog.upsert_model(_sample_model_card())
    catalog.upsert_harness(
        {
            'name': 'inspect_ai',
            'version': '0.3.50',
            'kind': 'reference',
            'aliases': ['inspect'],
        }
    )

    thin = {
        'benchmark_id': 'mmlu-pro',
        'evaluation_name': 'MMLU-Pro',
        'model_raw': 'gpt-4o (high)',
        'developer_raw': 'OpenAI',
        'score': 78.5,
        'metric_id': 'accuracy',
        'metric_name': 'Accuracy',
        'harness': 'inspect',
        'evaluation_timestamp': '2026-12-08T10:00:00+00:00',
        'retrieved_timestamp': '1765195200',
        'generation_config': {'additional_details': {'shots': 5}},
        'uncertainty': {'standard_error': {'value': 0.4, 'method': 'analytic'}},
        'score_details_extra': {'split': 'test'},
        'source_metadata_overrides': {'additional_details': {'run_tag': 'smoke'}},
    }

    res: HydrationResult = hydrate_thin_score(thin, catalog=catalog)
    assert res.hydrated is True
    assert res.record is not None
    rec = res.record

    assert rec['schema_version'] == get_schema_version()
    assert rec['evaluation_id'] == 'MMLU-Pro/openai/gpt-4o/1765195200'
    assert rec['eval_library'] == {'name': 'inspect_ai', 'version': '0.3.50'}
    assert rec['model_info']['id'] == 'openai/gpt-4o'
    assert rec['model_info']['developer'] == 'openai'
    assert rec['model_info']['additional_details']['deployment_type'] == 'externally_managed'
    assert rec['model_info']['additional_details']['model_availability'] == 'closed_weights'
    assert rec['source_metadata']['additional_details']['run_tag'] == 'smoke'

    ev0 = rec['evaluation_results'][0]
    assert ev0['metric_config']['metric_id'] == 'accuracy'
    assert ev0['metric_config']['max_score'] == 100.0
    assert ev0['score_details']['score'] == 78.5
    assert ev0['score_details']['details']['split'] == 'test'
    assert ev0['generation_config']['generation_args']['reasoning'] is True
    assert ev0['generation_config']['additional_details']['reasoning_effort'] == 'high'
    assert ev0['generation_config']['additional_details']['shots'] == '5'
    assert ev0['generation_config']['additional_details']['setting_alias'] == 'gpt-4o (high)'

    # Strict Pydantic + semantic + registry validation
    EvaluationLog.model_validate(rec)
    ds = DatastoreSync(store.config)
    from leagent_eee.extract import stage_path_for_record

    repo_path, path_err = stage_path_for_record(rec)
    assert path_err is None
    staged = ds.stage_record(repo_path, rec)
    report = validate_aggregate(
        staged,
        repo_path=repo_path,
        available_files={repo_path},
        run_semantic_checks=True,
        registry_check=True,
        registry_overlay=RegistryOverlay(store),
    )
    assert report.valid is True, report.errors
    assert report.errors == []

    # Unknown benchmark -> quarantine
    unk_bench = hydrate_thin_score(
        {**thin, 'benchmark_id': 'nonexistent-bench', 'evaluation_name': 'NonexistentBench'},
        catalog=catalog,
    )
    assert unk_bench.hydrated is False
    assert unk_bench.reason == 'unknown_benchmark'
    assert unk_bench.quarantine_entry is not None

    # Unknown model -> quarantine
    unk_model = hydrate_thin_score(
        {**thin, 'model_raw': 'UnknownModel-7B', 'developer_raw': 'UnknownOrg'},
        catalog=catalog,
    )
    assert unk_model.hydrated is False
    assert unk_model.reason == 'unknown_model'
    assert unk_model.quarantine_entry is not None


# ---------------------------------------------------------------------------
# 5. Quarantine Deduplication & Rematch Lifecycle
# ---------------------------------------------------------------------------


def test_quarantine_score_deduplication(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    catalog = CatalogStore(store)
    catalog.upsert_benchmark(_sample_benchmark_card())

    thin = {
        'benchmark_id': 'mmlu-pro',
        'evaluation_name': 'MMLU-Pro',
        'model_raw': 'MysteryModel-7B',
        'developer_raw': 'MysteryOrg',
        'score': 74.2,
        'metric_id': 'accuracy',
        'metric_name': 'Accuracy',
        'harness': 'leagent_eee',
        'retrieved_timestamp': '1765195200',
    }
    res1 = hydrate_thin_score(thin, catalog=catalog, source_url='https://example.com/lb')
    res2 = hydrate_thin_score(thin, catalog=catalog, source_url='https://example.com/lb')
    assert res1.quarantine_entry is not None and res2.quarantine_entry is not None

    qid1 = quarantine_score(store, res1.quarantine_entry)
    qid2 = quarantine_score(store, res2.quarantine_entry)
    assert qid1 == qid2
    rows = store.read_jsonl('scores/quarantine.jsonl')
    assert len(rows) == 1
    assert rows[0]['quarantine_id'] == qid1
    assert rows[0]['status'] == 'quarantined'


def test_rematch_quarantine_resolved_still_quarantined_and_failed(tmp_path: Path) -> None:
    mock_state_api = MagicMock()
    mock_ds_api = MagicMock()
    cfg = LeagentConfig(hf_token='hf_dummy', local_cache_dir=tmp_path / 'cache', dry_run=False)
    store = StateStore(cfg, api=mock_state_api)
    store.init_repo_layout()
    ds = DatastoreSync(cfg, api=mock_ds_api)
    catalog = CatalogStore(store)
    catalog.upsert_benchmark(_sample_benchmark_card())

    # 1. Unknown model that will be added before rematch -> resolved & published
    r1 = hydrate_thin_score(
        {
            'benchmark_id': 'mmlu-pro',
            'model_raw': 'MysteryModel-7B',
            'developer_raw': 'MysteryOrg',
            'score': 74.2,
            'metric_id': 'accuracy',
            'retrieved_timestamp': '1765195200',
        },
        catalog=catalog,
        source_url='https://example.com/lb',
    )
    # 2. Unknown model that stays unknown -> still_quarantined
    r2 = hydrate_thin_score(
        {
            'benchmark_id': 'mmlu-pro',
            'model_raw': 'StillMissing-13B',
            'developer_raw': 'UnknownOrg',
            'score': 61.0,
            'metric_id': 'accuracy',
            'retrieved_timestamp': '1765195200',
        },
        catalog=catalog,
        source_url='https://example.com/lb',
    )
    # 3. Unknown model later added, but score 150.0 violates [0, 100] -> failed
    r3 = hydrate_thin_score(
        {
            'benchmark_id': 'mmlu-pro',
            'model_raw': 'MysteryModel-7B',
            'developer_raw': 'MysteryOrg',
            'score': 150.0,
            'metric_id': 'accuracy',
            'retrieved_timestamp': '1765195200',
        },
        catalog=catalog,
        source_url='https://example.com/lb',
    )
    q1 = quarantine_score(store, r1.quarantine_entry)
    q2 = quarantine_score(store, r2.quarantine_entry)
    q3 = quarantine_score(store, r3.quarantine_entry)

    # Register MysteryModel-7B in models.json
    catalog.upsert_model(
        {
            'id': 'mysteryorg/mystery-model-7b',
            'name': 'MysteryModel-7B',
            'developer': 'mysteryorg',
            'aliases': ['MysteryModel-7B'],
            'settingAliases': [],
            'deployment_type': 'self_deployed',
            'model_availability': 'open_weights',
        }
    )

    report: RematchReport = rematch_quarantine(
        store,
        catalog,
        ds,
        publish=True,
        validate=True,
    )
    assert report.total_checked == 3
    assert report.resolved_count == 1
    assert report.still_quarantined == 1
    assert report.failed_count == 1
    assert report.published_count == 1
    assert len(report.valid_files) == 1
    assert len(report.errors) == 1

    mock_ds_api.create_commit.assert_called_once()
    assert mock_ds_api.create_commit.call_args.kwargs['repo_id'] == 'deeplumiere/EEE_datastore'

    after = {row['quarantine_id']: row for row in store.read_jsonl('scores/quarantine.jsonl')}
    assert after[q1]['status'] == 'resolved'
    assert after[q1]['resolved_at'] is not None
    assert after[q2]['status'] == 'quarantined'
    assert after[q3]['status'] == 'failed'
    assert '150.0' in after[q3]['error']


def test_rematch_quarantine_publish_failure_does_not_mark_resolved(tmp_path: Path) -> None:
    mock_state_api = MagicMock()
    mock_ds_api = MagicMock()
    mock_ds_api.create_commit.side_effect = RuntimeError('HF Hub 503 unavailable')

    cfg = LeagentConfig(hf_token='hf_dummy', local_cache_dir=tmp_path / 'cache', dry_run=False)
    store = StateStore(cfg, api=mock_state_api)
    store.init_repo_layout()
    ds = DatastoreSync(cfg, api=mock_ds_api)
    catalog = CatalogStore(store)
    catalog.upsert_benchmark(_sample_benchmark_card())

    res = hydrate_thin_score(
        {
            'benchmark_id': 'mmlu-pro',
            'model_raw': 'openai/gpt-4o',
            'score': 80.0,
            'metric_id': 'accuracy',
            'retrieved_timestamp': '1765195200',
        },
        catalog=catalog,
    )
    assert res.reason == 'unknown_model'
    qid = quarantine_score(store, res.quarantine_entry)

    catalog.upsert_model(_sample_model_card())

    with pytest.raises(RuntimeError, match='503'):
        rematch_quarantine(store, catalog, ds, publish=True, validate=True)

    # CRITICAL: quarantine.jsonl must still show 'quarantined' so next run retries!
    rows = store.read_jsonl('scores/quarantine.jsonl')
    assert len(rows) == 1
    assert rows[0]['quarantine_id'] == qid
    assert rows[0]['status'] == 'quarantined'
    assert rows[0]['resolved_at'] is None
