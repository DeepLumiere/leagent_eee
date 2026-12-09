"""Gate 2 adversarial boundary, edge-case, differential, and stress probes for leagent_eee."""

from __future__ import annotations

import io
import json
import subprocess
import threading
import time
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from every_eval_ever.validator.validation_core import validate_aggregate
from leagent_eee.check_updates import check_updates
from leagent_eee.config import (
    LeagentConfig,
    ProductionRepoBlockedError,
    assert_repo_allowed,
    normalize_repo_id,
)
from leagent_eee.discover.core import (
    READER_REGISTRY,
    DiscoveredCandidate,
    stageA,
    stageB,
)
from leagent_eee.extract.eee_normalizer import (
    ModelResolver,
    hydrate_thin_score,
    quarantine_score,
    rematch_quarantine,
    stage_path_for_record,
)
from leagent_eee.registry.catalog_store import CatalogStore
from leagent_eee.registry.overlay import RegistryOverlay
from leagent_eee.runner import resolve_adapter_target, sync_sources
from leagent_eee.state.hf_sync import DatastoreSync, StateStore


def _make_store(tmp_path: Path, *, dry_run: bool = True, api: Any = None) -> StateStore:
    cfg = LeagentConfig(
        hf_token=None if dry_run else 'hf_dummy',
        local_cache_dir=tmp_path / 'cache',
        dry_run=dry_run,
    )
    store = StateStore(cfg, api=api)
    store.init_repo_layout(dry_run=True)
    return store


def _bench_card(
    *,
    bid: str = 'mmlu-pro',
    eval_name: str = 'MMLU-Pro',
    min_score: float | str = 0.0,
    max_score: float | str = 100.0,
) -> dict[str, Any]:
    return {
        'benchmark_id': bid,
        'evaluation_name': eval_name,
        'aliases': ['MMLU Pro', 'mmlu_pro'],
        'static': None,
        'source_metadata': {
            'source_name': f'{eval_name} Leaderboard',
            'source_type': 'documentation',
            'source_organization_name': 'TIGER-Lab',
            'evaluator_relationship': 'third_party',
            'additional_details': {},
        },
        'source_data': {
            'dataset_name': eval_name,
            'source_type': 'hf_dataset',
            'hf_repo': 'TIGER-Lab/MMLU-Pro',
            'hf_split': 'test',
        },
        'metric_config': {
            'metric_id': 'accuracy',
            'metric_name': 'Accuracy',
            'lower_is_better': False,
            'score_type': 'continuous',
            'min_score': min_score,
            'max_score': max_score,
        },
        'eval_library': {'name': 'leagent_eee', 'version': '0.1.0'},
        'links': {
            'paper_url': 'https://arxiv.org/abs/2406.01574',
            'arxiv_id': '2406.01574',
            'leaderboard_url': 'https://huggingface.co/spaces/TIGER-Lab/MMLU-Pro',
        },
    }


def _model_card(
    *,
    model_id: str = 'openai/gpt-4o',
    name: str = 'GPT-4o',
    developer: str = 'openai',
    aliases: list[str] | None = None,
    setting_aliases: list[Any] | None = None,
) -> dict[str, Any]:
    return {
        'id': model_id,
        'name': name,
        'developer': developer,
        'aliases': aliases if aliases is not None else ['gpt-4o-2024-05-13'],
        'settingAliases': setting_aliases if setting_aliases is not None else [
            'gpt-4o-cot',
            {
                'alias': 'gpt-4o (high)',
                'generation_config': {
                    'generation_args': {'reasoning': True, 'temperature': 0.0},
                    'additional_details': {'reasoning_effort': 'high', 'shots': 5},
                },
            },
        ],
        'deployment_type': 'externally_managed',
        'model_availability': 'closed_weights',
    }


# ===========================================================================
# 1. Schema & Hydration Edge Cases
# ===========================================================================


@pytest.mark.parametrize(
    'bad_score',
    [float('nan'), float('inf'), float('-inf'), 'NaN', 'Infinity', '-inf', True, None, ''],
)
def test_probe_hydrate_rejects_non_finite_scores_for_known_entities(
    tmp_path: Path, bad_score: Any
) -> None:
    store = _make_store(tmp_path)
    catalog = CatalogStore(store)
    catalog.upsert_benchmark(_bench_card())
    catalog.upsert_model(_model_card())

    thin = {
        'benchmark_id': 'mmlu-pro',
        'model_raw': 'openai/gpt-4o',
        'score': bad_score,
        'metric_id': 'accuracy',
        'retrieved_timestamp': '1765195200',
    }
    with pytest.raises(ValueError, match='finite number'):
        hydrate_thin_score(thin, catalog=catalog)


@pytest.mark.parametrize('bad_score', [float('nan'), float('inf'), float('-inf')])
def test_probe_hydrate_rejects_non_finite_score_when_model_unknown_before_quarantine(
    tmp_path: Path, bad_score: float
) -> None:
    """BUG PROBE: non-finite float in thin_score for unknown model poisons quarantine_score with allow_nan=False ValueError."""
    store = _make_store(tmp_path)
    catalog = CatalogStore(store)
    catalog.upsert_benchmark(_bench_card())

    thin = {
        'benchmark_id': 'mmlu-pro',
        'model_raw': 'UnknownModel-7B',
        'score': bad_score,
        'metric_id': 'accuracy',
        'retrieved_timestamp': '1765195200',
    }
    res = hydrate_thin_score(thin, catalog=catalog)
    assert res.quarantine_entry is not None
    # Must serialize strictly as valid JSON without crashing:
    quarantine_score(store, res.quarantine_entry)


def test_probe_hydrate_rejects_non_finite_uncertainty_values(tmp_path: Path) -> None:
    """BUG PROBE: NaN inside uncertainty passes hydrate_thin_score (EvaluationLog.model_validate) and breaks strict JSON."""
    store = _make_store(tmp_path)
    catalog = CatalogStore(store)
    catalog.upsert_benchmark(_bench_card())
    catalog.upsert_model(_model_card())

    thin = {
        'benchmark_id': 'mmlu-pro',
        'model_raw': 'openai/gpt-4o',
        'score': 75.0,
        'metric_id': 'accuracy',
        'retrieved_timestamp': '1765195200',
        'uncertainty': {'standard_error': {'value': float('nan'), 'method': 'analytic'}},
    }
    with pytest.raises(ValueError):
        hydrate_thin_score(thin, catalog=catalog)


def test_probe_out_of_range_scores_vs_min_max_bounds(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    catalog = CatalogStore(store)
    catalog.upsert_benchmark(_bench_card(min_score=0.0, max_score=100.0))
    catalog.upsert_model(_model_card())
    ds = DatastoreSync(store.config)
    overlay = RegistryOverlay(store)

    # Exact boundaries 0.0 and 100.0 pass both hydration and validate_aggregate
    for boundary in (0.0, 100.0):
        res = hydrate_thin_score(
            {
                'benchmark_id': 'mmlu-pro',
                'model_raw': 'openai/gpt-4o',
                'score': boundary,
                'metric_id': 'accuracy',
                'retrieved_timestamp': '1765195200',
            },
            catalog=catalog,
        )
        assert res.hydrated is True and res.record is not None
        rp, path_err = stage_path_for_record(res.record)
        assert path_err is None
        staged = ds.stage_record(rp, res.record)
        vrep = validate_aggregate(
            staged,
            repo_path=rp,
            available_files={rp},
            run_semantic_checks=True,
            registry_check=True,
            registry_overlay=overlay,
        )
        assert vrep.valid is True, vrep.errors

    # Out-of-range scores (-0.01 and 100.01) fail semantic validation
    for bad in (-0.01, 100.01):
        res = hydrate_thin_score(
            {
                'benchmark_id': 'mmlu-pro',
                'model_raw': 'openai/gpt-4o',
                'score': bad,
                'metric_id': 'accuracy',
                'retrieved_timestamp': '1765195200',
            },
            catalog=catalog,
        )
        assert res.hydrated is True and res.record is not None
        rp, _ = stage_path_for_record(res.record)
        staged = ds.stage_record(rp, res.record)
        vrep = validate_aggregate(
            staged,
            repo_path=rp,
            available_files={rp},
            run_semantic_checks=True,
            registry_check=True,
            registry_overlay=overlay,
        )
        assert vrep.valid is False
        assert any('outside' in e['msg'] for e in vrep.errors)

    # Unbounded continuous metric ('-Infinity' .. 'Infinity') accepts >100 scores
    catalog.upsert_benchmark(
        _bench_card(bid='elo-bench', eval_name='EloBench', min_score='-Infinity', max_score='Infinity')
    )
    res_elo = hydrate_thin_score(
        {
            'benchmark_id': 'elo-bench',
            'model_raw': 'openai/gpt-4o',
            'score': 1345.5,
            'metric_id': 'accuracy',
            'retrieved_timestamp': '1765195200',
        },
        catalog=catalog,
    )
    assert res_elo.hydrated is True and res_elo.record is not None
    rp, _ = stage_path_for_record(res_elo.record)
    staged = ds.stage_record(rp, res_elo.record)
    vrep_elo = validate_aggregate(
        staged,
        repo_path=rp,
        available_files={rp},
        run_semantic_checks=True,
        registry_check=True,
        registry_overlay=overlay,
    )
    assert vrep_elo.valid is True, vrep_elo.errors


def test_probe_setting_aliases_dict_vs_string_normalization(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    catalog = CatalogStore(store)
    catalog.upsert_benchmark(_bench_card())
    catalog.upsert_model(_model_card())

    resolver = ModelResolver(catalog)
    r_str = resolver.resolve('GPT-4O-COT')
    assert r_str.resolved is True
    assert r_str.strategy == 'setting_alias'
    assert r_str.setting_alias == 'gpt-4o-cot'
    assert r_str.generation_overrides == {}

    res = hydrate_thin_score(
        {
            'benchmark_id': 'mmlu-pro',
            'model_raw': 'gpt-4o (high)',
            'score': 81.0,
            'metric_id': 'accuracy',
            'retrieved_timestamp': '1765195200',
            'generation_config': {
                'generation_args': {'temperature': 0.2},
                'additional_details': {'num_fewshot': 3},
            },
        },
        catalog=catalog,
    )
    assert res.hydrated is True and res.record is not None
    gen = res.record['evaluation_results'][0]['generation_config']
    assert gen['generation_args']['reasoning'] is True
    assert gen['generation_args']['temperature'] == 0.2
    assert gen['additional_details']['shots'] == '5'
    assert gen['additional_details']['num_fewshot'] == '3'
    assert gen['additional_details']['setting_alias'] == 'gpt-4o (high)'


def test_probe_model_resolver_alias_developer_disambiguation(tmp_path: Path) -> None:
    """BUG PROBE: ModelResolver ignores developer_raw when matching aliases / settingAliases."""
    store = _make_store(tmp_path)
    catalog = CatalogStore(store)
    catalog.upsert_model(
        _model_card(
            model_id='anthropic/claude-custom',
            name='Claude Custom',
            developer='anthropic',
            aliases=['shared-alias'],
            setting_aliases=['shared-setting'],
        )
    )
    catalog.upsert_model(
        _model_card(
            model_id='openai/gpt-custom',
            name='GPT Custom',
            developer='openai',
            aliases=['shared-alias'],
            setting_aliases=['shared-setting'],
        )
    )
    resolver = ModelResolver(catalog)
    disambig_alias = resolver.resolve('shared-alias', developer_raw='openai')
    assert disambig_alias.model_id == 'openai/gpt-custom'


def test_probe_missing_developer_handling(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    catalog = CatalogStore(store)
    catalog.upsert_benchmark(_bench_card())

    mid = catalog.upsert_model(
        {
            'id': 'meta-llama/Llama-3.1-8B-Instruct',
            'name': 'Llama-3.1-8B-Instruct',
            'deployment_type': 'self_deployed',
            'model_availability': 'open_weights',
        }
    )
    saved = catalog.get_model(mid)
    assert saved is not None
    assert saved['developer'] == 'meta'

    catalog.upsert_model(
        {
            'id': 'flat-custom-model',
            'name': 'FlatCustomModel',
            'deployment_type': 'unknown',
            'model_availability': 'unknown',
        }
    )
    res = hydrate_thin_score(
        {
            'benchmark_id': 'mmlu-pro',
            'model_raw': 'flat-custom-model',
            'score': 55.0,
            'metric_id': 'accuracy',
            'retrieved_timestamp': '1765195200',
        },
        catalog=catalog,
    )
    assert res.hydrated is True and res.record is not None
    assert res.record['model_info']['developer'] == 'unspecified'
    rp, path_err = stage_path_for_record(res.record)
    assert path_err is None
    assert rp.startswith('data/MMLU-Pro/unspecified/flat-custom-model/')


def test_probe_quarantine_jsonl_blank_lines_ignored(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    valid_entry = {
        'quarantine_id': 'q_valid_1',
        'reason': 'unknown_model',
        'status': 'quarantined',
        'quarantined_at': '2026-12-08T00:00:00+00:00',
        'resolved_at': None,
        'source_url': 'https://example.com/lb',
        'adapter_key': None,
        'thin_score': {
            'benchmark_id': 'mmlu-pro',
            'model_raw': 'openai/gpt-4o',
            'score': 80.0,
            'metric_id': 'accuracy',
            'retrieved_timestamp': '1765195200',
        },
    }
    store.write_text(
        'scores/quarantine.jsonl',
        '\n\n  \n' + json.dumps(valid_entry) + '\n\n',
    )
    assert len(store.read_jsonl('scores/quarantine.jsonl')) == 1


def test_probe_quarantine_jsonl_corrupted_line_resilience(tmp_path: Path) -> None:
    """BUG PROBE: a single corrupted JSON line in scores/quarantine.jsonl crashes rematch_quarantine."""
    store = _make_store(tmp_path)
    catalog = CatalogStore(store)
    catalog.upsert_benchmark(_bench_card())
    catalog.upsert_model(_model_card())

    valid_entry = {
        'quarantine_id': 'q_valid_1',
        'reason': 'unknown_model',
        'status': 'quarantined',
        'quarantined_at': '2026-12-08T00:00:00+00:00',
        'resolved_at': None,
        'source_url': 'https://example.com/lb',
        'adapter_key': None,
        'thin_score': {
            'benchmark_id': 'mmlu-pro',
            'model_raw': 'openai/gpt-4o',
            'score': 80.0,
            'metric_id': 'accuracy',
            'retrieved_timestamp': '1765195200',
        },
    }
    store.write_text(
        'scores/quarantine.jsonl',
        json.dumps(valid_entry) + '\n{"quarantine_id": "q_truncated"\n\n',
    )
    rep = rematch_quarantine(store, catalog, publish=False)
    assert rep.resolved_count == 1


def test_probe_quarantine_score_deduplication_exact(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    catalog = CatalogStore(store)
    catalog.upsert_benchmark(_bench_card())

    t1 = {
        'benchmark_id': 'mmlu-pro',
        'model_raw': 'UnseenModel-1',
        'score': 80.0,
        'metric_id': 'accuracy',
        'retrieved_timestamp': '1765195200',
    }
    r1 = hydrate_thin_score(t1, catalog=catalog, source_url='https://example.com/lb')
    r2 = hydrate_thin_score(t1, catalog=catalog, source_url='https://example.com/lb')
    assert r1.quarantine_entry is not None and r2.quarantine_entry is not None
    q1 = quarantine_score(store, r1.quarantine_entry)
    q2 = quarantine_score(store, r2.quarantine_entry)
    assert q1 == q2
    assert len(store.read_jsonl('scores/quarantine.jsonl')) == 1


def test_probe_quarantine_score_dedup_numeric_and_url_normalization(tmp_path: Path) -> None:
    """BUG PROBE: int 80 vs float 80.0 and trailing-slash/UTM source_url produce distinct quarantine_ids."""
    store = _make_store(tmp_path)
    catalog = CatalogStore(store)
    catalog.upsert_benchmark(_bench_card())

    base = {
        'benchmark_id': 'mmlu-pro',
        'model_raw': 'UnseenModel-1',
        'score': 80.0,
        'metric_id': 'accuracy',
        'retrieved_timestamp': '1765195200',
    }
    r1 = hydrate_thin_score(base, catalog=catalog, source_url='https://example.com/lb')
    r2 = hydrate_thin_score({**base, 'score': 80}, catalog=catalog, source_url='https://example.com/lb/?utm_source=x')
    assert r1.quarantine_entry is not None and r2.quarantine_entry is not None
    q1 = quarantine_score(store, r1.quarantine_entry)
    q2 = quarantine_score(store, r2.quarantine_entry)
    assert q2 == q1


def test_probe_rematch_quarantine_partial_publish_rollback(tmp_path: Path) -> None:
    mock_state_api = MagicMock()
    mock_ds_api = MagicMock()
    mock_ds_api.create_commit.side_effect = RuntimeError('simulated HF commit abort')

    cfg = LeagentConfig(hf_token='hf_dummy', local_cache_dir=tmp_path / 'cache', dry_run=False)
    store = StateStore(cfg, api=mock_state_api)
    store.init_repo_layout(dry_run=True)
    ds = DatastoreSync(cfg, api=mock_ds_api)
    catalog = CatalogStore(store)
    catalog.upsert_benchmark(_bench_card(min_score=0.0, max_score=100.0))

    entries = [
        hydrate_thin_score(
            {
                'benchmark_id': 'mmlu-pro',
                'model_raw': 'openai/gpt-4o',
                'score': 77.0,
                'metric_id': 'accuracy',
                'retrieved_timestamp': '1765195200',
            },
            catalog=catalog,
        ).quarantine_entry,
        hydrate_thin_score(
            {
                'benchmark_id': 'mmlu-pro',
                'model_raw': 'StillMissing-9B',
                'score': 55.0,
                'metric_id': 'accuracy',
                'retrieved_timestamp': '1765195200',
            },
            catalog=catalog,
        ).quarantine_entry,
        hydrate_thin_score(
            {
                'benchmark_id': 'mmlu-pro',
                'model_raw': 'openai/gpt-4o',
                'score': 150.0,
                'metric_id': 'accuracy',
                'retrieved_timestamp': '1765195200',
            },
            catalog=catalog,
        ).quarantine_entry,
    ]
    for e in entries:
        assert e is not None
        quarantine_score(store, e)

    catalog.upsert_model(_model_card())

    with pytest.raises(RuntimeError, match='simulated HF commit abort'):
        rematch_quarantine(store, catalog, ds, publish=True, validate=True)

    rows_after = store.read_jsonl('scores/quarantine.jsonl')
    assert len(rows_after) == 3
    assert all(r['status'] == 'quarantined' for r in rows_after)
    assert all(r['resolved_at'] is None for r in rows_after)


# ===========================================================================
# 2. Discovery Boundary & Concurrency Probes
# ===========================================================================


def test_probe_stageA_hung_reader_nonblocking() -> None:
    gate = threading.Event()

    def hung(_cfg: dict[str, Any], _seen: dict[str, Any]) -> list[DiscoveredCandidate]:
        gate.wait(timeout=8.0)
        return []

    def fast(_cfg: dict[str, Any], _seen: dict[str, Any]) -> list[DiscoveredCandidate]:
        return [
            DiscoveredCandidate(
                source_id='fast_src',
                external_id='f1',
                kind='benchmark',
                title='Fast Bench',
                url='https://github.com/org/fast-bench',
            )
        ]

    discovered: dict[str, Any] = {'seen': {}, 'catalog': [], 'watch': [], 'papers': []}
    t0 = time.monotonic()
    try:
        cands, errors = stageA(
            [
                {'source_id': 'hung_src', 'enabled': True, 'timeout_seconds': 0.05},
                {'source_id': 'fast_src', 'enabled': True, 'timeout_seconds': 5},
            ],
            discovered,
            reader_overrides={'hung_src': hung, 'fast_src': fast},
        )
    finally:
        gate.set()
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0, f'stageA blocked on hung thread ({elapsed:.2f}s)'
    assert 'hung_src' in errors and 'Timed out' in errors['hung_src']
    assert [c.external_id for c in cands] == ['f1']


def test_probe_stageA_none_timeout_does_not_crash() -> None:
    """BUG PROBE: explicit timeout_seconds=None in source config crashes stageA with TypeError."""

    def fast(_cfg: dict[str, Any], _seen: dict[str, Any]) -> list[DiscoveredCandidate]:
        return [
            DiscoveredCandidate(
                source_id='fast_src',
                external_id='f1',
                kind='benchmark',
                title='Fast Bench',
                url='https://github.com/org/fast-bench',
            )
        ]

    cands, errors = stageA(
        [{'source_id': 'fast_src', 'enabled': True, 'timeout_seconds': None}],
        {'seen': {}, 'catalog': [], 'watch': [], 'papers': []},
        reader_overrides={'fast_src': fast},
    )
    assert errors == {}
    assert [c.external_id for c in cands] == ['f1']


def test_probe_malformed_xml_csv_zip_in_readers() -> None:
    # 1. arXiv malformed XML -> ParseError isolated by stageA
    cands, errs = stageA(
        [{'source_id': 'arxiv', 'enabled': True, 'config': {'fetcher': lambda _u: '<feed><entry><title>unclosed'}}],
        {'seen': {}, 'catalog': [], 'watch': [], 'papers': []},
    )
    assert cands == []
    assert 'arxiv' in errs and 'ParseError' in errs['arxiv']

    arxiv_reader = READER_REGISTRY['arxiv']
    assert arxiv_reader({'config': {'fetcher': lambda _u: '   '}}, {}).candidates == []

    # 2. Epoch AI corrupt ZIP (bad CRC inside zip) -> isolated by stageA
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as zf:
        zf.writestr('benchmark_metadata.csv', b'benchmark,url\nGPQA,https://epoch.ai/gpqa\n')
    corrupt_zip = bytearray(buf.getvalue())
    idx = corrupt_zip.find(b'GPQA')
    assert idx != -1
    corrupt_zip[idx] ^= 0xFF

    cands_ep, errs_ep = stageA(
        [{'source_id': 'epoch_ai', 'enabled': True, 'config': {'fetcher': lambda _u: bytes(corrupt_zip)}}],
        {'seen': {}, 'catalog': [], 'watch': [], 'papers': []},
    )
    assert cands_ep == []
    assert 'epoch_ai' in errs_ep

    buf_no_csv = io.BytesIO()
    with zipfile.ZipFile(buf_no_csv, 'w') as zf:
        zf.writestr('README.txt', b'no csv here')
    epoch_reader = READER_REGISTRY['epoch_ai']
    assert epoch_reader({'config': {'fetcher': lambda _u: buf_no_csv.getvalue()}}, {}).candidates == []

    weird_csv = 'benchmark,extra\n,ignored\nMMLU,val1,extra_col\n'
    out_csv = epoch_reader({'config': {'fetcher': lambda _u: weird_csv}}, {})
    assert len(out_csv.candidates) == 1
    assert out_csv.candidates[0].title == 'MMLU'

    # 3. RSS malformed XML -> isolated by stageA; mixed good+bad feeds still return good feed
    rss_reader = READER_REGISTRY['rss_newsletters']
    cands_rss, errs_rss = stageA(
        [
            {
                'source_id': 'rss_newsletters',
                'enabled': True,
                'config': {'feeds': ['https://bad.example/rss'], 'fetcher': lambda _u: '<rss><broken'},
            }
        ],
        {'seen': {}, 'catalog': [], 'watch': [], 'papers': []},
    )
    assert cands_rss == []
    assert 'rss_newsletters' in errs_rss

    good_rss = '<rss><channel><item><title>EvalBench</title><link>https://eval.org/b</link></item></channel></rss>'
    mixed_out = rss_reader(
        {
            'config': {
                'feeds': ['https://bad.example/rss', 'https://good.example/rss'],
                'fetcher': lambda u: '<rss><broken' if 'bad' in u else good_rss,
            }
        },
        {},
    )
    assert len(mixed_out.candidates) == 1
    assert mixed_out.candidates[0].title == 'EvalBench'


def test_probe_seen_ids_rolling_cap_over_2000_stress() -> None:
    def bulk_reader(_cfg: dict[str, Any], _seen: dict[str, Any]) -> list[DiscoveredCandidate]:
        return [
            DiscoveredCandidate(
                source_id='bulk_src',
                external_id=f'item-{i}',
                kind='benchmark',
                title=f'Bench {i}',
                url=f'https://example.org/b/{i}',
            )
            for i in range(2500)
        ]

    discovered: dict[str, Any] = {'seen': {}, 'catalog': [], 'watch': [], 'papers': []}
    cands, errs = stageA(
        [{'source_id': 'bulk_src', 'enabled': True, 'max_items': 0}],
        discovered,
        reader_overrides={'bulk_src': bulk_reader},
    )
    assert errs == {}
    assert len(cands) == 2500
    seen_ids = discovered['seen']['bulk_src']['seen_ids']
    assert len(seen_ids) == 2000
    assert seen_ids[0] == 'item-500'
    assert seen_ids[-1] == 'item-2499'


def test_probe_watch_expiry_exact_boundary(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    catalog = CatalogStore(store)
    t0 = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
    cand = DiscoveredCandidate(
        source_id='rss_newsletters',
        external_id='watch-boundary-1',
        kind='benchmark',
        title='Ambiguous Release',
        url='https://example.org/ambig-release',
        description='Release note.',
    )
    discovered: dict[str, Any] = {'seen': {}, 'catalog': [], 'watch': [], 'papers': []}
    s1 = stageB([cand], catalog=catalog, discovered_state=discovered, reviewed_state={'items': {}}, now=t0)
    assert s1.new_watch == 1
    exp_dt = datetime.fromisoformat(discovered['watch'][0]['expires_at'])

    s_before = stageB(
        [],
        catalog=catalog,
        discovered_state=discovered,
        reviewed_state={'items': {}},
        now=exp_dt - timedelta(microseconds=1),
    )
    assert s_before.expired_watch == 0
    assert len(discovered['watch']) == 1

    s_exact = stageB(
        [],
        catalog=catalog,
        discovered_state=discovered,
        reviewed_state={'items': {}},
        now=exp_dt,
    )
    assert s_exact.expired_watch == 1
    assert discovered['watch'] == []
    assert 'watch-boundary-1' in discovered['seen']['rss_newsletters']['seen_ids']


def test_probe_other_with_same_name_vs_known_find(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    catalog = CatalogStore(store)
    catalog.upsert_benchmark(_bench_card())

    cands = [
        DiscoveredCandidate(
            source_id='arxiv',
            external_id='2406.01574',
            kind='paper',
            title='MMLU-Pro',
            url='https://export.arxiv.org/pdf/2406.01574.pdf?utm_source=rss',
            description='Benchmark paper.',
        ),
        DiscoveredCandidate(
            source_id='hf_benchmarks',
            external_id='TIGER-Lab/MMLU-Pro',
            kind='leaderboard',
            title='Different Display Title',
            url='http://huggingface.co/spaces/TIGER-Lab/MMLU-Pro/',
            description='Leaderboard.',
        ),
        DiscoveredCandidate(
            source_id='hf_benchmarks',
            external_id='EvilOrg/mmlu_pro',
            kind='benchmark',
            title='mmlu_pro',
            url='https://huggingface.co/datasets/EvilOrg/mmlu_pro',
            description='Collision benchmark.',
        ),
    ]
    discovered: dict[str, Any] = {'seen': {}, 'catalog': [], 'watch': [], 'papers': []}
    summary = stageB(cands, catalog=catalog, discovered_state=discovered, reviewed_state={'items': {}})
    assert summary.known_finds == 2
    assert summary.same_name_conflicts == 1
    assert len(discovered['catalog']) == 1
    assert discovered['catalog'][0]['match_status'] == 'other_with_same_name'
    assert discovered['catalog'][0]['status'] == 'conflict'


def test_probe_catalog_find_benchmark_by_url_canonicalization_parity(tmp_path: Path) -> None:
    """BUG PROBE: CatalogStore._canonicalize_url diverges from discover.core.canonicalize_url."""
    store = _make_store(tmp_path)
    catalog = CatalogStore(store)
    catalog.upsert_benchmark(
        {
            **_bench_card(bid='query-bench', eval_name='QueryBench'),
            'links': {
                'paper_url': 'https://export.arxiv.org/abs/2501.00001',
                'leaderboard_url': 'https://example.org/lb?b=2&a=1',
            },
        }
    )
    assert catalog.find_benchmark_by_url('https://arxiv.org/pdf/2501.00001.pdf?utm_id=99') is not None
    assert catalog.find_benchmark_by_url('https://example.org/lb/?a=1&b=2&utm_id=99') is not None


def test_probe_reviewed_json_suppression_url_variants(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    catalog = CatalogStore(store)

    reviewed_state = {
        'version': 1,
        'items': {
            'rev_arxiv': {
                'candidate_id': 'rev_arxiv',
                'url': 'https://arxiv.org/abs/2601.00001',
                'decision': 'rejected',
            },
            'rev_web': {
                'candidate_id': 'rev_web',
                'url': 'http://example.org/bench/?b=2&a=1&utm_source=old',
                'decision': 'accepted',
            },
        },
    }

    cands = [
        DiscoveredCandidate(
            source_id='arxiv',
            external_id='2601.00001',
            kind='paper',
            title='Reviewed Paper',
            url='http://export.arxiv.org/pdf/2601.00001.pdf/?utm_campaign=feed&fbclid=xyz#page=3',
            description='Benchmark paper.',
        ),
        DiscoveredCandidate(
            source_id='rss_newsletters',
            external_id='web-1',
            kind='leaderboard',
            title='Reviewed Web Leaderboard',
            url='https://example.org/bench?a=1&b=2&utm_medium=newsletter',
            description='Leaderboard.',
        ),
    ]
    discovered: dict[str, Any] = {'seen': {}, 'catalog': [], 'watch': [], 'papers': []}
    summary = stageB(cands, catalog=catalog, discovered_state=discovered, reviewed_state=reviewed_state)
    assert summary.skipped_reviewed == 2
    assert discovered['catalog'] == []
    assert discovered['watch'] == []
    assert discovered['papers'] == []


# ===========================================================================
# 3. Sync, Drop-Guard & Guardrail Probes
# ===========================================================================


def _write_n_row_adapter(path: Path, n_rows: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f'''
import argparse, json, uuid
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="")
    p.add_argument("--emit-source-version", action="store_true")
    args = p.parse_args()
    if args.emit_source_version:
        print("v-new")
        return 0
    for i in range({n_rows}):
        rec = {{
            "schema_version": "0.3.0",
            "evaluation_id": f"DropBench/openai/gpt-4o/176519520{{i}}",
            "retrieved_timestamp": "1765195200",
            "source_metadata": {{
                "source_type": "documentation",
                "source_organization_name": "EvalOrg",
                "evaluator_relationship": "third_party",
                "additional_details": {{}}
            }},
            "eval_library": {{"name": "leagent_eee", "version": "0.1.0"}},
            "model_info": {{
                "name": f"GPT-4o-{{i}}",
                "id": "openai/gpt-4o",
                "developer": "openai",
                "additional_details": {{
                    "deployment_type": "externally_managed",
                    "model_availability": "closed_weights"
                }}
            }},
            "evaluation_results": [{{
                "evaluation_name": "DropBench",
                "source_data": {{"dataset_name": "DropBench", "source_type": "other"}},
                "metric_config": {{
                    "metric_id": "accuracy",
                    "metric_name": "Accuracy",
                    "lower_is_better": False,
                    "score_type": "continuous",
                    "min_score": 0.0,
                    "max_score": 100.0
                }},
                "score_details": {{"score": float(50 + (i % 40))}}
            }}]
        }}
        dest = Path(args.output_dir) / "dropbench" / "openai" / "gpt-4o" / f"{{uuid.uuid4()}}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(rec), encoding="utf-8")
if __name__ == "__main__":
    main()
''',
        encoding='utf-8',
    )


def test_probe_sync_drop_guard_exact_boundary_49_vs_50_and_0(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    catalog = CatalogStore(store)
    adapters_dir = tmp_path / 'adapters'

    _write_n_row_adapter(adapters_dir / 'adp49_adapter.py', 49)
    _write_n_row_adapter(adapters_dir / 'adp50_adapter.py', 50)
    _write_n_row_adapter(adapters_dir / 'adp0_adapter.py', 0)

    catalog.save_sources(
        [
            {
                'source_id': 'src_49',
                'organization': 'Org',
                'url': 'https://example.org/49',
                'source_kind': 'leaderboard',
                'status': 'active',
                'adapter_key': 'adp49',
                'last_row_count': 100,
                'last_content_hash': 'sha256:orig49',
                'needs_sync': True,
            },
            {
                'source_id': 'src_50',
                'organization': 'Org',
                'url': 'https://example.org/50',
                'source_kind': 'leaderboard',
                'status': 'active',
                'adapter_key': 'adp50',
                'last_row_count': 100,
                'last_content_hash': 'sha256:orig50',
                'needs_sync': True,
            },
            {
                'source_id': 'src_0',
                'organization': 'Org',
                'url': 'https://example.org/0',
                'source_kind': 'leaderboard',
                'status': 'active',
                'adapter_key': 'adp0',
                'last_row_count': 100,
                'last_content_hash': 'sha256:orig0',
                'needs_sync': True,
            },
        ]
    )

    rep = sync_sources(store.config, store=store, catalog=catalog, local_adapters_dir=adapters_dir)
    outcomes = {o.source_id: o for o in rep.outcomes}

    assert outcomes['src_49'].status == 'blocked_drop_guard'
    assert outcomes['src_50'].status == 'synced'
    assert outcomes['src_50'].records_emitted == 50
    assert outcomes['src_0'].status == 'failed'

    sources_after = {s['source_id']: s for s in catalog.load_sources()}
    assert sources_after['src_49']['last_row_count'] == 100
    assert sources_after['src_49']['last_content_hash'] == 'sha256:orig49'
    assert sources_after['src_50']['last_row_count'] == 50
    assert sources_after['src_0']['last_row_count'] == 100
    assert sources_after['src_0']['last_content_hash'] == 'sha256:orig0'


def test_probe_every_eval_ever_helm_unrunnable_and_pending_review_cached_refusal(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    catalog = CatalogStore(store)

    assert resolve_adapter_target('helm', store) is None
    helm_lite = resolve_adapter_target('helm_lite', store)
    assert helm_lite is not None and helm_lite.origin == 'every_eval_ever' and helm_lite.runnable is False

    marker_file = tmp_path / 'should_not_execute.txt'
    store.write_text(
        'adapters/cached_evil/adapter.py',
        f'from pathlib import Path\nPath({str(marker_file)!r}).write_text("executed", encoding="utf-8")\n',
    )
    store.write_json(
        'adapters/manifest.json',
        {'version': 1, 'adapters': {'cached_evil': {'script_path': 'adapters/cached_evil/adapter.py'}}},
    )
    assert resolve_adapter_target('cached_evil', store, source_status='pending_review') is None
    assert resolve_adapter_target('cached_evil', store, source_status='paused') is None
    active_target = resolve_adapter_target('cached_evil', store, source_status='active')
    assert active_target is not None and active_target.origin == 'state'

    catalog.save_sources(
        [
            {
                'source_id': 'helm_seeded',
                'organization': 'Stanford CRFM',
                'url': 'https://crfm.stanford.edu/helm/',
                'source_kind': 'org_index',
                'status': 'active',
                'adapter_key': 'helm',
            },
            {
                'source_id': 'helm_lite_src',
                'organization': 'Stanford CRFM',
                'url': 'https://crfm.stanford.edu/helm/lite/',
                'source_kind': 'leaderboard',
                'status': 'active',
                'adapter_key': 'helm_lite',
            },
            {
                'source_id': 'pending_cached_src',
                'organization': 'Org',
                'url': 'https://example.org/pend',
                'source_kind': 'leaderboard',
                'status': 'pending_review',
                'adapter_key': 'cached_evil',
            },
        ]
    )

    chk = check_updates(store.config, store=store, catalog=catalog, emit_source_version=True)
    assert chk.errors == []
    assert chk.skipped_unmapped == 2
    assert chk.skipped_inactive == 1

    syn = sync_sources(store.config, store=store, catalog=catalog)
    outcomes = {o.source_id: o for o in syn.outcomes}
    assert outcomes['helm_seeded'].status == 'skipped_unmapped'
    assert outcomes['helm_lite_src'].status == 'skipped_unmapped'
    assert outcomes['pending_cached_src'].status == 'skipped_inactive'
    assert not marker_file.exists()


@pytest.mark.parametrize(
    'forbidden_input',
    [
        'evaleval/EEE_datastore',
        'EVALEVAL/eee_datastore',
        'EvalEval/EEE_datastore///',
        '  evaleval/EEE_raw  ',
        'https://huggingface.co/datasets/evaleval/EEE_datastore/',
        'http://huggingface.co/datasets/EVALEVAL/EEE_raw',
        'https://huggingface.co/spaces/evaleval/EEE_datastore',
        'https://huggingface.co/evaleval/EEE_raw/',
        'https://huggingface.co/datasets/evaleval/EEE_datastore?download=true',
        'https://huggingface.co/datasets/evaleval/EEE_raw#main',
        'https://www.huggingface.co/datasets/evaleval/EEE_datastore',
    ],
)
def test_probe_forbidden_repo_bypass_attempts(forbidden_input: str, tmp_path: Path) -> None:
    """Any casing, URL, trailing slash, query string, or fragment targeting evaleval/EEE_* must be blocked."""
    with pytest.raises(ProductionRepoBlockedError):
        assert_repo_allowed(forbidden_input)

    with pytest.raises(ProductionRepoBlockedError):
        LeagentConfig(state_repo_id=forbidden_input, local_cache_dir=tmp_path)

    with pytest.raises(ProductionRepoBlockedError):
        LeagentConfig(datastore_repo_id=forbidden_input, local_cache_dir=tmp_path)


def test_probe_normalize_repo_id_consistency() -> None:
    assert normalize_repo_id('https://huggingface.co/datasets/EvalEval/EEE_datastore/') == 'evaleval/eee_datastore'
    assert normalize_repo_id('  EVALEVAL/EEE_RAW/// ') == 'evaleval/eee_raw'


def test_probe_every_eval_ever_git_cleanliness() -> None:
    repo_root = Path(__file__).resolve().parent.parent.parent
    proc = subprocess.run(
        ['git', 'status', '--porcelain', '--', 'every_eval_ever'],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert proc.stdout.strip() == '', f'every_eval_ever/ has modifications:\n{proc.stdout}'
