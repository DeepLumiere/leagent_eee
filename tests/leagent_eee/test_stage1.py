"""Stage 1 unit tests: config guardrails, HF state sync, modular models, adapter auditor."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from leagent_eee.audit import audit_adapter_catalog
from leagent_eee.config import (
    DEFAULT_DATASTORE_REPO,
    DEFAULT_STATE_REPO,
    LeagentConfig,
    ProductionRepoBlockedError,
    assert_repo_allowed,
)
from leagent_eee.models import (
    GeminiBackend,
    InklingZeroGPUBackend,
    UnstructuredOnlyGuardError,
    ZeroGPUBudgetExceededError,
    build_default_harness_context,
    get_backend,
)
from leagent_eee.state import DEFAULT_SEED_FILES, DatastoreSync, StateStore


# ---------------------------------------------------------------------------
# 1.1 Config & Guardrails
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'forbidden',
    [
        'evaleval/EEE_datastore',
        'EvalEval/EEE_datastore/',
        'https://huggingface.co/datasets/evaleval/EEE_datastore',
        'https://huggingface.co/datasets/evaleval/EEE_datastore/',
        ' evaleval/EEE_raw ',
        'https://huggingface.co/datasets/EvalEval/EEE_raw',
    ],
)
def test_forbidden_repos_hard_blocked(forbidden: str) -> None:
    with pytest.raises(ProductionRepoBlockedError):
        assert_repo_allowed(forbidden)


def test_allowed_repos_and_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv('LEAGENT_CACHE_DIR', str(tmp_path))
    monkeypatch.delenv('EEE_DATASTORE_REPO_ID', raising=False)
    monkeypatch.delenv('LEAGENT_STATE_REPO', raising=False)

    cfg = LeagentConfig.from_env(dry_run=True)
    assert cfg.state_repo_id == DEFAULT_STATE_REPO
    assert cfg.datastore_repo_id == DEFAULT_DATASTORE_REPO
    assert cfg.dry_run is True


def test_from_env_rejects_production_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('EEE_DATASTORE_REPO_ID', 'evaleval/EEE_datastore')
    with pytest.raises(ProductionRepoBlockedError):
        LeagentConfig.from_env()


def test_invalid_repo_format_raises() -> None:
    with pytest.raises(ValueError):
        assert_repo_allowed('not-a-repo')
    with pytest.raises(ValueError):
        assert_repo_allowed('')


# ---------------------------------------------------------------------------
# 1.2 StateStore & DatastoreSync
# ---------------------------------------------------------------------------


def test_state_store_init_and_rw(tmp_path: Path) -> None:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg)
    created = store.init_repo_layout()

    assert set(created) == set(DEFAULT_SEED_FILES)
    # Second init is idempotent
    assert store.init_repo_layout() == []

    # JSON / JSONL / YAML roundtrips
    store.append_jsonl('queue/priority_intake.jsonl', [{'benchmark': 'mmmu', 'priority': 1}])
    rows = store.read_jsonl('queue/priority_intake.jsonl')
    assert len(rows) == 1 and rows[0]['benchmark'] == 'mmmu'

    search_cfg = store.read_yaml('search/where_to_search.yaml')
    assert search_cfg['relevance_threshold'] == 0.70

    store.write_json('registry_overlay/organizations.json', {'openai': {'canonical_name': 'OpenAI'}})
    assert store.read_json('registry_overlay/organizations.json')['openai']['canonical_name'] == 'OpenAI'

    with pytest.raises(ValueError):
        store.read_text('../outside.txt')


def test_state_store_pushes_to_mock_hf_api(tmp_path: Path) -> None:
    mock_api = MagicMock()
    mock_api.list_repo_files.return_value = []
    cfg = LeagentConfig(hf_token='hf_dummy', local_cache_dir=tmp_path, dry_run=False)
    store = StateStore(cfg, api=mock_api)
    store.init_repo_layout()

    mock_api.create_repo.assert_called_once_with(
        repo_id='deeplumiere/leagent_eee',
        repo_type='dataset',
        exist_ok=True,
    )
    mock_api.create_commit.assert_called_once()


def test_datastore_sync_stages_and_publishes(tmp_path: Path) -> None:
    mock_api = MagicMock()
    cfg = LeagentConfig(hf_token='hf_dummy', local_cache_dir=tmp_path, dry_run=False)
    ds = DatastoreSync(cfg, api=mock_api)
    staged = ds.stage_record('data/mmmu/test/model/rec.json', {'evaluation_id': 'x'})
    assert staged.exists()
    count = ds.publish_records(
        [('data/mmmu/test/model/rec.json', staged)],
        commit_message='Add test record',
    )
    assert count == 1
    mock_api.create_commit.assert_called_once()
    assert mock_api.create_commit.call_args.kwargs['repo_id'] == 'deeplumiere/EEE_datastore'


# ---------------------------------------------------------------------------
# 1.3 Modular Models & Harness Context
# ---------------------------------------------------------------------------


def test_harness_context_loads_bundled_schema() -> None:
    ctx = build_default_harness_context()
    assert ctx.schema_version
    assert 'evaluation_results' in ctx.eval_schema.get('properties', {})
    payload = ctx.to_payload()
    assert payload['daemon_hooks']['datastore_repo_id'] == 'deeplumiere/EEE_datastore'
    assert 'record_template' in payload
    assert 'adapter_template' in payload


def test_gemini_backend_with_mock_client(tmp_path: Path) -> None:
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text='{"evaluation_id": "mmmu/gpt4/2026"}'
    )
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    backend = get_backend('gemini', cfg, client=mock_client)
    assert isinstance(backend, GeminiBackend)

    resp = backend.extract_to_schema('Model GPT-4 scored 75.0 on MMMU.', source_url='https://arxiv.org/abs/1')
    assert resp.backend == 'gemini'
    assert resp.parsed == {'evaluation_id': 'mmmu/gpt4/2026'}


def test_inkling_zerogpu_guards_and_harness(tmp_path: Path) -> None:
    mock_client = MagicMock()
    mock_client.predict.return_value = json.dumps({'evaluation_id': 'new_bench/m1/1'})
    cfg = LeagentConfig(
        local_cache_dir=tmp_path,
        zerogpu_daily_budget_seconds=40,
        dry_run=True,
    )
    backend = get_backend('hf_zerogpu', cfg, client=mock_client)
    assert isinstance(backend, InklingZeroGPUBackend)

    # Guard: cannot run on non-new / structured sources
    with pytest.raises(UnstructuredOnlyGuardError):
        backend.extract_to_schema('already structured', is_new_unstructured=False)

    # First call succeeds and passes harness_json
    resp = backend.extract_to_schema('New paper benchmark results: 88.2%', source_url='https://arxiv.org/abs/2601.0001')
    assert resp.parsed == {'evaluation_id': 'new_bench/m1/1'}
    call_kwargs = mock_client.predict.call_args.kwargs
    harness_sent = json.loads(call_kwargs['harness_json'])
    assert harness_sent['daemon_hooks']['datastore_repo_id'] == 'deeplumiere/EEE_datastore'

    # Second call exceeds 40s budget (since 1st used >=1s + estimated 30s = 31s, wait: 31+30 > 40)
    backend.seconds_used_today = 15.0
    with pytest.raises(ZeroGPUBudgetExceededError):
        backend.extract_to_schema('Another paper')


# ---------------------------------------------------------------------------
# 1.4 Adapter Auditor
# ---------------------------------------------------------------------------


def test_adapter_auditor_scans_real_catalog(tmp_path: Path) -> None:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()

    report = audit_adapter_catalog(probe_source_version=False, state_store=store)
    assert report.total_adapters > 10
    assert report.runnable_count > 0
    assert report.unrunnable_count >= 0
    assert len(report.tickets) == report.unrunnable_count

    health_json = store.read_json('audits/adapter_health.json')
    assert health_json['total_adapters'] == report.total_adapters
