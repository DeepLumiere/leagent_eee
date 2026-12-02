"""Unit tests for Stage 3.4: adapter audit & registry compliance fixes."""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path

import pytest

from every_eval_ever.adapters.catalog import ADAPTERS
from every_eval_ever.validator.validation_core import check_registry_compliance
from leagent_eee.audit.adapter_auditor import audit_adapter_catalog
from leagent_eee.config import LeagentConfig
from leagent_eee.registry.overlay import RegistryOverlay
from leagent_eee.state.hf_sync import StateStore


@pytest.mark.parametrize(
    'adapter_key',
    [
        'exgentic',
        'global_mmlu_lite',
        'multi_swe_bench',
        'swe_bench_verified',
        'swe_polybench',
    ],
)
def test_updated_adapters_emit_metric_id(adapter_key: str) -> None:
    spec = next(a for a in ADAPTERS if a.key == adapter_key)
    src = inspect.getsource(importlib.import_module(spec.module))
    assert 'metric_id=' in src


def test_adapter_catalog_audit_logs_findings_to_state_store(tmp_path: Path) -> None:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()

    report = audit_adapter_catalog(probe_source_version=False, state_store=store)
    assert report.total_adapters == len(ADAPTERS)
    assert report.unrunnable_count > 0

    health = store.read_json('audits/adapter_health.json')
    assert health is not None
    assert health['total_adapters'] == len(ADAPTERS)
    tickets = store.read_jsonl('audits/improvement_tickets.jsonl')
    assert len(tickets) >= report.unrunnable_count


def test_registry_check_on_swe_bench_verified_output(tmp_path: Path) -> None:
    import json
    from every_eval_ever.adapters.swe_bench_verified.adapter import convert_submission

    sub_dir = tmp_path / '20241022_anthropic_claude-3-5-sonnet'
    (sub_dir / 'results').mkdir(parents=True)
    (sub_dir / 'metadata.yaml').write_text(
        'info:\n  name: Claude 3.5 Sonnet\ntags:\n  model:\n    - claude-3-5-sonnet-20241022\n',
        encoding='utf-8',
    )
    (sub_dir / 'results' / 'results.json').write_text(
        json.dumps({'resolved': ['inst-1', 'inst-2']}),
        encoding='utf-8',
    )

    log = convert_submission(sub_dir, '1700000000', total_instances=10)
    record = log.model_dump(mode='json')
    assert record['evaluation_results'][0]['metric_config']['metric_id'] == 'resolved_rate'

    cfg = LeagentConfig(local_cache_dir=tmp_path / 'cache', dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()
    overlay = RegistryOverlay(store)

    findings = check_registry_compliance(record, overlay=overlay, stage_unknown=True)
    # 'anthropic' resolves in eval_card_registry.json; benchmark/metric are staged
    assert not any('anthropic' in f for f in findings)
    assert any('SWE-bench Verified' in f for f in findings)
    assert any('resolved_rate' in f for f in findings)
    staged = store.read_jsonl('registry_overlay/pending_approvals.jsonl')
    assert any(r['proposed_name'] == 'SWE-bench Verified' for r in staged)
    assert any(r['proposed_name'] == 'resolved_rate' for r in staged)
