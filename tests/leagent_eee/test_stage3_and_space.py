"""Unit tests for semantic registry overlay, submitter privacy, and lightweight Space/CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from leagent_eee.config import LeagentConfig
from leagent_eee.registry import (
    OrganizationEntry,
    RegistryOverlay,
    validate_record_against_registry,
)
from leagent_eee.state import StateStore


def test_submitter_uid_pseudonymization_and_registry_overlay(tmp_path: Path) -> None:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()
    overlay = RegistryOverlay(store)

    uid1 = overlay.get_or_create_submitter_uid('alice_hf')
    uid2 = overlay.get_or_create_submitter_uid('alice_hf')
    uid3 = overlay.get_or_create_submitter_uid('bob_hf')

    assert uid1 == uid2
    assert uid1.startswith('sub_')
    assert uid1 != uid3
    assert 'alice_hf' not in uid1

    overlay.approve_organization(
        'apr_test1',
        OrganizationEntry(
            canonical_name='DeepLumiere',
            logo_url='https://example.com/logo.png',
            team_member_hf_ids=('alice_hf',),
            aliases=('deep-lumiere', 'DL'),
        ),
    )
    assert overlay.resolve_similar_name('organizations', 'deep-lumiere') == 'DeepLumiere'
    assert overlay.resolve_similar_name('organizations', 'DeepLumier') == 'DeepLumiere'

    record = {
        'schema_version': '0.3.0',
        'model_info': {'developer': 'deep-lumiere', 'name': 'DL-1', 'id': 'dl/1'},
        'evaluation_results': [{'evaluation_name': 'UnknownBench'}],
    }
    res = validate_record_against_registry(record, overlay=overlay, queue_unknown=True)
    assert res.valid is True
    assert res.resolved_developer == 'DeepLumiere'
    assert len(res.pending_approval_ids) == 1
    assert any('Unknown benchmark' in w for w in res.warnings)


def test_space_app_priority_privacy_and_daily_cap(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv('LEAGENT_CACHE_DIR', str(tmp_path))
    import space.app as space_app

    space_app.CONFIG = LeagentConfig.from_env(dry_run=True)

    req = SimpleNamespace(username='secret_hf_user')
    status = space_app.submit_priority_request(
        'MMMU',
        'https://arxiv.org/abs/2311.16502',
        'unstructured',
        'Multimodal benchmark',
        request=req,
    )
    assert 'Queued MMMU' in status
    assert 'secret_hf_user' not in status

    # First daily run succeeds; second run on same UTC day is capped
    now = datetime(2026, 12, 2, 10, 0, tzinfo=timezone.utc)
    out1 = json.loads(space_app.run_space_daily_ui(build_adapters=False, now=now))
    assert out1.get('skipped') is not True
    assert out1['run_date'] == '2026-12-02'

    out2 = json.loads(space_app.run_space_daily_ui(build_adapters=False, now=now))
    assert out2['skipped'] is True
    assert '1 run/day limit' in out2['reason']

    # Specific link UI delegates to run_specific_link
    with patch('space.app.run_specific_link') as mock_link:
        from leagent_eee.runner import RunSummary

        mock_link.return_value = RunSummary(
            run_date='2026-12-02',
            started_at='2026-12-02T10:00:00Z',
            finished_at='2026-12-02T10:00:01Z',
            dry_run=True,
            state_repo_id='deeplumiere/leagent_eee',
            datastore_repo_id='deeplumiere/EEE_datastore',
            mode='run-link',
            acquired_records=1,
            published_records=1,
        )
        link_res = json.loads(
            space_app.run_specific_link_ui('https://example.com/bench.csv', 'OrgA', 'BenchA')
        )
        assert link_res['acquired_records'] == 1


def test_cli_dry_run_smoke(tmp_path: Path) -> None:
    env = dict(**__import__('os').environ)
    env['LEAGENT_CACHE_DIR'] = str(tmp_path)
    proc = subprocess.run(
        [sys.executable, '-m', 'leagent_eee', '--dry-run'],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert 'complete:' in proc.stdout
