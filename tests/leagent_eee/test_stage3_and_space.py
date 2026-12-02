"""Unit tests for semantic registry overlay, submitter privacy, and Space/CLI."""

from __future__ import annotations

import json
import subprocess
import sys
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

    # Approve an organization with aliases & team members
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

    # Semantic validation against v0.3.0 record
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


def test_space_app_priority_and_extraction_privacy(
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

    # Mock Inkling pipeline output
    fake_json = json.dumps({'schema_version': '0.3.0', 'evaluation_id': 'mmmu/m1/1'})
    fake_pipe = lambda prompt, **kwargs: [{'generated_text': prompt + fake_json}]
    with patch.object(space_app, '_get_inkling_pipeline', return_value=fake_pipe):
        out = space_app.run_inkling_extraction('MMMU paper text', request=req)
    parsed = json.loads(out)
    assert parsed['submitter_id'].startswith('sub_')
    assert 'secret_hf_user' not in out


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
