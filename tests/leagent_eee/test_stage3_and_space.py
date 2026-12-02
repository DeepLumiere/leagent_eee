"""Unit tests for semantic registry overlay, submitter privacy, and Step 1 CLI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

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


def test_cli_help_smoke() -> None:
    proc = subprocess.run(
        [sys.executable, '-m', 'leagent_eee', '--help'],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert 'pdf' in proc.stdout
    assert 'build-adapter' in proc.stdout
