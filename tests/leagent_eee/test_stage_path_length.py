"""Regression tests for bounding datastore path components against ENAMETOOLONG."""

from __future__ import annotations

from pathlib import Path

from leagent_eee.config import LeagentConfig
from leagent_eee.extract.eee_normalizer import (
    _slug_component,
    stage_path_for_record,
)
from leagent_eee.state.hf_sync import DatastoreSync


def test_long_evaluation_name_is_bounded_and_stageable(tmp_path: Path) -> None:
    long_eval_name = (
        'ReMemSplat - MethodStream128views256views512viewsall_2.8K_views'
        'PSNR_SSIM_LPIPS_G_' + ('X' * 900)
    )
    rec = {
        'schema_version': '0.3.0',
        'evaluation_id': f'{long_eval_name}/cvlab-kaist/C3G/1234',
        'model_info': {
            'id': 'cvlab-kaist/C3G',
            'developer': 'cvlab-kaist',
            'name': 'C3G',
        },
        'evaluation_results': [
            {
                'evaluation_name': long_eval_name,
                'score_details': {'score': 16.48},
            }
        ],
    }

    repo_path, path_err = stage_path_for_record(rec)
    assert path_err is None
    parts = repo_path.split('/')
    assert len(parts) == 5
    assert parts[0] == 'data'
    assert parts[2] == 'cvlab-kaist'
    assert parts[3] == 'C3G'
    assert len(parts[1].encode('utf-8')) <= 80
    assert all(len(p.encode('utf-8')) <= 255 for p in parts)

    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    ds = DatastoreSync(cfg)
    staged = ds.stage_record(repo_path, rec)
    assert staged.is_file()


def test_long_slug_components_remain_distinct() -> None:
    prefix = 'A' * 100
    s1 = _slug_component(prefix + '_one')
    s2 = _slug_component(prefix + '_two')
    assert len(s1) <= 80
    assert len(s2) <= 80
    assert s1 != s2


def test_overlong_model_id_falls_back_cleanly(tmp_path: Path) -> None:
    huge_model = 'org/' + ('m' * 300)
    rec = {
        'schema_version': '0.3.0',
        'model_info': {
            'id': huge_model,
            'developer': 'org',
            'name': 'm' * 300,
        },
        'evaluation_results': [{'evaluation_name': 'Bench'}],
    }

    repo_path, path_err = stage_path_for_record(rec, default_collection='bench')
    assert path_err is not None
    assert '255 bytes' in path_err
    assert all(len(p.encode('utf-8')) <= 255 for p in repo_path.split('/'))

    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    ds = DatastoreSync(cfg)
    staged = ds.stage_record(repo_path, rec)
    assert staged.is_file()
