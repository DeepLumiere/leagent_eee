"""Tests for full EEE v0.3.0 schema & validator compliance across onboard, rematch, runner, and space/app.py."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from every_eval_ever.eval_types import EvaluationLog
from every_eval_ever.schema import get_schema_version
from every_eval_ever.validator.validation_core import (
    check_registry_compliance,
    validate_aggregate,
)
from leagent_eee.config import LeagentConfig
from leagent_eee.extract.eee_normalizer import rematch_quarantine
from leagent_eee.models import GeminiBackend
from leagent_eee.onboard import onboard_paper
from leagent_eee.registry.catalog_store import CatalogStore
from leagent_eee.registry.overlay import RegistryOverlay
from leagent_eee.runner import sync_sources
from leagent_eee.state.hf_sync import DatastoreSync, StateStore

_CANONICAL_PATH_RE = re.compile(
    r'^data/[^/]+/[^/]+/[^/]+/[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\.json$'
)


def _valid_v030_record(
    *,
    eval_name: str = 'AlpacaEval 2.0',
    model_name: str = 'gpt-4o',
    model_id: str = 'openai/gpt-4o',
    developer: str = 'openai',
    harness: str = 'leagent_eee',
    score: float = 55.0,
) -> dict:
    return {
        'schema_version': get_schema_version(),
        'evaluation_id': f'{eval_name}/{model_id}/1700000000',
        'retrieved_timestamp': '1700000000',
        'source_metadata': {
            'source_type': 'documentation',
            'source_organization_name': 'EvalEval',
            'evaluator_relationship': 'third_party',
            'additional_details': {},
        },
        'eval_library': {'name': harness, 'version': '0.1.0'},
        'model_info': {
            'name': model_name,
            'id': model_id,
            'developer': developer,
            'additional_details': {
                'deployment_type': 'externally_managed',
                'model_availability': 'closed_weights',
            },
        },
        'evaluation_results': [
            {
                'evaluation_name': eval_name,
                'source_data': {'dataset_name': eval_name, 'source_type': 'other'},
                'metric_config': {
                    'metric_id': 'win_rate',
                    'metric_name': 'Win Rate',
                    'lower_is_better': False,
                    'score_type': 'continuous',
                    'min_score': 0.0,
                    'max_score': 100.0,
                },
                'score_details': {'score': score},
            }
        ],
    }


def _write_test_adapter(path: Path, payload_records: list[dict]) -> None:
    payload_json = json.dumps(payload_records)
    code = f"""
import argparse, json, uuid
from pathlib import Path

RECORDS = json.loads({payload_json!r})

def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="")
    p.add_argument("--emit-source-version", action="store_true")
    return p.parse_args(argv)

def main(argv=None):
    args = parse_args(argv)
    if args.emit_source_version:
        print("v1.0")
        return 0
    out_root = Path(args.output_dir)
    for rec in RECORDS:
        dest = out_root / "alpacaeval" / "openai" / "gpt-4o" / f"{{uuid.uuid4()}}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(rec), encoding="utf-8")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code.strip() + '\n', encoding='utf-8')


def test_registry_overlay_seeds_leagent_eee_harness(tmp_path: Path) -> None:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()
    overlay = RegistryOverlay(store)

    assert overlay.resolve_similar_name('harnesses', 'leagent_eee') == 'leagent_eee'
    assert overlay.resolve_similar_name('harnesses', 'leagent-eee') == 'leagent_eee'

    rec = _valid_v030_record(harness='leagent_eee')
    findings = check_registry_compliance(rec, overlay=overlay, stage_unknown=True)
    assert not any('leagent_eee' in f for f in findings)
    assert not any('eval_library.name' in f for f in findings)


def test_onboard_paper_and_rematch_full_eee_compliance(tmp_path: Path) -> None:
    mock_state_api = MagicMock()
    mock_ds_api = MagicMock()
    cfg = LeagentConfig(hf_token='hf_dummy', local_cache_dir=tmp_path, dry_run=False)
    store = StateStore(cfg, api=mock_state_api)
    store.init_repo_layout()
    datastore = DatastoreSync(cfg, api=mock_ds_api)
    catalog = CatalogStore(store)

    catalog.upsert_model(
        {
            'id': 'openai/gpt-4o',
            'name': 'GPT-4o',
            'developer': 'openai',
            'aliases': ['gpt-4o'],
            'settingAliases': [],
            'deployment_type': 'externally_managed',
            'model_availability': 'closed_weights',
        }
    )

    paper_payload = {
        'records': [
            _valid_v030_record(model_name='gpt-4o', model_id='openai/gpt-4o', score=72.4),
            _valid_v030_record(
                model_name='FutureModel-9B',
                model_id='futurelab/future-9b',
                developer='futurelab',
                score=68.1,
            ),
        ]
    }
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(paper_payload)
    )
    backend = GeminiBackend(cfg, client=mock_client)

    with patch(
        'leagent_eee.pdf_scraper.extract_pdf_text',
        return_value=('AlpacaEval 2.0 results table', 2),
    ):
        res = onboard_paper(
            'https://arxiv.org/abs/2601.01234',
            organization='EvalEval',
            benchmark_hint='AlpacaEval 2.0',
            config=cfg,
            backend=backend,
            publish=True,
            store=store,
            catalog=catalog,
            datastore=datastore,
        )

    assert res.success is True, res.errors
    assert res.hydrated_count == 1
    assert res.quarantined_count == 1
    assert res.published_count == 1
    assert mock_ds_api.create_commit.call_count == 1

    # Register quarantined model and run rematch
    catalog.upsert_model(
        {
            'id': 'futurelab/future-9b',
            'name': 'FutureModel-9B',
            'developer': 'futurelab',
            'aliases': ['FutureModel-9B'],
            'settingAliases': [],
            'deployment_type': 'self_deployed',
            'model_availability': 'open_weights',
        }
    )
    rematch_rep = rematch_quarantine(store, catalog, datastore, publish=True, validate=True)
    assert rematch_rep.resolved_count == 1
    assert rematch_rep.published_count == 1
    assert mock_ds_api.create_commit.call_count == 2

    ds_root = cfg.local_cache_dir / cfg.datastore_repo_id.replace('/', '__')
    json_files = list((ds_root / 'data').rglob('*.json'))
    assert len(json_files) == 2

    overlay = RegistryOverlay(store)
    for jf in json_files:
        rel = jf.relative_to(ds_root).as_posix()
        assert _CANONICAL_PATH_RE.match(rel), f'Non-canonical path: {rel}'
        raw_obj = json.loads(jf.read_text(encoding='utf-8'))
        EvaluationLog.model_validate(raw_obj)
        rep = validate_aggregate(
            jf,
            repo_path=rel,
            available_files={rel},
            run_semantic_checks=True,
            registry_check=True,
            registry_overlay=overlay,
            stage_unknown_registry=False,
        )
        assert rep.valid is True, rep.errors


def test_sync_sources_full_eee_compliance_and_blocks_invalid_before_publish(tmp_path: Path) -> None:
    mock_state_api = MagicMock()
    mock_ds_api = MagicMock()
    cfg = LeagentConfig(hf_token='hf_dummy', local_cache_dir=tmp_path, dry_run=False)
    store = StateStore(cfg, api=mock_state_api)
    store.init_repo_layout()
    datastore = DatastoreSync(cfg, api=mock_ds_api)
    catalog = CatalogStore(store)

    adapters_dir = tmp_path / 'adapters'
    _write_test_adapter(adapters_dir / 'good_bench_adapter.py', [_valid_v030_record(score=61.5)])
    _write_test_adapter(adapters_dir / 'bad_bench_adapter.py', [_valid_v030_record(score=999.0)])

    catalog.save_sources(
        [
            {
                'source_id': 'good_src',
                'organization': 'EvalEval',
                'url': 'https://example.com/good',
                'source_kind': 'leaderboard',
                'status': 'active',
                'adapter_key': 'good_bench',
                'last_content_hash': '',
                'pending_content_hash': 'sha256:good1',
                'needs_sync': True,
            },
            {
                'source_id': 'bad_src',
                'organization': 'EvalEval',
                'url': 'https://example.com/bad',
                'source_kind': 'leaderboard',
                'status': 'active',
                'adapter_key': 'bad_bench',
                'last_content_hash': 'sha256:old',
                'pending_content_hash': 'sha256:bad1',
                'needs_sync': True,
            },
        ]
    )

    rep = sync_sources(
        cfg,
        store=store,
        catalog=catalog,
        datastore=datastore,
        publish=True,
        local_adapters_dir=adapters_dir,
    )
    assert rep.synced == 1
    assert rep.failed == 1
    assert rep.published_records == 1
    assert mock_ds_api.create_commit.call_count == 1

    # Verify bad_src did NOT advance last_content_hash
    updated_sources = {s['source_id']: s for s in catalog.load_sources()}
    assert updated_sources['good_src']['last_content_hash'] == 'sha256:good1'
    assert updated_sources['good_src']['needs_sync'] is False
    assert updated_sources['bad_src']['last_content_hash'] == 'sha256:old'
    assert updated_sources['bad_src']['needs_sync'] is True


def test_space_app_scrape_pdf_ui_and_build_adapter_ui_eee_compliance(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv('LEAGENT_CACHE_DIR', str(tmp_path))
    monkeypatch.setenv('HF_TOKEN', 'hf_dummy')
    import space.app as space_app

    valid_rec = _valid_v030_record()
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps({'records': [valid_rec]})
    )

    with (
        patch('leagent_eee.pdf_scraper.extract_pdf_text', return_value=('AlpacaEval 55.0', 1)),
        patch.object(GeminiBackend, '_get_client', return_value=mock_client),
        patch.object(StateStore, 'init_repo_layout', return_value=[]),
        patch.object(DatastoreSync, 'publish_records', return_value=1) as mock_pub,
    ):
        dry_json = space_app.scrape_pdf_ui(
            'https://example.com/paper.pdf',
            organization='EvalEval',
            benchmark_hint='AlpacaEval 2.0',
            commit_to_datastore=False,
        )
        dry_out = json.loads(dry_json)
        assert dry_out['valid_records'] == 1
        assert dry_out['published_to_hf'] == 0
        mock_pub.assert_not_called()

        live_json = space_app.scrape_pdf_ui(
            'https://example.com/paper.pdf',
            organization='EvalEval',
            benchmark_hint='AlpacaEval 2.0',
            commit_to_datastore=True,
        )
        live_out = json.loads(live_json)
        assert live_out['valid_records'] == 1
        assert live_out['published_to_hf'] == 1
        assert mock_pub.call_count == 1

    csv_file = tmp_path / 'board.csv'
    csv_file.write_text('Model,Developer,Score\ngpt-4o,openai,55.0\n', encoding='utf-8')
    adapter_code = f'''
import argparse, json, uuid
from pathlib import Path

def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="")
    p.add_argument("--emit-source-version", action="store_true")
    return p.parse_args(argv)

def main(argv=None):
    args = parse_args(argv)
    if args.emit_source_version:
        print("v1.0")
        return 0
    out = Path(args.output_dir) / "alpacaeval" / "openai" / "gpt-4o" / f"{{uuid.uuid4()}}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(json.loads({json.dumps(valid_rec)!r})), encoding="utf-8")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''
    adp_mock_client = MagicMock()
    adp_mock_client.models.generate_content.return_value = SimpleNamespace(text=adapter_code)
    with (
        patch.object(GeminiBackend, '_get_client', return_value=adp_mock_client),
        patch.object(DatastoreSync, 'publish_records', return_value=1),
    ):
        summary_str, code_str = space_app.build_adapter_ui(
            str(csv_file),
            collection='alpacaeval',
            organization='EvalEval',
            commit_to_hf=False,
        )
    summary = json.loads(summary_str)
    assert summary['success'] is True, summary['errors']
    assert summary['valid_records'] == 1
    assert 'parse_args' in code_str
