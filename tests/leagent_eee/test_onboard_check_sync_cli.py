"""Unit tests for M3: onboard, check_updates, runner.sync_sources, and unified CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from every_eval_ever.schema import get_schema_version
from leagent_eee.__main__ import main as cli_main
from leagent_eee.check_updates import check_updates
from leagent_eee.config import LeagentConfig
from leagent_eee.models import GeminiBackend
from leagent_eee.onboard import (
    onboard_leaderboard,
    onboard_organization,
    onboard_paper,
)
from leagent_eee.registry.catalog_store import CatalogStore
from leagent_eee.runner import resolve_adapter_target, sync_sources
from leagent_eee.state.hf_sync import DatastoreSync, StateStore


def _make_record(
    *,
    eval_name: str = 'LiveBench',
    model_name: str = 'GPT-4o',
    model_id: str = 'openai/gpt-4o',
    developer: str = 'openai',
    score: float = 75.0,
) -> dict:
    return {
        'schema_version': get_schema_version(),
        'evaluation_id': f'{eval_name}/{model_id}/1765195200',
        'retrieved_timestamp': '1765195200',
        'source_metadata': {
            'source_name': f'{eval_name} Source',
            'source_type': 'documentation',
            'source_organization_name': 'EvalOrg',
            'evaluator_relationship': 'third_party',
            'additional_details': {},
        },
        'eval_library': {'name': 'leagent_eee', 'version': '0.1.0'},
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
                    'metric_id': 'accuracy',
                    'metric_name': 'Accuracy',
                    'lower_is_better': False,
                    'score_type': 'continuous',
                    'min_score': 0.0,
                    'max_score': 100.0,
                },
                'score_details': {'score': score},
            }
        ],
    }


def _sample_model_card(model_id: str = 'openai/gpt-4o', name: str = 'GPT-4o', dev: str = 'openai') -> dict:
    return {
        'id': model_id,
        'name': name,
        'developer': dev,
        'aliases': [name, name.lower()],
        'settingAliases': [],
        'deployment_type': 'externally_managed',
        'model_availability': 'closed_weights',
    }


def _write_adapter_script(path: Path, *, code: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code.strip() + '\n', encoding='utf-8')
    return path


# ---------------------------------------------------------------------------
# 1. Onboarding (paper, leaderboard w/ pr_gate, organization)
# ---------------------------------------------------------------------------


def test_onboard_paper_hydrates_known_quarantines_unknown_and_marks_static_reviewed(
    tmp_path: Path,
) -> None:
    mock_state_api = MagicMock()
    mock_ds_api = MagicMock()
    cfg = LeagentConfig(hf_token='hf_dummy', local_cache_dir=tmp_path, dry_run=False)
    store = StateStore(cfg, api=mock_state_api)
    store.init_repo_layout()
    datastore = DatastoreSync(cfg, api=mock_ds_api)
    catalog = CatalogStore(store)
    catalog.upsert_model(_sample_model_card())

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                'records': [
                    _make_record(eval_name='PaperBench', model_name='GPT-4o', model_id='openai/gpt-4o', score=82.5),
                    _make_record(
                        eval_name='PaperBench',
                        model_name='Mystery-12B',
                        model_id='mystery/mystery-12b',
                        developer='mystery',
                        score=64.0,
                    ),
                ]
            }
        )
    )
    backend = GeminiBackend(cfg, client=mock_client)

    with patch('leagent_eee.pdf_scraper.extract_pdf_text', return_value=('PaperBench table', 4)):
        res = onboard_paper(
            'https://arxiv.org/abs/2602.12345',
            organization='PaperOrg',
            benchmark_hint='PaperBench',
            config=cfg,
            backend=backend,
            publish=True,
            candidate_id='cand_paper_1',
            store=store,
            catalog=catalog,
            datastore=datastore,
        )

    assert res.success is True, res.errors
    assert res.benchmark_id == 'paperbench'
    assert res.hydrated_count == 1
    assert res.quarantined_count == 1
    assert res.published_count == 1
    mock_ds_api.create_commit.assert_called_once()

    # Benchmarks card has static == "paper"
    bcard = catalog.get_benchmark('paperbench')
    assert bcard is not None
    assert bcard['static'] == 'paper'
    assert bcard['links']['arxiv_id'] == '2602.12345'

    # Unknown model quarantined, NOT auto-registered
    assert catalog.get_model('mystery/mystery-12b') is None
    q_rows = store.read_jsonl('scores/quarantine.jsonl')
    assert len(q_rows) == 1
    assert q_rows[0]['reason'] == 'unknown_model'

    # Marked accepted in discover/reviewed.json
    reviewed = store.read_json('discover/reviewed.json')
    assert reviewed['items']['cand_paper_1']['decision'] == 'accepted'
    assert reviewed['items']['cand_paper_1']['linked_benchmark_id'] == 'paperbench'


def test_onboard_leaderboard_pr_gate_and_no_every_eval_ever_writes(tmp_path: Path) -> None:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()
    catalog = CatalogStore(store)

    csv_file = tmp_path / 'lb.csv'
    csv_file.write_text('Model,Developer,Score\nGPT-4o,openai,91.2\n', encoding='utf-8')
    rec = _make_record(eval_name='CoolBoard', score=91.2)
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
    dest = Path(args.output_dir) / "coolboard" / "openai" / "gpt-4o" / f"{{uuid.uuid4()}}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(json.loads({json.dumps(rec)!r})), encoding="utf-8")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(text=adapter_code)
    backend = GeminiBackend(cfg, client=mock_client)

    # Guard against writing inside every_eval_ever/
    with pytest.raises(ValueError, match='every_eval_ever'):
        onboard_leaderboard(
            str(csv_file),
            source_name='CoolBoard',
            organization='TestOrg',
            adapter_dir=Path('every_eval_ever/adapters/bad'),
            config=cfg,
            backend=backend,
            store=store,
            catalog=catalog,
        )

    out_dir = tmp_path / 'leagent_adapters'
    res = onboard_leaderboard(
        str(csv_file),
        source_name='CoolBoard',
        organization='TestOrg',
        adapter_dir=out_dir,
        config=cfg,
        backend=backend,
        publish=True,
        pr_gate=True,
        candidate_id='cand_lb_1',
        store=store,
        catalog=catalog,
    )
    assert res.success is True, res.errors
    assert res.status == 'pending_review'
    assert res.published_count == 0
    assert res.adapter_path is not None and res.adapter_path.is_file()
    assert res.benchmark_card_path is not None and res.benchmark_card_path.is_file()
    assert res.benchmark_card_path.name == f'{res.adapter_key}_benchmark.json'

    card_json = json.loads(res.benchmark_card_path.read_text(encoding='utf-8'))
    assert card_json['static'] is None
    assert card_json['adapter_key'] == res.adapter_key
    assert card_json['last_row_count'] == 1

    # pr_gate=True must NOT store unreviewed adapter in StateStore or activate in benchmarks.json
    manifest = store.read_json('adapters/manifest.json')
    assert res.adapter_key not in manifest.get('adapters', {})
    assert catalog.get_benchmark('coolboard') is None

    sources = {s['adapter_key']: s for s in catalog.load_sources() if s.get('adapter_key')}
    assert sources[res.adapter_key]['status'] == 'pending_review'
    assert sources[res.adapter_key]['adapter_origin'] == 'leagent_eee'

    reviewed = store.read_json('discover/reviewed.json')
    assert reviewed['items']['cand_lb_1']['decision'] == 'accepted'

    # pr_gate=False activates immediately
    res_active = onboard_leaderboard(
        str(csv_file),
        source_name='CoolBoard',
        organization='TestOrg',
        adapter_dir=out_dir,
        config=cfg,
        backend=backend,
        publish=False,
        pr_gate=False,
        store=store,
        catalog=catalog,
    )
    assert res_active.success is True
    assert res_active.status == 'active'
    assert catalog.get_benchmark('coolboard') is not None


def test_onboard_organization_crawls_dedups_and_queues(tmp_path: Path) -> None:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()
    catalog = CatalogStore(store)

    catalog.save_sources(
        [
            {
                'source_id': 'existing_bench',
                'organization': 'OrgX',
                'url': 'https://orgx.ai/evals/already-known',
                'source_kind': 'leaderboard',
                'status': 'active',
                'known_eval_urls': [],
            }
        ]
    )
    store.write_json(
        'discover/reviewed.json',
        {
            'version': 1,
            'updated_at': '',
            'items': {
                'rev_1': {
                    'candidate_id': 'rev_1',
                    'url': 'https://orgx.ai/evals/already-reviewed',
                    'canonical_url': 'https://orgx.ai/evals/already-reviewed',
                    'decision': 'rejected',
                }
            },
        },
    )

    org_html = (
        '<html><body>'
        '<a href="/evals/already-known">Known Leaderboard</a>'
        '<a href="/evals/already-reviewed">Reviewed Benchmark</a>'
        '<a href="/evals/new-robotics-leaderboard">New Robotics Leaderboard</a>'
        '<a href="/data/new_scores.csv">Download Scores</a>'
        '</body></html>'
    )
    res = onboard_organization(
        'https://orgx.ai/evals',
        organization='OrgX',
        config=cfg,
        fetcher=lambda u: org_html,
        store=store,
        catalog=catalog,
    )
    assert res.success is True, res.errors
    assert res.queued_count == 2
    assert 'https://orgx.ai/evals/new-robotics-leaderboard' in res.discovered_urls
    assert 'https://orgx.ai/data/new_scores.csv' in res.discovered_urls
    assert 'https://orgx.ai/evals/already-known' not in res.discovered_urls
    assert 'https://orgx.ai/evals/already-reviewed' not in res.discovered_urls

    disc = store.read_json('discover/discovered.json')
    cat_urls = {item['canonical_url'] for item in disc['catalog']}
    assert 'https://orgx.ai/evals/new-robotics-leaderboard' in cat_urls
    assert 'https://orgx.ai/data/new_scores.csv' in cat_urls

    srcs = {s['source_id']: s for s in catalog.load_sources()}
    assert 'https://orgx.ai/evals/new-robotics-leaderboard' in srcs[res.source_id]['known_eval_urls']


# ---------------------------------------------------------------------------
# 2. Check-Updates
# ---------------------------------------------------------------------------


def test_check_updates_skips_paper_inactive_unmapped_preserves_last_hashes_and_rematches(
    tmp_path: Path,
) -> None:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()
    catalog = CatalogStore(store)

    adapters_dir = tmp_path / 'adapters'
    _write_adapter_script(
        adapters_dir / 'ver_adp_adapter.py',
        code="""
import argparse
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--emit-source-version", action="store_true")
    p.add_argument("--output-dir", default="")
    args = p.parse_args()
    if args.emit_source_version:
        print("commit-v2")
if __name__ == "__main__":
    main()
""",
    )
    _write_adapter_script(
        adapters_dir / 'url_adp_adapter.py',
        code="""
import argparse
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="")
    p.parse_args()
if __name__ == "__main__":
    main()
""",
    )

    # Static paper benchmark -> MUST be skipped
    catalog.upsert_benchmark(
        {
            'benchmark_id': 'static-paper-bench',
            'evaluation_name': 'Static Paper',
            'static': 'paper',
            'source_metadata': {
                'source_type': 'documentation',
                'source_organization_name': 'Lab',
                'evaluator_relationship': 'first_party',
                'additional_details': {},
            },
            'source_data': {'dataset_name': 'Static Paper', 'source_type': 'other'},
            'metric_config': {
                'metric_id': 'accuracy',
                'lower_is_better': False,
                'score_type': 'continuous',
                'min_score': 0.0,
                'max_score': 100.0,
            },
            'eval_library': {'name': 'leagent_eee', 'version': '0.1.0'},
            'links': {'leaderboard_url': 'https://example.com/static-paper'},
            'last_content_hash': 'sha256:orig',
        }
    )

    catalog.save_sources(
        [
            {
                'source_id': 'helm_unmapped',
                'organization': 'Stanford CRFM',
                'url': 'https://crfm.stanford.edu/helm/',
                'source_kind': 'org_index',
                'status': 'active',
                'adapter_key': 'helm',
            },
            {
                'source_id': 'aider_unrunnable',
                'organization': 'Aider',
                'url': 'https://aider.chat',
                'source_kind': 'leaderboard',
                'status': 'active',
                'adapter_key': 'aider_polyglot',
            },
            {
                'source_id': 'pending_src',
                'organization': 'Org',
                'url': 'https://example.com/pending',
                'source_kind': 'leaderboard',
                'status': 'pending_review',
                'adapter_key': 'url_adp',
            },
            {
                'source_id': 'paused_src',
                'organization': 'Org',
                'url': 'https://example.com/paused',
                'source_kind': 'leaderboard',
                'status': 'paused',
                'adapter_key': 'url_adp',
            },
            {
                'source_id': 'ver_src',
                'organization': 'Org',
                'url': 'https://example.com/ver',
                'source_kind': 'leaderboard',
                'status': 'active',
                'adapter_key': 'ver_adp',
                'last_source_version': 'commit-v1',
                'pending_source_version': '',
            },
            {
                'source_id': 'url_src',
                'organization': 'Org',
                'url': 'https://example.com/live-data',
                'source_kind': 'leaderboard',
                'status': 'active',
                'adapter_key': 'url_adp',
                'last_content_hash': 'sha256:previous_hash',
                'pending_content_hash': '',
            },
        ]
    )

    # Add a quarantined score + register the model so models.json["updated_at"] triggers auto-rematch
    catalog.upsert_benchmark(
        {
            'benchmark_id': 'live-q-bench',
            'evaluation_name': 'LiveQBench',
            'static': 'paper',
            'source_metadata': {
                'source_type': 'documentation',
                'source_organization_name': 'EvalOrg',
                'evaluator_relationship': 'third_party',
                'additional_details': {},
            },
            'source_data': {'dataset_name': 'LiveQBench', 'source_type': 'other'},
            'metric_config': {
                'metric_id': 'accuracy',
                'lower_is_better': False,
                'score_type': 'continuous',
                'min_score': 0.0,
                'max_score': 100.0,
            },
            'eval_library': {'name': 'leagent_eee', 'version': '0.1.0'},
        }
    )
    store.append_jsonl(
        'scores/quarantine.jsonl',
        [
            {
                'quarantine_id': 'q_auto_1',
                'reason': 'unknown_model',
                'status': 'quarantined',
                'quarantined_at': '2026-12-08T00:00:00+00:00',
                'resolved_at': None,
                'source_url': 'https://example.com/live',
                'adapter_key': None,
                'thin_score': {
                    'benchmark_id': 'live-q-bench',
                    'model_raw': 'openai/gpt-4o',
                    'score': 88.0,
                    'metric_id': 'accuracy',
                    'retrieved_timestamp': '1765195200',
                },
            }
        ],
    )
    catalog.upsert_model(_sample_model_card())

    pages = {
        'https://example.com/live-data': b'updated leaderboard rows v2',
        'https://example.com/static-paper': b'should not be fetched',
    }
    rep = check_updates(
        cfg,
        store=store,
        catalog=catalog,
        rematch=False,  # auto-triggered by models.json["updated_at"]
        emit_source_version=True,
        fetcher=lambda u: pages[u],
        local_adapters_dir=adapters_dir,
    )

    assert rep.errors == []
    assert rep.skipped_static >= 1
    assert rep.skipped_inactive == 2
    assert rep.skipped_unmapped == 2  # helm + aider_polyglot
    assert set(rep.changed_sources) == {'ver_src', 'url_src'}

    sources = {s['source_id']: s for s in catalog.load_sources()}
    # CRITICAL: last_* hashes MUST NOT be overwritten before runner.sync_sources runs!
    assert sources['ver_src']['last_source_version'] == 'commit-v1'
    assert sources['ver_src']['pending_source_version'] == 'commit-v2'
    assert sources['ver_src']['needs_sync'] is True
    assert sources['url_src']['last_content_hash'] == 'sha256:previous_hash'
    assert sources['url_src']['pending_content_hash'].startswith('sha256:')
    assert sources['url_src']['needs_sync'] is True
    assert sources['url_src']['last_checked'] != ''

    # Auto-rematch ran because models.json updated_at > last_rematch_at
    assert rep.rematch_report is not None
    assert rep.rematch_report.resolved_count == 1


# ---------------------------------------------------------------------------
# 3. Runner: resolve_adapter_target & sync_sources
# ---------------------------------------------------------------------------


def test_runner_resolve_adapter_target_gates_and_origins(tmp_path: Path) -> None:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()

    # every_eval_ever read-only catalog
    assert resolve_adapter_target('helm', store) is None
    aider_t = resolve_adapter_target('aider_polyglot', store)
    assert aider_t is not None and aider_t.origin == 'every_eval_ever' and aider_t.runnable is False
    lb_t = resolve_adapter_target('livebench', store)
    assert lb_t is not None and lb_t.origin == 'every_eval_ever' and lb_t.runnable is True

    # StateStore adapter refused when source_status != 'active'
    store.write_text('adapters/state_adp/adapter.py', 'print("hi")\n')
    store.write_json(
        'adapters/manifest.json',
        {'version': 1, 'adapters': {'state_adp': {'script_path': 'adapters/state_adp/adapter.py'}}},
    )
    assert resolve_adapter_target('state_adp', store, source_status='pending_review') is None
    st_t = resolve_adapter_target('state_adp', store, source_status='active')
    assert st_t is not None and st_t.origin == 'state' and st_t.runnable is True


def test_runner_sync_sources_drop_guard_empty_guard_dedup_env_strip_and_thin_quarantine(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv('HF_TOKEN', 'secret_hf_token_should_be_stripped')
    monkeypatch.setenv('HF_HUB_TOKEN', 'secret_hub_token')
    mock_state_api = MagicMock()
    mock_ds_api = MagicMock()
    cfg = LeagentConfig(hf_token='secret_hf_token_should_be_stripped', local_cache_dir=tmp_path, dry_run=False)
    store = StateStore(cfg, api=mock_state_api)
    store.init_repo_layout()
    datastore = DatastoreSync(cfg, api=mock_ds_api)
    catalog = CatalogStore(store)

    catalog.upsert_model(_sample_model_card())
    catalog.upsert_benchmark(
        {
            'benchmark_id': 'thin-bench',
            'evaluation_name': 'ThinBench',
            'static': None,
            'adapter_key': 'thin_adp',
            'source_id': 'thin_src',
            'source_metadata': {
                'source_type': 'documentation',
                'source_organization_name': 'EvalOrg',
                'evaluator_relationship': 'third_party',
                'additional_details': {},
            },
            'source_data': {'dataset_name': 'ThinBench', 'source_type': 'other'},
            'metric_config': {
                'metric_id': 'accuracy',
                'metric_name': 'Accuracy',
                'lower_is_better': False,
                'score_type': 'continuous',
                'min_score': 0.0,
                'max_score': 100.0,
            },
            'eval_library': {'name': 'leagent_eee', 'version': '0.1.0'},
        }
    )

    adapters_dir = tmp_path / 'adapters'
    env_dump_file = tmp_path / 'subproc_env.json'
    rec1 = _make_record(eval_name='LiveBench', score=80.0)

    # Adapter 1: emits 1 EEE record (checks env stripping, ignores adapter_reports/, handles data/data/)
    _write_adapter_script(
        adapters_dir / 'full_adp_adapter.py',
        code=f'''
import argparse, json, os, uuid
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="")
    p.add_argument("--emit-source-version", action="store_true")
    args = p.parse_args()
    if args.emit_source_version:
        print("v2")
        return 0
    Path({str(env_dump_file)!r}).write_text(json.dumps(dict(os.environ)), encoding="utf-8")
    out_root = Path(args.output_dir)
    # Write under data/ inside output-dir to test data/data/ normalization
    dest = out_root / "data" / "livebench" / "openai" / "gpt-4o" / f"{{uuid.uuid4()}}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(json.loads({json.dumps(rec1)!r})), encoding="utf-8")
    # Also write a failure report outside data/ which MUST be ignored by runner
    rep = out_root.parent / "adapter_reports" / "run_failures.json"
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps({{"failed": 1}}), encoding="utf-8")

if __name__ == "__main__":
    main()
''',
    )

    # Adapter 2: empty output guard
    _write_adapter_script(
        adapters_dir / 'empty_adp_adapter.py',
        code='import argparse\np=argparse.ArgumentParser()\np.add_argument("--output-dir",default="")\np.add_argument("--emit-source-version",action="store_true")\np.parse_args()\n',
    )

    # Adapter 3: thin score emitter (1 known model + 1 unknown model -> quarantine)
    _write_adapter_script(
        adapters_dir / 'thin_adp_adapter.py',
        code="""
import argparse, json
from pathlib import Path
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="")
    p.add_argument("--emit-source-version", action="store_true")
    args = p.parse_args()
    if args.emit_source_version:
        return 1
    out = Path(args.output_dir) / "rows.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "records": [
            {"benchmark_id": "thin-bench", "model_raw": "GPT-4o", "score": 90.0, "metric_id": "accuracy", "retrieved_timestamp": "1765195200"},
            {"benchmark_id": "thin-bench", "model_raw": "UnseenModel-X", "score": 50.0, "metric_id": "accuracy", "retrieved_timestamp": "1765195200"}
        ]
    }), encoding="utf-8")
if __name__ == "__main__":
    main()
""",
    )

    catalog.save_sources(
        [
            {
                'source_id': 'full_src',
                'organization': 'Org',
                'url': 'https://example.com/full',
                'source_kind': 'leaderboard',
                'status': 'active',
                'adapter_key': 'full_adp',
                'last_source_version': 'v1',
                'pending_source_version': 'v2',
                'needs_sync': True,
                'last_row_count': 2,
            },
            {
                'source_id': 'drop_guard_src',
                'organization': 'Org',
                'url': 'https://example.com/drop',
                'source_kind': 'leaderboard',
                'status': 'active',
                'adapter_key': 'full_adp',
                'last_content_hash': 'sha256:old',
                'pending_content_hash': 'sha256:new',
                'needs_sync': True,
                'last_row_count': 4,  # new_count=1 < 0.5 * 4 -> blocked_drop_guard!
            },
            {
                'source_id': 'pending_src',
                'organization': 'Org',
                'url': 'https://example.com/pend',
                'source_kind': 'leaderboard',
                'status': 'pending_review',
                'adapter_key': 'full_adp',
            },
            {
                'source_id': 'empty_src',
                'organization': 'Org',
                'url': 'https://example.com/empty',
                'source_kind': 'leaderboard',
                'status': 'active',
                'adapter_key': 'empty_adp',
                'last_content_hash': 'sha256:keep',
                'pending_content_hash': 'sha256:drop',
                'needs_sync': True,
            },
            {
                'source_id': 'thin_src',
                'organization': 'Org',
                'url': 'https://example.com/thin',
                'source_kind': 'leaderboard',
                'status': 'active',
                'adapter_key': 'thin_adp',
                'benchmark_id': 'thin-bench',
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
    outcomes = {o.source_id: o for o in rep.outcomes}

    assert outcomes['full_src'].status == 'synced'
    assert outcomes['full_src'].published_count == 1
    assert outcomes['pending_src'].status == 'skipped_inactive'
    assert outcomes['empty_src'].status == 'failed'
    assert outcomes['drop_guard_src'].status == 'blocked_drop_guard'
    assert outcomes['thin_src'].status == 'synced'
    assert outcomes['thin_src'].published_count == 1
    assert outcomes['thin_src'].quarantined_count == 1

    # Subprocess had HF tokens stripped
    seen_env = json.loads(env_dump_file.read_text(encoding='utf-8'))
    for tok in ('HF_TOKEN', 'HF_HUB_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'HUGGINGFACEHUB_API_TOKEN'):
        assert tok not in seen_env

    # Drop guard logged ticket and did NOT advance hashes/counts
    tickets = store.read_jsonl('audits/improvement_tickets.jsonl')
    assert len(tickets) == 1
    assert tickets[0]['kind'] == 'row_count_drop_guard'
    sources_after = {s['source_id']: s for s in catalog.load_sources()}
    assert sources_after['drop_guard_src']['last_content_hash'] == 'sha256:old'
    assert sources_after['drop_guard_src']['last_row_count'] == 4
    assert sources_after['empty_src']['last_content_hash'] == 'sha256:keep'
    assert sources_after['full_src']['last_source_version'] == 'v2'
    assert sources_after['full_src']['needs_sync'] is False

    # Re-running full_src with force=True deduplicates via normalized_hash
    rep_dedup = sync_sources(
        cfg,
        store=store,
        catalog=catalog,
        datastore=datastore,
        only_source='full_src',
        force=True,
        publish=True,
        local_adapters_dir=adapters_dir,
    )
    assert rep_dedup.outcomes[0].status == 'synced'
    assert rep_dedup.outcomes[0].skipped_duplicate == 1
    assert rep_dedup.outcomes[0].published_count == 0

    # force=True bypasses drop-guard on drop_guard_src
    rep_force_drop = sync_sources(
        cfg,
        store=store,
        catalog=catalog,
        datastore=datastore,
        only_source='drop_guard_src',
        force=True,
        publish=True,
        local_adapters_dir=adapters_dir,
    )
    assert rep_force_drop.outcomes[0].status == 'synced'


def test_runner_sync_sources_read_only_every_eval_ever_adapter(tmp_path: Path) -> None:
    mock_state_api = MagicMock()
    mock_ds_api = MagicMock()
    cfg = LeagentConfig(hf_token='hf_dummy', local_cache_dir=tmp_path, dry_run=False)
    store = StateStore(cfg, api=mock_state_api)
    store.init_repo_layout()
    datastore = DatastoreSync(cfg, api=mock_ds_api)
    catalog = CatalogStore(store)

    catalog.save_sources(
        [
            {
                'source_id': 'livebench_ee',
                'organization': 'LiveBench',
                'url': 'https://livebench.ai/',
                'source_kind': 'leaderboard',
                'status': 'active',
                'adapter_key': 'livebench',
                'needs_sync': True,
            }
        ]
    )

    rec = _make_record(eval_name='LiveBench', score=79.3)

    def fake_subproc(argv, **kwargs):
        if '--emit-source-version' in argv:
            return subprocess.CompletedProcess(argv, 0, stdout='lb-rev-1\n', stderr='')
        out_idx = argv.index('--output-dir')
        out_dir = Path(argv[out_idx + 1])
        dest = out_dir / 'openai' / 'gpt-4o' / '11111111-1111-4111-8111-111111111111.json'
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(rec), encoding='utf-8')
        return subprocess.CompletedProcess(argv, 0, stdout='ok\n', stderr='')

    rep = sync_sources(
        cfg,
        store=store,
        catalog=catalog,
        datastore=datastore,
        publish=True,
        subproc_runner=fake_subproc,
    )
    assert rep.synced == 1
    assert rep.published_records == 1
    mock_ds_api.create_commit.assert_called_once()
    assert mock_ds_api.create_commit.call_args.kwargs['repo_id'] == 'deeplumiere/EEE_datastore'


# ---------------------------------------------------------------------------
# 4. Unified CLI
# ---------------------------------------------------------------------------


def test_cli_help_json_dry_run_and_require_auth(tmp_path: Path, monkeypatch, capsys) -> None:
    proc = subprocess.run(
        [sys.executable, '-m', 'leagent_eee', '--help'],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    for cmd in ('discover', 'check-updates', 'onboard', 'sync', 'rematch', 'pdf', 'build-adapter'):
        assert cmd in proc.stdout

    monkeypatch.setenv('LEAGENT_CACHE_DIR', str(tmp_path))
    monkeypatch.setenv('LEAGENT_ADAPTERS_DIR', str(tmp_path / 'empty_adapters'))
    cfg = LeagentConfig.from_env(dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()
    store.write_json('registry/source_registry.json', {'version': 1, 'sources': []})

    # Empty state: check-updates, sync, rematch in --dry-run --json
    assert cli_main(['check-updates', '--dry-run', '--json']) == 0
    out_chk = json.loads(capsys.readouterr().out)
    assert 'checked_sources' in out_chk

    assert cli_main(['sync', '--dry-run', '--json']) == 0
    out_sync = json.loads(capsys.readouterr().out)
    assert 'total_sources' in out_sync

    assert cli_main(['rematch', '--dry-run', '--json']) == 0
    out_rem = json.loads(capsys.readouterr().out)
    assert out_rem['total_checked'] == 0

    with patch('leagent_eee.__main__.run_discovery') as mock_disc:
        from leagent_eee.discover.core import DiscoveryRunSummary

        mock_disc.return_value = DiscoveryRunSummary(sources_run=1, new_catalog=2)
        assert cli_main(['discover', '--sources', 'hf_daily_papers', '--dry-run', '--json']) == 0
        out_disc = json.loads(capsys.readouterr().out)
        assert out_disc['new_catalog'] == 2

    # Missing HF_TOKEN in live mode (no --dry-run) fails fast via require_auth=True
    monkeypatch.delenv('HF_TOKEN', raising=False)
    with patch('huggingface_hub.get_token', return_value=None):
        with pytest.raises(RuntimeError, match='HF_TOKEN'):
            cli_main(['rematch', '--json'])


def test_onboard_discovered_queue_respects_limit_reviewed_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from leagent_eee.onboard import OnboardPaperResult, onboard_discovered_queue

    monkeypatch.setenv('LEAGENT_CACHE_DIR', str(tmp_path))
    cfg = LeagentConfig.from_env(dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()

    store.write_json(
        'discover/discovered.json',
        {
            'version': 1,
            'updated_at': '',
            'seen': {},
            'catalog': [
                {
                    'candidate_id': 'c_already',
                    'kind': 'paper',
                    'url': 'https://arxiv.org/abs/2601.00001',
                    'title': 'Already Reviewed Bench',
                    'stageB_score': 0.99,
                },
                {
                    'candidate_id': 'c_top1',
                    'kind': 'paper',
                    'url': 'https://huggingface.co/papers/2601.00002',
                    'arxiv_id': '2601.00002',
                    'title': 'Top Paper 1',
                    'stageB_score': 0.95,
                },
                {
                    'candidate_id': 'c_lb',
                    'kind': 'leaderboard',
                    'url': 'https://example.com/board',
                    'title': 'Board 1',
                    'stageB_score': 0.92,
                },
                {
                    'candidate_id': 'c_top2',
                    'kind': 'paper',
                    'url': 'https://arxiv.org/abs/2601.00003',
                    'arxiv_id': '2601.00003',
                    'title': 'Top Paper 2',
                    'stageB_score': 0.85,
                },
            ],
            'watch': [],
            'papers': [
                {
                    'candidate_id': 'c_paper_bucket',
                    'kind': 'paper',
                    'url': 'https://arxiv.org/abs/2601.00004',
                    'arxiv_id': '2601.00004',
                    'title': 'Paper Bucket Entry',
                    'score': 0.80,
                }
            ],
        },
    )
    store.write_json(
        'discover/reviewed.json',
        {
            'version': 1,
            'updated_at': '',
            'items': {
                'c_already': {
                    'candidate_id': 'c_already',
                    'url': 'https://arxiv.org/abs/2601.00001',
                    'canonical_url': 'https://arxiv.org/abs/2601.00001',
                    'decision': 'accepted',
                }
            },
        },
    )

    called: list[str] = []

    def _fake_onboard_paper(source: str, **kwargs: Any) -> OnboardPaperResult:
        called.append(source)
        return OnboardPaperResult(
            success=True,
            source=source,
            benchmark_id='bench',
            published_count=2,
            quarantined_count=1,
        )

    with patch('leagent_eee.onboard.onboard_paper', side_effect=_fake_onboard_paper):
        rep = onboard_discovered_queue(cfg, limit=1, kind='paper', publish=False, store=store)

    assert rep.total_eligible == 3
    assert rep.processed == 1
    assert rep.succeeded == 1
    assert rep.published_count == 2
    assert rep.quarantined_count == 1
    assert called == ['https://huggingface.co/papers/2601.00002']
    assert rep.remaining_catalog == 4

    # Also verify CLI subcommand wiring
    with patch('leagent_eee.__main__.onboard_discovered_queue') as mock_oq:
        mock_oq.return_value = rep
        assert cli_main(['onboard-queue', '--limit', '10', '--kind', 'paper', '--dry-run', '--json']) == 0
        out = json.loads(capsys.readouterr().out)
        assert out['processed'] == 1
        assert out['succeeded'] == 1
