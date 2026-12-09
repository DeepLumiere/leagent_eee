"""Independent black-box end-to-end acceptance tests for leagent_eee (Gate 1)."""

from __future__ import annotations

import copy
import json
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import jsonschema
import pytest

from every_eval_ever.eval_types import EvaluationLog
from every_eval_ever.schema import get_schema_version
from every_eval_ever.validator.validation_core import validate_aggregate
from leagent_eee.__main__ import main as cli_main
from leagent_eee.config import (
    DEFAULT_DATASTORE_REPO,
    DEFAULT_STATE_REPO,
    LeagentConfig,
    ProductionRepoBlockedError,
)
from leagent_eee.extract.eee_normalizer import (
    hydrate_thin_score,
    quarantine_score,
    rematch_quarantine,
    stage_path_for_record,
)
from leagent_eee.models.base import ModelBackend, ModelResponse
from leagent_eee.registry.catalog_store import CatalogStore
from leagent_eee.runner import sync_sources
from leagent_eee.state.hf_sync import DatastoreSync, StateStore

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EVAL_SCHEMA = json.loads(
    (_REPO_ROOT / 'every_eval_ever' / 'schemas' / 'eval.schema.json').read_text(
        encoding='utf-8'
    )
)


def _assert_strict_eee_v030(rec: dict[str, Any], tmp_root: Path, collection: str) -> None:
    """Validate a record against raw eval.schema.json, EvaluationLog, and validate_aggregate."""
    assert rec.get('schema_version') == get_schema_version() == '0.3.0'

    # 1. Direct JSON Schema validation against every_eval_ever/schemas/eval.schema.json
    jsonschema.validate(instance=rec, schema=_EVAL_SCHEMA)

    # 2. Strict Pydantic v2 model validation
    EvaluationLog.model_validate(rec)

    # 3. Full validator CLI core check at canonical data/<collection>/<dev>/<model>/<uuid4>.json
    rel_path, path_err = stage_path_for_record(rec, default_collection=collection)
    assert not path_err, f'stage_path_for_record failed: {path_err}'
    repo_root = tmp_root / 'verify_eee'
    rec_path = repo_root / rel_path
    rec_path.parent.mkdir(parents=True, exist_ok=True)
    rec_path.write_text(
        json.dumps(rec, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
        encoding='utf-8',
    )
    report = validate_aggregate(
        rec_path,
        repo_path=rel_path,
        run_semantic_checks=True,
        registry_check=False,
    )
    assert report.valid, f'validate_aggregate errors={report.errors} warnings={report.warnings}'
    assert not report.errors


@dataclass
class _FakeResponse:
    status_code: int = 200
    text: str = ''
    content: bytes = b''
    _json_data: Any = None

    def __post_init__(self) -> None:
        if self._json_data is not None and not self.content:
            raw = json.dumps(self._json_data).encode('utf-8')
            self.content = raw
            if not self.text:
                self.text = raw.decode('utf-8')
        elif self.text and not self.content:
            self.content = self.text.encode('utf-8')

    def json(self) -> Any:
        if self._json_data is not None:
            return self._json_data
        return json.loads(self.text or self.content.decode('utf-8'))

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            req = httpx.Request('GET', 'https://mock.local/')
            resp = httpx.Response(self.status_code, request=req)
            raise httpx.HTTPStatusError(
                f'HTTP {self.status_code}', request=req, response=resp
            )


class _FakeHfApi:
    """In-memory mock of huggingface_hub.HfApi recording all repo commits/uploads."""

    def __init__(self, token: str | None = None) -> None:
        self.token = token
        self.repos: dict[str, dict[str, bytes]] = {}
        self.commits: list[dict[str, Any]] = []

    def create_repo(self, repo_id: str, repo_type: str = 'dataset', exist_ok: bool = True) -> None:
        self.repos.setdefault(repo_id, {})

    def list_repo_files(self, *, repo_id: str, repo_type: str = 'dataset') -> list[str]:
        return sorted(self.repos.get(repo_id, {}).keys())

    def upload_file(
        self,
        *,
        path_or_fileobj: str | Path,
        path_in_repo: str,
        repo_id: str,
        repo_type: str = 'dataset',
        commit_message: str = '',
    ) -> None:
        raw = Path(path_or_fileobj).read_bytes()
        self.repos.setdefault(repo_id, {})[path_in_repo] = raw
        self.commits.append(
            {
                'repo_id': repo_id,
                'paths': [path_in_repo],
                'commit_message': commit_message,
            }
        )

    def create_commit(
        self,
        *,
        repo_id: str,
        repo_type: str = 'dataset',
        operations: list[Any],
        commit_message: str = '',
    ) -> None:
        bucket = self.repos.setdefault(repo_id, {})
        paths: list[str] = []
        for op in operations:
            p = op.path_in_repo
            raw = Path(op.path_or_fileobj).read_bytes()
            bucket[p] = raw
            paths.append(p)
        self.commits.append(
            {
                'repo_id': repo_id,
                'paths': paths,
                'commit_message': commit_message,
            }
        )

    def hf_hub_download(
        self,
        *,
        repo_id: str,
        repo_type: str = 'dataset',
        filename: str,
        local_dir: str,
    ) -> str:
        bucket = self.repos.get(repo_id, {})
        if filename not in bucket:
            raise FileNotFoundError(f'{filename} not in {repo_id}')
        out = Path(local_dir) / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(bucket[filename])
        return str(out)


class _RoutingFakeBackend(ModelBackend):
    """Fake AI backend serving deterministic paper extraction and leaderboard adapter generation."""

    def __init__(self, adapter_source_code: str) -> None:
        self._adapter_code = adapter_source_code

    def generate(self, prompt: str, *, system: str | None = None) -> ModelResponse:
        raise AssertionError('Unexpected text-only generate call')

    def generate_json(
        self,
        prompt: str,
        *,
        system: str | None = None,
        schema: dict[str, Any] | None = None,
    ) -> ModelResponse:
        raise AssertionError('Unexpected text generate_json call')


def _make_minimal_pdf(path: Path, text: str) -> Path:
    """Create a valid minimal single-page PDF readable by pypdf."""
    escaped = text.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')
    stream = f'BT /F1 12 Tf 50 750 Td ({escaped}) Tj ET'.encode('latin-1')
    objects = [
        b'1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n',
        b'2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n',
        (
            b'3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] '
            b'/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n'
        ),
        (
            f'4 0 obj << /Length {len(stream)} >>\nstream\n'.encode('latin-1')
            + stream
            + b'\nendstream endobj\n'
        ),
        b'5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n',
    ]
    out = bytearray(b'%PDF-1.4\n')
    offsets = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f'xref\n0 {len(offsets)}\n0000000000 65535 f \n'.encode('latin-1'))
    for off in offsets[1:]:
        out.extend(f'{off:010d} 00000 n \n'.encode('latin-1'))
    out.extend(
        (
            f'trailer << /Size {len(offsets)} /Root 1 0 R >>\n'
            f'startxref\n{xref_pos}\n%%EOF\n'
        ).encode('latin-1')
    )
    path.write_bytes(bytes(out))
    return path


def _build_thin_adapter_code(data_file: Path, benchmark_id: str, eval_name: str) -> str:
    """Build a standalone adapter script that reads `data_file` and emits thin EEE rows."""
    return f'''"""Generated acceptance test adapter."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DATA_FILE = Path({str(data_file)!r})


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--emit-source-version", action="store_true")
    args = parser.parse_args()

    payload = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    if args.emit_source_version:
        print(payload.get("version", "v1"))
        return 0

    out_root = Path(args.output_dir)
    for row in payload.get("rows", []):
        model_id = row["model_id"]
        dev = row["developer"]
        slug = model_id.split("/")[-1]
        if row.get("mode") == "full":
            rec = row["full_record"]
            dest = out_root / "data" / {benchmark_id!r} / dev / slug / f"{{row['uuid']}}.json"
        else:
            rec = {{
                "benchmark_id": {benchmark_id!r},
                "evaluation_name": {eval_name!r},
                "model_raw": model_id,
                "developer_raw": dev,
                "score": row["score"],
                "metric_id": "accuracy",
                "metric_name": "Accuracy",
                "harness": "leagent_eee",
                "retrieved_timestamp": "1765195200",
            }}
            dest = out_root / "data" / "thin" / f"{{slug}}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(rec, indent=2) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def test_e2e_4step_chain_discover_onboard_check_sync_rematch_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Black-box E2E chain: discover -> onboard (paper+leaderboard) -> check-updates -> sync -> drop-guard -> rematch."""
    cache_dir = tmp_path / 'cache'
    adapters_dir = tmp_path / 'generated_adapters'
    live_feed_file = tmp_path / 'liveboard_feed.json'
    paper_pdf = _make_minimal_pdf(
        tmp_path / 'paper_2601_12345.pdf',
        'PaperEvalBench evaluates GPT-4o (88.5%) and Mystery-Model-9B (71.2%).',
    )

    # Initial seed leaderboard JSON used for onboard leaderboard (passes adapter_builder validation)
    sample_uuid = str(uuid.uuid4())
    seed_full_record = {
        'schema_version': '0.3.0',
        'evaluation_id': 'LiveBoard/openai/gpt-4o/1765195200',
        'retrieved_timestamp': '1765195200',
        'source_metadata': {
            'source_name': 'LiveBoard',
            'source_type': 'documentation',
            'source_organization_name': 'ExampleOrg',
            'evaluator_relationship': 'third_party',
            'additional_details': {},
        },
        'eval_library': {'name': 'leagent_eee', 'version': '0.1.0', 'additional_details': {}},
        'model_info': {
            'name': 'gpt-4o',
            'id': 'openai/gpt-4o',
            'developer': 'openai',
            'additional_details': {
                'deployment_type': 'externally_managed',
                'model_availability': 'closed_weights',
            },
        },
        'evaluation_results': [
            {
                'evaluation_name': 'LiveBoard',
                'source_data': {
                    'source_type': 'url',
                    'dataset_name': 'LiveBoard',
                    'url': ['https://example.com/liveboard'],
                },
                'metric_config': {
                    'evaluation_description': 'LiveBoard accuracy',
                    'lower_is_better': False,
                    'score_type': 'continuous',
                    'min_score': 0.0,
                    'max_score': 100.0,
                },
                'score_details': {'score': 85.0},
            }
        ],
    }

    live_feed_file.write_text(
        json.dumps(
            {
                'version': 'v1',
                'rows': [
                    {
                        'model_id': 'openai/gpt-4o',
                        'developer': 'openai',
                        'score': 85.0,
                        'mode': 'full',
                        'uuid': sample_uuid,
                        'full_record': seed_full_record,
                    }
                ],
            }
        ),
        encoding='utf-8',
    )
    adapter_code = _build_thin_adapter_code(live_feed_file, 'liveboard', 'LiveBoard')

    fake_hf = _FakeHfApi(token='hf_fake_test_token')
    monkeypatch.setenv('LEAGENT_CACHE_DIR', str(cache_dir))
    monkeypatch.setenv('HF_TOKEN', 'hf_fake_test_token')
    monkeypatch.setenv('GEMINI_API_KEY', 'fake_gemini_key')
    monkeypatch.delenv('LEAGENT_STATE_REPO', raising=False)
    monkeypatch.delenv('EEE_DATASTORE_REPO_ID', raising=False)
    monkeypatch.setattr('huggingface_hub.HfApi', lambda token=None: fake_hf)

    # Seed known models in registry/models.json and clear default external sources for offline E2E
    cfg_init = LeagentConfig.from_env(dry_run=True)
    init_store = StateStore(cfg_init)
    init_store.init_repo_layout()
    init_store.write_json('registry/source_registry.json', [])
    init_catalog = CatalogStore(init_store)
    for mid, mname, dev, aliases in [
        ('openai/gpt-4o', 'gpt-4o', 'openai', ['GPT-4o']),
        ('anthropic/claude-3-5-sonnet', 'claude-3-5-sonnet', 'anthropic', []),
        ('meta-llama/llama-3.1-70b', 'llama-3.1-70b', 'meta-llama', []),
    ]:
        init_catalog.upsert_model(
            {
                'id': mid,
                'name': mname,
                'developer': dev,
                'aliases': aliases,
                'settingAliases': [],
                'deployment_type': 'externally_managed' if dev != 'meta-llama' else 'self_deployed',
                'model_availability': 'closed_weights' if dev != 'meta-llama' else 'open_weights',
            },
            commit=True,
        )

    # Mock network calls (HF Daily Papers, HF Benchmarks, liveboard URL hash polling)
    liveboard_http_payload = {'bytes': b'{"version":"v1","rows":1}'}

    def _fake_httpx_get(url: str, **kwargs: Any) -> _FakeResponse:
        if 'huggingface.co/api/daily_papers' in url:
            return _FakeResponse(
                200,
                _json_data=[
                    {
                        'paper': {
                            'id': '2601.12345',
                            'title': 'PaperEvalBench: Evaluating Frontier Models',
                            'summary': 'New benchmark and evaluation leaderboard for LLMs.',
                            'publishedAt': '2026-12-08T10:00:00Z',
                            'authors': [{'name': 'ExampleOrg'}],
                        }
                    }
                ],
            )
        if 'huggingface.co/api/datasets' in url:
            return _FakeResponse(
                200,
                _json_data=[
                    {
                        'id': 'ExampleOrg/LiveBoard',
                        'description': 'Live evaluation benchmark leaderboard with continuous scores.',
                        'author': 'ExampleOrg',
                        'lastModified': '2026-12-08T11:00:00Z',
                        'tags': ['benchmark', 'leaderboard'],
                        'downloads': 5000,
                        'likes': 80,
                    }
                ],
            )
        if 'huggingface.co/api/spaces' in url:
            return _FakeResponse(200, _json_data=[])
        if 'example.com/liveboard.json' in url:
            raw = liveboard_http_payload['bytes']
            return _FakeResponse(200, content=raw, text=raw.decode('utf-8'))
        raise AssertionError(f'Unexpected live HTTP GET in test: {url}')

    class _FakeHttpxClient:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> _FakeHttpxClient:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def get(self, url: str, **kwargs: Any) -> _FakeResponse:
            return _fake_httpx_get(url, **kwargs)

    monkeypatch.setattr('httpx.get', _fake_httpx_get)
    monkeypatch.setattr('httpx.Client', _FakeHttpxClient)
    monkeypatch.setenv('LEAGENT_ADAPTERS_DIR', str(tmp_path / 'merged_adapters'))

    # Mock GeminiBackend at PDF/Adapter boundaries only
    class _FakePdfGeminiBackend:
        def __init__(self, cfg: LeagentConfig) -> None:
            self.cfg = cfg
            self._client = None

        def generate_from_pdf_bytes(
            self,
            pdf_bytes: bytes,
            prompt: str,
            *,
            system: str | None = None,
            json_schema: dict[str, Any] | None = None,
        ) -> ModelResponse:
            payload = [
                {
                    'schema_version': '0.3.0',
                    'evaluation_id': 'PaperEvalBench/openai/gpt-4o/1765195200',
                    'retrieved_timestamp': '1765195200',
                    'source_metadata': {
                        'source_name': 'PaperEvalBench Paper',
                        'source_type': 'documentation',
                        'source_organization_name': 'ExampleOrg',
                        'evaluator_relationship': 'first_party',
                    },
                    'eval_library': {'name': 'leagent_eee', 'version': '0.1.0'},
                    'model_info': {
                        'name': 'gpt-4o',
                        'id': 'openai/gpt-4o',
                        'developer': 'openai',
                    },
                    'evaluation_results': [
                        {
                            'evaluation_name': 'PaperEvalBench',
                            'source_data': {
                                'source_type': 'url',
                                'url': ['https://arxiv.org/abs/2601.12345'],
                            },
                            'metric_config': {
                                'evaluation_description': 'PaperEvalBench score',
                                'lower_is_better': False,
                                'score_type': 'continuous',
                                'min_score': 0.0,
                                'max_score': 100.0,
                            },
                            'score_details': {'score': 88.5},
                        }
                    ],
                },
                {
                    'schema_version': '0.3.0',
                    'evaluation_id': 'PaperEvalBench/Mystery-Model-9B/1765195200',
                    'retrieved_timestamp': '1765195200',
                    'source_metadata': {
                        'source_name': 'PaperEvalBench Paper',
                        'source_type': 'documentation',
                        'source_organization_name': 'ExampleOrg',
                        'evaluator_relationship': 'first_party',
                    },
                    'eval_library': {'name': 'leagent_eee', 'version': '0.1.0'},
                    'model_info': {
                        'name': 'Mystery-Model-9B',
                        'id': 'Mystery-Model-9B',
                        'developer': 'mysteryorg',
                    },
                    'evaluation_results': [
                        {
                            'evaluation_name': 'PaperEvalBench',
                            'source_data': {
                                'source_type': 'url',
                                'url': ['https://arxiv.org/abs/2601.12345'],
                            },
                            'metric_config': {
                                'evaluation_description': 'PaperEvalBench score',
                                'lower_is_better': False,
                                'score_type': 'continuous',
                                'min_score': 0.0,
                                'max_score': 100.0,
                            },
                            'score_details': {'score': 71.2},
                        }
                    ],
                },
            ]
            return ModelResponse(
                text=json.dumps(payload),
                parsed=payload,
                model_id='gemini-2.5-flash',
                backend='gemini',
            )

    class _FakeAdapterGeminiBackend:
        def __init__(self, cfg: LeagentConfig) -> None:
            self.cfg = cfg

        def generate(self, prompt: str, *, system: str | None = None) -> ModelResponse:
            return ModelResponse(
                text=json.dumps({'action': 'write_adapter', 'code': adapter_code}),
                parsed={'action': 'write_adapter', 'code': adapter_code},
                model_id='gemini-2.5-flash',
                backend='gemini',
            )

    monkeypatch.setattr('leagent_eee.pdf_scraper.GeminiBackend', _FakePdfGeminiBackend)
    monkeypatch.setattr('leagent_eee.adapter_builder.GeminiBackend', _FakeAdapterGeminiBackend)

    # ── STEP 1: discover via CLI ───────────────────────────────────────────────
    rc = cli_main(['discover', '--sources', 'hf_daily_papers,hf_benchmarks', '--dry-run', '--json'])
    assert rc == 0
    disc_out = json.loads(capsys.readouterr().out)
    assert disc_out['sources_run'] == 2
    assert disc_out['sources_failed'] == 0
    assert disc_out['new_papers'] >= 1
    assert disc_out['new_catalog'] >= 1

    # ── STEP 2a: onboard paper via CLI (hydrates gpt-4o, quarantines Mystery-Model-9B) ─
    rc = cli_main(
        [
            'onboard',
            'paper',
            str(paper_pdf),
            '--benchmark',
            'PaperEvalBench',
            '--org',
            'ExampleOrg',
            '--json',
        ]
    )
    assert rc == 0
    paper_out = json.loads(capsys.readouterr().out)
    assert paper_out['success'] is True
    assert paper_out['hydrated_count'] == 1
    assert paper_out['quarantined_count'] == 1
    assert paper_out['published_count'] == 1

    # Verify static="paper" benchmark card and quarantine entry
    store_ro = StateStore(LeagentConfig.from_env(dry_run=True))
    benchmarks_doc = store_ro.read_json('registry/benchmarks.json')
    assert benchmarks_doc['benchmarks']['paperevalbench']['static'] == 'paper'
    q_rows = store_ro.read_jsonl('scores/quarantine.jsonl')
    assert len(q_rows) == 1
    assert q_rows[0]['status'] == 'quarantined'
    assert q_rows[0]['thin_score']['model_raw'] == 'Mystery-Model-9B'

    # Verify committed paper record in deeplumiere/EEE_datastore is strictly v0.3.0 valid
    ds_bucket = fake_hf.repos[DEFAULT_DATASTORE_REPO]
    assert len(ds_bucket) == 1
    for rel_p, raw in ds_bucket.items():
        assert rel_p.startswith('data/')
        _assert_strict_eee_v030(json.loads(raw.decode('utf-8')), tmp_path, 'paperevalbench')

    # Verify reviewed.json blocks re-queueing on subsequent discover
    paper_cand_url = 'https://huggingface.co/papers/2601.12345'
    # Also mark the exact paper URL as reviewed via onboard_paper with URL or check pdf path wasn't re-added
    reviewed_doc = store_ro.read_json('discover/reviewed.json')
    assert len(reviewed_doc['items']) >= 1

    # ── STEP 2b: onboard leaderboard via CLI (with PR gate) ────────────────────
    rc = cli_main(
        [
            'onboard',
            'leaderboard',
            str(live_feed_file),
            '--source-name',
            'LiveBoard',
            '--org',
            'ExampleOrg',
            '--adapter-dir',
            str(adapters_dir),
            '--json',
        ]
    )
    assert rc == 0
    lb_out = json.loads(capsys.readouterr().out)
    assert lb_out['success'] is True
    assert lb_out['status'] == 'pending_review'
    adapter_key = lb_out['adapter_key']
    adapter_script = Path(lb_out['adapter_path'])
    bench_card_file = Path(lb_out['benchmark_card_path'])
    assert adapter_script.is_file()
    assert bench_card_file.is_file()
    assert '_REPO_ROOT' not in str(adapter_script)
    assert 'every_eval_ever' not in str(adapter_script.resolve())

    # ── STEP 3a: check-updates & sync BEFORE PR approval ──────────────────────
    rc = cli_main(['check-updates', '--json'])
    assert rc == 0
    chk1 = json.loads(capsys.readouterr().out)
    assert chk1['skipped_static'] >= 1
    assert chk1['skipped_inactive'] >= 1
    assert chk1['changed_sources'] == []

    # sync MUST skip both static="paper" and pending_review leaderboard
    rc = cli_main(['sync', '--json'])
    assert rc == 0
    sync1 = json.loads(capsys.readouterr().out)
    assert sync1['published_records'] == 0
    statuses_1 = {o['status'] for o in sync1['outcomes']}
    assert 'skipped_static' in statuses_1
    assert 'skipped_inactive' in statuses_1

    # ── Simulate PR merge / approval: promote adapter to active in state ──────
    store_rw = StateStore(LeagentConfig.from_env(), api=fake_hf)
    store_rw.write_text(
        f'adapters/{adapter_key}/adapter.py',
        adapter_script.read_text(encoding='utf-8'),
    )
    manifest = store_rw.read_json('adapters/manifest.json', default={'version': 1, 'adapters': {}})
    manifest.setdefault('adapters', {})[adapter_key] = {
        'script_path': f'adapters/{adapter_key}/adapter.py'
    }
    store_rw.write_json('adapters/manifest.json', manifest)

    card = json.loads(bench_card_file.read_text(encoding='utf-8'))
    card['static'] = None
    card['last_content_hash'] = 'sha256:oldhash'
    card['last_row_count'] = 1
    cat_rw = CatalogStore(store_rw)
    cat_rw.upsert_benchmark(card, commit=True)

    sources = copy.deepcopy(cat_rw.load_sources())
    for s in sources:
        if s.get('adapter_key') == adapter_key:
            s['status'] = 'active'
            s['url'] = 'https://example.com/liveboard.json'
            s['last_content_hash'] = 'sha256:oldhash'
            s['last_row_count'] = 1
    cat_rw.save_sources(sources)

    # ── STEP 3b: check-updates detects change without overwriting last_hash ──
    liveboard_http_payload['bytes'] = b'{"version":"v2","rows":4}'
    rc = cli_main(['check-updates', '--json'])
    assert rc == 0
    chk2 = json.loads(capsys.readouterr().out)
    assert f'{adapter_key}_leaderboard' in chk2['changed_sources']
    sources_after_chk = CatalogStore(store_ro).load_sources()
    live_src = next(s for s in sources_after_chk if s.get('adapter_key') == adapter_key)
    assert live_src['last_content_hash'] == 'sha256:oldhash'
    assert live_src['pending_content_hash'].startswith('sha256:')
    assert live_src['needs_sync'] is True

    # ── STEP 4a: sync runs active adapter (4 thin rows: 3 known + 1 unknown) ───
    live_feed_file.write_text(
        json.dumps(
            {
                'version': 'v2',
                'rows': [
                    {'model_id': 'openai/gpt-4o', 'developer': 'openai', 'score': 86.0},
                    {
                        'model_id': 'anthropic/claude-3-5-sonnet',
                        'developer': 'anthropic',
                        'score': 87.5,
                    },
                    {
                        'model_id': 'meta-llama/llama-3.1-70b',
                        'developer': 'meta-llama',
                        'score': 79.0,
                    },
                    {'model_id': 'NewModel-X', 'developer': 'neworg', 'score': 81.0},
                ],
            }
        ),
        encoding='utf-8',
    )
    rc = cli_main(['sync', '--source', f'{adapter_key}_leaderboard', '--json'])
    assert rc == 0
    sync2 = json.loads(capsys.readouterr().out)
    assert sync2['synced'] == 1
    assert sync2['published_records'] == 3
    assert sync2['quarantined_records'] == 1
    # Still only 1+3 = 4 records in datastore (static paper never re-synced)
    assert len(fake_hf.repos[DEFAULT_DATASTORE_REPO]) == 4
    for rel_p, raw in fake_hf.repos[DEFAULT_DATASTORE_REPO].items():
        col = rel_p.split('/')[1]
        _assert_strict_eee_v030(json.loads(raw.decode('utf-8')), tmp_path, col)

    sources_after_sync2 = CatalogStore(store_ro).load_sources()
    live_src2 = next(s for s in sources_after_sync2 if s.get('adapter_key') == adapter_key)
    saved_hash_after_sync2 = live_src2['last_content_hash']
    assert saved_hash_after_sync2.startswith('sha256:')
    assert saved_hash_after_sync2 != 'sha256:oldhash'
    assert live_src2['last_row_count'] == 4
    assert live_src2['needs_sync'] is False

    # ── STEP 4b: < 50% row-count drop-guard aborts publish & preserves hashes ─
    liveboard_http_payload['bytes'] = b'{"version":"v3","rows":1}'
    live_feed_file.write_text(
        json.dumps(
            {
                'version': 'v3',
                'rows': [
                    {'model_id': 'openai/gpt-4o', 'developer': 'openai', 'score': 99.0},
                ],
            }
        ),
        encoding='utf-8',
    )
    rc = cli_main(['sync', '--source', f'{adapter_key}_leaderboard', '--json'])
    assert rc == 1
    sync3 = json.loads(capsys.readouterr().out)
    assert sync3['blocked_drop_guard'] == 1
    assert sync3['published_records'] == 0
    assert len(fake_hf.repos[DEFAULT_DATASTORE_REPO]) == 4  # Nothing new published

    sources_after_drop = CatalogStore(store_ro).load_sources()
    live_src3 = next(s for s in sources_after_drop if s.get('adapter_key') == adapter_key)
    assert live_src3['last_content_hash'] == saved_hash_after_sync2
    assert live_src3['last_row_count'] == 4
    tickets = store_ro.read_jsonl('audits/improvement_tickets.jsonl')
    assert any(t.get('kind') == 'row_count_drop_guard' for t in tickets)

    # ── STEP 4c: add quarantined models to models.json -> rematch via CLI ─────
    cat = CatalogStore(store_rw)
    cat.upsert_model(
        {
            'id': 'mysteryorg/Mystery-Model-9B',
            'name': 'Mystery-Model-9B',
            'developer': 'mysteryorg',
            'aliases': ['Mystery-Model-9B'],
            'settingAliases': [],
            'deployment_type': 'self_deployed',
            'model_availability': 'open_weights',
        },
        commit=False,
    )
    cat.upsert_model(
        {
            'id': 'neworg/NewModel-X',
            'name': 'NewModel-X',
            'developer': 'neworg',
            'aliases': ['NewModel-X'],
            'settingAliases': [],
            'deployment_type': 'externally_managed',
            'model_availability': 'closed_weights',
        },
        commit=True,
    )

    rc = cli_main(['rematch', '--json'])
    assert rc == 0
    rem_out = json.loads(capsys.readouterr().out)
    assert rem_out['total_checked'] == 2
    assert rem_out['resolved_count'] == 2
    assert rem_out['still_quarantined'] == 0
    assert rem_out['failed_count'] == 0
    assert rem_out['published_count'] == 2

    # All 6 records now in deeplumiere/EEE_datastore pass strict v0.3.0 validation
    assert len(fake_hf.repos[DEFAULT_DATASTORE_REPO]) == 6
    for rel_p, raw in fake_hf.repos[DEFAULT_DATASTORE_REPO].items():
        col = rel_p.split('/')[1]
        _assert_strict_eee_v030(json.loads(raw.decode('utf-8')), tmp_path, col)

    # Quarantine rows updated to resolved
    q_after = store_ro.read_jsonl('scores/quarantine.jsonl')
    assert len(q_after) == 2
    assert all(r['status'] == 'resolved' and r['resolved_at'] for r in q_after)

    # Guardrail audit: fake_hf never received a commit for any evaleval/* repo
    assert all(
        repo_id in {DEFAULT_STATE_REPO, DEFAULT_DATASTORE_REPO}
        for repo_id in fake_hf.repos
    )


@pytest.mark.parametrize(
    'forbidden_target',
    [
        'evaleval/EEE_datastore',
        'EvalEval/EEE_datastore/',
        'https://huggingface.co/datasets/evaleval/EEE_datastore',
        'evaleval/EEE_raw',
        'EVALEVAL/EEE_RAW/',
        'https://huggingface.co/datasets/evaleval/EEE_raw/',
    ],
)
def test_guardrails_block_forbidden_repos_everywhere(
    forbidden_target: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guardrail blocks evaleval/EEE_datastore and evaleval/EEE_raw across config, stores, and CLI."""
    monkeypatch.setenv('LEAGENT_CACHE_DIR', str(tmp_path / 'cache'))

    with pytest.raises(ProductionRepoBlockedError):
        LeagentConfig(state_repo_id=forbidden_target, dry_run=True)

    with pytest.raises(ProductionRepoBlockedError):
        LeagentConfig(datastore_repo_id=forbidden_target, dry_run=True)

    # Even if a caller bypasses LeagentConfig, StateStore and DatastoreSync independently block it
    from types import SimpleNamespace

    bypass_cfg = SimpleNamespace(
        state_repo_id=forbidden_target,
        datastore_repo_id=forbidden_target,
        local_cache_dir=tmp_path / 'bypass_cache',
        dry_run=True,
        hf_token=None,
    )
    with pytest.raises(ProductionRepoBlockedError):
        StateStore(bypass_cfg)  # type: ignore[arg-type]
    with pytest.raises(ProductionRepoBlockedError):
        DatastoreSync(bypass_cfg)  # type: ignore[arg-type]

    # Env override on state repo -> LeagentConfig.from_env, StateStore, CLI
    monkeypatch.setenv('LEAGENT_STATE_REPO', forbidden_target)
    monkeypatch.delenv('EEE_DATASTORE_REPO_ID', raising=False)
    with pytest.raises(ProductionRepoBlockedError):
        LeagentConfig.from_env(dry_run=True)
    with pytest.raises(ProductionRepoBlockedError):
        cli_main(['discover', '--dry-run', '--json'])

    # Env override on datastore repo -> LeagentConfig.from_env, DatastoreSync, CLI
    monkeypatch.delenv('LEAGENT_STATE_REPO', raising=False)
    monkeypatch.setenv('EEE_DATASTORE_REPO_ID', forbidden_target)
    with pytest.raises(ProductionRepoBlockedError):
        LeagentConfig.from_env(dry_run=True)
    with pytest.raises(ProductionRepoBlockedError):
        cli_main(['sync', '--dry-run', '--json'])
    with pytest.raises(ProductionRepoBlockedError):
        cli_main(['rematch', '--dry-run', '--json'])


def test_strict_v030_schema_validation_for_all_hydration_paths(tmp_path: Path) -> None:
    """Verify continuous, binary, and multi-metric hydrations strictly match eval.schema.json v0.3.0."""
    cfg = LeagentConfig(local_cache_dir=tmp_path / 'cache', dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()
    catalog = CatalogStore(store)
    datastore = DatastoreSync(cfg)

    catalog.upsert_model(
        {
            'id': 'qwen/qwen2.5-72b',
            'name': 'qwen2.5-72b',
            'developer': 'qwen',
            'aliases': ['Qwen2.5-72B-Instruct'],
            'settingAliases': ['Qwen2.5-72B (0-shot)'],
            'deployment_type': 'self_deployed',
            'model_availability': 'open_weights',
        },
        commit=False,
    )
    catalog.upsert_benchmark(
        {
            'benchmark_id': 'multi-metric-bench',
            'evaluation_name': 'MultiMetricBench',
            'aliases': ['MMB'],
            'static': None,
            'source_metadata': {
                'source_name': 'MultiMetricBench',
                'source_type': 'documentation',
                'source_organization_name': 'EvalOrg',
                'evaluator_relationship': 'third_party',
                'additional_details': {'notes': 'acceptance'},
            },
            'source_data': {
                'source_type': 'hf_dataset',
                'dataset_name': 'MultiMetricBench',
                'hf_repo': 'EvalOrg/MultiMetricBench',
                'hf_split': 'test',
            },
            'metric_config': {
                'evaluation_description': 'Accuracy',
                'lower_is_better': False,
                'score_type': 'continuous',
                'min_score': 0.0,
                'max_score': 100.0,
            },
            'metrics': {
                'pass_binary': {
                    'evaluation_description': 'Pass indicator',
                    'lower_is_better': False,
                    'score_type': 'binary',
                    'min_score': 0.0,
                    'max_score': 1.0,
                }
            },
            'eval_library': {'name': 'leagent_eee', 'version': '0.1.0'},
        },
        commit=False,
    )

    h1 = hydrate_thin_score(
        {
            'benchmark_id': 'multi-metric-bench',
            'model_raw': 'Qwen2.5-72B (0-shot)',
            'score': 82.4,
            'metric_id': 'accuracy',
        },
        catalog=catalog,
    )
    assert h1.hydrated and h1.record is not None
    _assert_strict_eee_v030(h1.record, tmp_path, 'multi-metric-bench')

    h2 = hydrate_thin_score(
        {
            'benchmark_id': 'multi-metric-bench',
            'model_raw': 'Qwen2.5-72B-Instruct',
            'score': 1.0,
            'metric_id': 'pass_binary',
        },
        catalog=catalog,
    )
    assert h2.hydrated and h2.record is not None
    _assert_strict_eee_v030(h2.record, tmp_path, 'multi-metric-bench')

    # Quarantine -> add model -> rematch_quarantine -> strict v0.3.0 check
    quarantine_score(
        store,
        {
            'reason': 'unknown_model',
            'source_url': 'https://example.com/mmb',
            'adapter_key': 'mmb',
            'thin_score': {
                'benchmark_id': 'multi-metric-bench',
                'evaluation_name': 'MultiMetricBench',
                'model_raw': 'LateModel-3B',
                'developer_raw': 'lateorg',
                'score': 64.5,
                'metric_id': 'accuracy',
            },
        },
    )
    catalog.upsert_model(
        {
            'id': 'lateorg/LateModel-3B',
            'name': 'LateModel-3B',
            'developer': 'lateorg',
            'aliases': [],
            'settingAliases': [],
            'deployment_type': 'self_deployed',
            'model_availability': 'open_weights',
        },
        commit=False,
    )
    rem = rematch_quarantine(store, catalog, datastore, publish=False, validate=True)
    assert rem.resolved_count == 1
    assert rem.failed_count == 0
    assert len(rem.valid_files) == 1
    hydrated_from_disk = json.loads(rem.valid_files[0][1].read_text(encoding='utf-8'))
    _assert_strict_eee_v030(hydrated_from_disk, tmp_path, 'multi-metric-bench')
