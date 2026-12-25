"""Tests for schema-driven prompts, HF availability evidence, agent loop, triage, verifier, and crawler depth."""

from __future__ import annotations

import json
from pathlib import Path

from every_eval_ever.schema import get_schema_version
from leagent_eee.adapter_verifier import verify_adapter_code, verify_adapter_outputs
from leagent_eee.agent.runtime import AgentLoop, ToolSpec
from leagent_eee.agent.tools.search import SearchResult
from leagent_eee.agent.triage import triage_source
from leagent_eee.extract.eee_normalizer import (
    HFModelMetadata,
    classify_hf_model_availability,
    is_placeholder_model_name,
    validate_benchmark_name,
)
from leagent_eee.leaderboard_crawler import discover_leaderboard_structure
from leagent_eee.maintenance import audit_adapters_dir, find_duplicate_models, find_transient_rejections
from leagent_eee.models.base import ModelBackend, ModelResponse
from leagent_eee.models.harness import RECORD_TEMPLATE, build_default_harness_context
from leagent_eee.onboard import _is_quota_exhausted, _is_transient_failure
from leagent_eee.schema_access import (
    describe_schema_section,
    describe_schema_summary,
    get_required_fields,
)


class _ScriptedBackend(ModelBackend):
    name = 'scripted'

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def generate(self, prompt, *, system=None, json_schema=None):
        text = self._responses[min(self.calls, len(self._responses) - 1)]
        self.calls += 1
        return ModelResponse(text=text, model_id='scripted', backend=self.name)

    def extract_to_schema(self, source_text, *, source_url='', harness=None, is_new_unstructured=True):
        return self.generate(source_text)

    def extract_from_media(self, media_path, *, prompt='', harness=None, is_new_unstructured=True):
        return self.generate(prompt)


def test_schema_access_is_dynamic_and_harness_matches():
    live_ver = get_schema_version()
    summary = describe_schema_summary('eval.schema.json')
    assert summary['schema_version'] == live_ver
    assert 'evaluation_results' in get_required_fields('eval.schema.json')
    assert RECORD_TEMPLATE['schema_version'] == live_ver

    section = describe_schema_section('model_info', name='eval.schema.json')
    assert section['schema_version'] == live_ver
    assert 'spec' in section

    ctx = build_default_harness_context()
    assert ctx.schema_version == live_ver

    from leagent_eee.models.harness import get_adapter_contract_summary

    contract = get_adapter_contract_summary()
    assert 'require_identity(value:' in contract
    assert 'make_source_metadata(source_name:' in contract
    assert 'SourceRecordFailure(source_ref:' in contract


def test_hf_availability_is_evidence_based_not_blind_open_weights():
    # Card-only stub on HF (no weights) MUST NOT be open_weights
    stub = HFModelMetadata(model_id='org/card-only', developer='org', gated=False, private=False, has_weights=False)
    assert classify_hf_model_availability(stub) == ('unknown', 'unknown')

    # Gated repo with weights MUST NOT be open_weights
    gated = HFModelMetadata(model_id='org/gated-m', developer='org', gated=True, private=False, has_weights=True)
    assert classify_hf_model_availability(gated) == ('unknown', 'unknown')

    # Private repo MUST be closed_weights
    priv = HFModelMetadata(model_id='org/priv-m', developer='org', gated=False, private=True, has_weights=True)
    assert classify_hf_model_availability(priv) == ('externally_managed', 'closed_weights')

    # Proprietary license MUST NOT be open_weights
    prop = HFModelMetadata(model_id='org/prop-m', developer='org', gated=False, private=False, has_weights=True, license='proprietary')
    assert classify_hf_model_availability(prop) == ('unknown', 'unknown')

    # Genuine downloadable open weights
    open_m = HFModelMetadata(
        model_id='org/open-m',
        developer='org',
        gated=False,
        private=False,
        has_weights=True,
        license='apache-2.0',
    )
    assert classify_hf_model_availability(open_m) == ('self_deployed', 'open_weights')


def test_placeholder_and_benchmark_name_hygiene():
    for bad in ('Top-2a', 'Top-4', 'Search Only', 'CAMEL-AI.org/Search Only', 'Ours', 'Baseline', 'Model 1'):
        assert is_placeholder_model_name(bad), f'Expected placeholder: {bad}'
    assert not is_placeholder_model_name('openai/gpt-4.1')
    assert not is_placeholder_model_name('Qwen/Qwen3-8B')

    assert validate_benchmark_name('ReMemSplat - MethodStream128viewsPSNR↑SSIM↑OOMOOMOOM') != ''
    assert validate_benchmark_name('Ablations on 14 PerfRace test tasks with a four-hour budget.') != ''
    assert validate_benchmark_name('Best generalist policy') != ''
    assert validate_benchmark_name('SWE-bench Verified') == ''


def test_adapter_verifier_catches_static_and_dummy_bugs():
    bad_code = '''
import argparse, hashlib
SOURCE_URL = "https://example.com"
SCHEMA_VERSION = "0.3.0"
def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir")
    p.add_argument("--emit-source-version", action="store_true")
    return p.parse_args(argv)
def main():
    args = parse_args()
    if args.emit_source_version:
        print("my-adapter-v0.3.0")
        return
    try:
        ts = "2025-01-01T00:00:00Z"
        h = hashlib.sha256(SOURCE_URL.encode()).hexdigest()
        # fallback dummy row
    except Exception:
        pass
'''
    rep = verify_adapter_code(bad_code, strict_helpers=True)
    assert not rep.passed
    joined = '\n'.join(rep.errors)
    assert 'static_schema_version' in joined
    assert 'static_source_version' in joined
    assert 'silent_except_pass' in joined
    assert 'fake_timestamp' in joined
    assert 'dummy_fallback' in joined
    assert 'invalid_source_version' in joined
    assert 'missing_eee_helpers' in joined


def test_adapter_verifier_semantic_checks(tmp_path: Path):
    bad_json = tmp_path / 'bad.json'
    bad_json.write_text(
        json.dumps(
            {
                'model_info': {'id': 'org/ego-hand-recordings', 'name': 'ego-hand-recordings'},
                'evaluation_results': [{'evaluation_name': 'ego-hand-recordings'}],
            }
        ),
        encoding='utf-8',
    )
    rep = verify_adapter_outputs([bad_json], min_distinct_models=2)
    assert not rep.passed
    assert any('dataset_as_model' in e for e in rep.errors)
    assert any('insufficient_distinct_models' in e for e in rep.errors)


def test_agent_loop_and_triage_paper_upgrade():
    calls: list[str] = []

    def fake_web(q: str, n: int) -> list[SearchResult]:
        calls.append(q)
        return [SearchResult(title='FooBench Live Leaderboard', url='https://foobench.ai/leaderboard', snippet='Scores')]

    backend = _ScriptedBackend(
        [
            json.dumps({'thought': 'check for live leaderboard', 'tool': 'find_companion_leaderboard', 'args': {'name': 'FooBench'}}),
            json.dumps(
                {
                    'thought': 'found live leaderboard with real models',
                    'final': True,
                    'result': {
                        'verdict': 'live_leaderboard',
                        'reason': 'Live leaderboard found at foobench.ai/leaderboard',
                        'benchmark_name': 'FooBench',
                        'discovered_primary_url': 'https://foobench.ai/leaderboard',
                        'evidence_models': ['openai/gpt-4.1', 'anthropic/claude-3.7-sonnet'],
                        'companion_urls': ['https://foobench.ai/leaderboard'],
                    },
                }
            ),
        ]
    )
    decision = triage_source(
        'https://arxiv.org/abs/2501.00001',
        title='FooBench',
        backend=backend,
        web_searcher=fake_web,
        gh_fetcher=lambda _u: {'items': []},
        hf_fetcher=lambda _u: [],
    )
    assert decision.accepted
    assert decision.verdict == 'live_leaderboard'
    assert decision.discovered_primary_url == 'https://foobench.ai/leaderboard'
    assert calls

    # Insufficient distinct models must be rejected even if LLM claims accepted
    bad_backend = _ScriptedBackend(
        [
            json.dumps(
                {
                    'final': True,
                    'result': {
                        'verdict': 'live_leaderboard',
                        'benchmark_name': 'OnlyOne',
                        'evidence_models': ['Ours'],
                    },
                }
            )
        ]
    )
    rej = triage_source('https://example.com', backend=bad_backend)
    assert not rej.accepted
    assert rej.verdict == 'reject'
    assert rej.category == 'insufficient_evidence'


def test_crawler_follows_links_even_when_page0_has_table():
    pages = {
        'https://bench.example.org/': (
            '<html><body><h1>Bench</h1>'
            '<table><tr><th>Model</th><th>Score</th></tr><tr><td>A</td><td>1</td></tr></table>'
            '<a href="/leaderboard/full">Full Leaderboard Results</a>'
            '</body></html>'
        ),
        'https://bench.example.org/leaderboard/full': (
            '<html><body>'
            '<table><tr><th>Model</th><th>FullScore</th></tr><tr><td>A</td><td>90</td></tr><tr><td>B</td><td>85</td></tr></table>'
            '</body></html>'
        ),
    }
    disc = discover_leaderboard_structure(
        'https://bench.example.org/',
        max_pages=4,
        max_depth=2,
        fetcher=lambda u: pages[u],
    )
    assert 'https://bench.example.org/leaderboard/full' in disc.pages_crawled
    assert len(disc.tables_info) == 2


def test_transient_vs_permanent_failure_classification():
    assert _is_transient_failure("fetch_error: Client error '429 Too Many Requests'")
    assert _is_transient_failure("ai_error: 402 RESOURCE_EXHAUSTED")
    assert _is_transient_failure("per_item_timeout_exceeded (120s)")
    assert _is_quota_exhausted("402 RESOURCE_EXHAUSTED")
    assert not _is_transient_failure("fetch_error: Client error '404 Not Found'")
    assert not _is_transient_failure("rejected_non_eval: product_pitch")


def test_agent_loop_trace_logging(tmp_path: Path):
    backend = _ScriptedBackend(
        [
            json.dumps({'thought': 'call echo', 'tool': 'echo', 'args': {'msg': 'hi'}}),
            json.dumps({'thought': 'done', 'final': True, 'result': {'ok': True}}),
        ]
    )
    loop = AgentLoop(
        backend,
        [ToolSpec('echo', 'echo text', {'msg': 'str'}, lambda msg: f'echo:{msg}')],
        system_prompt='test',
        max_steps=4,
    )
    trace_file = tmp_path / 'trace.jsonl'
    res = loop.run('say hi', trace_path=trace_file)
    assert res.completed
    assert res.final_output == {'ok': True}
    lines = trace_file.read_text(encoding='utf-8').strip().splitlines()
    assert len(lines) == 2


def test_maintenance_audits_real_repo_state():
    root = Path(__file__).resolve().parent.parent.parent / 'leagent_eee'
    if (root / 'adapters').exists():
        rep = audit_adapters_dir(root / 'adapters')
        assert rep['total'] >= 31
        assert rep['failed'] >= 31
    if (root / 'discover' / 'reviewed.json').exists():
        recov = find_transient_rejections(root / 'discover' / 'reviewed.json')
        assert len(recov) >= 200
    if (root / 'registry' / 'models.json').exists():
        dups = find_duplicate_models(root / 'registry' / 'models.json')
        assert 'llama4maverick' in dups or 'minimaxm25' in dups


def test_gated_hf_model_not_overridden_by_open_name_hints(tmp_path: Path):
    from leagent_eee.config import LeagentConfig
    from leagent_eee.extract.eee_normalizer import ModelResolver
    from leagent_eee.registry.catalog_store import CatalogStore
    from leagent_eee.state.hf_sync import StateStore

    cfg = LeagentConfig(dry_run=True, local_cache_dir=tmp_path)
    store = StateStore(cfg)
    store.init_repo_layout()
    catalog = CatalogStore(store)

    # Even though "llama" is in _OPEN_MODEL_HINTS, gated=True must keep it unknown (NOT open_weights).
    def fake_hf(url: str):
        return {
            'id': 'meta-llama/Llama-3-8B',
            'gated': True,
            'private': False,
            'siblings': [{'rfilename': 'model.safetensors'}],
            'tags': ['license:llama3'],
        }

    resolver = ModelResolver(catalog, hf_fetcher=fake_hf, enable_hf_lookup=True)
    res = resolver.resolve('meta-llama/Llama-3-8B')
    assert res.resolved and res.model_card is not None
    assert res.model_card['model_availability'] == 'unknown'
    assert res.model_card['deployment_type'] == 'unknown'


def test_adapter_verifier_catches_static_return_and_clock_version():
    bad = '''
import argparse, datetime
from every_eval_ever.helpers import SCHEMA_VERSION
def emit_source_version():
    return "static-v1"
def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir")
    p.add_argument("--emit-source-version", action="store_true")
    return p.parse_args(argv)
'''
    rep = verify_adapter_code(bad, strict_helpers=True)
    assert not rep.passed
    assert any('static_source_version' in e for e in rep.errors)

    bad_clock = bad.replace('return "static-v1"', 'return datetime.datetime.now().isoformat()')
    rep2 = verify_adapter_code(bad_clock, strict_helpers=True)
    assert not rep2.passed
    assert any('unstable_source_version' in e for e in rep2.errors)

    bad_import = bad.replace(
        'from every_eval_ever.helpers import SCHEMA_VERSION',
        'from every_eval_ever.helpers import SCHEMA_VERSION, fetch_html, parse_args',
    )
    rep3 = verify_adapter_code(bad_import, strict_helpers=True)
    assert not rep3.passed
    assert any('invalid_eee_helper_import' in e for e in rep3.errors)


def test_runner_discovers_canonical_nested_adapter_layout(tmp_path: Path):
    from leagent_eee.config import LeagentConfig
    from leagent_eee.registry.catalog_store import CatalogStore
    from leagent_eee.runner import register_local_adapters
    from leagent_eee.state.hf_sync import StateStore

    cfg = LeagentConfig(dry_run=True, local_cache_dir=tmp_path / 'cache')
    store = StateStore(cfg)
    store.init_repo_layout()
    catalog = CatalogStore(store)

    pkg = tmp_path / 'adapters' / 'mybench_12345678'
    pkg.mkdir(parents=True)
    (pkg / 'adapter.py').write_text('# stub\n', encoding='utf-8')
    (pkg / 'benchmark.json').write_text(
        json.dumps(
            {
                'benchmark_id': 'mybench',
                'adapter_key': 'mybench_12345678',
                'source_id': 'mybench_12345678_leaderboard',
                'evaluation_name': 'MyBench',
            }
        ),
        encoding='utf-8',
    )
    count = register_local_adapters(catalog, local_adapters_dir=tmp_path / 'adapters')
    assert count >= 1
    assert 'mybench' in catalog.load_benchmarks()
    assert any(s.get('adapter_key') == 'mybench_12345678' for s in catalog.load_sources())


def test_sync_sources_rejects_overlong_table_dump_without_nameerror(tmp_path: Path):
    import sys
    from leagent_eee.config import LeagentConfig
    from leagent_eee.registry.catalog_store import CatalogStore
    from leagent_eee.runner import sync_sources
    from leagent_eee.state.hf_sync import StateStore

    cfg = LeagentConfig(dry_run=True, local_cache_dir=tmp_path / 'cache')
    store = StateStore(cfg)
    store.init_repo_layout()
    catalog = CatalogStore(store)

    adapters_dir = tmp_path / 'adapters'
    pkg = adapters_dir / 'remem_bad_1234'
    pkg.mkdir(parents=True)
    bad_eval = 'ReMemSplat - MethodStream128viewsPSNR↑SSIM↑' + ('OOM' * 200)
    (pkg / 'adapter.py').write_text(
        f"""\
import argparse, json, uuid
from pathlib import Path
from every_eval_ever.helpers import SCHEMA_VERSION
def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir")
    p.add_argument("--emit-source-version", action="store_true")
    return p.parse_args(argv)
def main():
    args = parse_args()
    if args.emit_source_version:
        print("v1")
        return
    out = Path(args.output_dir) / "b" / "org" / "m"
    out.mkdir(parents=True, exist_ok=True)
    rec = {{
        "schema_version": SCHEMA_VERSION,
        "evaluation_id": "b/org/m/1",
        "retrieved_timestamp": "1700000000",
        "source_metadata": {{"source_type": "documentation", "source_organization_name": "org", "evaluator_relationship": "third_party"}},
        "eval_library": {{"name": "unknown", "version": "unknown"}},
        "model_info": {{"id": "org/m", "name": "m", "developer": "org"}},
        "evaluation_results": [{{
            "evaluation_name": {bad_eval!r},
            "source_data": {{"dataset_name": "b", "source_type": "other"}},
            "metric_config": {{"lower_is_better": False, "score_type": "continuous", "min_score": 0.0, "max_score": 100.0}},
            "score_details": {{"score": 25.0}}
        }}]
    }}
    (out / f"{{uuid.uuid4()}}.json").write_text(json.dumps(rec), encoding="utf-8")
if __name__ == "__main__":
    main()
""",
        encoding='utf-8',
    )
    (pkg / 'benchmark.json').write_text(
        json.dumps(
            {
                'benchmark_id': 'remem_bad',
                'adapter_key': 'remem_bad_1234',
                'source_id': 'remem_bad_1234_leaderboard',
                'evaluation_name': 'ReMemSplat',
                'needs_sync': True,
            }
        ),
        encoding='utf-8',
    )

    rep = sync_sources(
        cfg,
        store=store,
        catalog=catalog,
        local_adapters_dir=adapters_dir,
        only_source='remem_bad_1234_leaderboard',
        force=True,
        publish=False,
    )
    assert rep.failed == 1 or any('invalid_benchmark_name' in e for e in rep.errors)


