"""Tests for discovery concept filtering, web/repo readers, attribution fixes, and quality gates."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from leagent_eee.config import LeagentConfig
from leagent_eee.discover import (
    READER_REGISTRY,
    DiscoveredCandidate,
    ReaderOutput,
    load_all_readers,
    score_candidate,
)
from leagent_eee.extract.eee_normalizer import (
    hydrate_thin_score,
    is_placeholder_model_name,
    resolve_evaluator_relationship,
)
from leagent_eee.models.base import ModelBackend, ModelResponse
from leagent_eee.onboard import onboard_paper
from leagent_eee.registry.catalog_store import CatalogStore
from leagent_eee.state.hf_sync import DatastoreSync, StateStore


class _StubBackend(ModelBackend):
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> ModelResponse:
        return ModelResponse(text='{}', parsed=self._payload, model_id='stub', backend='stub')

    def extract_to_schema(
        self,
        prompt: str,
        schema: dict[str, Any],
        *,
        system: str | None = None,
    ) -> dict[str, Any]:
        return self._payload

    def extract_from_media(
        self,
        media_bytes: bytes,
        mime_type: str,
        prompt: str,
        *,
        system: str | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> ModelResponse:
        return ModelResponse(text='{}', parsed=self._payload, model_id='stub', backend='stub')


def _make_env(tmp_path: Path) -> tuple[LeagentConfig, StateStore, CatalogStore, DatastoreSync]:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg, require_auth=False)
    store.init_repo_layout(dry_run=True)
    catalog = CatalogStore(store)
    datastore = DatastoreSync(cfg)
    return cfg, store, catalog, datastore


def test_placeholder_model_names_rejected() -> None:
    assert is_placeholder_model_name('Ours')
    assert is_placeholder_model_name('KAIST/Ours')
    assert is_placeholder_model_name('Ours (Full)')
    assert is_placeholder_model_name('Proposed Method')
    assert is_placeholder_model_name('w/o CoT')
    assert is_placeholder_model_name('Human Baseline')
    assert not is_placeholder_model_name('GPT-4o')
    assert not is_placeholder_model_name('Qwen/Qwen2.5-72B-Instruct')


def test_resolve_evaluator_relationship_per_model() -> None:
    assert resolve_evaluator_relationship('Amazon', 'openai', explicit_rel='first_party') == 'third_party'
    assert resolve_evaluator_relationship('Amazon', 'Amazon', explicit_rel='third_party') == 'first_party'
    assert resolve_evaluator_relationship('KAIST', 'anthropic', explicit_rel='first_party') == 'third_party'
    assert resolve_evaluator_relationship('OpenAI', 'unknown', explicit_rel='first_party') == 'first_party'


def test_onboard_paper_blocks_ours_and_wrong_org_auto_registration(
    tmp_path: Path, monkeypatch
) -> None:
    cfg, store, catalog, datastore = _make_env(tmp_path)
    catalog.upsert_model(
        {
            'id': 'openai/gpt-4o',
            'name': 'gpt-4o',
            'developer': 'openai',
            'aliases': ['GPT-4o'],
            'settingAliases': [],
        },
        commit=False,
    )
    catalog.save_all()

    monkeypatch.setattr(
        'leagent_eee.pdf_scraper.extract_pdf_text',
        lambda _src: ('Table 1: Ours 82.0, GPT-4o 79.0, HRM Text 1B 64.0', 2),
    )
    backend = _StubBackend(
        {
            'benchmark': {
                'evaluation_name': 'AmazonEval',
                'source_organization_name': 'Amazon',
                'evaluator_relationship': 'first_party',
                'description': 'Test benchmark',
            },
            'rows': [
                {'model': 'Ours', 'developer': 'Amazon', 'scores': {'acc': 82.0}},
                {'model': 'GPT-4o', 'developer': 'Amazon', 'scores': {'acc': 79.0}},
                {'model': 'HRM Text 1B', 'developer': 'Amazon', 'scores': {'acc': 64.0}},
            ],
        }
    )

    res = onboard_paper(
        'https://arxiv.org/abs/2601.99999',
        organization='Amazon',
        benchmark_hint='AmazonEval',
        config=cfg,
        backend=backend,
        publish=False,
        auto_register_models=True,
        min_published_models=1,
        store=store,
        catalog=catalog,
        datastore=datastore,
    )

    models = catalog.load_models()
    assert 'Amazon/Ours' not in models
    assert 'Amazon/HRM Text 1B' not in models
    # Only GPT-4o (already in catalog) should hydrate, and its relationship must be third_party
    assert res.hydrated_count == 1
    assert res.records[0]['model_info']['id'] == 'openai/gpt-4o'
    assert res.records[0]['source_metadata']['evaluator_relationship'] == 'third_party'
    # HRM Text 1B must be quarantined, not auto-registered under Amazon
    assert res.quarantined_count == 1


def test_onboard_paper_quality_gate_rejects_insufficient_models(
    tmp_path: Path, monkeypatch
) -> None:
    cfg, store, catalog, datastore = _make_env(tmp_path)
    catalog.upsert_model(
        {
            'id': 'openai/gpt-4o',
            'name': 'gpt-4o',
            'developer': 'openai',
            'aliases': ['GPT-4o'],
            'settingAliases': [],
        },
        commit=False,
    )
    catalog.save_all()

    monkeypatch.setattr(
        'leagent_eee.pdf_scraper.extract_pdf_text',
        lambda _src: ('Table 1: GPT-4o 79.0', 2),
    )
    backend = _StubBackend(
        {
            'benchmark': {
                'evaluation_name': 'TinyBench',
                'source_organization_name': 'ExampleLab',
                'evaluator_relationship': 'third_party',
            },
            'rows': [
                {'model': 'GPT-4o', 'developer': 'openai', 'scores': {'acc': 79.0}},
            ],
        }
    )

    res = onboard_paper(
        'https://arxiv.org/abs/2601.88888',
        organization='ExampleLab',
        config=cfg,
        backend=backend,
        publish=False,
        min_published_models=2,
        store=store,
        catalog=catalog,
        datastore=datastore,
    )
    assert not res.success
    assert res.hydrated_count == 0
    assert any('quality_gate_failed' in e for e in res.errors)


def test_hydrate_quarantines_placeholder_model_name(tmp_path: Path) -> None:
    _, _, catalog, _ = _make_env(tmp_path)
    catalog.upsert_benchmark({'benchmark_id': 'mmlu', 'evaluation_name': 'MMLU'}, commit=False)
    catalog.save_all()
    hres = hydrate_thin_score(
        {'benchmark_id': 'mmlu', 'model_raw': 'KAIST/Ours', 'score': 75.0},
        catalog=catalog,
    )
    assert not hres.hydrated
    assert hres.reason == 'placeholder_model_name'


def test_concept_and_domain_filtering_blocks_pokemon_and_non_ai() -> None:
    pokemon = DiscoveredCandidate(
        source_id='rss_newsletters',
        external_id='poke-1',
        kind='leaderboard',
        title='Pokemon Battle Arena Leaderboard & Scoreboard',
        url='https://www.pokemon.tv/episodes',
        description='Watch Pokemon episodes and check arena battle scores.',
    )
    assert score_candidate(pokemon) == 0.0

    cursorbench = DiscoveredCandidate(
        source_id='curated_web_hubs',
        external_id='cursorbench',
        kind='leaderboard',
        title='CursorBench',
        url='https://cursor.com/cursorbench',
        organization='Cursor',
        description='AI coding agent benchmark and evaluation leaderboard.',
    )
    assert score_candidate(cursorbench) >= 0.65


def test_curated_web_hubs_and_github_benchmarks_registered_and_parse() -> None:
    load_all_readers()
    assert 'curated_web_hubs' in READER_REGISTRY
    assert 'github_benchmarks' in READER_REGISTRY

    hub_html = '''
    <html><body>
      <a href="/blog/novelty-bench">NoveltyBench: Evaluating LLM Diversity</a>
      <a href="/about">About Us</a>
    </body></html>
    '''
    hub_out = READER_REGISTRY['curated_web_hubs'](
        {
            'config': {
                'hubs': [
                    {'url': 'https://allenai.org/blog', 'org': 'AllenAI', 'mode': 'blog', 'kind': 'benchmark'},
                    {'url': 'https://cursor.com/cursorbench', 'org': 'Cursor', 'mode': 'direct', 'kind': 'leaderboard', 'title': 'CursorBench'},
                ],
                'fetcher': lambda _u: hub_html,
            }
        },
        {},
    )
    assert isinstance(hub_out, ReaderOutput)
    urls = {c.url for c in hub_out.candidates}
    assert 'https://allenai.org/blog/novelty-bench' in urls
    assert 'https://cursor.com/cursorbench' in urls

    gh_payload = {
        'items': [
            {
                'full_name': 'ethz-spylab/agentdojo',
                'html_url': 'https://github.com/ethz-spylab/agentdojo',
                'homepage': 'https://agentdojo.spylab.ai/results/',
                'description': 'Dynamic environment and leaderboard for evaluating AI agents.',
                'stargazers_count': 420,
                'topics': ['llm-evaluation', 'benchmark'],
                'updated_at': '2026-12-01T00:00:00Z',
            }
        ]
    }
    gh_out = READER_REGISTRY['github_benchmarks'](
        {'config': {'fetcher': lambda _u: gh_payload, 'min_stars': 50}},
        {},
    )
    gh_urls = {c.url for c in gh_out.candidates}
    assert 'https://github.com/ethz-spylab/agentdojo' in gh_urls
    assert 'https://agentdojo.spylab.ai/results/' in gh_urls


def test_hf_daily_papers_extracts_project_leaderboard_urls() -> None:
    payload = [
        {
            'title': 'RoboCurve: Benchmarking Robot Policies',
            'summary': 'We introduce RoboCurve, a benchmark and leaderboard at https://robocurve.org/ for robot evaluation.',
            'publishedAt': '2026-12-08T10:00:00Z',
            'paper': {
                'id': '2612.00999',
                'title': 'RoboCurve: Benchmarking Robot Policies',
                'summary': 'We introduce RoboCurve, a benchmark and leaderboard at https://robocurve.org/ for robot evaluation.',
                'upvotes': 30,
                'projectPage': 'https://robocurve.org/',
            },
        }
    ]
    out = READER_REGISTRY['hf_daily_papers']({'config': {'fetcher': lambda _u: payload}}, {})
    kinds_by_url = {c.url: c.kind for c in out.candidates}
    assert kinds_by_url['https://arxiv.org/abs/2612.00999'] == 'paper'
    assert kinds_by_url['https://robocurve.org'] == 'leaderboard'


def test_epoch_ai_marks_synthetic_url_when_missing_explicit_url() -> None:
    load_all_readers()
    csv_data = (
        b'benchmark,release_date,url\n'
        b'RealURLBench,2026-01-01,https://example.org/leaderboard\n'
        b'NoURLBench,2026-01-02,\n'
    )
    out = READER_REGISTRY['epoch_ai']({'config': {'fetcher': lambda _u: csv_data}}, {})
    by_title = {c.title: c for c in out.candidates}
    assert by_title['RealURLBench'].url == 'https://example.org/leaderboard'
    assert not by_title['RealURLBench'].raw_meta.get('synthetic_url')
    assert by_title['NoURLBench'].url == 'https://epoch.ai/data/benchmarks/nourlbench'
    assert by_title['NoURLBench'].raw_meta.get('synthetic_url') is True


def test_onboard_queue_prunes_synthetic_epoch_urls_and_diversifies_hosts(tmp_path: Path, monkeypatch) -> None:
    from leagent_eee.onboard import BatchOnboardItem, OnboardLeaderboardResult, onboard_discovered_queue
    import leagent_eee.onboard as onboard_mod

    cfg, store, catalog, datastore = _make_env(tmp_path)
    store.write_json(
        'discover/discovered.json',
        {
            'catalog': [
                {
                    'candidate_id': 'epoch-1',
                    'kind': 'leaderboard',
                    'title': 'GSO-Bench',
                    'url': 'https://epoch.ai/data/benchmarks/gso-bench',
                    'stageB_score': 0.99,
                },
                {
                    'candidate_id': 'epoch-2',
                    'kind': 'benchmark',
                    'title': 'HellaSwag',
                    'url': 'https://epoch.ai/data/benchmarks/hellaswag',
                    'stageB_score': 0.98,
                },
                {
                    'candidate_id': 'poke-1',
                    'kind': 'leaderboard',
                    'title': 'Pokemon Arena',
                    'url': 'https://www.pokemon.tv/episodes',
                    'stageB_score': 0.97,
                },
                {
                    'candidate_id': 'zip-1',
                    'kind': 'benchmark',
                    'title': 'Archive Dump',
                    'url': 'https://example.org/data.zip',
                    'stageB_score': 0.96,
                },
                {
                    'candidate_id': 'surge-1',
                    'kind': 'leaderboard',
                    'title': 'Surge 1',
                    'url': 'https://surgehq.ai/benchmarks/b1',
                    'stageB_score': 0.95,
                },
                {
                    'candidate_id': 'surge-2',
                    'kind': 'leaderboard',
                    'title': 'Surge 2',
                    'url': 'https://surgehq.ai/benchmarks/b2',
                    'stageB_score': 0.94,
                },
                {
                    'candidate_id': 'surge-3',
                    'kind': 'leaderboard',
                    'title': 'Surge 3',
                    'url': 'https://surgehq.ai/benchmarks/b3',
                    'stageB_score': 0.93,
                },
                {
                    'candidate_id': 'cursor-1',
                    'kind': 'leaderboard',
                    'title': 'CursorBench',
                    'url': 'https://cursor.com/cursorbench',
                    'stageB_score': 0.80,
                },
            ],
            'papers': [],
        },
    )

    seen_urls: list[str] = []

    def _fake_onboard_lb(url: str, **_kwargs):
        seen_urls.append(url)
        return OnboardLeaderboardResult(
            success=True,
            source='mock',
            adapter_key='mock_key',
            benchmark_id='mock_bench',
            published_count=3,
        )

    monkeypatch.setattr(onboard_mod, 'onboard_leaderboard', _fake_onboard_lb)

    report = onboard_discovered_queue(
        cfg,
        limit=3,
        kind='all',
        publish=False,
        store=store,
        catalog=catalog,
        datastore=datastore,
    )
    assert report.skipped == 4
    assert report.processed == 3
    assert report.succeeded == 3
    assert 'https://epoch.ai/data/benchmarks/gso-bench' not in seen_urls
    assert 'https://epoch.ai/data/benchmarks/hellaswag' not in seen_urls
    assert 'https://www.pokemon.tv/episodes' not in seen_urls
    assert 'https://example.org/data.zip' not in seen_urls
    # Max 2 from surgehq.ai, so cursor.com is picked for the 3rd slot
    assert seen_urls == [
        'https://surgehq.ai/benchmarks/b1',
        'https://surgehq.ai/benchmarks/b2',
        'https://cursor.com/cursorbench',
    ]
    # Unsuitable URLs were pruned from discovered.json and marked reviewed with specific reasons
    persisted_disc = store.read_json('discover/discovered.json')
    assert [c['candidate_id'] for c in persisted_disc['catalog']] == ['surge-3']
    reviewed = store.read_json('discover/reviewed.json')
    assert reviewed['items']['epoch-1']['decision'] == 'rejected'
    assert reviewed['items']['epoch-1']['reason'] == 'non_crawlable_synthetic_url'
    assert reviewed['items']['poke-1']['reason'] == 'blocked_domain'
    assert reviewed['items']['zip-1']['reason'] == 'non_crawlable_binary_asset'


def test_sitemap_and_new_readers_openreview_frameworks_awesome() -> None:
    load_all_readers()
    for sid in ('openreview_benchmarks', 'eval_frameworks', 'awesome_eval_lists'):
        assert sid in READER_REGISTRY

    sitemap_xml = '''<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>https://allenai.org/blog/olmo-eval-leaderboard</loc></url>
      <url><loc>https://allenai.org/careers</loc></url>
    </urlset>'''
    sm_out = READER_REGISTRY['curated_web_hubs'](
        {
            'config': {
                'hubs': [
                    {'url': 'https://allenai.org/sitemap.xml', 'org': 'AllenAI', 'mode': 'sitemap', 'kind': 'benchmark'}
                ],
                'fetcher': lambda _u: sitemap_xml,
            }
        },
        {},
    )
    assert [c.url for c in sm_out.candidates] == ['https://allenai.org/blog/olmo-eval-leaderboard']
    assert sm_out.candidates[0].kind == 'leaderboard'

    or_payload = {
        'notes': [
            {
                'id': 'abc123',
                'forum': 'abc123',
                'cdate': 1765000000000,
                'content': {
                    'title': {'value': 'AgentEvalBench: Evaluating Tool-Use Agents'},
                    'abstract': {'value': 'Leaderboard at https://agentevalbench.org/leaderboard'},
                },
            }
        ]
    }
    or_out = READER_REGISTRY['openreview_benchmarks'](
        {'config': {'invitations': ['NeurIPS.cc/2025/Datasets_and_Benchmarks_Track/-/Submission'], 'fetcher': lambda _u: or_payload}},
        {},
    )
    assert {c.url for c in or_out.candidates} == {
        'https://openreview.net/forum?id=abc123',
        'https://agentevalbench.org/leaderboard',
    }

    fw_out = READER_REGISTRY['eval_frameworks'](
        {
            'config': {
                'repos': [{'repo': 'open-compass/VLMEvalKit', 'path': 'vlmeval/dataset', 'org': 'OpenCompass'}],
                'fetcher': lambda _u: [{'name': 'mmmu.py', 'path': 'vlmeval/dataset/mmmu.py', 'html_url': 'https://github.com/open-compass/VLMEvalKit/blob/main/vlmeval/dataset/mmmu.py'}],
            }
        },
        {},
    )
    assert len(fw_out.candidates) == 1
    assert fw_out.candidates[0].kind == 'harness_task'

    md_text = '- [KernelBench](https://scalingintelligence.stanford.edu/KernelBenchLeaderboard/)\n- [Badge](https://img.shields.io/badge/test-blue)\n'
    aw_out = READER_REGISTRY['awesome_eval_lists'](
        {'config': {'lists': [{'url': 'https://example.org/README.md', 'org': 'Test'}], 'fetcher': lambda _u: md_text}},
        {},
    )
    assert [c.url for c in aw_out.candidates] == ['https://scalingintelligence.stanford.edu/KernelBenchLeaderboard/']


def test_stageB_liveness_sibling_grouping_yield_and_adapter_dedup(tmp_path: Path, monkeypatch) -> None:
    from leagent_eee.discover.core import compute_domain_yield_adjustments, stageB
    from leagent_eee.onboard import OnboardLeaderboardResult, onboard_discovered_queue
    import leagent_eee.onboard as onboard_mod

    _, store, catalog, datastore = _make_env(tmp_path)
    cfg, store, catalog, datastore = _make_env(tmp_path)

    reviewed_state = {
        'items': {
            'a1': {'url': 'https://goodbench.ai/b1', 'decision': 'accepted'},
            'a2': {'url': 'https://goodbench.ai/b2', 'decision': 'published'},
            'a3': {'url': 'https://goodbench.ai/b3', 'decision': 'accepted'},
            'b1': {'url': 'https://badhost.example/1', 'decision': 'rejected'},
            'b2': {'url': 'https://badhost.example/2', 'decision': 'rejected'},
            'b3': {'url': 'https://badhost.example/3', 'decision': 'rejected'},
        }
    }
    adj = compute_domain_yield_adjustments(reviewed_state)
    assert adj['goodbench.ai'] > 0
    assert adj['badhost.example'] < 0

    disc_state = {'catalog': [], 'watch': [], 'papers': [], 'seen': {}}
    cands = [
        DiscoveredCandidate(
            source_id='arxiv',
            external_id='2612.01010',
            kind='paper',
            title='BenchX: We introduce a new benchmark suite for coding agents',
            url='https://arxiv.org/abs/2612.01010',
            description='We introduce BenchX benchmark suite at https://benchx.org/leaderboard',
            raw_meta={'arxiv_id': '2612.01010', 'project_urls': ['https://benchx.org/leaderboard']},
        ),
        DiscoveredCandidate(
            source_id='arxiv',
            external_id='2612.01010:project',
            kind='leaderboard',
            title='BenchX Leaderboard',
            url='https://benchx.org/leaderboard',
            description='AI coding agent benchmark leaderboard.',
            raw_meta={'arxiv_id': '2612.01010'},
        ),
        DiscoveredCandidate(
            source_id='curated_web_hubs',
            external_id='dead-1',
            kind='leaderboard',
            title='DeadBench AI Leaderboard',
            url='https://deadbench.example/404',
            description='AI benchmark leaderboard.',
        ),
    ]
    stageB(
        cands,
        catalog=catalog,
        discovered_state=disc_state,
        reviewed_state=reviewed_state,
        liveness_checker=lambda u: 'deadbench.example' not in u,
    )
    assert [c['url'] for c in disc_state['catalog']] == ['https://benchx.org/leaderboard']
    assert disc_state['papers'][0]['raw_meta']['preferred_leaderboard_url'] == 'https://benchx.org/leaderboard'

    # Built-in adapter dedup in onboard_discovered_queue
    store.write_json(
        'discover/discovered.json',
        {
            'catalog': [
                {'candidate_id': 'lb-1', 'kind': 'leaderboard', 'title': 'LiveBench', 'url': 'https://livebench.ai/', 'stageB_score': 0.99},
                {'candidate_id': 'new-1', 'kind': 'leaderboard', 'title': 'CursorBench', 'url': 'https://cursor.com/cursorbench', 'stageB_score': 0.85},
            ],
            'papers': [],
        },
    )
    monkeypatch.setattr(
        onboard_mod,
        'onboard_leaderboard',
        lambda url, **_kw: OnboardLeaderboardResult(success=True, source='mock', adapter_key='k', benchmark_id='b', published_count=2),
    )
    rep = onboard_discovered_queue(cfg, limit=5, kind='all', publish=False, store=store, catalog=catalog, datastore=datastore)
    assert rep.skipped == 1
    assert rep.succeeded == 1
    rev = store.read_json('discover/reviewed.json')
    assert rev['items']['lb-1']['reason'] == 'already_covered_by_adapter:livebench'


def test_adapter_builder_sanitizes_non_finite_floats_and_coerces_eee_defaults() -> None:
    from leagent_eee.adapter_builder import _coerce_eee_record_defaults, _sanitize_json_floats

    cleaned = _sanitize_json_floats({'score': float('inf'), 'nested': [float('-inf'), float('nan'), 1.5]})
    assert cleaned == {'score': None, 'nested': [None, None, 1.5]}

    rec = {
        'model_info': {'id': 'openai/gpt-4o'},
        'source_metadata': {'source_type': 'project_site', 'organization': 'ExampleOrg'},
    }
    _coerce_eee_record_defaults(rec, schema_ver='0.3.0', organization='FallbackOrg', collection='TestBench')
    assert rec['schema_version'] == '0.3.0'
    assert rec['source_metadata']['source_type'] == 'documentation'
    assert rec['source_metadata']['source_organization_name'] == 'ExampleOrg'
    assert rec['source_metadata']['evaluator_relationship'] == 'third_party'
    assert rec['evaluation_id'].startswith('testbench/openai_gpt_4o/')


def test_multihop_crawler_and_model_resolution_hf_modelsdev_eee_seed(tmp_path: Path) -> None:
    from leagent_eee.extract.eee_normalizer import (
        ModelResolver,
        resolve_hf_model_id,
    )
    from leagent_eee.leaderboard_crawler import discover_leaderboard_structure

    # 1. Multi-hop 4-step link finding: root -> /eval -> /results -> /leaderboard (table)
    pages = {
        'https://example.org/': '<html><body><a href="/eval">Evaluation</a></body></html>',
        'https://example.org/eval': '<html><body><a href="/results">Results</a></body></html>',
        'https://example.org/results': '<html><body><a href="/leaderboard">Leaderboard</a></body></html>',
        'https://example.org/leaderboard': '<html><body><table><tr><th>Model</th><th>Score</th></tr><tr><td>GPT-4o</td><td>88.5</td></tr></table></body></html>',
    }
    disc = discover_leaderboard_structure(
        'https://example.org/',
        max_pages=6,
        max_depth=4,
        fetcher=lambda u: pages[u],
    )
    assert len(disc.pages_crawled) == 4
    assert len(disc.html_tables) == 1

    # 2. Direct org/repo HF lookup & dot/underscore variant + deprioritize GGUF mirror
    assert resolve_hf_model_id(
        'OpenGVLab/InternVL3_5-8B',
        hf_fetcher=lambda u: {'id': 'OpenGVLab/InternVL3_5-8B'} if u.endswith('/OpenGVLab/InternVL3_5-8B') else [],
    ) == ('OpenGVLab/InternVL3_5-8B', 'OpenGVLab')

    assert resolve_hf_model_id(
        'InternVL3.5-8B',
        hf_fetcher=lambda u: [
            {'id': 'bartowski/InternVL3_5-8B-GGUF', 'downloads': 99999},
            {'id': 'OpenGVLab/InternVL3_5-8B', 'downloads': 5000},
        ] if 'InternVL3_5-8B' in u else [],
    ) == ('OpenGVLab/InternVL3_5-8B', 'OpenGVLab')

    # 3. hf_resolved => open_weights + self_deployed, plus models.dev & eee github seed
    _, _, catalog, _ = _make_env(tmp_path)
    resolver = ModelResolver(
        catalog,
        enable_hf_lookup=True,
        hf_fetcher=lambda u: {'id': 'InnovatorLab/InnovatorVL-v2'} if 'InnovatorVL-v2' in u else [],
        models_dev_fetcher=lambda _u: {
            'openai': {
                'id': 'openai',
                'models': {
                    'gpt-4.5-preview': {'id': 'gpt-4.5-preview', 'name': 'GPT-4.5 Preview', 'open_weights': False},
                },
            }
        },
        seed_fetcher=lambda u: (
            [{'name': 'anthropic.json', 'download_url': 'https://raw.githubusercontent.com/evaleval/eval-entity-registry/main/seed/models/sources/anthropic.json'}]
            if 'api.github.com' in u
            else [{'id': 'anthropic/claude-4-sonnet', 'name': 'Claude 4 Sonnet', 'developer': 'anthropic', 'deployment_type': 'externally_managed', 'model_availability': 'closed_weights'}]
        ),
    )

    res_hf = resolver.resolve('InnovatorLab/InnovatorVL-v2')
    assert res_hf.resolved and res_hf.strategy == 'hf_hub'
    assert res_hf.model_card['model_availability'] == 'open_weights'
    assert res_hf.model_card['deployment_type'] == 'self_deployed'

    res_seed = resolver.resolve('Claude 4 Sonnet')
    assert res_seed.resolved and res_seed.strategy == 'eee_github_seed'
    assert res_seed.model_id == 'anthropic/claude-4-sonnet'

    res_mdev = resolver.resolve('gpt-4.5-preview', developer_raw='openai')
    assert res_mdev.resolved and res_mdev.strategy == 'models_dev'
    assert res_mdev.model_card['model_availability'] == 'closed_weights'
    assert res_mdev.model_card['deployment_type'] == 'externally_managed'
