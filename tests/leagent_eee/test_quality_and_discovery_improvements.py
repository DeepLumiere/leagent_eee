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
