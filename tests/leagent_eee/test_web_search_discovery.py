"""Tests for Tavily freshness-windowed, rotating web search discovery reader."""

from __future__ import annotations

from unittest.mock import patch

from leagent_eee.agent.tools.search import SearchResult, web_search
from leagent_eee.discover.sources.web_search_discovery import (
    DEFAULT_EXCLUDED_DOMAINS,
    read_web_search_discovery,
)


def test_tavily_passes_freshness_depth_and_exclude_domains(monkeypatch):
    monkeypatch.setenv('TAVILY_API_KEY', 'tvly-test-key')
    captured = {}

    def fake_post(url, payload, **kwargs):
        captured['url'] = url
        captured['payload'] = payload
        return {
            'results': [
                {'title': 'NewBench Leaderboard', 'url': 'https://newbench.ai/leaderboard', 'content': 'Fresh scores'}
            ]
        }

    with patch('leagent_eee.agent.tools.search._http_post_json', side_effect=fake_post):
        hits = web_search(
            'introducing new AI leaderboard',
            max_results=5,
            time_range='week',
            search_depth='advanced',
            exclude_domains=['linkedin.com'],
        )
    assert len(hits) == 1
    assert hits[0].source == 'tavily'
    assert captured['url'] == 'https://api.tavily.com/search'
    assert captured['payload']['time_range'] == 'week'
    assert captured['payload']['search_depth'] == 'advanced'
    assert 'linkedin.com' in captured['payload']['exclude_domains']


def test_web_search_discovery_rotates_excludes_linkedin_and_suggests_org_hub():
    seen_queries = []

    def fake_provider(q: str, limit: int):
        seen_queries.append(q)
        return [
            SearchResult(
                title='LinkedIn post should be filtered',
                url='https://www.linkedin.com/posts/someone_bench',
                snippet='check this out',
                source='tavily',
            ),
            SearchResult(
                title='FreshBench Leaderboard',
                url='https://newlab.ai/benchmarks/freshbench',
                snippet='New leaderboard released with GitHub https://github.com/newlab/freshbench',
                source='tavily',
            ),
            SearchResult(
                title='Kaggle Partner Eval',
                url='https://www.kaggle.com/benchmarks/partner-eval',
                snippet='Collaborative LLM eval benchmark',
                source='tavily',
            ),
        ]

    src_cfg = {
        'source_id': 'web_search',
        'config': {
            'provider_override': fake_provider,
            'max_queries_per_run': 2,
        },
    }
    out = read_web_search_discovery(src_cfg, {'cursor': '0'})
    assert len(seen_queries) == 2
    assert out.next_cursor == '1'
    urls = [c.url for c in out.candidates]
    assert not any('linkedin.com' in u for u in urls)
    assert 'https://newlab.ai/benchmarks/freshbench' in urls
    assert 'https://www.kaggle.com/benchmarks/partner-eval' in urls
    newlab = next(c for c in out.candidates if 'newlab.ai' in c.url)
    assert newlab.raw_meta['suggested_org_hub'] == 'https://newlab.ai/benchmarks'
    assert 'https://github.com/newlab/freshbench' in newlab.raw_meta['github_urls']
    assert 'linkedin.com' in DEFAULT_EXCLUDED_DOMAINS

    # Next run rotates to pack index 1 (kaggle_collabs)
    seen_queries.clear()
    out2 = read_web_search_discovery(src_cfg, {'cursor': out.next_cursor})
    assert out2.next_cursor == '2'
    assert any('kaggle' in q.lower() or 'challenge' in q.lower() for q in seen_queries)


def test_web_search_discovery_aborts_on_quota_error():
    calls = 0

    def quota_fail(q: str, limit: int):
        nonlocal calls
        calls += 1
        raise RuntimeError('429 Too Many Requests')

    out = read_web_search_discovery(
        {'source_id': 'web_search', 'config': {'provider_override': quota_fail, 'max_queries_per_run': 4}},
        {'cursor': '0'},
    )
    assert calls == 1
    assert out.candidates == []


def test_default_sources_auto_includes_web_search_without_manual_json_edit(tmp_path):
    from leagent_eee.config import LeagentConfig
    from leagent_eee.discover.core import DEFAULT_DISCOVER_SOURCES
    from leagent_eee.discover.source_manager import load_sources_doc
    from leagent_eee.state.hf_sync import StateStore

    assert any(s.get('source_id') == 'web_search' for s in DEFAULT_DISCOVER_SOURCES['sources'])

    cfg = LeagentConfig(dry_run=True, local_cache_dir=tmp_path)
    store = StateStore(cfg)
    store.init_repo_layout()
    # Simulate an older HF discover/sources.json missing web_search
    store.write_json('discover/sources.json', {'version': 1, 'sources': [{'source_id': 'arxiv', 'enabled': True}]})
    doc = load_sources_doc(store, persist_if_missing=False)
    ids = {s['source_id'] for s in doc['sources']}
    assert 'arxiv' in ids
    assert 'web_search' in ids


def test_org_discovery_finds_github_and_hf_benchmarks():
    from leagent_eee.agent.org_discovery import discover_org_profiles_and_benchmarks

    def fake_fetch(url: str):
        if 'api.github.com/users/' in url:
            return [
                {'name': 'awesome-eval-suite', 'full_name': 'newlab/awesome-eval-suite', 'html_url': 'https://github.com/newlab/awesome-eval-suite', 'description': 'LLM benchmark suite', 'stargazers_count': 42, 'topics': ['benchmark']},
                {'name': 'website', 'full_name': 'newlab/website', 'html_url': 'https://github.com/newlab/website', 'description': 'marketing page', 'stargazers_count': 5, 'topics': []},
            ]
        if 'huggingface.co/api/spaces' in url:
            return [
                {'id': 'newlab/agent-leaderboard', 'tags': ['leaderboard'], 'likes': 12},
                {'id': 'newlab/demo-chat', 'tags': ['gradio'], 'likes': 3},
            ]
        if 'huggingface.co/api/datasets' in url:
            return [
                {'id': 'newlab/known-bench', 'tags': ['benchmark'], 'downloads': 100},
                {'id': 'newlab/new-eval-v2', 'tags': ['evaluation'], 'downloads': 500},
            ]
        return []

    res = discover_org_profiles_and_benchmarks(
        'newlab',
        source_url='https://newlab.ai/benchmarks/foo',
        known_urls={'https://huggingface.co/datasets/newlab/known-bench'},
        fetcher=fake_fetch,
    )
    urls = [lead.url for lead in res.leads]
    assert 'https://github.com/newlab/awesome-eval-suite' in urls
    assert 'https://huggingface.co/spaces/newlab/agent-leaderboard' in urls
    assert 'https://huggingface.co/datasets/newlab/new-eval-v2' in urls
    assert 'https://huggingface.co/datasets/newlab/known-bench' not in urls
    assert 'https://github.com/newlab/website' not in urls
    assert 'https://huggingface.co/spaces/newlab/demo-chat' not in urls


def test_evaluate_onboarding_quality_blocks_junk(tmp_path):
    import json
    from leagent_eee.adapter_verifier import evaluate_onboarding_quality

    bad_file = tmp_path / 'bad.json'
    bad_file.write_text(
        json.dumps(
            {
                'model_info': {'id': 'org/my-bench', 'name': 'my-bench'},
                'evaluation_results': [{'evaluation_name': 'Best generalist policy'}],
            }
        ),
        encoding='utf-8',
    )
    remark = evaluate_onboarding_quality(
        benchmark_name='Best generalist policy',
        records_count=1,
        valid_records_count=1,
        json_files=[bad_file],
        min_distinct_models=2,
    )
    assert not remark.passed
    assert remark.grade == 'reject'
    assert remark.score < 1.0
    assert any('bad_benchmark_name' in r for r in remark.reasons)
    assert any('insufficient_distinct_models' in r for r in remark.reasons)


def test_run_discovery_persists_web_search_and_discovered_org_hubs_to_hf_state(tmp_path):
    from leagent_eee.config import LeagentConfig
    from leagent_eee.discover.core import DiscoveredCandidate, run_discovery
    from leagent_eee.state.hf_sync import StateStore

    cfg = LeagentConfig(dry_run=True, local_cache_dir=tmp_path)
    store = StateStore(cfg)
    store.init_repo_layout()
    # Start with an older HF discover/sources.json missing web_search and with empty hubs
    store.write_json(
        'discover/sources.json',
        {
            'version': 1,
            'sources': [
                {'source_id': 'curated_web_hubs', 'enabled': True, 'config': {'hubs': []}},
            ],
        },
    )

    def fake_ws_reader(_src, _seen):
        return [
            DiscoveredCandidate(
                source_id='web_search',
                external_id='https://neworg.ai/benchmarks/eval-2026',
                kind='leaderboard',
                title='NewOrg LLM Benchmark Leaderboard',
                url='https://neworg.ai/benchmarks/eval-2026',
                organization='neworg.ai',
                description='Evaluation leaderboard scores for LLM models',
                raw_meta={'suggested_org_hub': 'https://neworg.ai/benchmarks'},
            )
        ]

    run_discovery(
        cfg,
        store=store,
        only_sources=['web_search'],
        reader_overrides={'web_search': fake_ws_reader},
    )

    persisted = store.read_json('discover/sources.json')
    sids = {s['source_id'] for s in persisted['sources']}
    assert 'web_search' in sids
    hubs_src = next(s for s in persisted['sources'] if s['source_id'] == 'curated_web_hubs')
    hub_urls = [h['url'] for h in hubs_src['config']['hubs']]
    assert 'https://neworg.ai/benchmarks' in hub_urls


def test_openreview_uses_term_param_not_query():
    from leagent_eee.discover.sources.openreview_benchmarks import read_openreview_benchmarks

    captured = []

    def fake_fetch(url: str):
        captured.append(url)
        return {
            'notes': [
                {
                    'id': 'abc123',
                    'forum': 'abc123',
                    'cdate': 1700000000000,
                    'content': {
                        'title': {'value': 'FooBench: A Benchmark'},
                        'abstract': {'value': 'We evaluate LLMs at https://foobench.ai'},
                    },
                }
            ]
        }

    out = read_openreview_benchmarks({'source_id': 'openreview_benchmarks', 'config': {'fetcher': fake_fetch}}, {})
    assert len(captured) == 1
    assert 'term=' in captured[0]
    assert 'query=' not in captured[0]
    assert len(out.candidates) >= 1



