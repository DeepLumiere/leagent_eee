"""Unit and integration tests for Milestone M2: pluggable discovery engine & Tier 1 readers."""

from __future__ import annotations

import io
import json
import threading
import time
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from leagent_eee.config import LeagentConfig
from leagent_eee.discover import (
    READER_REGISTRY,
    DiscoveredCandidate,
    ReaderOutput,
    canonicalize_url,
    register_reader,
    run_discovery,
    score_candidate,
    stageA,
    stageB,
)
from leagent_eee.registry.catalog_store import CatalogStore
from leagent_eee.state.hf_sync import StateStore


def _make_store(tmp_path: Path) -> StateStore:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout(dry_run=True)
    return store


# ---------------------------------------------------------------------------
# Registry, URL Canonicalization & Scoring
# ---------------------------------------------------------------------------


def test_tier1_readers_registered_automatically() -> None:
    expected = {
        'hf_daily_papers',
        'hf_benchmarks',
        'inspect_evals',
        'lm_evaluation_harness',
        'epoch_ai',
        'arxiv',
        'rss_newsletters',
    }
    assert expected.issubset(set(READER_REGISTRY.keys()))


def test_register_reader_decorator_roundtrip() -> None:
    key = '_test_custom_reader_temp'
    try:

        @register_reader(key)
        def _reader(cfg: dict[str, Any], seen: dict[str, Any]) -> list[DiscoveredCandidate]:
            return []

        assert READER_REGISTRY[key] is _reader
    finally:
        READER_REGISTRY.pop(key, None)


def test_canonicalize_url_normalizations() -> None:
    assert (
        canonicalize_url('http://arxiv.org/pdf/2406.01574.pdf?utm_source=x#page=2')
        == 'https://arxiv.org/abs/2406.01574'
    )
    assert (
        canonicalize_url('https://www.github.com/UKGovernmentBEIS/inspect_evals.git/')
        == 'https://github.com/UKGovernmentBEIS/inspect_evals'
    )
    assert (
        canonicalize_url('http://Example.COM/bench/?b=2&utm_medium=rss&a=1&fbclid=zzz')
        == 'https://example.com/bench?a=1&b=2'
    )


def test_score_candidate_tiers() -> None:
    high = DiscoveredCandidate(
        source_id='hf_benchmarks',
        external_id='TIGER-Lab/MMLU-Pro',
        kind='leaderboard',
        title='MMLU-Pro Leaderboard',
        url='https://huggingface.co/spaces/TIGER-Lab/MMLU-Pro',
        organization='TIGER-Lab',
        description='Comprehensive benchmark and evaluation leaderboard.',
    )
    assert score_candidate(high) >= 0.65

    medium = DiscoveredCandidate(
        source_id='rss_newsletters',
        external_id='tool-1',
        kind='benchmark',
        title='CoolTool Release',
        url='https://example.org/cooltool',
        description='New release notes.',
    )
    mid_score = score_candidate(medium)
    assert 0.35 <= mid_score < 0.65

    low = DiscoveredCandidate(
        source_id='rss_newsletters',
        external_id='blog-1',
        kind='benchmark',
        title='AI Evaluation Tutorial Blog Guide Newsletter',
        url='https://medium.com/ai-eval-tutorial',
        description='Weekly podcast roundup and career hiring guide.',
    )
    assert score_candidate(low) < 0.35

    paper = DiscoveredCandidate(
        source_id='arxiv',
        external_id='2601.12345',
        kind='paper',
        title='AgentBench: Evaluating LLM Coding Agents',
        url='https://arxiv.org/abs/2601.12345',
        description='We introduce a new benchmark and evaluation suite for agents.',
    )
    assert score_candidate(paper) >= 0.45


# ---------------------------------------------------------------------------
# Tier 1 Readers (Mocked Network/HTTP)
# ---------------------------------------------------------------------------


def test_reader_hf_daily_papers_mocked() -> None:
    payload = [
        {
            'title': 'NewAgentBench: Evaluating Multi-Step Agents',
            'summary': 'A benchmark for autonomous agents.',
            'publishedAt': '2026-12-08T10:00:00Z',
            'paper': {
                'id': '2612.00101',
                'title': 'NewAgentBench: Evaluating Multi-Step Agents',
                'summary': 'A benchmark for autonomous agents.',
                'publishedAt': '2026-12-08T10:00:00Z',
                'upvotes': 42,
                'authors': [{'name': 'Alice'}, {'name': 'Bob'}],
                'organization': {'fullname': 'DeepResearch Lab'},
            },
        }
    ]
    reader = READER_REGISTRY['hf_daily_papers']
    out = reader({'config': {'fetcher': lambda _u: payload}}, {})
    assert isinstance(out, ReaderOutput)
    assert len(out.candidates) == 1
    c = out.candidates[0]
    assert c.kind == 'paper'
    assert c.external_id == '2612.00101'
    assert c.url == 'https://arxiv.org/abs/2612.00101'
    assert c.organization == 'DeepResearch Lab'
    assert c.raw_meta['upvotes'] == 42
    assert out.next_cursor == '2026-12-08'


def test_reader_hf_benchmarks_mocked() -> None:
    def fake_fetch(url: str) -> Any:
        if '/api/spaces' in url:
            return [
                {
                    'id': 'open-llm-leaderboard/open_llm_leaderboard',
                    'tags': ['leaderboard', 'evaluation'],
                    'likes': 500,
                    'lastModified': '2026-12-07T00:00:00Z',
                }
            ]
        return [
            {
                'id': 'TIGER-Lab/MMLU-Pro',
                'tags': ['benchmark', 'english'],
                'downloads': 12000,
                'lastModified': '2026-12-08T00:00:00Z',
                'cardData': {'pretty_name': 'MMLU-Pro'},
            }
        ]

    reader = READER_REGISTRY['hf_benchmarks']
    out = reader(
        {'config': {'tags': ['benchmark'], 'fetcher': fake_fetch}},
        {},
    )
    assert len(out.candidates) == 2
    by_ext = {c.external_id: c for c in out.candidates}
    assert by_ext['dataset:TIGER-Lab/MMLU-Pro'].kind == 'benchmark'
    assert by_ext['dataset:TIGER-Lab/MMLU-Pro'].title == 'MMLU-Pro'
    assert by_ext['space:open-llm-leaderboard/open_llm_leaderboard'].kind == 'leaderboard'


def test_reader_inspect_evals_mocked() -> None:
    gh_contents = [
        {'name': '_utils', 'type': 'dir', 'sha': '000'},
        {'name': 'README.md', 'type': 'file', 'sha': '111'},
        {
            'name': 'gpqa',
            'type': 'dir',
            'path': 'src/inspect_evals/gpqa',
            'html_url': 'https://github.com/UKGovernmentBEIS/inspect_evals/tree/main/src/inspect_evals/gpqa',
            'sha': 'abc',
        },
        {
            'name': 'swe_bench',
            'type': 'dir',
            'path': 'src/inspect_evals/swe_bench',
            'html_url': 'https://github.com/UKGovernmentBEIS/inspect_evals/tree/main/src/inspect_evals/swe_bench',
            'sha': 'def',
        },
    ]
    reader = READER_REGISTRY['inspect_evals']
    out = reader({'config': {'fetcher': lambda _u: gh_contents}}, {})
    assert [c.title for c in out.candidates] == ['gpqa', 'swe_bench']
    assert all(c.kind == 'harness_task' for c in out.candidates)
    assert out.candidates[0].organization == 'UKGovernmentBEIS'


def test_reader_lm_eval_harness_mocked() -> None:
    gh_tree = {
        'tree': [
            {'path': 'lm_eval/tasks/_templates', 'type': 'tree', 'sha': '000'},
            {'path': 'lm_eval/tasks/mmlu', 'type': 'tree', 'sha': '111'},
            {'path': 'lm_eval/tasks/mmlu/sub', 'type': 'tree', 'sha': '222'},
            {'path': 'lm_eval/tasks/gsm8k', 'type': 'tree', 'sha': '333'},
            {'path': 'lm_eval/tasks/README.md', 'type': 'blob', 'sha': '444'},
        ]
    }
    reader = READER_REGISTRY['lm_evaluation_harness']
    out = reader({'config': {'fetcher': lambda _u: gh_tree}}, {})
    assert [c.title for c in out.candidates] == ['mmlu', 'gsm8k']
    assert all(c.kind == 'harness_task' for c in out.candidates)
    assert out.candidates[0].organization == 'EleutherAI'


def test_reader_epoch_ai_zip_and_csv_mocked() -> None:
    fixture_csv = Path('tests/fixtures/epoch_ai/benchmark_metadata.csv').read_bytes()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as zf:
        zf.writestr('benchmark_metadata.csv', fixture_csv)
    zip_bytes = buf.getvalue()

    reader = READER_REGISTRY['epoch_ai']
    out_zip = reader({'config': {'fetcher': lambda _u: zip_bytes}}, {})
    out_csv = reader({'config': {'fetcher': lambda _u: fixture_csv}}, {})

    assert len(out_zip.candidates) == 5
    assert len(out_csv.candidates) == 5
    titles = {c.title for c in out_zip.candidates}
    assert {'GPQA diamond', 'Aider polyglot', 'MMLU', 'OSWorld', 'HLE'} == titles
    assert all(c.organization == 'Epoch AI' and c.kind == 'benchmark' for c in out_zip.candidates)
    assert out_zip.next_cursor == '2025-01-23'


def test_reader_arxiv_atom_xml_mocked() -> None:
    atom_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2612.00101v1</id>
        <published>2026-12-08T01:00:00Z</published>
        <title>NewAgentBench: Evaluating
          Multi-Step Agents</title>
        <summary>We propose an evaluation benchmark for coding agents.</summary>
        <author><name>Alice Researcher</name></author>
        <category term="cs.AI" />
        <category term="cs.CL" />
      </entry>
    </feed>"""
    reader = READER_REGISTRY['arxiv']
    out = reader({'config': {'fetcher': lambda _u: atom_xml}}, {})
    assert len(out.candidates) == 1
    c = out.candidates[0]
    assert c.kind == 'paper'
    assert c.external_id == '2612.00101'
    assert c.url == 'https://arxiv.org/abs/2612.00101'
    assert c.title == 'NewAgentBench: Evaluating Multi-Step Agents'
    assert c.raw_meta['categories'] == ['cs.AI', 'cs.CL']


def test_reader_rss_newsletters_rss_and_atom_mocked() -> None:
    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Eval Digest</title>
      <item>
        <title>OpenArena Leaderboard Launch</title>
        <link>https://openarena.example.org/leaderboard</link>
        <guid>openarena-1</guid>
        <description>New multimodal benchmark leaderboard.</description>
        <pubDate>Mon, 08 Dec 2026 10:00:00 GMT</pubDate>
      </item>
    </channel></rss>"""
    atom_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>tag:example.org,2026:2</id>
        <title>New Paper on Reasoning Benchmarks</title>
        <link rel="alternate" href="https://arxiv.org/abs/2612.00999" />
        <summary>Benchmark paper summary.</summary>
        <published>2026-12-08T09:00:00Z</published>
        <author><name>EvalOrg</name></author>
      </entry>
    </feed>"""

    def fake_fetch(url: str) -> str:
        return rss_xml if 'rss' in url else atom_xml

    reader = READER_REGISTRY['rss_newsletters']
    empty_out = reader({'config': {'feeds': []}}, {})
    assert empty_out.candidates == []

    out = reader(
        {
            'config': {
                'feeds': [
                    {'url': 'https://example.org/rss.xml', 'organization': 'OpenArena'},
                    'https://example.org/atom.xml',
                ],
                'fetcher': fake_fetch,
            }
        },
        {},
    )
    assert len(out.candidates) == 2
    assert out.candidates[0].kind == 'leaderboard'
    assert out.candidates[0].organization == 'OpenArena'
    assert out.candidates[1].kind == 'paper'
    assert out.candidates[1].organization == 'EvalOrg'


# ---------------------------------------------------------------------------
# Stage A: Timeout Isolation, Error Isolation, Seen Cursor & Rolling Window
# ---------------------------------------------------------------------------


def test_stageA_nonblocking_timeout_and_error_isolation() -> None:
    release_hung = threading.Event()

    def hung_reader(_cfg: dict[str, Any], _seen: dict[str, Any]) -> list[DiscoveredCandidate]:
        release_hung.wait(timeout=5.0)
        return []

    def broken_reader(_cfg: dict[str, Any], _seen: dict[str, Any]) -> list[DiscoveredCandidate]:
        raise RuntimeError('upstream 503')

    def healthy_reader(_cfg: dict[str, Any], _seen: dict[str, Any]) -> ReaderOutput:
        return ReaderOutput(
            candidates=[
                DiscoveredCandidate(
                    source_id='healthy_src',
                    external_id='ext-1',
                    kind='benchmark',
                    title='Healthy Benchmark',
                    url='https://github.com/org/healthy-bench',
                )
            ],
            next_cursor='cursor-42',
        )

    sources_cfg = [
        {'source_id': 'hung_src', 'enabled': True, 'timeout_seconds': 0.1},
        {'source_id': 'broken_src', 'enabled': True, 'timeout_seconds': 5},
        {'source_id': 'disabled_src', 'enabled': False, 'timeout_seconds': 5},
        {'source_id': 'healthy_src', 'enabled': True, 'timeout_seconds': 5},
    ]
    discovered: dict[str, Any] = {'seen': {}, 'catalog': [], 'watch': [], 'papers': []}

    t0 = time.monotonic()
    try:
        cands, errors = stageA(
            sources_cfg,
            discovered,
            reader_overrides={
                'hung_src': hung_reader,
                'broken_src': broken_reader,
                'healthy_src': healthy_reader,
            },
        )
    finally:
        release_hung.set()
    elapsed = time.monotonic() - t0

    assert elapsed < 1.5, f'stageA blocked on hung thread ({elapsed:.2f}s)'
    assert 'hung_src' in errors and 'Timed out' in errors['hung_src']
    assert 'broken_src' in errors and 'RuntimeError' in errors['broken_src']
    assert 'disabled_src' not in discovered['seen']
    assert len(cands) == 1
    assert cands[0].external_id == 'ext-1'
    assert discovered['seen']['healthy_src']['cursor'] == 'cursor-42'
    assert discovered['seen']['healthy_src']['seen_ids'] == ['ext-1']


def test_stageA_seen_dedup_and_rolling_window_cap() -> None:
    def reader(_cfg: dict[str, Any], _seen: dict[str, Any]) -> list[DiscoveredCandidate]:
        return [
            DiscoveredCandidate(
                source_id='s1',
                external_id='already-seen',
                kind='benchmark',
                title='Old Bench',
                url='https://github.com/org/old',
            ),
            DiscoveredCandidate(
                source_id='s1',
                external_id='new-item',
                kind='benchmark',
                title='New Bench',
                url='https://github.com/org/new',
            ),
        ]

    old_ids = [f'id-{i}' for i in range(2005)]
    old_ids.append('already-seen')
    discovered: dict[str, Any] = {
        'seen': {'s1': {'cursor': '', 'seen_ids': old_ids, 'last_run_at': ''}},
        'catalog': [],
        'watch': [],
        'papers': [],
    }
    cands, errors = stageA(
        [{'source_id': 's1', 'enabled': True}],
        discovered,
        reader_overrides={'s1': reader},
    )
    assert errors == {}
    assert [c.external_id for c in cands] == ['new-item']
    assert len(discovered['seen']['s1']['seen_ids']) == 2000
    assert discovered['seen']['s1']['seen_ids'][-1] == 'new-item'


# ---------------------------------------------------------------------------
# Stage B: Classification, Cross-Source Dedup, Watch Expiry & Reviewed Filter
# ---------------------------------------------------------------------------


def test_stageB_known_find_same_name_cross_source_and_reviewed(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    catalog = CatalogStore(store)
    catalog.upsert_benchmark(
        {
            'benchmark_id': 'mmlu-pro',
            'evaluation_name': 'MMLU-Pro',
            'aliases': ['MMLU Pro'],
            'static': None,
            'links': {
                'paper_url': 'https://arxiv.org/abs/2406.01574',
                'arxiv_id': '2406.01574',
                'leaderboard_url': 'https://huggingface.co/spaces/TIGER-Lab/MMLU-Pro',
            },
        }
    )

    now = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
    reviewed_cand = DiscoveredCandidate(
        source_id='hf_daily_papers',
        external_id='2601.00001',
        kind='paper',
        title='Reviewed Bench',
        url='https://arxiv.org/abs/2601.00001',
    )
    reviewed_state = {
        'version': 1,
        'items': {
            reviewed_cand.candidate_id: {
                'candidate_id': reviewed_cand.candidate_id,
                'canonical_url': 'https://arxiv.org/abs/2601.00001',
                'decision': 'rejected',
                'reason': 'out of scope',
            }
        },
    }

    candidates = [
        # 1. Reviewed via /pdf/ variant -> must be skipped
        DiscoveredCandidate(
            source_id='arxiv',
            external_id='2601.00001',
            kind='paper',
            title='Reviewed Bench',
            url='http://arxiv.org/pdf/2601.00001.pdf?utm_source=feed',
            description='Benchmark paper.',
        ),
        # 2. Known benchmark by arXiv ID -> known_find, not added to catalog
        DiscoveredCandidate(
            source_id='arxiv',
            external_id='2406.01574',
            kind='paper',
            title='MMLU-Pro Paper',
            url='https://arxiv.org/abs/2406.01574',
            description='Benchmark paper.',
        ),
        # 3. Same name as MMLU-Pro but different URL -> other_with_same_name conflict
        DiscoveredCandidate(
            source_id='hf_benchmarks',
            external_id='OtherOrg/MMLU-Pro',
            kind='benchmark',
            title='MMLU-Pro',
            url='https://huggingface.co/datasets/OtherOrg/MMLU-Pro',
            organization='OtherOrg',
            description='Unrelated dataset using same name.',
        ),
        # 4 & 5. Cross-source duplicate paper from hf_daily_papers & arxiv -> single papers entry
        DiscoveredCandidate(
            source_id='hf_daily_papers',
            external_id='2612.99999',
            kind='paper',
            title='CodeArena: Evaluating Coding Agents Benchmark',
            url='https://arxiv.org/abs/2612.99999',
            description='Benchmark and evaluation suite for coding agents.',
        ),
        DiscoveredCandidate(
            source_id='arxiv',
            external_id='2612.99999',
            kind='paper',
            title='CodeArena: Evaluating Coding Agents Benchmark',
            url='http://arxiv.org/pdf/2612.99999.pdf',
            description='Benchmark and evaluation suite for coding agents.',
        ),
    ]

    discovered_state: dict[str, Any] = {'seen': {}, 'catalog': [], 'watch': [], 'papers': []}
    summary = stageB(
        candidates,
        catalog=catalog,
        discovered_state=discovered_state,
        reviewed_state=reviewed_state,
        now=now,
    )

    assert summary.skipped_reviewed == 1
    assert summary.known_finds == 1
    assert summary.same_name_conflicts == 1
    assert summary.new_papers == 1
    assert len(discovered_state['papers']) == 1
    assert discovered_state['papers'][0]['raw_meta']['also_seen_in'] == ['arxiv']
    assert len(discovered_state['catalog']) == 1
    assert discovered_state['catalog'][0]['match_status'] == 'other_with_same_name'
    assert discovered_state['catalog'][0]['status'] == 'conflict'
    assert discovered_state['catalog'][0]['matched_benchmark_id'] == 'mmlu-pro'


def test_stageB_watch_creation_promotion_and_14_day_expiry(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    catalog = CatalogStore(store)
    t0 = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)

    watch_cand = DiscoveredCandidate(
        source_id='rss_newsletters',
        external_id='ambig-1',
        kind='benchmark',
        title='Project Alpha',
        url='https://alpha.example.org/release',
        description='Initial announcement.',
    )
    discovered: dict[str, Any] = {'seen': {}, 'catalog': [], 'watch': [], 'papers': []}
    s1 = stageB(
        [watch_cand],
        catalog=catalog,
        discovered_state=discovered,
        reviewed_state={'items': {}},
        now=t0,
    )
    assert s1.new_watch == 1
    assert len(discovered['watch']) == 1
    exp_dt = datetime.fromisoformat(discovered['watch'][0]['expires_at'])
    assert exp_dt == t0 + timedelta(days=14)

    # 14 days later: item expires and is pruned from watch + recorded in seen
    t14 = t0 + timedelta(days=14)
    s2 = stageB(
        [],
        catalog=catalog,
        discovered_state=discovered,
        reviewed_state={'items': {}},
        now=t14,
    )
    assert s2.expired_watch == 1
    assert discovered['watch'] == []
    assert 'ambig-1' in discovered['seen']['rss_newsletters']['seen_ids']

    # Test promotion from watch -> catalog when seen again with higher score before expiry
    discovered2: dict[str, Any] = {'seen': {}, 'catalog': [], 'watch': [], 'papers': []}
    stageB(
        [watch_cand],
        catalog=catalog,
        discovered_state=discovered2,
        reviewed_state={'items': {}},
        now=t0,
    )
    upgraded_cand = DiscoveredCandidate(
        source_id='hf_benchmarks',
        external_id='alpha/bench',
        kind='leaderboard',
        title='Project Alpha Benchmark Leaderboard',
        url='https://alpha.example.org/release',
        organization='AlphaOrg',
        description='Full benchmark evaluation suite and leaderboard.',
    )
    s3 = stageB(
        [upgraded_cand],
        catalog=catalog,
        discovered_state=discovered2,
        reviewed_state={'items': {}},
        now=t0 + timedelta(days=2),
    )
    assert s3.new_catalog == 1
    assert discovered2['watch'] == []
    assert len(discovered2['catalog']) == 1
    assert discovered2['catalog'][0]['status'] == 'promoted'


def test_run_discovery_end_to_end_persists_state(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    cfg = store.config

    def fake_hf_papers(_cfg: dict[str, Any], _seen: dict[str, Any]) -> ReaderOutput:
        return ReaderOutput(
            candidates=[
                DiscoveredCandidate(
                    source_id='hf_daily_papers',
                    external_id='2612.77777',
                    kind='paper',
                    title='OmniEval: Multimodal Reasoning Benchmark',
                    url='https://arxiv.org/abs/2612.77777',
                    description='Evaluation benchmark across modalities.',
                )
            ],
            next_cursor='2026-12-08',
        )

    def fake_epoch(_cfg: dict[str, Any], _seen: dict[str, Any]) -> list[DiscoveredCandidate]:
        return [
            DiscoveredCandidate(
                source_id='epoch_ai',
                external_id='frontier-math',
                kind='benchmark',
                title='FrontierMath Benchmark',
                url='https://epoch.ai/data/benchmarks/frontier-math',
                organization='Epoch AI',
                description='Epoch AI math benchmark and evaluation dataset.',
            )
        ]

    summary = run_discovery(
        cfg,
        store=store,
        only_sources=['hf_daily_papers', 'epoch_ai'],
        reader_overrides={
            'hf_daily_papers': fake_hf_papers,
            'epoch_ai': fake_epoch,
        },
    )

    assert summary.sources_run == 2
    assert summary.sources_failed == 0
    assert summary.new_papers == 1
    assert summary.new_catalog == 1

    persisted = store.read_json('discover/discovered.json')
    assert len(persisted['papers']) == 1
    assert len(persisted['catalog']) == 1
    assert persisted['seen']['hf_daily_papers']['cursor'] == '2026-12-08'
    assert persisted['seen']['epoch_ai']['seen_ids'] == ['frontier-math']


@pytest.mark.parametrize('bad_timeout', [None, '', -5, 0, float('nan'), True])
def test_stageA_and_tier1_readers_handle_none_or_invalid_timeout(bad_timeout: Any) -> None:
    empty_payloads = {
        'hf_daily_papers': [],
        'hf_benchmarks': [],
        'inspect_evals': [],
        'lm_evaluation_harness': {'tree': []},
        'epoch_ai': b'',
        'arxiv': '',
        'rss_newsletters': '<rss><channel></channel></rss>',
    }
    sources_cfg = [
        {
            'source_id': sid,
            'enabled': True,
            'timeout_seconds': bad_timeout,
            'config': {
                'fetcher': (lambda _u, p=payload: p),
                **({'feeds': ['https://example.org/rss']} if sid == 'rss_newsletters' else {}),
            },
        }
        for sid, payload in empty_payloads.items()
    ]
    discovered: dict[str, Any] = {'seen': {}, 'catalog': [], 'watch': [], 'papers': []}
    cands, errors = stageA(sources_cfg, discovered)
    assert errors == {}
    assert cands == []
