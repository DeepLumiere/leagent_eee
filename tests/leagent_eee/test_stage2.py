"""Stage 2 unit tests: guarded search, recursive sheet walker, 5-stage runner."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from leagent_eee.config import LeagentConfig
from leagent_eee.extract import walk_csv_text, walk_grid
from leagent_eee.models import GeminiBackend
from leagent_eee.runner import run_daily_pipeline
from leagent_eee.search import SearchCandidate, classify_source_kind, discover_candidates
from leagent_eee.state import StateStore


def test_guarded_search_gates_and_history_logging(tmp_path: Path) -> None:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()

    candidates = [
        SearchCandidate(
            source_id='arxiv:2601.0001',
            url='https://arxiv.org/abs/2601.0001',
            title='RoboLab-120: A Multimodal Robotics Evaluation Benchmark',
            snippet='We introduce a benchmark and leaderboard for robot evaluation.',
            provider='arxiv',
        ),
        SearchCandidate(
            source_id='blocked:1',
            url='https://www.pinterest.com/pin/123',
            title='Benchmark pin',
            provider='web',
        ),
        SearchCandidate(
            source_id='blocked:2',
            url='https://example.com/post',
            title='Best crypto benchmark coins 2026',
            provider='web',
        ),
        SearchCandidate(
            source_id='low:1',
            url='https://example.com/cooking',
            title='Sourdough bread recipe',
            snippet='Flour and water.',
            provider='web',
        ),
    ]

    accepted, rejected = discover_candidates(store, candidates)
    assert len(accepted) == 1
    assert accepted[0].source_id == 'arxiv:2601.0001'
    assert accepted[0].source_kind == 'unstructured'
    assert len(rejected) == 3

    # Running again deduplicates via searched_history.jsonl
    accepted2, rejected2 = discover_candidates(store, candidates)
    assert len(accepted2) == 0
    assert len(rejected2) == 4
    assert all(r.reason == 'duplicate_in_history' for r in rejected2)

    backlog = store.read_jsonl('queue/discovered_backlog.jsonl')
    assert len(backlog) == 1


def test_classify_source_kind() -> None:
    assert classify_source_kind('https://huggingface.co/datasets/org/bench') == 'structured'
    assert classify_source_kind('https://arxiv.org/abs/2601.0001', 'New VLM paper') == 'unstructured'


def test_recursive_sheet_walker_multi_block_and_merged_headers() -> None:
    grid = [
        ['MMLU', None, 'GSM8K', None],
        ['Model', 'Accuracy', 'Model', 'Score'],
        ['GPT-4', '86.4', 'Claude-3', '92.0'],
        [],
        ['Section: Vision Benchmarks', None, None, None],
        ['Model', 'Developer', 'Score', 'Notes'],
        ['Gemini-2.5', 'Google', '88.1', 'zero-shot'],
    ]
    tables = walk_grid(grid, tab_name='Overview')
    assert len(tables) == 2
    assert tables[0].headers == ['MMLU / Model', 'MMLU / Accuracy', 'GSM8K / Model', 'GSM8K / Score']
    assert tables[0].rows[0]['MMLU / Accuracy'] == '86.4'
    assert tables[1].column_mapping['Model'] == 'model_name'
    assert tables[1].column_mapping['Developer'] == 'developer'
    assert tables[1].column_mapping['Score'] == 'score'


def test_sheet_walker_llm_fallback_only_when_ambiguous() -> None:
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps({'ColA': 'model_name', 'ColB': 'score'})
    )
    backend = GeminiBackend(client=mock_client)

    csv_text = 'ColA,ColB\nAlpha,91.2\nBeta,85.0\n'
    tables = walk_csv_text(csv_text, backend=backend)
    assert len(tables) == 1
    assert tables[0].used_llm_fallback is True
    assert tables[0].column_mapping['ColA'] == 'model_name'
    assert tables[0].column_mapping['ColB'] == 'score'


def test_daily_runner_end_to_end_dry_run(tmp_path: Path) -> None:
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    store = StateStore(cfg)
    store.init_repo_layout()
    store.append_jsonl(
        'queue/priority_intake.jsonl',
        [
            {
                'source_kind': 'structured',
                'url': 'https://example.com/table.csv',
                'csv_text': 'Model,Developer,Score\nM1,OrgA,90.5\n',
            }
        ],
    )

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps({'evaluation_id': 'robolab/m1/2026', 'score': 77.5})
    )
    backend = GeminiBackend(cfg, client=mock_client)

    candidates = [
        SearchCandidate(
            source_id='arxiv:2601.9999',
            url='https://arxiv.org/abs/2601.9999',
            title='New Multimodal Evaluation Benchmark',
            snippet='Benchmark accuracy and leaderboard results.',
            provider='arxiv',
        )
    ]

    summary = run_daily_pipeline(cfg, backend=backend, candidates=candidates)
    assert summary.dry_run is True
    assert summary.adapters_total > 10
    assert summary.discovered_accepted == 1
    assert summary.acquired_records == 2  # 1 structured CSV + 1 unstructured candidate
    assert summary.published_records == 2

    run_log = store.read_json(f'runs/{summary.run_date}/run_summary.json')
    assert run_log['acquired_records'] == 2
