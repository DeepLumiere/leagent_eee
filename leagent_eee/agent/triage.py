"""Pre-build relevance triage & companion-leaderboard discovery agent."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from leagent_eee.agent.runtime import AgentLoop, ToolSpec
from leagent_eee.agent.tools.explore import github_inspect_repo, hf_inspect_repo
from leagent_eee.agent.tools.search import (
    SearchResult,
    find_companion_leaderboard,
    github_search_repos,
    hf_search_resources,
    web_search,
)
from leagent_eee.extract.eee_normalizer import is_placeholder_model_name, validate_benchmark_name
from leagent_eee.leaderboard_crawler import discover_leaderboard_structure
from leagent_eee.models.base import ModelBackend

VALID_VERDICTS = frozenset({'live_leaderboard', 'live_dataset_evals', 'static_paper', 'reject'})
VALID_REJECT_CATEGORIES = frozenset(
    {
        'product_pitch',
        'raw_dataset_no_scores',
        'not_an_eval',
        'unusable_source',
        'duplicate_of_builtin',
        'insufficient_evidence',
    }
)


@dataclass
class TriageDecision:
    """Structured gate outcome produced before building an adapter or extracting a paper."""

    verdict: str  # live_leaderboard | live_dataset_evals | static_paper | reject
    category: str = ''
    reason: str = ''
    benchmark_name: str = ''
    discovered_primary_url: str = ''
    evidence_models: list[str] = field(default_factory=list)
    companion_urls: list[str] = field(default_factory=list)
    steps_taken: int = 0

    @property
    def accepted(self) -> bool:
        return self.verdict in {'live_leaderboard', 'live_dataset_evals', 'static_paper'}


def _extract_hf_repo_from_url(url: str) -> tuple[str, str] | None:
    lower = url.lower()
    for kind in ('datasets', 'spaces', 'models'):
        marker = f'huggingface.co/{kind}/'
        if marker in lower:
            tail = url[lower.index(marker) + len(marker) :].split('?', 1)[0].split('#', 1)[0].strip('/')
            parts = tail.split('/')
            if len(parts) >= 2:
                return kind, f'{parts[0]}/{parts[1]}'
    return None


def _extract_gh_repo_from_url(url: str) -> str | None:
    lower = url.lower()
    marker = 'github.com/'
    if marker not in lower:
        return None
    tail = url[lower.index(marker) + len(marker) :].split('?', 1)[0].split('#', 1)[0].strip('/')
    parts = tail.split('/')
    if len(parts) >= 2:
        return f'{parts[0]}/{parts[1].removesuffix(".git")}'
    return None


def triage_source(
    source_url: str,
    *,
    title: str = '',
    description: str = '',
    backend: ModelBackend,
    max_steps: int = 6,
    min_evidence_models: int = 2,
    web_searcher: Callable[[str, int], list[SearchResult]] | None = None,
    gh_fetcher: Callable[[str], Any] | None = None,
    hf_fetcher: Callable[[str], Any] | None = None,
) -> TriageDecision:
    """Inspect a candidate source using search & repo tools before any onboarding build."""

    def _tool_crawl(url: str, max_depth: int = 2) -> str:
        disc = discover_leaderboard_structure(url, max_pages=6, max_depth=min(3, max(1, int(max_depth))))
        return disc.format_for_prompt(max_chars=6000)

    def _tool_web_search(query: str, max_results: int = 6) -> list[dict[str, str]]:
        return [r.to_dict() for r in web_search(query, max_results=max_results, provider_override=web_searcher)]

    def _tool_find_leaderboard(name: str) -> dict[str, list[dict[str, str]]]:
        return find_companion_leaderboard(
            title or name,
            benchmark_hint=name,
            web_searcher=web_searcher,
            gh_fetcher=gh_fetcher,
            hf_fetcher=hf_fetcher,
        )

    def _tool_hf_inspect(repo_id: str, repo_type: str = 'datasets') -> dict[str, Any]:
        return hf_inspect_repo(repo_id, repo_type=repo_type, fetcher=hf_fetcher)

    def _tool_gh_inspect(owner_repo: str) -> dict[str, Any]:
        return github_inspect_repo(owner_repo, fetcher=gh_fetcher)

    def _tool_gh_search(query: str) -> list[dict[str, str]]:
        return [r.to_dict() for r in github_search_repos(query, max_results=6, fetcher=gh_fetcher)]

    def _tool_hf_search(query: str, kind: str = 'datasets') -> list[dict[str, str]]:
        return [r.to_dict() for r in hf_search_resources(query, kind=kind, max_results=6, fetcher=hf_fetcher)]

    tools = [
        ToolSpec('crawl_url', 'Crawl a URL with depth-aware BFS to inspect tables, links, APIs, and pagination.', {'url': 'str', 'max_depth': 'int'}, _tool_crawl),
        ToolSpec('web_search', 'Search the web for leaderboards, project pages, or official benchmark results.', {'query': 'str', 'max_results': 'int'}, _tool_web_search),
        ToolSpec('find_companion_leaderboard', 'Search web, GitHub, and HF Spaces/Datasets for a live leaderboard companion to a paper.', {'name': 'str'}, _tool_find_leaderboard),
        ToolSpec('hf_inspect_repo', 'Inspect HF dataset/space/model files, cardData, gated/private status, and sample rows.', {'repo_id': 'str', 'repo_type': 'str'}, _tool_hf_inspect),
        ToolSpec('github_inspect_repo', 'Inspect GitHub repo metadata and file tree for CSV/JSON eval result files.', {'owner_repo': 'str'}, _tool_gh_inspect),
        ToolSpec('github_search_repos', 'Search GitHub repositories for benchmark/leaderboard repos.', {'query': 'str'}, _tool_gh_search),
        ToolSpec('hf_search_resources', 'Search Hugging Face datasets, spaces, or models.', {'query': 'str', 'kind': 'str'}, _tool_hf_search),
    ]

    hints: list[str] = []
    hf_pair = _extract_hf_repo_from_url(source_url)
    if hf_pair:
        hints.append(f'Hint: source is HF {hf_pair[0]} `{hf_pair[1]}` — call hf_inspect_repo first.')
    gh_slug = _extract_gh_repo_from_url(source_url)
    if gh_slug:
        hints.append(f'Hint: source is GitHub repo `{gh_slug}` — call github_inspect_repo first.')

    prompt = (
        f'SOURCE_URL: {source_url}\n'
        f'TITLE: {title or "(unknown)"}\n'
        f'DESCRIPTION: {description[:600] or "(none)"}\n'
        + ('\n'.join(hints) + '\n' if hints else '')
        + '\nDetermine whether this source genuinely contains quantitative evaluation scores of AI models '
        'on named benchmarks/tasks. If it is a paper, use `find_companion_leaderboard` / `web_search` to check '
        'whether a live leaderboard or GitHub/HF results repo exists BEFORE deciding `static_paper`.\n'
        'REJECT raw datasets (recordings/assets/prompts without model scores), product pitches, tutorials, '
        'single-model logs, or broken/login-gated pages.\n\n'
        'When ready, finish with:\n'
        '{"final": true, "result": {\n'
        '  "verdict": "live_leaderboard" | "live_dataset_evals" | "static_paper" | "reject",\n'
        '  "category": "<product_pitch|raw_dataset_no_scores|not_an_eval|unusable_source|duplicate_of_builtin|>",\n'
        '  "reason": "<1 sentence grounded in inspected evidence>",\n'
        '  "benchmark_name": "<clean short benchmark name, NOT a table dump or caption>",\n'
        '  "discovered_primary_url": "<best live URL if upgraded from paper, else source_url>",\n'
        '  "evidence_models": ["<real model 1>", "<real model 2>"],\n'
        '  "companion_urls": ["<discovered related URLs>"]\n'
        '}}'
    )

    loop = AgentLoop(
        backend,
        tools,
        system_prompt=(
            'You are a strict EveryEvalEver triage agent. Your job is to block junk/non-eval sources '
            'and upgrade papers to live leaderboards when one exists. Never guess — inspect with tools.'
        ),
        max_steps=max_steps,
    )
    run = loop.run(prompt)
    if not run.completed or not isinstance(run.final_output, dict):
        return TriageDecision(
            verdict='reject',
            category='unusable_source',
            reason=run.error or 'triage_agent_did_not_complete',
            steps_taken=run.steps_taken,
        )

    out = run.final_output
    verdict = str(out.get('verdict') or 'reject').strip().lower()
    if verdict not in VALID_VERDICTS:
        verdict = 'reject'
    category = str(out.get('category') or '').strip().lower()
    reason = str(out.get('reason') or '').strip()
    bname = str(out.get('benchmark_name') or title or '').strip()
    primary = str(out.get('discovered_primary_url') or source_url).strip() or source_url
    raw_models = [
        str(m).strip()
        for m in (out.get('evidence_models') or [])
        if isinstance(m, str) and m.strip() and not is_placeholder_model_name(m)
    ]
    companion = [str(u).strip() for u in (out.get('companion_urls') or []) if isinstance(u, str) and u.strip()]

    # Enforce hard evidence gates in Python (never trust LLM verdict alone)
    if verdict != 'reject':
        distinct_models = list(dict.fromkeys(raw_models))
        if len(distinct_models) < max(1, int(min_evidence_models)):
            return TriageDecision(
                verdict='reject',
                category='insufficient_evidence',
                reason=f'Only {len(distinct_models)} real model(s) evidenced; minimum {min_evidence_models} required.',
                benchmark_name=bname,
                evidence_models=distinct_models,
                companion_urls=companion,
                steps_taken=run.steps_taken,
            )
        bname_err = validate_benchmark_name(bname)
        if bname_err:
            # Don't block if title itself is clean; surface cleanly otherwise
            alt = (title or '').strip()
            if alt and not validate_benchmark_name(alt):
                bname = alt
            else:
                reason = f'{reason} (benchmark_name flagged: {bname_err})'.strip()

    return TriageDecision(
        verdict=verdict,
        category=category,
        reason=reason,
        benchmark_name=bname,
        discovered_primary_url=primary,
        evidence_models=list(dict.fromkeys(raw_models)),
        companion_urls=companion,
        steps_taken=run.steps_taken,
    )
