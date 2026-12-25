"""Structured data -> Agentic exploration -> AI-built every_eval_ever adapter -> validated EEE JSON."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx

from every_eval_ever.helpers.eval_card_registry import Registry
from every_eval_ever.validator.validation_core import validate_aggregate
from leagent_eee.adapter_verifier import verify_adapter_code, verify_adapter_outputs
from leagent_eee.agent.tools.explore import github_inspect_repo, hf_inspect_repo
from leagent_eee.agent.tools.search import find_companion_leaderboard, web_search
from leagent_eee.config import LeagentConfig
from leagent_eee.extract.eee_normalizer import canonicalize_with_entity_registry
from leagent_eee.leaderboard_crawler import (
    DEFAULT_USER_AGENT,
    LeaderboardDiscovery,
    discover_leaderboard_structure,
)
from leagent_eee.models import get_backend
from leagent_eee.models.base import ModelBackend
from leagent_eee.models.gemini import GeminiBackend
from leagent_eee.models.harness import get_adapter_contract_summary
from leagent_eee.registry.overlay import RegistryOverlay
from leagent_eee.runner import sanitized_subprocess_env
from leagent_eee.schema_access import describe_schema_section, describe_schema_summary, get_schema_version
from leagent_eee.state.hf_sync import DatastoreSync, StateStore

_GSHEET_RE = re.compile(
    r'^https?://docs\.google\.com/spreadsheets/d/([a-zA-Z0-9_-]+)',
    re.IGNORECASE,
)

_EXPLORATION_ACTIONS = frozenset(
    {
        'inspect_table',
        'fetch_url',
        'inspect_json',
        'search_html',
        'get_html_snippet',
        'inspect_schema',
        'search_web',
        'find_leaderboard',
        'hf_inspect_repo',
        'github_inspect_repo',
    }
)


@dataclass
class AdapterBuildResult:
    success: bool
    adapter_key: str
    adapter_code: str = ''
    saved_adapter_path: Path | None = None
    state_repo_path: str = ''
    records_count: int = 0
    exploration_steps: int = 0
    rejected_reason: str = ''
    valid_files: list[tuple[str, Path]] = field(default_factory=list)
    validation_reports: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _sanitize_json_floats(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN, Inf, -Inf) with None for strict JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_floats(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_floats(v) for v in obj]
    return obj


def resolve_structured_source_url(url_or_path: str) -> str:
    """Resolve Google Sheets / GitHub blob URLs to direct raw/CSV download URLs."""
    cleaned = url_or_path.strip()
    gs_match = _GSHEET_RE.match(cleaned)
    if gs_match:
        sheet_id = gs_match.group(1)
        parsed = urlparse(cleaned)
        qs = parse_qs(parsed.query)
        gid = qs.get('gid', [None])[0]
        if not gid and parsed.fragment:
            gid = parse_qs(parsed.fragment).get('gid', [None])[0]
        out = f'https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv'
        if gid:
            out += f'&gid={gid}'
        return out

    gh_match = re.match(
        r'^https?://github\.com/([^/]+)/([^/]+)/blob/([^/]+)/(.*)$',
        cleaned,
        re.IGNORECASE,
    )
    if gh_match:
        owner, repo, branch, path = gh_match.groups()
        return f'https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{path}'

    return cleaned


def _fetch_structured_preview(source: str, max_chars: int = 6000) -> tuple[str, str]:
    """Return ``(resolved_source, preview_text)`` for a local file or HTTP URL."""
    resolved = resolve_structured_source_url(source)
    local_file = Path(resolved)
    if local_file.exists() and local_file.is_file():
        text = local_file.read_text(encoding='utf-8', errors='replace')
        return str(local_file.resolve()), text[:max_chars]

    resp = httpx.get(
        resolved,
        headers={'User-Agent': DEFAULT_USER_AGENT},
        follow_redirects=True,
        timeout=30.0,
    )
    resp.raise_for_status()
    return str(resp.url), resp.text[:max_chars]


def _strip_python_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith('```'):
        cleaned = re.sub(r'^```(?:python|py)?\s*', '', cleaned)
        cleaned = re.sub(r'\s*```$', '', cleaned)
    return cleaned.strip()


def _make_adapter_key(source: str, collection: str) -> str:
    base = collection.strip() or urlparse(source).netloc or Path(source).stem or 'adapter'
    slug = re.sub(r'[^a-z0-9]+', '_', base.lower()).strip('_')[:32] or 'adapter'
    digest = hashlib.sha256(source.strip().encode('utf-8')).hexdigest()[:8]
    return f'{slug}_{digest}'


def _parse_agent_response(text: str) -> tuple[dict[str, Any] | None, str]:
    """Parse an LLM response as either a JSON tool action or raw Python adapter code."""
    stripped = text.strip()
    candidate = stripped
    if candidate.startswith('```json'):
        candidate = re.sub(r'^```json\s*', '', candidate)
        candidate = re.sub(r'\s*```$', '', candidate).strip()
    elif candidate.startswith('```') and candidate.lstrip('`').strip().startswith('{'):
        candidate = re.sub(r'^```\w*\s*', '', candidate)
        candidate = re.sub(r'\s*```$', '', candidate).strip()

    if candidate.startswith('{'):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict) and isinstance(obj.get('action'), str):
                return obj, ''
        except json.JSONDecodeError:
            pass

    return None, _strip_python_fences(text)


def _execute_exploration_action(
    action: dict[str, Any],
    discovery: LeaderboardDiscovery,
    fetched_pages: dict[str, LeaderboardDiscovery],
) -> str:
    """Run a read-only exploration action requested by the agent."""
    act = action.get('action', '')
    target_url = str(action.get('url') or '').strip()
    active_disc = fetched_pages.get(target_url, discovery) if target_url else discovery

    if act == 'inspect_table':
        idx = int(action.get('table_index', 0))
        start = int(action.get('start_row', 0))
        limit = int(action.get('limit', 50))
        return active_disc.inspect_table(idx, start_row=start, limit=limit)

    if act == 'inspect_json':
        idx = int(action.get('index', 0))
        offset = int(action.get('offset', 0))
        limit = int(action.get('limit', 4000))
        return active_disc.inspect_json(idx, offset=offset, limit=limit)

    if act == 'search_html':
        pattern = str(action.get('pattern') or '')
        return active_disc.search_html(pattern, url=target_url or None)

    if act == 'get_html_snippet':
        offset = int(action.get('offset', 0))
        limit = int(action.get('limit', 4000))
        return active_disc.get_html_snippet(url=target_url or None, offset=offset, limit=limit)

    if act == 'fetch_url':
        if not target_url:
            return 'fetch_url error: missing "url" field.'
        if target_url in fetched_pages:
            return f'ALREADY FETCHED {target_url}:\n{fetched_pages[target_url].format_for_prompt(max_chars=10_000)}'
        try:
            sub_disc = discover_leaderboard_structure(resolve_structured_source_url(target_url))
            fetched_pages[target_url] = sub_disc
            return f'FETCHED {target_url}:\n{sub_disc.format_for_prompt(max_chars=10_000)}'
        except Exception as exc:
            return f'fetch_url error for {target_url}: {exc}'

    try:
        if act == 'inspect_schema':
            section = str(action.get('section') or '').strip()
            if not section:
                return json.dumps(describe_schema_summary('eval.schema.json'), indent=2)
            return json.dumps(describe_schema_section(section, name='eval.schema.json'), indent=2)

        if act == 'search_web':
            query = str(action.get('query') or '').strip()
            hits = web_search(query, max_results=int(action.get('max_results', 6)))
            return json.dumps([h.to_dict() for h in hits], indent=2, ensure_ascii=False)

        if act == 'find_leaderboard':
            name = str(action.get('name') or '').strip()
            return json.dumps(find_companion_leaderboard(name, benchmark_hint=name), indent=2, ensure_ascii=False)

        if act == 'hf_inspect_repo':
            repo_id = str(action.get('repo_id') or '').strip()
            repo_type = str(action.get('repo_type') or 'datasets').strip()
            return json.dumps(hf_inspect_repo(repo_id, repo_type=repo_type), indent=2, ensure_ascii=False)

        if act == 'github_inspect_repo':
            owner_repo = str(action.get('owner_repo') or '').strip()
            return json.dumps(github_inspect_repo(owner_repo), indent=2, ensure_ascii=False)
    except Exception as exc:
        return f'{act} error: {type(exc).__name__}: {exc}'

    return f'Unknown exploration action: {act!r}'


def _build_initial_prompt(
    *,
    resolved_source: str,
    collection: str,
    organization: str,
    schema_ver: str,
    preview: str,
) -> str:
    schema_summary = json.dumps(describe_schema_summary('eval.schema.json'), separators=(',', ':'))
    contract_summary = get_adapter_contract_summary()
    return (
        'You are building a complete, production-ready Python 3.12+ EveryEvalEver (EEE) adapter script '
        'following the exact structure of `every_eval_ever/adapters/`.\n\n'
        f'SOURCE: {resolved_source}\n'
        f'COLLECTION / BENCHMARK_NAME: {collection}\n'
        f'ORGANIZATION: {organization}\n'
        f'SCHEMA_VERSION: {schema_ver} (ALWAYS import `SCHEMA_VERSION` from `every_eval_ever.helpers`, never hardcode!)\n\n'
        'EXPLORATION PROTOCOL (USE THIS BEFORE WRITING CODE IF THE SOURCE HAS MULTIPLE TABLES, LINKS, REPOS, OR JSON):\n'
        'Return a single JSON object with one of these actions:\n'
        '- {"action": "inspect_table", "table_index": 3, "start_row": 0, "limit": 50}  (optionally "url": "..." for a fetched sub-page)\n'
        '- {"action": "fetch_url", "url": "https://..."}  (fetch a discovered API/JSON/CSV URL, pagination page, or related benchmark page)\n'
        '- {"action": "inspect_json", "index": 0, "offset": 0, "limit": 4000}\n'
        '- {"action": "search_html", "pattern": "...", "url": "..."}\n'
        '- {"action": "get_html_snippet", "url": "...", "offset": 0, "limit": 4000}\n'
        '- {"action": "inspect_schema", "section": "evaluation_results.metric_config"}  (queries every_eval_ever/schemas/eval.schema.json live)\n'
        '- {"action": "hf_inspect_repo", "repo_id": "owner/repo", "repo_type": "datasets"}\n'
        '- {"action": "github_inspect_repo", "owner_repo": "owner/repo"}\n'
        '- {"action": "search_web", "query": "... leaderboard"}\n'
        '- {"action": "find_leaderboard", "name": "<benchmark name>"}\n'
        'When ready, return either:\n'
        '- {"action": "write_adapter", "code": "<full python script>"}\n'
        '- {"action": "reject_source", "reason": "<category>: <1-sentence explanation>"}\n'
        'OR raw Python code directly (no markdown fences).\n\n'
        'EVALUATION RELEVANCE GATE (REJECT NON-EVALS IMMEDIATELY — DO NOT FORCE-FIT):\n'
        'Verify SOURCE reports quantitative evaluation scores of >= 2 distinct AI models/systems on named benchmarks/tasks. '
        'If SOURCE is a product pitch, raw dataset/assets/recordings without model scores, docs, or single-model log, return '
        '{"action": "reject_source", "reason": "<product_pitch|raw_dataset_no_scores|not_an_eval|unusable_source>: <reason>"}.\n\n'
        f'{contract_summary}\n\n'
        'STRICT VERIFIER RULES (YOUR CODE WILL BE REJECTED BY AST + SEMANTIC VERIFIER IF VIOLATED):\n'
        '1. Import `SCHEMA_VERSION` from `every_eval_ever.helpers` — NO hardcoded `"0.3.0"` literals.\n'
        '2. `--emit-source-version` MUST fetch upstream state (ETag/Last-Modified/commit SHA/body hash) — NEVER a static string or URL hash.\n'
        '3. NEVER invent static fallback rows, sample/dummy records, or synthetic default scores; '
        'NO `except: pass`, NO hardcoded fake timestamps, NO `pandas`/`playwright`/`selenium`.\n'
        '4. Output records via `save_evaluation_logs(...)`, track row failures with `save_failure_report(...)`, exit non-zero on 0 records.\n'
        '5. Use `inspect_schema` to check exact enum values/fields in `every_eval_ever/schemas/eval.schema.json`.\n\n'
        f'EEE SCHEMA SUMMARY (eval.schema.json):\n{schema_summary}\n\n'
        f'DISCOVERED SOURCE STRUCTURE & DATA PREVIEW:\n{preview}'
    )


_BANNED_ADAPTER_MODULES = frozenset({'pandas', 'playwright', 'selenium'})


def _check_adapter_code_contract(code: str) -> str:
    """Return an error string if generated adapter violates AST/helper/security rules, else ''."""
    rep = verify_adapter_code(code, strict_helpers=True)
    return '; '.join(rep.errors) if not rep.passed else ''


def build_adapter_from_structured_source(
    source_url_or_path: str,
    *,
    collection: str,
    organization: str,
    config: LeagentConfig | None = None,
    backend: ModelBackend | None = None,
    save_to_state: bool = True,
    publish_records: bool = False,
    local_adapter_dir: Path | None = None,
    timeout_s: int = 60,
    max_explore_steps: int = 8,
    store: StateStore | None = None,
) -> AdapterBuildResult:
    """Explore a structured/HTML source agentically, build a reusable EEE adapter, run it, and validate."""
    cfg = config or LeagentConfig.from_env()
    active_backend = backend or (
        GeminiBackend(cfg)
        if cfg.model_backend.strip().lower() == 'gemini'
        else get_backend(cfg.model_backend, cfg)
    )
    schema_ver = get_schema_version()
    eff_store = store or StateStore(cfg)
    eff_store.init_repo_layout()
    adapter_key = _make_adapter_key(source_url_or_path, collection)

    try:
        resolved_source = resolve_structured_source_url(source_url_or_path)
        discovery = discover_leaderboard_structure(resolved_source)
        preview = discovery.format_for_prompt()
    except Exception as exc:
        return AdapterBuildResult(
            success=False,
            adapter_key=adapter_key,
            errors=[f'fetch_error: {exc}'],
        )

    base_prompt = _build_initial_prompt(
        resolved_source=resolved_source,
        collection=collection,
        organization=organization,
        schema_ver=schema_ver,
        preview=preview,
    )

    sys_msg = (
        'You are an expert Python engineer building EveryEvalEver adapters. '
        'Explore the full source first using JSON exploration actions when needed, '
        'then return complete, valid Python adapter code.'
    )
    result = AdapterBuildResult(success=False, adapter_key=adapter_key)
    datastore = DatastoreSync(cfg)

    sub_env = sanitized_subprocess_env()

    fetched_pages: dict[str, LeaderboardDiscovery] = {resolved_source: discovery}
    exploration_history: list[str] = []
    exploration_steps = 0

    code = ''
    last_error = ''
    max_fix_attempts = 2
    fix_attempt = 0

    while fix_attempt <= max_fix_attempts:
        if last_error:
            cur_prompt = (
                f'Fix the Python adapter below which failed with:\n{last_error}\n\n'
                f'Original prompt context:\n{base_prompt[:3000]}\n\n'
                f'Broken adapter code:\n{code}\n\n'
                'Return ONLY the corrected raw Python code (no markdown fences).'
            )
        elif exploration_history:
            condensed = [
                h if i >= len(exploration_history) - 4 else (h[:800] + ' ... [summarized]' if len(h) > 800 else h)
                for i, h in enumerate(exploration_history)
            ]
            history_block = '\n\n'.join(condensed)
            remaining = max(0, max_explore_steps - exploration_steps)
            cur_prompt = (
                f'{base_prompt}\n\n'
                f'EXPLORATION LOG ({exploration_steps} steps used, {remaining} remaining):\n'
                f'{history_block}\n\n'
                + (
                    'Continue exploring with a JSON action if you still need more tables/URLs/details, '
                    'or return {"action": "write_adapter", "code": "..."} / raw Python code now.'
                    if remaining > 0
                    else 'Exploration budget reached. Return {"action": "write_adapter", "code": "..."} or raw Python code now.'
                )
            )
        else:
            cur_prompt = base_prompt

        try:
            resp = active_backend.generate(cur_prompt, system=sys_msg)
        except Exception as exc:
            return AdapterBuildResult(
                success=False,
                adapter_key=adapter_key,
                exploration_steps=exploration_steps,
                errors=[f'ai_error: {exc}'],
            )

        action_obj, parsed_code = _parse_agent_response(resp.text)
        if action_obj is not None and action_obj.get('action') in _EXPLORATION_ACTIONS and exploration_steps < max_explore_steps and not last_error:
            exploration_steps += 1
            obs = _execute_exploration_action(action_obj, discovery, fetched_pages)
            exploration_history.append(
                f'[Step {exploration_steps}] Action: {json.dumps(action_obj)}\nObservation:\n{obs[:6000]}'
            )
            continue

        if action_obj is not None and action_obj.get('action') == 'reject_source':
            rej_reason = str(action_obj.get('reason') or 'not_an_eval').strip()
            return AdapterBuildResult(
                success=False,
                adapter_key=adapter_key,
                exploration_steps=exploration_steps,
                rejected_reason=rej_reason,
                errors=[f'rejected_non_eval: {rej_reason}'],
            )

        if action_obj is not None and action_obj.get('action') == 'write_adapter':
            code = _strip_python_fences(str(action_obj.get('code') or ''))
        else:
            code = parsed_code

        fix_attempt += 1
        contract_err = _check_adapter_code_contract(code)
        if contract_err:
            last_error = contract_err
            continue

        result = AdapterBuildResult(
            success=False,
            adapter_key=adapter_key,
            adapter_code=code,
            exploration_steps=exploration_steps,
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            script_path = tmp_path / 'adapter.py'
            out_dir = tmp_path / 'output'
            script_path.write_text(code, encoding='utf-8')

            ver_proc = subprocess.run(
                [sys.executable, str(script_path), '--emit-source-version'],
                capture_output=True,
                text=True,
                env=sub_env,
                timeout=15,
                check=False,
            )
            if ver_proc.returncode != 0 or not ver_proc.stdout.strip():
                last_error = f'emit_source_version_failed: {(ver_proc.stderr or ver_proc.stdout).strip()[:500]}'
                result.errors = [last_error]
                continue

            run_proc = subprocess.run(
                [sys.executable, str(script_path), '--output-dir', str(out_dir)],
                capture_output=True,
                text=True,
                env=sub_env,
                timeout=timeout_s,
                check=False,
            )
            if run_proc.returncode != 0:
                last_error = (
                    f'adapter_exec_failed (exit {run_proc.returncode}): '
                    f'{(run_proc.stderr or run_proc.stdout).strip()[:600]}'
                )
                result.errors = [last_error]
                continue

            # Exclude failure report artifacts written by every_eval_ever.helpers.save_failure_report
            json_files = sorted(
                jf
                for jf in out_dir.rglob('*.json')
                if not jf.name.lower().endswith(('failure_report.json', '_failures.json', 'failures.json'))
            )
            if not json_files:
                last_error = 'adapter_produced_zero_files'
                result.errors = [last_error]
                continue

            sem_rep = verify_adapter_outputs(json_files, min_distinct_models=2)
            if not sem_rep.passed:
                last_error = 'semantic_verification_failed: ' + '; '.join(sem_rep.errors[:4])
                result.errors = [last_error]
                continue

            overlay = RegistryOverlay(eff_store)
            entity_registry = Registry(enabled=True, live=not cfg.dry_run)

            staged: list[tuple[str, Path]] = []
            stage_error = ''
            for jf in json_files:
                rel_under_out = jf.relative_to(out_dir).as_posix()
                repo_rel = rel_under_out if rel_under_out.startswith('data/') else f'data/{rel_under_out}'
                try:
                    raw_rec = json.loads(jf.read_text(encoding='utf-8'))
                    raw_rec = _sanitize_json_floats(raw_rec)
                    # Validate adapter output strictly without silently patching missing required fields.
                    if isinstance(raw_rec, dict):
                        canonicalize_with_entity_registry(raw_rec, registry=entity_registry)
                    staged_path = datastore.stage_record(repo_rel, raw_rec)
                    staged.append((repo_rel, staged_path))
                except Exception as exc:
                    stage_error = f'stage_record_failed[{repo_rel}]: {exc}'
                    break
            if stage_error:
                last_error = stage_error
                result.errors = [stage_error]
                continue

            available = frozenset(rel for rel, _ in staged)
            with eff_store.batch(f'Stage registry findings for {adapter_key}'):
                for repo_rel, staged_path in staged:
                    report = validate_aggregate(
                        staged_path,
                        repo_path=repo_rel,
                        available_files=available,
                        run_semantic_checks=True,
                        registry_check=True,
                        registry_overlay=overlay,
                        stage_unknown_registry=True,
                    )
                    result.validation_reports.append(
                        {
                            'repo_path': repo_rel,
                            'valid': report.valid,
                            'errors': report.errors,
                            'warnings': report.warnings,
                        }
                    )
                    if report.valid:
                        result.valid_files.append((repo_rel, staged_path))
                    else:
                        result.errors.append(f'validation_failed[{repo_rel}]: {report.errors[:3]}')

            result.records_count = len(staged)
            if result.valid_files and len(result.valid_files) == len(staged):
                last_error = ''
                break
            last_error = '; '.join(result.errors[:3])

    if not result.valid_files or len(result.valid_files) != result.records_count or result.records_count == 0:
        if not result.errors and last_error:
            result.errors = [last_error]
        return result

    # Save verified adapter in canonical adapters/<adapter_key>/adapter.py layout
    if local_adapter_dir is not None:
        pkg_dir = local_adapter_dir / adapter_key
        pkg_dir.mkdir(parents=True, exist_ok=True)
        saved_local = pkg_dir / 'adapter.py'
        saved_local.write_text(code + '\n', encoding='utf-8')
        result.saved_adapter_path = saved_local

    if save_to_state:
        with eff_store.batch(f'Save verified adapter {adapter_key}'):
            rel_script = f'adapters/{adapter_key}/adapter.py'
            eff_store.write_text(
                rel_script,
                code + '\n',
                commit_message=f'Save verified adapter {adapter_key}',
            )
            result.state_repo_path = rel_script
            manifest = eff_store.read_json('adapters/manifest.json', default={'version': 1, 'adapters': {}})
            if not isinstance(manifest, dict):
                manifest = {'version': 1, 'adapters': {}}
            manifest.setdefault('adapters', {})[adapter_key] = {
                'adapter_key': adapter_key,
                'source_url': source_url_or_path,
                'resolved_source': resolved_source,
                'collection': collection,
                'organization': organization,
                'script_path': rel_script,
                'updated_at': datetime.now(timezone.utc).isoformat(),
            }
            eff_store.write_json(
                'adapters/manifest.json',
                manifest,
                commit_message=f'Update adapter manifest for {adapter_key}',
            )

    if publish_records and result.valid_files and not cfg.dry_run:
        datastore.publish_records(
            result.valid_files,
            commit_message=f'Adapter {adapter_key}: {len(result.valid_files)} validated record(s)',
        )

    result.success = True
    return result
