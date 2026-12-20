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
from every_eval_ever.schema import get_schema_version, schema_json
from every_eval_ever.validator.validation_core import validate_aggregate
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
from leagent_eee.models.harness import RECORD_TEMPLATE
from leagent_eee.registry.overlay import RegistryOverlay
from leagent_eee.state.hf_sync import DatastoreSync, StateStore

_GSHEET_RE = re.compile(
    r'^https?://docs\.google\.com/spreadsheets/d/([a-zA-Z0-9_-]+)',
    re.IGNORECASE,
)

_EXPLORATION_ACTIONS = frozenset(
    {'inspect_table', 'fetch_url', 'inspect_json', 'search_html', 'get_html_snippet'}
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


def _coerce_eee_record_defaults(
    raw_rec: dict[str, Any],
    *,
    schema_ver: str,
    organization: str,
    collection: str,
) -> None:
    """Fix common non-EEE defaults (source_type, org name, evaluation_id) before validation."""
    if not isinstance(raw_rec, dict):
        return
    raw_rec.setdefault('schema_version', schema_ver)
    sm = raw_rec.get('source_metadata')
    if isinstance(sm, dict):
        st = str(sm.get('source_type') or '').strip().lower()
        if st not in {'documentation', 'evaluation_run'}:
            sm['source_type'] = 'documentation'
        if not sm.get('source_organization_name'):
            sm['source_organization_name'] = str(
                sm.get('organization') or organization or 'unspecified'
            )
        if not sm.get('evaluator_relationship'):
            sm['evaluator_relationship'] = 'third_party'
        if not sm.get('source_name'):
            sm['source_name'] = collection or organization or 'leaderboard'
    if not raw_rec.get('evaluation_id'):
        mi = raw_rec.get('model_info')
        model_id = str(mi.get('id') or mi.get('name') or '') if isinstance(mi, dict) else str(raw_rec.get('model_id') or raw_rec.get('model') or '')
        bench_slug = re.sub(r'[^a-z0-9_]+', '_', (collection or 'eval').lower()).strip('_') or 'eval'
        model_slug = re.sub(r'[^a-z0-9_]+', '_', model_id.lower()).strip('_') or 'model'
        ts = str(raw_rec.get('retrieved_timestamp') or int(datetime.now(timezone.utc).timestamp()))
        raw_rec['evaluation_id'] = f'{bench_slug}/{model_slug}/{ts}'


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

    return f'Unknown exploration action: {act!r}'


def _build_initial_prompt(
    *,
    resolved_source: str,
    collection: str,
    organization: str,
    schema_ver: str,
    preview: str,
) -> str:
    full_eval_schema = json.dumps(schema_json('eval.schema.json'), separators=(',', ':'))
    return (
        'You are building a complete, production-ready Python 3.12+ EveryEvalEver (EEE) adapter script '
        'following the exact structure of `every_eval_ever/adapters/`.\n\n'
        f'SOURCE: {resolved_source}\n'
        f'COLLECTION / BENCHMARK_NAME: {collection}\n'
        f'ORGANIZATION: {organization}\n'
        f'SCHEMA_VERSION: {schema_ver}\n\n'
        'EXPLORATION PROTOCOL (USE THIS BEFORE WRITING CODE IF THE SOURCE HAS MULTIPLE TABLES, LINKS, OR JSON):\n'
        'Instead of guessing from a truncated preview, you may first explore the full source by returning a single '
        'JSON object with one of these actions:\n'
        '- {"action": "inspect_table", "table_index": 3, "start_row": 0, "limit": 50}  (optionally "url": "..." for a fetched sub-page)\n'
        '- {"action": "fetch_url", "url": "https://..."}  (fetch a discovered API/JSON/CSV URL, pagination page, or related benchmark page)\n'
        '- {"action": "inspect_json", "index": 0, "offset": 0, "limit": 4000}\n'
        '- {"action": "search_html", "pattern": "...", "url": "..."}\n'
        '- {"action": "get_html_snippet", "url": "...", "offset": 0, "limit": 4000}\n'
        'When you have explored all relevant tables/endpoints and are ready, return either:\n'
        '- {"action": "write_adapter", "code": "<full python script>"}\n'
        '- {"action": "reject_source", "reason": "<category>: <1-sentence explanation>"}  (if SOURCE is NOT a real AI model evaluation)\n'
        'OR raw Python code directly (no markdown fences).\n\n'
        'EVALUATION RELEVANCE GATE (REJECT NON-EVALS IMMEDIATELY — DO NOT FORCE-FIT):\n'
        'Before writing any adapter code, verify that SOURCE actually reports quantitative evaluation scores/metrics '
        'of AI models or agents on named benchmarks/tasks (a leaderboard, benchmark results table, or model evaluation log). '
        'Note: a genuine model release page/card that includes real benchmark score tables IS valid; however, if SOURCE is just '
        'releasing/pitching a product, tool, SDK, framework, or dataset without real model evaluation results, DO NOT invent '
        'synthetic metrics or force-map unrelated properties into EvaluationResults — return '
        '{"action": "reject_source", "reason": "<category>: <1-sentence explanation>"} immediately:\n'
        '- product_pitch: product, tool, SDK, agent platform, or commercial launch/landing page (including vague promotional claims) without a real benchmark evaluation table.\n'
        '- raw_dataset_no_scores: a training/QA/3D-asset/media/corpus dataset (e.g. raw prompts, images, recordings, assets) with NO evaluated model scores.\n'
        '- not_an_eval: docs, tutorial, blog post, crawler/domain stats, or repository README without model evaluation results.\n'
        '- unusable_source: login-gated, empty JS shell, or broken page with no extractable evaluation table/API.\n\n'
        'STRICT `every_eval_ever/adapters/` CONTRACT (NO STATIC BLOAT):\n'
        '1. Expose `parse_args(argv: list[str] | None = None)` supporting `--output-dir` (required unless '
        '`--emit-source-version` is set) and `--emit-source-version`.\n'
        '   - `--emit-source-version` MUST compute and print an upstream source state token (e.g. commit SHA, ETag/Last-Modified, '
        'or `hashlib.sha256(raw_bytes).hexdigest()[:16]` of the fetched source) and exit 0. NEVER print a static hardcoded version string.\n'
        '2. Use `every_eval_ever.helpers` and `every_eval_ever.eval_types` instead of hand-rolling raw dicts or duplicate boilerplate:\n'
        '   - Fetching & raw capture: use `fetch_json` / `fetch_csv` from `every_eval_ever.helpers`, or call `raw_capture.record(...)` '
        'for custom HTTP/HTML fetches (pass a standard browser `User-Agent` header).\n'
        '   - Identity & validation helpers: use `get_developer`, `get_model_id`, `require_identity`, `require_finite_number`, `SCHEMA_VERSION` '
        'from `every_eval_ever.helpers` instead of duplicating large static model/developer lookup tables.\n'
        '   - Typed models: build `EvaluationLog`, `EvaluationResult`, `MetricConfig`, `ModelInfo`, `ScoreDetails`, `SourceDataUrl`, '
        '`SourceMetadata`, `Uncertainty`, `ConfidenceInterval` from `every_eval_ever.eval_types` (or `make_evaluation_log`, '
        '`make_evaluation_result`, `make_metric_config`, `make_model_info`, `make_source_metadata` from `every_eval_ever.helpers`).\n'
        '   - Output & error accounting: write logs with `save_evaluation_logs(...)` (using `EvaluationLogOutput` or '
        '`<output-dir>/<benchmark_slug>/<developer_slug>/<model_slug>/<uuid4>.json`), track dropped/invalid rows with '
        '`SourceConversionResult` + `SourceRecordFailure` + `save_failure_report(..., default_failure_report_path(...))`, '
        'and exit non-zero (`sys.exit(1)`) if 0 records are produced or rows fail.\n'
        '3. NEVER invent static fallback rows, sample/dummy records, or synthetic default scores when a table or endpoint fails to parse; '
        'fail loudly with a clear error instead.\n'
        '4. Actually fetch/read ALL rows, ALL relevant result tables, and ALL pages/endpoints from SOURCE. '
        'Merge all metrics for each model into its `evaluation_results` list, including CI/uncertainty, effort/reasoning '
        '`generation_config.additional_details`, and `source_metadata.additional_details` (all `additional_details` and '
        '`score_details.details` values must be strings). Use exact enums from `eval.schema.json`.\n'
        '5. Use ONLY Python stdlib (`html.parser`, `json`, `csv`, `re`, `urllib`) + `httpx`/`requests`/`bs4` (`BeautifulSoup`)/`every_eval_ever`. '
        'Do NOT import `pandas`, `playwright`, or `selenium`.\n\n'
        f'FULL EEE AGGREGATE JSON SCHEMA (eval.schema.json):\n{full_eval_schema}\n\n'
        f'DISCOVERED SOURCE STRUCTURE & DATA PREVIEW:\n{preview}'
    )


_BANNED_ADAPTER_MODULES = frozenset({'pandas', 'playwright', 'selenium'})


def _check_adapter_code_contract(code: str) -> str:
    """Return an error string if generated adapter violates static/dependency rules, else ''."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f'syntax_error: {exc}'

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split('.', 1)[0]
                if top in _BANNED_ADAPTER_MODULES:
                    return f'banned_dependency: do not import {top!r}'
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split('.', 1)[0]
            if top in _BANNED_ADAPTER_MODULES:
                return f'banned_dependency: do not import {top!r}'

    has_parse_args = any(
        isinstance(node, ast.FunctionDef) and node.name == 'parse_args'
        for node in tree.body
    )
    if not has_parse_args:
        return 'contract_error: missing top-level parse_args(argv=None)'
    if '--output-dir' not in code or '--emit-source-version' not in code:
        return 'contract_error: parse_args must support --output-dir and --emit-source-version'
    return ''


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

    repo_root = str(Path(__file__).resolve().parent.parent)
    sub_env = dict(os.environ)
    existing_pp = sub_env.get('PYTHONPATH', '')
    sub_env['PYTHONPATH'] = (
        f'{repo_root}{os.pathsep}{existing_pp}' if existing_pp else repo_root
    )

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
            history_block = '\n\n'.join(exploration_history[-6:])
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

            json_files = sorted(out_dir.rglob('*.json'))
            if not json_files:
                last_error = 'adapter_produced_zero_files'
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
                    if isinstance(raw_rec, dict):
                        _coerce_eee_record_defaults(
                            raw_rec,
                            schema_ver=schema_ver,
                            organization=organization,
                            collection=collection,
                        )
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

    # Save verified adapter locally and/or to StateStore
    if local_adapter_dir is not None:
        local_adapter_dir.mkdir(parents=True, exist_ok=True)
        saved_local = local_adapter_dir / f'{adapter_key}_adapter.py'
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
