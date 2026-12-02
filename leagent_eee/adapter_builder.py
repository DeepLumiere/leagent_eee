"""Structured data -> AI-built every_eval_ever adapter -> validated EEE JSON."""

from __future__ import annotations

import ast
import hashlib
import json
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
from every_eval_ever.schema import get_schema_version
from every_eval_ever.validator.validation_core import validate_aggregate
from leagent_eee.config import LeagentConfig
from leagent_eee.extract.eee_normalizer import canonicalize_with_entity_registry
from leagent_eee.leaderboard_crawler import discover_leaderboard_structure
from leagent_eee.models.base import ModelBackend
from leagent_eee.models.gemini import GeminiBackend
from leagent_eee.models.harness import RECORD_TEMPLATE
from leagent_eee.registry.overlay import RegistryOverlay
from leagent_eee.state.hf_sync import DatastoreSync, StateStore

_GSHEET_RE = re.compile(
    r'^https?://docs\.google\.com/spreadsheets/d/([a-zA-Z0-9_-]+)',
    re.IGNORECASE,
)


@dataclass
class AdapterBuildResult:
    success: bool
    adapter_key: str
    adapter_code: str = ''
    saved_adapter_path: Path | None = None
    state_repo_path: str = ''
    records_count: int = 0
    valid_files: list[tuple[str, Path]] = field(default_factory=list)
    validation_reports: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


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

    resp = httpx.get(resolved, follow_redirects=True, timeout=30.0)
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
) -> AdapterBuildResult:
    """Use AI to build a reusable every_eval_ever adapter from structured data, run it, and validate."""
    cfg = config or LeagentConfig.from_env()
    active_backend = backend or GeminiBackend(cfg)
    schema_ver = get_schema_version()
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

    prompt = (
        'Write a complete, production-ready Python 3.12+ EveryEvalEver (EEE) adapter script '
        'for the leaderboard/data source below.\n\n'
        f'SOURCE: {resolved_source}\n'
        f'COLLECTION / BENCHMARK_NAME: {collection}\n'
        f'ORGANIZATION: {organization}\n'
        f'SCHEMA_VERSION: {schema_ver}\n\n'
        'STRICT ADAPTER CONTRACT:\n'
        '1. Expose `parse_args(argv: list[str] | None = None)` supporting `--output-dir` (required unless '
        '`--emit-source-version` is set) and `--emit-source-version` (prints a version/hash string and exits 0).\n'
        '2. Actually fetch/read ALL rows/pages from SOURCE (if DISCOVERED_DATA_OR_API_URLS or PAGINATION_URLS are listed '
        'below, fetch those structured endpoints or loop across all pages). NEVER hardcode sample rows.\n'
        '3. Write one JSON file per (benchmark, model) at:\n'
        '   `<output-dir>/<benchmark_slug>/<developer_slug>/<model_slug>/<uuid4>.json`\n'
        '   If using `every_eval_ever.helpers.io.datastore_repo_file_path`, its exact signature is:\n'
        '   `datastore_repo_file_path(collection, model_id, developer, filename)` (4 positional args, returns `data/...`), '
        'or simply construct `Path(args.output_dir) / benchmark_slug / developer_slug / model_slug / f"{uuid.uuid4()}.json"`.\n'
        '4. Validate each record with `every_eval_ever.eval_types.EvaluationLog.model_validate(rec)` before writing, '
        'ensuring strict compliance with this EEE v0.3.0 schema template (no `<...>` placeholders, all `additional_details` values strings, '
        'valid `source_metadata`, `eval_library`, `model_info`, `evaluation_results` with `metric_config` & `score_details`).\n'
        '5. Use ONLY Python stdlib (`html.parser`, `json`, `csv`, `re`, `urllib`) + `httpx`/`requests`/`bs4` (`BeautifulSoup`)/`every_eval_ever`. '
        'Do NOT import `pandas`, `playwright`, or `selenium`.\n'
        '6. Return ONLY raw Python code (no markdown fences).\n\n'
        f'EEE Record Template:\n{json.dumps(RECORD_TEMPLATE, indent=2)}\n\n'
        f'DISCOVERED SOURCE STRUCTURE & DATA PREVIEW:\n{preview}'
    )

    sys_msg = 'You are an expert Python engineer writing EveryEvalEver adapters. Return valid Python code only.'
    result = AdapterBuildResult(success=False, adapter_key=adapter_key)
    datastore = DatastoreSync(cfg)

    repo_root = str(Path(__file__).resolve().parent.parent)
    sub_env = dict(os.environ)
    existing_pp = sub_env.get('PYTHONPATH', '')
    sub_env['PYTHONPATH'] = (
        f'{repo_root}{os.pathsep}{existing_pp}' if existing_pp else repo_root
    )

    code = ''
    last_error = ''
    for attempt in range(2):
        cur_prompt = prompt if attempt == 0 else (
            f'Fix the Python adapter below which failed with:\n{last_error}\n\n'
            f'Original prompt context:\n{prompt[:3000]}\n\n'
            f'Broken adapter code:\n{code}\n\n'
            'Return ONLY the corrected raw Python code (no markdown fences).'
        )
        try:
            resp = active_backend.generate(cur_prompt, system=sys_msg)
            code = _strip_python_fences(resp.text)
            ast.parse(code)
        except SyntaxError as exc:
            last_error = f'syntax_error: {exc}'
            continue
        except Exception as exc:
            return AdapterBuildResult(
                success=False,
                adapter_key=adapter_key,
                errors=[f'ai_error: {exc}'],
            )

        result = AdapterBuildResult(
            success=False,
            adapter_key=adapter_key,
            adapter_code=code,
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

            store = StateStore(cfg)
            store.init_repo_layout()
            overlay = RegistryOverlay(store)
            entity_registry = Registry(enabled=True, live=not cfg.dry_run)

            staged: list[tuple[str, Path]] = []
            for jf in json_files:
                rel_under_out = jf.relative_to(out_dir).as_posix()
                repo_rel = rel_under_out if rel_under_out.startswith('data/') else f'data/{rel_under_out}'
                raw_rec = json.loads(jf.read_text(encoding='utf-8'))
                canonicalize_with_entity_registry(raw_rec, registry=entity_registry)
                staged_path = datastore.stage_record(repo_rel, raw_rec)
                staged.append((repo_rel, staged_path))

            available = frozenset(rel for rel, _ in staged)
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
        store = StateStore(cfg)
        store.init_repo_layout()
        rel_script = f'adapters/{adapter_key}/adapter.py'
        store.write_text(
            rel_script,
            code + '\n',
            commit_message=f'Save verified adapter {adapter_key}',
        )
        result.state_repo_path = rel_script
        manifest = store.read_json('adapters/manifest.json', default={'version': 1, 'adapters': {}})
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
        store.write_json(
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
