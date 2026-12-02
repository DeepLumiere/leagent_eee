"""Build, test, validate, and persist reusable Python EEE adapters."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from every_eval_ever.adapters.catalog import ADAPTERS
from every_eval_ever.schema import get_schema_version
from every_eval_ever.validator.validation_core import validate_aggregate
from leagent_eee.extract.eee_normalizer import (
    normalize_extracted_record,
    stage_path_for_record,
)
from leagent_eee.models.base import ModelBackend
from leagent_eee.models.harness import ADAPTER_TEMPLATE, RECORD_TEMPLATE
from leagent_eee.registry.overlay import RegistryOverlay
from leagent_eee.search.web_search import normalize_url
from leagent_eee.state.hf_sync import StateStore

MANIFEST_PATH = 'adapters/manifest.json'

_KNOWN_DOMAIN_ADAPTERS: tuple[tuple[str, str], ...] = (
    ('epoch.ai', 'epoch_ai'),
    ('livebench.ai', 'livebench'),
    ('vals.ai', 'vals_ai'),
    ('crfm.stanford.edu', 'helm'),
    ('bountybench', 'bountybench'),
    ('swe-bench', 'swe_bench_verified'),
    ('swebench.com', 'swe_bench_verified'),
    ('artificialanalysis.ai', 'artificial_analysis'),
    ('rewardbench', 'rewardbench'),
    ('mt-bench', 'mt_bench'),
    ('tau-bench', 'tau_bench'),
    ('terminal-bench', 'terminal_bench'),
)


@dataclass
class AdapterBuildResult:
    success: bool
    adapter_key: str
    script_rel_path: str = ''
    produced_records: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _strip_python_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith('```'):
        cleaned = re.sub(r'^```(?:python|py)?\s*', '', cleaned)
        cleaned = re.sub(r'\s*```$', '', cleaned)
    return cleaned.strip()


def _make_adapter_key(source_url: str, benchmark_name: str = '') -> str:
    base = benchmark_name.strip() or urlparse(source_url).netloc or 'adapter'
    slug = re.sub(r'[^a-z0-9]+', '_', base.lower()).strip('_')[:32] or 'adapter'
    digest = hashlib.sha256(normalize_url(source_url).encode('utf-8')).hexdigest()[:8]
    return f'{slug}_{digest}'


def list_saved_adapters(state_store: StateStore) -> dict[str, dict[str, Any]]:
    data = state_store.read_json(MANIFEST_PATH, default={'version': 1, 'adapters': {}})
    if isinstance(data, dict) and isinstance(data.get('adapters'), dict):
        return data['adapters']
    return {}


def _save_manifest_entry(
    state_store: StateStore,
    adapter_key: str,
    entry: dict[str, Any],
) -> None:
    data = state_store.read_json(MANIFEST_PATH, default={'version': 1, 'adapters': {}})
    if not isinstance(data, dict):
        data = {'version': 1, 'adapters': {}}
    adapters = data.setdefault('adapters', {})
    adapters[adapter_key] = entry
    state_store.write_json(
        MANIFEST_PATH,
        data,
        commit_message=f'Register saved adapter {adapter_key}',
    )


def find_matching_adapter(
    state_store: StateStore,
    *,
    source_url: str,
) -> tuple[str, str] | None:
    """Return ``('saved', adapter_key)`` or ``('catalog', catalog_key)`` if matched."""
    norm = normalize_url(source_url)
    saved = list_saved_adapters(state_store)
    for key, meta in saved.items():
        if isinstance(meta, dict) and normalize_url(str(meta.get('source_url') or '')) == norm:
            return ('saved', key)

    lower = source_url.lower()
    catalog_runnable = {spec.key for spec in ADAPTERS if spec.runnable}
    for hint, cat_key in _KNOWN_DOMAIN_ADAPTERS:
        if hint in lower and cat_key in catalog_runnable:
            return ('catalog', cat_key)
    return None


def run_saved_adapter(
    state_store: StateStore,
    adapter_key: str,
    *,
    output_dir: Path,
    timeout_s: int = 60,
) -> tuple[list[dict[str, Any]], str | None]:
    """Execute a saved adapter from ``StateStore`` and return parsed JSON records."""
    script_rel = f'adapters/{adapter_key}/adapter.py'
    script_text = state_store.read_text(script_rel)
    local_script = state_store._local_path(script_rel)
    if not local_script.exists():
        local_script.write_text(script_text, encoding='utf-8')

    output_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [sys.executable, str(local_script), '--output-dir', str(output_dir)],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()[:300]
        return ([], f'Adapter {adapter_key} failed (exit {proc.returncode}): {err}')

    records: list[dict[str, Any]] = []
    for jf in sorted(output_dir.rglob('*.json')):
        try:
            loaded = json.loads(jf.read_text(encoding='utf-8'))
            if isinstance(loaded, dict):
                records.append(loaded)
            elif isinstance(loaded, list):
                records.extend(r for r in loaded if isinstance(r, dict))
        except Exception as exc:
            return ([], f'Invalid JSON produced by {adapter_key} in {jf.name}: {exc}')
    return (records, None)


def build_and_save_adapter(
    state_store: StateStore,
    *,
    source_url: str,
    source_content: str,
    benchmark_name: str,
    organization: str,
    backend: ModelBackend,
    overlay: RegistryOverlay | None = None,
    timeout_s: int = 60,
) -> AdapterBuildResult:
    """Use AI to write a reusable EEE adapter, verify it, and save it to HF StateStore."""
    adapter_key = _make_adapter_key(source_url, benchmark_name)
    schema_ver = get_schema_version()
    prompt = (
        'Write a self-contained Python 3.12+ EEE adapter script for the source below.\n'
        f'Source URL: {source_url}\n'
        f'Benchmark Name: {benchmark_name}\n'
        f'Organization: {organization}\n'
        f'Target EEE schema_version: {schema_ver}\n\n'
        'Requirements:\n'
        '1. Follow this CLI contract:\n'
        f'{ADAPTER_TEMPLATE}\n'
        '2. When executed with `--output-dir <dir>`, fetch or parse the data and write one or more '
        'JSON files under `<dir>/<developer>/<model>/<uuid4>.json`.\n'
        '3. Each JSON file MUST conform strictly to this EEE v0.3.0 template:\n'
        f'{json.dumps(RECORD_TEMPLATE, indent=2)}\n'
        '4. Only use Python stdlib + httpx/requests/json/csv. Return ONLY Python code, no markdown.\n\n'
        'Sample of the source content:\n'
        f'{source_content[:5000]}'
    )

    try:
        resp = backend.generate(
            prompt,
            system='You are an expert Python engineer building EveryEvalEver adapters. Return valid Python code only.',
        )
        code = _strip_python_fences(resp.text)
    except Exception as exc:
        return AdapterBuildResult(
            success=False,
            adapter_key=adapter_key,
            errors=[f'AI generation failed: {exc}'],
        )

    try:
        ast.parse(code)
    except SyntaxError as exc:
        return AdapterBuildResult(
            success=False,
            adapter_key=adapter_key,
            errors=[f'Generated adapter has SyntaxError: {exc}'],
        )

    script_rel = f'adapters/{adapter_key}/adapter.py'
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        tmp_script = tmp_path / 'adapter.py'
        tmp_out = tmp_path / 'out'
        tmp_script.write_text(code, encoding='utf-8')
        try:
            proc = subprocess.run(
                [sys.executable, str(tmp_script), '--output-dir', str(tmp_out)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except Exception as exc:
            return AdapterBuildResult(
                success=False,
                adapter_key=adapter_key,
                errors=[f'Adapter execution failed: {exc}'],
            )

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()[:300]
            return AdapterBuildResult(
                success=False,
                adapter_key=adapter_key,
                errors=[f'Adapter exited {proc.returncode}: {err}'],
            )

        raw_files = sorted(tmp_out.rglob('*.json'))
        if not raw_files:
            return AdapterBuildResult(
                success=False,
                adapter_key=adapter_key,
                errors=['Adapter produced 0 JSON files'],
            )

        produced: list[tuple[str, dict[str, Any]]] = []
        active_overlay = overlay or RegistryOverlay(state_store)
        for jf in raw_files:
            try:
                raw_obj = json.loads(jf.read_text(encoding='utf-8'))
            except Exception as exc:
                return AdapterBuildResult(
                    success=False,
                    adapter_key=adapter_key,
                    errors=[f'Invalid JSON from adapter ({jf.name}): {exc}'],
                )
            rec = normalize_extracted_record(
                raw_obj,
                source_url=source_url,
                item_meta={
                    'benchmark_name': benchmark_name,
                    'source_organization_name': organization,
                },
                schema_version=schema_ver,
            )
            rel_path, path_err = stage_path_for_record(
                rec, default_collection=benchmark_name or adapter_key
            )
            if path_err:
                return AdapterBuildResult(
                    success=False,
                    adapter_key=adapter_key,
                    errors=[f'Non-canonical path from adapter: {path_err}'],
                )
            val_file = tmp_path / f'{jf.stem}_val.json'
            val_file.write_text(json.dumps(rec, indent=2), encoding='utf-8')
            report = validate_aggregate(
                val_file,
                repo_path=rel_path,
                available_files={rel_path},
                run_semantic_checks=True,
                registry_check=True,
                registry_overlay=active_overlay,
                stage_unknown_registry=True,
            )
            if not report.valid:
                return AdapterBuildResult(
                    success=False,
                    adapter_key=adapter_key,
                    errors=[f'Validation failed: {report.errors[:3]}'],
                )
            produced.append((rel_path, rec))

    # Persist verified adapter to StateStore (HF)
    state_store.write_text(
        script_rel,
        code + '\n',
        commit_message=f'Save verified auto-built adapter {adapter_key}',
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    _save_manifest_entry(
        state_store,
        adapter_key,
        {
            'adapter_key': adapter_key,
            'source_url': source_url,
            'organization': organization,
            'benchmark_name': benchmark_name,
            'script_path': script_rel,
            'created_at': now_iso,
            'updated_at': now_iso,
            'last_status': 'ok',
        },
    )
    return AdapterBuildResult(
        success=True,
        adapter_key=adapter_key,
        script_rel_path=script_rel,
        produced_records=produced,
    )
