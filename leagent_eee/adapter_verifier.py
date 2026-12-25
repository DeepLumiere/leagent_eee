"""Strict AST, contract, and semantic verifier for generated EEE adapters."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from leagent_eee.extract.eee_normalizer import is_placeholder_model_name, validate_benchmark_name

BANNED_ADAPTER_MODULES = frozenset({'pandas', 'playwright', 'selenium'})
_FAKE_TIMESTAMP_RE = re.compile(r'\b20(?:20|21|22|23|24|25)-01-01T00:00:00Z\b')
_HARDCODED_VER_RE = re.compile(r"""["']0\.\d+\.\d+["']""")
_DUMMY_LOGIC_RE = re.compile(
    r'\b(?:fallback\s+dummy|dummy\s+row|representative\s+evaluation\s+record|'
    r'example_asset|if\s+not\s+\w+.*:\s*#.*dummy)\b',
    re.IGNORECASE,
)


@dataclass
class VerificationReport:
    """Result of verifying a generated adapter script and/or its output JSON records."""

    passed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def verify_adapter_code(code: str, *, strict_helpers: bool = True) -> VerificationReport:
    """Run static AST and policy checks on generated adapter Python source."""
    errors: list[str] = []
    warnings: list[str] = []

    if not code or not code.strip():
        return VerificationReport(passed=False, errors=['empty_adapter_code'])

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return VerificationReport(passed=False, errors=[f'syntax_error: {exc}'])

    imports: set[str] = set()
    imported_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split('.', 1)[0]
                imports.add(alias.name)
                if top in BANNED_ADAPTER_MODULES:
                    errors.append(f'banned_dependency: do not import {top!r}')
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split('.', 1)[0]
            imports.add(node.module)
            for alias in node.names:
                imported_names.add(alias.name)
            if top in BANNED_ADAPTER_MODULES:
                errors.append(f'banned_dependency: do not import {top!r}')
            if node.module == 'every_eval_ever.helpers':
                from every_eval_ever import helpers as eee_helpers
                valid_exports = set(getattr(eee_helpers, '__all__', ()))
                for alias in node.names:
                    if alias.name != '*' and valid_exports and alias.name not in valid_exports:
                        errors.append(
                            f'invalid_eee_helper_import: {alias.name!r} is not in every_eval_ever.helpers '
                            f'(valid: {sorted(valid_exports)})'
                        )
        elif isinstance(node, ast.ExceptHandler):
            if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                errors.append(f'silent_except_pass: line {node.lineno}')

    has_parse_args = any(
        isinstance(node, ast.FunctionDef) and node.name == 'parse_args'
        for node in tree.body
    )
    if not has_parse_args:
        errors.append('contract_error: missing top-level parse_args(argv=None)')
    if '--output-dir' not in code or '--emit-source-version' not in code:
        errors.append('contract_error: parse_args must support --output-dir and --emit-source-version')

    # Hardcoded schema version strings like "0.3.0" are forbidden
    if _HARDCODED_VER_RE.search(code):
        errors.append('static_schema_version: hardcoded semver literal found; import SCHEMA_VERSION from every_eval_ever.helpers')

    if _FAKE_TIMESTAMP_RE.search(code):
        errors.append('fake_timestamp: hardcoded placeholder timestamp (e.g. 2025-01-01T00:00:00Z)')

    if _DUMMY_LOGIC_RE.search(code):
        errors.append('dummy_fallback: adapter appears to contain hardcoded dummy/representative fallback rows')

    # Reject URL-only hashing for --emit-source-version
    if re.search(r'hashlib\.sha256\s*\(\s*(?:SOURCE_URL|url)\b', code):
        errors.append('invalid_source_version: hashing URL string does not detect upstream data changes')

    # Reject static literal print("...-v0.3.0") inside --emit-source-version branch,
    # AND static return "..." or fake clock values inside def emit_source_version().
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            cond_src = ast.get_source_segment(code, node.test) or ''
            if 'emit_source_version' in cond_src:
                for stmt in ast.walk(node):
                    if isinstance(stmt, ast.Call) and isinstance(stmt.func, ast.Name) and stmt.func.id == 'print':
                        if stmt.args and isinstance(stmt.args[0], ast.Constant) and isinstance(stmt.args[0].value, str):
                            errors.append(f'static_source_version: literal print({stmt.args[0].value!r}) in emit_source_version branch')
        elif isinstance(node, ast.FunctionDef) and node.name == 'emit_source_version':
            fn_src = ast.get_source_segment(code, node) or ''
            if re.search(r'\b(?:datetime\.now|time\.time)\s*\(', fn_src):
                errors.append('unstable_source_version: emit_source_version() must not use current wall-clock time')
            for stmt in ast.walk(node):
                if isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                    errors.append(f'static_source_version: literal return {stmt.value.value!r} in emit_source_version()')

    if strict_helpers:
        uses_eee_helpers = any(m.startswith('every_eval_ever.helpers') for m in imports)
        if not uses_eee_helpers:
            errors.append('missing_eee_helpers: must import helpers from every_eval_ever.helpers')
        if 'SCHEMA_VERSION' not in imported_names and 'get_schema_version' not in imported_names:
            errors.append('missing_dynamic_schema_version: import SCHEMA_VERSION or get_schema_version')
        if 'save_evaluation_logs' not in imported_names and 'save_evaluation_log' not in imported_names:
            warnings.append('missing_save_evaluation_logs: prefer save_evaluation_logs from every_eval_ever.helpers')
        if 'save_failure_report' not in imported_names:
            warnings.append('missing_save_failure_report: prefer save_failure_report for failed row accounting')
        if 'raw_capture' not in code:
            warnings.append('missing_raw_capture: prefer raw_capture.record for upstream fetch provenance')

    return VerificationReport(passed=not errors, errors=errors, warnings=warnings)


def verify_adapter_outputs(
    json_files: list[Path],
    *,
    min_distinct_models: int = 2,
) -> VerificationReport:
    """Semantic sanity checks on raw JSON outputs produced by a generated adapter."""
    errors: list[str] = []
    warnings: list[str] = []
    if not json_files:
        return VerificationReport(passed=False, errors=['zero_output_files'])

    distinct_models: set[str] = set()
    for jf in json_files:
        try:
            rec = json.loads(jf.read_text(encoding='utf-8'))
        except Exception as exc:
            errors.append(f'invalid_json[{jf.name}]: {exc}')
            continue
        if not isinstance(rec, dict):
            errors.append(f'non_object_record[{jf.name}]')
            continue

        mi = rec.get('model_info') or {}
        m_id = str(mi.get('id') or '').strip()
        m_name = str(mi.get('name') or '').strip()
        if not m_id or is_placeholder_model_name(m_id) or is_placeholder_model_name(m_name):
            errors.append(f'placeholder_or_missing_model[{jf.name}]: {m_id or m_name!r}')
        else:
            distinct_models.add(m_id.lower())

        results = rec.get('evaluation_results') or []
        if not isinstance(results, list) or not results:
            errors.append(f'empty_evaluation_results[{jf.name}]')
            continue

        for er in results:
            if not isinstance(er, dict):
                continue
            eval_name = str(er.get('evaluation_name') or '').strip()
            bname_err = validate_benchmark_name(eval_name)
            if bname_err:
                errors.append(f'bad_benchmark_name[{jf.name}]: {bname_err} ({eval_name[:60]!r})')
            # Catch dataset-posing-as-model (e.g. ego-hand-recordings evaluating ego-hand-recordings)
            eval_slug = re.sub(r'[^a-z0-9]+', '', eval_name.lower())
            model_tail = re.sub(r'[^a-z0-9]+', '', m_id.split('/', 1)[-1].lower())
            if eval_slug and model_tail and eval_slug == model_tail:
                errors.append(f'dataset_as_model[{jf.name}]: model {m_id!r} matches benchmark {eval_name!r}')

    if len(distinct_models) < max(1, int(min_distinct_models)):
        errors.append(
            f'insufficient_distinct_models: got {len(distinct_models)} ({sorted(distinct_models)[:5]}), '
            f'minimum required is {min_distinct_models}'
        )

    return VerificationReport(passed=not errors, errors=errors, warnings=warnings)


@dataclass
class QualityRemark:
    """Structured quality gate verdict attached to every onboarding attempt."""

    grade: str  # 'pass' | 'reject'
    score: float  # 0.0 .. 1.0
    reasons: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.grade == 'pass'

    def to_dict(self) -> dict[str, Any]:
        return {'grade': self.grade, 'score': round(self.score, 3), 'reasons': list(self.reasons)}


def evaluate_onboarding_quality(
    *,
    benchmark_name: str,
    records_count: int,
    valid_records_count: int,
    adapter_code: str = '',
    json_files: list[Path] | None = None,
    min_distinct_models: int = 2,
) -> QualityRemark:
    """Strict quality remark check ensuring random/non-eval junk never passes onboarding."""
    reasons: list[str] = []
    score = 1.0

    bname_err = validate_benchmark_name(benchmark_name)
    if bname_err:
        reasons.append(f'bad_benchmark_name: {bname_err}')
        score -= 0.4

    if records_count <= 0 or valid_records_count <= 0:
        reasons.append('zero_valid_records')
        score -= 0.6
    elif valid_records_count < records_count:
        ratio = valid_records_count / records_count
        if ratio < 0.8:
            reasons.append(f'low_valid_ratio: {valid_records_count}/{records_count}')
            score -= 0.3

    if adapter_code:
        code_rep = verify_adapter_code(adapter_code, strict_helpers=True)
        if not code_rep.passed:
            reasons.extend(f'adapter_code: {e}' for e in code_rep.errors[:5])
            score -= 0.5

    if json_files is not None:
        out_rep = verify_adapter_outputs(json_files, min_distinct_models=min_distinct_models)
        if not out_rep.passed:
            reasons.extend(f'output_check: {e}' for e in out_rep.errors[:5])
            score -= 0.5

    clamped = max(0.0, min(1.0, score))
    grade = 'pass' if not reasons else 'reject'
    return QualityRemark(grade=grade, score=clamped, reasons=reasons)
