"""Conversion & normalization of structured and unstructured extractions to EEE v0.3.0."""

from __future__ import annotations

import copy
import math
import re
import time
import uuid
from typing import Any
from urllib.parse import urlparse

from every_eval_ever.helpers.io import (
    datastore_repo_file_path,
    sanitize_filename,
)
from every_eval_ever.schema import get_schema_version
from leagent_eee.extract.sheet_walker import ExtractedTable

_KNOWN_DEV_PREFIXES: tuple[tuple[str, str], ...] = (
    ('gpt-', 'openai'),
    ('o1-', 'openai'),
    ('o3-', 'openai'),
    ('o4-', 'openai'),
    ('chatgpt', 'openai'),
    ('claude', 'anthropic'),
    ('gemini', 'google'),
    ('gemma', 'google'),
    ('llama', 'meta-llama'),
    ('qwen', 'Qwen'),
    ('mistral', 'mistralai'),
    ('mixtral', 'mistralai'),
    ('deepseek', 'deepseek-ai'),
)


def _slug_component(raw: str, fallback: str = 'leagent_eee') -> str:
    cleaned = re.sub(r'[^A-Za-z0-9._-]+', '_', raw.strip()).strip('._-')
    sanitized = sanitize_filename(cleaned) if cleaned else ''
    if not sanitized or sanitized.lower() in {'unknown', 'data'}:
        return fallback
    return sanitized


def _parse_finite_score(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        num = float(val)
        return num if math.isfinite(num) else None
    if isinstance(val, str):
        cleaned = val.strip().rstrip('%').strip()
        if not cleaned:
            return None
        try:
            num = float(cleaned)
        except ValueError:
            return None
        return num if math.isfinite(num) else None
    return None


def _score_bounds(score: float) -> tuple[float | str, float | str]:
    if 0.0 <= score <= 1.0:
        return 0.0, 1.0
    if 0.0 <= score <= 100.0:
        return 0.0, 100.0
    if score >= 0.0:
        return 0.0, 'Infinity'
    return '-Infinity', 'Infinity'


def _infer_developer(
    model_name: str,
    model_id: str | None = None,
    fallback: str = 'unspecified',
) -> str:
    if isinstance(model_id, str) and '/' in model_id:
        prefix = model_id.split('/', 1)[0].strip()
        if prefix and prefix.lower() != 'unknown':
            return prefix
    lower = model_name.strip().lower()
    for prefix, dev in _KNOWN_DEV_PREFIXES:
        if lower.startswith(prefix):
            return dev
    return fallback


def _org_from_url(source_url: str, fallback: str = 'leagent_eee') -> str:
    if source_url:
        netloc = urlparse(source_url).netloc.strip()
        if netloc:
            return netloc
    return fallback


def _inject_submitter_id(record: dict[str, Any], submitter_uid: str | None) -> None:
    if not submitter_uid:
        return
    sm = record.get('source_metadata')
    if isinstance(sm, dict):
        details = sm.setdefault('additional_details', {})
        if isinstance(details, dict):
            details['submitter_id'] = submitter_uid


def canonical_repo_path(
    record: dict[str, Any],
    *,
    default_collection: str = 'leagent_eee',
) -> str:
    """Compute canonical ``data/<collection>/<developer>/<model>/<uuid4>.json`` POSIX path."""
    results = record.get('evaluation_results')
    raw_collection = ''
    if isinstance(results, list) and results and isinstance(results[0], dict):
        raw_collection = str(results[0].get('evaluation_name') or '').strip()
    if not raw_collection:
        eval_id = str(record.get('evaluation_id') or '').strip()
        if '/' in eval_id:
            raw_collection = eval_id.split('/', 1)[0].strip()
    collection = _slug_component(raw_collection, fallback=default_collection)

    model_info = record.get('model_info')
    if not isinstance(model_info, dict):
        raise ValueError('model_info must be an object to compute datastore path')
    model_id = model_info.get('id')
    developer = model_info.get('developer')
    return datastore_repo_file_path(
        collection,
        model_id,
        developer,
        f'{uuid.uuid4()}.json',
    )


def stage_path_for_record(
    record: dict[str, Any],
    *,
    default_collection: str = 'leagent_eee',
) -> tuple[str, str | None]:
    """Return ``(repo_path, path_error)``; falls back to an invalid-identity path on error."""
    try:
        return canonical_repo_path(record, default_collection=default_collection), None
    except ValueError as exc:
        collection = _slug_component(default_collection, fallback='leagent_eee')
        fallback_path = f'data/{collection}/invalid/invalid/{uuid.uuid4()}.json'
        return fallback_path, str(exc)


def tables_to_eee_records(
    tables: list[ExtractedTable],
    *,
    source_url: str = '',
    item_meta: dict[str, Any] | None = None,
    retrieved_timestamp: str | None = None,
    schema_version: str | None = None,
) -> list[dict[str, Any]]:
    """Convert ``SheetWalker`` ``ExtractedTable`` objects into full EEE v0.3.0 records."""
    meta = item_meta or {}
    ts = retrieved_timestamp or str(int(time.time()))
    ver = schema_version or get_schema_version()
    submitter_uid = meta.get('submitter_uid')
    source_org = (
        str(meta.get('source_organization_name') or '').strip()
        or _org_from_url(source_url)
    )
    records: list[dict[str, Any]] = []

    for tbl in tables:
        if not tbl.rows or not tbl.headers:
            continue

        model_name_col = next(
            (h for h, target in tbl.column_mapping.items() if target == 'model_name'),
            None,
        )
        model_id_col = next(
            (h for h, target in tbl.column_mapping.items() if target == 'model_id'),
            None,
        )
        developer_col = next(
            (h for h, target in tbl.column_mapping.items() if target == 'developer'),
            None,
        )
        eval_name_col = next(
            (h for h, target in tbl.column_mapping.items() if target == 'evaluation_name'),
            None,
        )
        score_cols = [
            h for h, target in tbl.column_mapping.items() if target == 'score'
        ]

        if not model_name_col and not model_id_col:
            for h in tbl.headers:
                if h not in {developer_col, eval_name_col} and h not in score_cols:
                    if any(
                        r.get(h) is not None and _parse_finite_score(r.get(h)) is None
                        for r in tbl.rows
                    ):
                        model_name_col = h
                        break

        if not score_cols:
            excluded = {model_name_col, model_id_col, developer_col, eval_name_col}
            score_cols = [
                h
                for h in tbl.headers
                if h not in excluded
                and any(_parse_finite_score(r.get(h)) is not None for r in tbl.rows)
            ]

        if not score_cols:
            continue

        default_eval_name = (
            str(meta.get('benchmark_name') or '').strip()
            or str(meta.get('title') or '').strip()
            or (tbl.tab_name if tbl.tab_name and tbl.tab_name != 'Sheet1' else '')
            or 'extracted_leaderboard'
        )

        for row in tbl.rows:
            raw_model_name = str(row.get(model_name_col) or '').strip() if model_name_col else ''
            raw_model_id = str(row.get(model_id_col) or '').strip() if model_id_col else ''
            model_name = raw_model_name or raw_model_id
            if not model_name:
                continue

            raw_dev = str(row.get(developer_col) or '').strip() if developer_col else ''
            if not raw_dev or raw_dev.lower() == 'unknown':
                raw_dev = str(meta.get('developer') or '').strip()
            developer = (
                raw_dev
                if raw_dev and raw_dev.lower() != 'unknown'
                else _infer_developer(model_name, raw_model_id)
            )

            if raw_model_id and '/' in raw_model_id:
                model_id = raw_model_id
            else:
                flat_name = sanitize_filename(model_name) or 'model'
                model_id = f'{sanitize_filename(developer)}/{flat_name}'

            row_eval_name = (
                str(row.get(eval_name_col) or '').strip()
                if eval_name_col
                else ''
            ) or default_eval_name

            eval_results: list[dict[str, Any]] = []
            for s_col in score_cols:
                score_val = _parse_finite_score(row.get(s_col))
                if score_val is None:
                    continue
                lo, hi = _score_bounds(score_val)
                bench_name = (
                    row_eval_name
                    if len(score_cols) == 1
                    else s_col
                )
                metric_slug = _slug_component(s_col.lower(), fallback='score')
                source_data: dict[str, Any] = (
                    {
                        'dataset_name': bench_name,
                        'source_type': 'url',
                        'url': [source_url],
                    }
                    if source_url
                    else {'dataset_name': bench_name, 'source_type': 'other'}
                )
                eval_results.append(
                    {
                        'evaluation_name': bench_name,
                        'source_data': source_data,
                        'metric_config': {
                            'metric_id': metric_slug,
                            'metric_name': s_col,
                            'lower_is_better': False,
                            'score_type': 'continuous',
                            'min_score': lo,
                            'max_score': hi,
                        },
                        'score_details': {'score': score_val},
                    }
                )

            if not eval_results:
                continue

            source_meta: dict[str, Any] = {
                'source_type': 'documentation',
                'source_organization_name': source_org,
                'evaluator_relationship': 'third_party',
                'additional_details': {'block_path': tbl.block_path},
            }
            if source_url:
                source_meta['source_organization_url'] = source_url
            if submitter_uid:
                source_meta['additional_details']['submitter_id'] = str(submitter_uid)

            rec: dict[str, Any] = {
                'schema_version': ver,
                'evaluation_id': f'{eval_results[0]["evaluation_name"]}/{model_id}/{ts}',
                'retrieved_timestamp': ts,
                'source_metadata': source_meta,
                'eval_library': {'name': 'leagent_eee', 'version': '0.1.0'},
                'model_info': {
                    'name': model_name,
                    'id': model_id,
                    'developer': developer,
                    'additional_details': {
                        'deployment_type': 'unknown',
                        'model_availability': 'unknown',
                    },
                },
                'evaluation_results': eval_results,
            }
            records.append(rec)

    return records


def normalize_extracted_record(
    raw: dict[str, Any],
    *,
    source_url: str = '',
    item_meta: dict[str, Any] | None = None,
    submitter_uid: str | None = None,
    retrieved_timestamp: str | None = None,
    schema_version: str | None = None,
) -> dict[str, Any]:
    """Normalize an LLM-extracted dict into EEE v0.3.0 form without fabricating broken records."""
    rec = copy.deepcopy(raw)
    meta = item_meta or {}
    ts = retrieved_timestamp or str(int(time.time()))
    ver = schema_version or get_schema_version()
    effective_uid = submitter_uid or meta.get('submitter_uid')

    # Never leave top-level submitter_id on the EEE record (EvaluationLog forbids extra keys).
    rec.pop('submitter_id', None)

    # Coerce compact partial LLM output (e.g. {'evaluation_id': 'robolab/m1/2026', 'score': 88.0})
    # only when both model_info and evaluation_results are absent and a finite score is present.
    if 'model_info' not in rec and 'evaluation_results' not in rec and 'score' in rec:
        score_val = _parse_finite_score(rec.pop('score'))
        if score_val is not None:
            eval_id = str(rec.get('evaluation_id') or '').strip()
            parts = [p for p in eval_id.split('/') if p]
            bench_name = (
                str(meta.get('benchmark_name') or '').strip()
                or str(meta.get('title') or '').strip()
                or (parts[0] if parts else 'extracted_benchmark')
            )
            raw_model = (
                str(rec.pop('model_name', '') or '').strip()
                or (parts[1] if len(parts) >= 2 else 'extracted_model')
            )
            developer = _infer_developer(raw_model)
            model_id = raw_model if '/' in raw_model else f'{developer}/{sanitize_filename(raw_model)}'
            lo, hi = _score_bounds(score_val)
            source_data: dict[str, Any] = (
                {
                    'dataset_name': bench_name,
                    'source_type': 'url',
                    'url': [source_url],
                }
                if source_url
                else {'dataset_name': bench_name, 'source_type': 'other'}
            )
            rec.setdefault('schema_version', ver)
            rec.setdefault('retrieved_timestamp', ts)
            rec['evaluation_id'] = eval_id or f'{bench_name}/{model_id}/{ts}'
            rec.setdefault(
                'source_metadata',
                {
                    'source_type': 'documentation',
                    'source_organization_name': _org_from_url(source_url),
                    'evaluator_relationship': 'third_party',
                    'additional_details': {},
                },
            )
            rec.setdefault('eval_library', {'name': 'leagent_eee', 'version': '0.1.0'})
            rec['model_info'] = {
                'name': raw_model,
                'id': model_id,
                'developer': developer,
                'additional_details': {
                    'deployment_type': 'unknown',
                    'model_availability': 'unknown',
                },
            }
            rec['evaluation_results'] = [
                {
                    'evaluation_name': bench_name,
                    'source_data': source_data,
                    'metric_config': {
                        'metric_id': 'score',
                        'metric_name': 'score',
                        'lower_is_better': False,
                        'score_type': 'continuous',
                        'min_score': lo,
                        'max_score': hi,
                    },
                    'score_details': {'score': score_val},
                }
            ]

    if isinstance(rec.get('source_metadata'), dict):
        _inject_submitter_id(rec, str(effective_uid) if effective_uid else None)

    if isinstance(rec.get('model_info'), dict):
        mi = rec['model_info']
        details = mi.get('additional_details')
        if not isinstance(details, dict):
            details = {}
            mi['additional_details'] = details
        details.setdefault('deployment_type', 'unknown')
        details.setdefault('model_availability', 'unknown')

    if isinstance(rec.get('eval_library'), dict):
        rec['eval_library'].setdefault('name', 'leagent_eee')
        rec['eval_library'].setdefault('version', '0.1.0')

    rec.setdefault('schema_version', ver)
    rec.setdefault('retrieved_timestamp', ts)
    return rec


def extract_record_list(parsed: Any) -> list[dict[str, Any]]:
    """Unwrap either a single record dict, ``{"records": [...]}``, or a list of dicts."""
    if isinstance(parsed, dict):
        if isinstance(parsed.get('records'), list):
            return [r for r in parsed['records'] if isinstance(r, dict)]
        return [parsed]
    if isinstance(parsed, list):
        return [r for r in parsed if isinstance(r, dict)]
    return []
