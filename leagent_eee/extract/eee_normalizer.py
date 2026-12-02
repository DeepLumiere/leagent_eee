"""Conversion & normalization of structured and unstructured extractions to EEE v0.3.0."""

from __future__ import annotations

import copy
import math
import re
import time
import uuid
from typing import Any
from urllib.parse import urlparse

from every_eval_ever.helpers.eval_card_registry import Registry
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
                source_data = _build_source_data(bench_name, source_url)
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


_ALLOWED_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        'schema_version',
        'evaluation_id',
        'evaluation_timestamp',
        'retrieved_timestamp',
        'source_metadata',
        'eval_library',
        'model_info',
        'evaluation_results',
        'detailed_evaluation_results',
    }
)
_VALID_SOURCE_TYPES = frozenset({'documentation', 'evaluation_run'})
_VALID_EVAL_RELS = frozenset({'first_party', 'third_party', 'collaborative', 'other'})
_VALID_DEPLOY_TYPES = frozenset({'self_deployed', 'externally_managed', 'unknown'})
_VALID_AVAIL_TYPES = frozenset({'open_weights', 'closed_weights', 'unknown'})


def _stringify_details(obj: Any) -> dict[str, str]:
    if not isinstance(obj, dict):
        return {}
    return {str(k): str(v) for k, v in obj.items() if v is not None}


def _build_source_data(bench_name: str, source_url: str) -> dict[str, Any]:
    if source_url:
        hf_match = re.match(
            r'^https?://huggingface\.co/datasets/([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)',
            source_url.strip(),
            re.IGNORECASE,
        )
        if hf_match:
            return {
                'dataset_name': bench_name,
                'source_type': 'hf_dataset',
                'hf_repo': hf_match.group(1),
            }
        return {
            'dataset_name': bench_name,
            'source_type': 'url',
            'url': [source_url],
        }
    return {'dataset_name': bench_name, 'source_type': 'other'}


def normalize_extracted_record(
    raw: dict[str, Any],
    *,
    source_url: str = '',
    item_meta: dict[str, Any] | None = None,
    submitter_uid: str | None = None,
    retrieved_timestamp: str | None = None,
    schema_version: str | None = None,
) -> dict[str, Any]:
    """Normalize an extracted dict into strict EEE v0.3.0 form without fabricating broken records."""
    rec = copy.deepcopy(raw)
    meta = item_meta or {}
    ts = retrieved_timestamp or str(int(time.time()))
    ver = schema_version or get_schema_version()
    effective_uid = submitter_uid or meta.get('submitter_uid')

    # Never leave top-level extra keys (eval.schema.json has additionalProperties: false).
    rec.pop('submitter_id', None)

    # Coerce compact partial LLM/JSON output (e.g. {'evaluation_id': 'robolab/m1/2026', 'score': 88.0})
    # when both model_info and evaluation_results are absent and a finite score is present.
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
                str(rec.pop('model_name', '') or rec.pop('model', '') or '').strip()
                or (parts[1] if len(parts) >= 2 else 'extracted_model')
            )
            developer = str(rec.pop('developer', '') or '').strip() or _infer_developer(raw_model)
            model_id = raw_model if '/' in raw_model else f'{developer}/{sanitize_filename(raw_model)}'
            lo, hi = _score_bounds(score_val)
            rec.setdefault('schema_version', ver)
            rec.setdefault('retrieved_timestamp', ts)
            rec['evaluation_id'] = eval_id or f'{bench_name}/{model_id}/{ts}'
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
                    'source_data': _build_source_data(bench_name, source_url),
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

    # Strip unknown top-level keys only after compact coercion
    for key in list(rec.keys()):
        if key not in _ALLOWED_TOP_LEVEL_KEYS:
            rec.pop(key, None)

    # source_metadata compliance
    sm = rec.get('source_metadata')
    if not isinstance(sm, dict):
        sm = {}
        rec['source_metadata'] = sm
    if sm.get('source_type') not in _VALID_SOURCE_TYPES:
        sm['source_type'] = 'documentation'
    if not str(sm.get('source_organization_name') or '').strip():
        sm['source_organization_name'] = (
            str(meta.get('source_organization_name') or '').strip()
            or _org_from_url(source_url)
        )
    if sm.get('evaluator_relationship') not in _VALID_EVAL_RELS:
        sm['evaluator_relationship'] = 'third_party'
    sm['additional_details'] = _stringify_details(sm.get('additional_details'))
    if effective_uid:
        _inject_submitter_id(rec, str(effective_uid))

    # eval_library compliance
    el = rec.get('eval_library')
    if not isinstance(el, dict):
        el = {}
        rec['eval_library'] = el
    el['name'] = str(el.get('name') or 'leagent_eee').strip() or 'leagent_eee'
    el['version'] = str(el.get('version') or '0.1.0').strip() or '0.1.0'
    if 'additional_details' in el:
        el['additional_details'] = _stringify_details(el.get('additional_details'))

    # model_info compliance
    if isinstance(rec.get('model_info'), dict):
        mi = rec['model_info']
        m_name = str(mi.get('name') or mi.get('id') or 'extracted_model').strip()
        m_id = str(mi.get('id') or '').strip()
        m_dev = str(mi.get('developer') or '').strip()
        if not m_dev or m_dev.lower() == 'unknown':
            m_dev = _infer_developer(m_name, m_id)
        if not m_id:
            m_id = f'{sanitize_filename(m_dev)}/{sanitize_filename(m_name) or "model"}'
        mi['name'] = m_name
        mi['id'] = m_id
        mi['developer'] = m_dev
        details = _stringify_details(mi.get('additional_details'))
        if details.get('deployment_type') not in _VALID_DEPLOY_TYPES:
            details['deployment_type'] = 'unknown'
        if details.get('model_availability') not in _VALID_AVAIL_TYPES:
            details['model_availability'] = 'unknown'
        mi['additional_details'] = details

    # evaluation_results compliance
    if isinstance(rec.get('evaluation_results'), list):
        default_bench = (
            str(meta.get('benchmark_name') or '').strip()
            or str(meta.get('title') or '').strip()
            or 'extracted_benchmark'
        )
        for er in rec['evaluation_results']:
            if not isinstance(er, dict):
                continue
            eval_name = str(er.get('evaluation_name') or default_bench).strip() or default_bench
            er['evaluation_name'] = eval_name

            sd = er.get('source_data')
            if not isinstance(sd, dict) or sd.get('source_type') not in {'url', 'hf_dataset', 'other'}:
                er['source_data'] = _build_source_data(eval_name, source_url)
            else:
                sd.setdefault('dataset_name', eval_name)
                if sd.get('source_type') == 'url' and not sd.get('url'):
                    if source_url:
                        sd['url'] = [source_url]
                    else:
                        sd['source_type'] = 'other'
                        sd.pop('url', None)

            sc = er.get('score_details')
            if not isinstance(sc, dict):
                sc = {'score': 0.0}
                er['score_details'] = sc
            parsed_score = _parse_finite_score(sc.get('score'))
            if parsed_score is not None:
                sc['score'] = parsed_score
            if 'details' in sc:
                sc['details'] = _stringify_details(sc.get('details'))

            mc = er.get('metric_config')
            if not isinstance(mc, dict):
                mc = {}
                er['metric_config'] = mc
            if not isinstance(mc.get('lower_is_better'), bool):
                mc['lower_is_better'] = False
            mc.setdefault('score_type', 'continuous')
            if mc.get('score_type') == 'continuous':
                s_for_bounds = parsed_score if parsed_score is not None else 0.0
                lo, hi = _score_bounds(s_for_bounds)
                if mc.get('min_score') is None:
                    mc['min_score'] = lo
                if mc.get('max_score') is None:
                    mc['max_score'] = hi

    rec['schema_version'] = ver
    raw_ts = str(rec.get('retrieved_timestamp') or '').strip()
    rec['retrieved_timestamp'] = raw_ts if raw_ts.isdigit() else ts
    if not str(rec.get('evaluation_id') or '').strip():
        bench = default_bench if isinstance(rec.get('evaluation_results'), list) else 'eval'
        if isinstance(rec.get('evaluation_results'), list) and rec['evaluation_results']:
            bench = str(rec['evaluation_results'][0].get('evaluation_name') or bench)
        mid = (
            str(rec['model_info'].get('id'))
            if isinstance(rec.get('model_info'), dict) and rec['model_info'].get('id')
            else 'unknown/model'
        )
        rec['evaluation_id'] = f'{bench}/{mid}/{rec["retrieved_timestamp"]}'
    return rec


def canonicalize_with_entity_registry(
    rec: dict[str, Any],
    *,
    registry: Registry | None = None,
    live: bool = False,
) -> dict[str, Any]:
    """Canonicalize org, benchmark, metric, and harness IDs against eval-entity-registry."""
    reg = registry or Registry(enabled=True, live=live)

    if isinstance(rec.get('model_info'), dict):
        dev = rec['model_info'].get('developer')
        if isinstance(dev, str) and dev.strip():
            org_res = reg.org(dev)
            if org_res.canonical_id:
                rec['model_info']['developer'] = org_res.canonical_id

    if isinstance(rec.get('eval_library'), dict):
        lib_name = rec['eval_library'].get('name')
        if isinstance(lib_name, str) and lib_name.strip():
            h_res = reg.harness(lib_name)
            if h_res.canonical_id:
                rec['eval_library']['name'] = h_res.canonical_id

    if isinstance(rec.get('evaluation_results'), list):
        for er in rec['evaluation_results']:
            if not isinstance(er, dict):
                continue
            b_name = er.get('evaluation_name')
            if isinstance(b_name, str) and b_name.strip():
                b_res = reg.benchmark(b_name)
                if b_res.canonical_id:
                    er['evaluation_name'] = b_res.canonical_id
            mc = er.get('metric_config')
            if isinstance(mc, dict):
                m_key = str(mc.get('metric_id') or mc.get('metric_name') or '').strip()
                if m_key:
                    m_res = reg.metric(m_key)
                    if m_res.canonical_id:
                        mc['metric_id'] = m_res.canonical_id
                    if isinstance(m_res.record, dict):
                        if 'lower_is_better' in m_res.record and mc.get('lower_is_better') is None:
                            mc['lower_is_better'] = bool(m_res.record['lower_is_better'])
                        if m_res.record.get('min_score') is not None and mc.get('min_score') is None:
                            mc['min_score'] = m_res.record['min_score']
                        if m_res.record.get('max_score') is not None and mc.get('max_score') is None:
                            mc['max_score'] = m_res.record['max_score']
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


def structured_json_to_eee_records(
    raw_rows: list[dict[str, Any]],
    *,
    source_url: str = '',
    item_meta: dict[str, Any] | None = None,
    retrieved_timestamp: str | None = None,
    schema_version: str | None = None,
) -> list[dict[str, Any]]:
    """Convert structured JSON/JSONL objects (EEE or flat leaderboard rows) to EEE v0.3.0."""
    if not raw_rows:
        return []
    first = raw_rows[0]
    if 'evaluation_results' in first and 'model_info' in first:
        return [
            normalize_extracted_record(
                row,
                source_url=source_url,
                item_meta=item_meta,
                retrieved_timestamp=retrieved_timestamp,
                schema_version=schema_version,
            )
            for row in raw_rows
        ]
    headers = list(dict.fromkeys(k for row in raw_rows for k in row.keys()))
    from leagent_eee.extract.sheet_walker import ExtractedTable, map_columns_deterministic

    mapping = map_columns_deterministic(headers)
    tbl = ExtractedTable(
        tab_name='JSON',
        block_path='JSON#b0.s0',
        headers=headers,
        rows=raw_rows,
        column_mapping=mapping,
    )
    return tables_to_eee_records(
        [tbl],
        source_url=source_url,
        item_meta=item_meta,
        retrieved_timestamp=retrieved_timestamp,
        schema_version=schema_version,
    )
