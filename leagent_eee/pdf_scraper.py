"""PDF -> EveryEvalEver (EEE) JSON scraper using native multimodal PDF reading & per-benchmark paths."""

from __future__ import annotations

import copy
import io
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from every_eval_ever.helpers.eval_card_registry import Registry
from every_eval_ever.schema import get_schema_version, schema_json
from every_eval_ever.validator.validation_core import validate_aggregate
from leagent_eee.config import LeagentConfig
from leagent_eee.extract.eee_normalizer import (
    canonicalize_with_entity_registry,
    extract_record_list,
    is_placeholder_model_name,
    normalize_extracted_record,
    resolve_evaluator_relationship,
    stage_path_for_record,
)
from leagent_eee.models import get_backend
from leagent_eee.models.base import ModelBackend
from leagent_eee.models.gemini import GeminiBackend
from leagent_eee.registry.overlay import RegistryOverlay
from leagent_eee.state.hf_sync import DatastoreSync, StateStore

_PLACEHOLDER_RE = re.compile(r'<[a-zA-Z0-9_/-]+>')
_MAX_PDF_PAGES = 80
_MAX_PDF_CHARS = 80_000


@dataclass
class PdfScrapeResult:
    source: str
    pages_read: int
    records: list[dict[str, Any]] = field(default_factory=list)
    valid_files: list[tuple[str, Path]] = field(default_factory=list)
    published_count: int = 0
    validation_reports: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def read_pdf_bytes(pdf_url_or_path: str) -> tuple[bytes, int]:
    """Fetch or read raw PDF bytes and return ``(pdf_bytes, total_pages)``."""
    from pypdf import PdfReader

    target = pdf_url_or_path.strip()
    local_path = Path(target)
    if local_path.exists() and local_path.is_file():
        raw_bytes = local_path.read_bytes()
    else:
        headers = {
            'User-Agent': (
                'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                'AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36'
            ),
            'Accept': 'application/pdf,*/*;q=0.8',
        }
        last_exc: Exception | None = None
        raw_bytes = b''
        for attempt in range(2):
            try:
                resp = httpx.get(target, headers=headers, follow_redirects=True, timeout=60.0)
                resp.raise_for_status()
                raw_bytes = resp.content
                # Validate PDF can actually be parsed before returning (catches truncated streams)
                reader = PdfReader(io.BytesIO(raw_bytes), strict=False)
                return raw_bytes, len(reader.pages)
            except Exception as exc:
                last_exc = exc
                if attempt == 0:
                    time.sleep(1.0)
        raise RuntimeError(f'Failed to read PDF from {target}: {last_exc}') from last_exc

    reader = PdfReader(io.BytesIO(raw_bytes), strict=False)
    return raw_bytes, len(reader.pages)


def extract_pdf_text(
    pdf_url_or_path: str,
    *,
    max_pages: int = _MAX_PDF_PAGES,
    max_chars: int = _MAX_PDF_CHARS,
) -> tuple[str, int]:
    """Read text from a local PDF path or remote PDF URL."""
    from pypdf import PdfReader

    raw_bytes, _ = read_pdf_bytes(pdf_url_or_path)
    reader = PdfReader(io.BytesIO(raw_bytes))
    pages = reader.pages[:max_pages]
    chunks: list[str] = []
    for idx, page in enumerate(pages, start=1):
        txt = (page.extract_text() or '').strip()
        if txt:
            chunks.append(f'--- Page {idx} ---\n{txt}')
    combined = '\n\n'.join(chunks)
    if not combined.strip():
        raise ValueError(f'PDF at {pdf_url_or_path!r} yielded no extractable text.')
    return combined[:max_chars], len(pages)


def _has_placeholder_values(obj: Any) -> bool:
    if isinstance(obj, str):
        return bool(_PLACEHOLDER_RE.search(obj))
    if isinstance(obj, list):
        return any(_has_placeholder_values(v) for v in obj)
    if isinstance(obj, dict):
        return any(_has_placeholder_values(v) for v in obj.values())
    return False


def split_record_by_benchmark(rec: dict[str, Any]) -> list[dict[str, Any]]:
    """Split a multi-benchmark record so each benchmark lands under ``data/<benchmark>/<org>/<model>/``."""
    results = rec.get('evaluation_results')
    if not isinstance(results, list) or len(results) <= 1:
        return [rec]

    grouped: dict[str, list[dict[str, Any]]] = {}
    for er in results:
        if not isinstance(er, dict):
            continue
        bname = str(er.get('evaluation_name') or 'benchmark').strip() or 'benchmark'
        grouped.setdefault(bname, []).append(er)

    if len(grouped) <= 1:
        return [rec]

    mid = ''
    if isinstance(rec.get('model_info'), dict):
        mid = str(rec['model_info'].get('id') or '').strip()
    ts = str(rec.get('retrieved_timestamp') or '').strip()

    out: list[dict[str, Any]] = []
    for bname, group_results in grouped.items():
        sub = copy.deepcopy(rec)
        sub['evaluation_results'] = group_results
        if mid and ts:
            sub['evaluation_id'] = f'{bname}/{mid}/{ts}'
        out.append(sub)
    return out


def _expand_compact_extraction(
    parsed: Any,
    *,
    organization: str,
    benchmark_hint: str,
    source_url: str,
    schema_ver: str,
    ts: str,
) -> list[dict[str, Any]]:
    """Expand compact ``{"benchmark": ..., "rows": [...]}`` into EEE-like dicts, or pass through ``records``."""
    if not isinstance(parsed, dict) or not isinstance(parsed.get('rows'), list):
        return extract_record_list(parsed)

    bmeta = parsed.get('benchmark') if isinstance(parsed.get('benchmark'), dict) else {}
    default_eval_name = str(
        bmeta.get('evaluation_name') or benchmark_hint or 'extracted_benchmark'
    ).strip()
    org_name = str(bmeta.get('source_organization_name') or organization or '').strip()
    eval_rel = str(bmeta.get('evaluator_relationship') or 'third_party').strip()
    if eval_rel not in {'first_party', 'third_party', 'collaborative', 'other'}:
        eval_rel = 'third_party'
    metric_configs = bmeta.get('metric_configs') if isinstance(bmeta.get('metric_configs'), dict) else {}
    desc = str(bmeta.get('description') or '').strip()

    # Group-level scale reconciliation across all rows per (benchmark, metric_key)
    group_values: dict[tuple[str, str], list[float]] = {}
    for row in parsed['rows']:
        if not isinstance(row, dict):
            continue
        row_bench = str(row.get('benchmark') or default_eval_name).strip() or default_eval_name
        s_map = row.get('scores') if isinstance(row.get('scores'), dict) else (
            {str(row.get('metric') or 'score').strip() or 'score': row['score']}
            if row.get('score') is not None
            else {}
        )
        for mk, rv in s_map.items():
            if rv is None or isinstance(rv, bool):
                continue
            try:
                nv = float(rv)
            except (TypeError, ValueError):
                continue
            group_values.setdefault((row_bench, str(mk)), []).append(nv)

    group_bounds: dict[tuple[str, str], tuple[float | str, float | str, str]] = {}
    for gk, vals in group_values.items():
        vmin, vmax = min(vals), max(vals)
        if vmin < 0.0:
            group_bounds[gk] = ('-Infinity', 'Infinity', 'score')
        elif vmax > 100.0:
            group_bounds[gk] = (0.0, 'Infinity', 'score')
        elif vmax > 1.0:
            group_bounds[gk] = (0.0, 100.0, 'percent')
        else:
            group_bounds[gk] = (0.0, 1.0, 'proportion')

    out: list[dict[str, Any]] = []
    for row in parsed['rows']:
        if not isinstance(row, dict):
            continue
        model_name = str(row.get('model') or row.get('model_name') or '').strip()
        if not model_name or is_placeholder_model_name(model_name):
            continue
        dev = str(row.get('developer') or '').strip()
        row_rel = resolve_evaluator_relationship(
            org_name,
            dev,
            explicit_rel=str(row.get('evaluator_relationship') or eval_rel).strip(),
        )
        harness = str(row.get('harness') or '').strip()
        effort = str(row.get('effort') or row.get('setting') or '').strip()
        row_bench = str(row.get('benchmark') or default_eval_name).strip() or default_eval_name

        scores_map: dict[str, Any] = {}
        if isinstance(row.get('scores'), dict):
            scores_map = dict(row['scores'])
        elif row.get('score') is not None:
            m_label = str(row.get('metric') or 'score').strip() or 'score'
            scores_map = {m_label: row['score']}

        eval_results: list[dict[str, Any]] = []
        for metric_key, raw_val in scores_map.items():
            if raw_val is None or isinstance(raw_val, bool):
                continue
            try:
                num_val = float(raw_val)
            except (TypeError, ValueError):
                continue
            mc_src = metric_configs.get(metric_key) if isinstance(metric_configs.get(metric_key), dict) else {}
            g_min, g_max, g_unit = group_bounds.get(
                (row_bench, str(metric_key)),
                (0.0, 100.0 if num_val > 1.0 else 1.0, 'percent' if num_val > 1.0 else 'proportion'),
            )
            mc = {
                'evaluation_description': str(mc_src.get('evaluation_description') or desc or f'{row_bench} {metric_key}'),
                'metric_id': str(mc_src.get('metric_id') or re.sub(r'[^a-z0-9_]+', '_', metric_key.lower()).strip('_') or 'score'),
                'metric_name': str(mc_src.get('metric_name') or metric_key),
                'metric_kind': str(mc_src.get('metric_kind') or 'accuracy'),
                'metric_unit': str(mc_src.get('metric_unit') or g_unit),
                'lower_is_better': bool(mc_src.get('lower_is_better', False)),
                'score_type': (
                    str(mc_src.get('score_type')).strip().lower()
                    if str(mc_src.get('score_type') or '').strip().lower() in {'binary', 'continuous', 'levels'}
                    else 'continuous'
                ),
                'min_score': mc_src.get('min_score', g_min),
                'max_score': mc_src.get('max_score', g_max),
            }
            er_item: dict[str, Any] = {
                'evaluation_name': row_bench,
                'source_data': {
                    'dataset_name': row_bench,
                    'source_type': 'url' if source_url else 'private',
                    **({'url': [source_url]} if source_url else {}),
                    'additional_details': {'subset': str(metric_key)},
                },
                'metric_config': mc,
                'score_details': {'score': num_val},
            }
            gen_details: dict[str, str] = {}
            if effort:
                gen_details['reasoning_effort'] = effort
            if harness:
                gen_details['harness'] = harness
            if gen_details:
                er_item['generation_config'] = {'additional_details': gen_details}
            eval_results.append(er_item)

        if not eval_results:
            continue

        rec: dict[str, Any] = {
            'schema_version': schema_ver,
            'retrieved_timestamp': ts,
            'source_metadata': {
                'source_name': row_bench,
                'source_type': 'documentation',
                'source_organization_name': org_name or 'unspecified',
                'evaluator_relationship': row_rel,
                'additional_details': {
                    **({'benchmark_description': desc} if desc else {}),
                    **({'source_url': source_url} if source_url else {}),
                },
            },
            'eval_library': {
                'name': harness or 'unknown',
                'version': 'unknown',
            },
            'model_info': {
                'name': model_name,
                'developer': dev,
            },
            'evaluation_results': eval_results,
        }
        out.append(rec)
    return out


def scrape_pdf_to_eee(
    pdf_url_or_path: str,
    *,
    organization: str = '',
    benchmark_hint: str = '',
    config: LeagentConfig | None = None,
    backend: ModelBackend | None = None,
    publish: bool = False,
) -> PdfScrapeResult:
    """Scrape evaluation results from a PDF (native multimodal PDF preferred) into EEE JSON."""
    cfg = config or LeagentConfig.from_env()
    active_backend = backend or (
        GeminiBackend(cfg)
        if cfg.model_backend.strip().lower() == 'gemini'
        else get_backend(cfg.model_backend, cfg)
    )
    schema_ver = get_schema_version()

    is_url = bool(re.match(r'^https?://', pdf_url_or_path.strip(), re.IGNORECASE))
    source_url = pdf_url_or_path.strip() if is_url else ''
    ts = str(int(time.time()))

    base_prompt = (
        'Inspect ALL pages, ALL tables, AND ALL embedded images/charts/figures in this PDF and extract EVERY evaluated '
        'model/system row and EVERY metric column.\n'
        f'Source URL: {source_url or "local_pdf"}\n'
        f'Organization hint: {organization or "infer from PDF"}\n'
        f'Benchmark hint: {benchmark_hint or "infer each benchmark name from PDF tables/charts"}\n\n'
        'STRICT RULES:\n'
        '1. Return ONLY a compact JSON object with two keys: "benchmark" and "rows" (do NOT repeat schema boilerplate per row).\n'
        '2. In "rows", include EVERY evaluated model/system in the tables/charts (e.g. all 19+ rows, not just the top 1), '
        'with "model", "developer" (the actual creator org of that specific model, e.g. "openai", "anthropic", "google", "meta-llama", "Qwen", "deepseek-ai", "xai", "zai", "moonshotai", "minimax", "ByteDance", or "" if unknown — NEVER copy the paper authors\' organization onto third-party models), '
        'optional "harness", "effort", and "evaluator_relationship" ("first_party" ONLY if the evaluating organization created that model, else "third_party"), and "scores" mapping every table column/metric name to its numeric score.\n'
        '3. Resolve relative labels like "Ours", "Our method", or "Proposed" to the paper\'s actual named model/method. NEVER output "Ours", "Proposed", "Baseline", "Human", "Average", placeholder strings, or dummy 0.0 scores. Omit unnamed ablation, non-numeric, or summary/mean rows.\n'
        '4. In "benchmark", set "evaluation_name", "source_organization_name", "evaluator_relationship" ("first_party" or "third_party"), '
        '"description", and "metric_configs" keyed by each metric name in "scores" with {metric_id, metric_name, metric_kind, metric_unit, lower_is_better, score_type, min_score, max_score}.\n'
        '5. If the PDF is just releasing/pitching a product, tool, SDK, framework, or dataset without quantitative AI model evaluation tables on named benchmarks (a genuine model card/paper with real benchmark tables IS valid), '
        'do NOT fabricate scores — return {"rejected_reason": "<product_pitch|raw_dataset_no_scores|not_an_eval>: <brief reason>", "benchmark": {}, "rows": []}.\n'
        f'Schema version target: {schema_ver}.\n'
    )
    sys_msg = (
        'You are a precision scientific data extractor for EveryEvalEver. '
        'Read all tables in the PDF carefully and output valid JSON only, with zero fabricated or placeholder values.'
    )

    pages_read = 0
    resp = None
    use_native_pdf = (
        isinstance(active_backend, GeminiBackend)
        and active_backend._client is None
        and not hasattr(extract_pdf_text, 'mock_calls')
    )

    if use_native_pdf:
        try:
            pdf_bytes, pages_read = read_pdf_bytes(pdf_url_or_path)
            resp = active_backend.generate_from_pdf_bytes(
                pdf_bytes,
                base_prompt,
                system=sys_msg,
                json_schema={'type': 'object'},
            )
        except Exception as exc:
            return PdfScrapeResult(
                source=pdf_url_or_path,
                pages_read=pages_read,
                errors=[f'native_pdf_error: {exc}'],
            )
    else:
        try:
            pdf_text, pages_read = extract_pdf_text(pdf_url_or_path)
            resp = active_backend.generate(
                f'{base_prompt}\n\nPDF CONTENT:\n{pdf_text}',
                system=sys_msg,
                json_schema={'type': 'object'},
            )
        except Exception as exc:
            return PdfScrapeResult(
                source=pdf_url_or_path,
                pages_read=pages_read,
                errors=[f'pdf_extract_error: {exc}'],
            )

    if resp is None or resp.parsed is None:
        raw_preview = resp.text[:300] if resp is not None else ''
        return PdfScrapeResult(
            source=pdf_url_or_path,
            pages_read=pages_read,
            errors=[f'ai_non_json: {raw_preview}'],
        )

    if isinstance(resp.parsed, dict) and resp.parsed.get('rejected_reason'):
        rej = str(resp.parsed.get('rejected_reason') or '').strip()
        return PdfScrapeResult(
            source=pdf_url_or_path,
            pages_read=pages_read,
            errors=[f'rejected_non_eval: {rej}'],
        )

    raw_records = _expand_compact_extraction(
        resp.parsed,
        organization=organization,
        benchmark_hint=benchmark_hint,
        source_url=source_url,
        schema_ver=schema_ver,
        ts=ts,
    )
    if not raw_records:
        return PdfScrapeResult(
            source=pdf_url_or_path,
            pages_read=pages_read,
            errors=['ai_empty_records: model returned 0 records'],
        )

    datastore = DatastoreSync(cfg)
    store = StateStore(cfg)
    store.init_repo_layout()
    overlay = RegistryOverlay(store)
    entity_registry = Registry(enabled=True, live=not cfg.dry_run)
    result = PdfScrapeResult(source=pdf_url_or_path, pages_read=pages_read)
    staged_pairs: list[tuple[str, Path, dict[str, Any]]] = []

    for idx, raw_rec in enumerate(raw_records):
        norm = normalize_extracted_record(
            raw_rec,
            source_url=source_url,
            item_meta={
                'source_organization_name': organization,
                'benchmark_name': benchmark_hint,
            },
            retrieved_timestamp=ts,
            schema_version=schema_ver,
        )
        canonicalize_with_entity_registry(norm, registry=entity_registry)
        for rec in split_record_by_benchmark(norm):
            if _has_placeholder_values(rec):
                result.errors.append(
                    f'record[{idx}]: rejected because it still contained <...> placeholders'
                )
                continue

            rel_path, path_err = stage_path_for_record(
                rec,
                default_collection=benchmark_hint or 'pdf_extraction',
            )
            if path_err:
                result.errors.append(f'record[{idx}] path_error: {path_err}')
                continue

            local_path = datastore.stage_record(rel_path, rec)
            staged_pairs.append((rel_path, local_path, rec))

    available_files = frozenset(rel for rel, _, _ in staged_pairs)
    for rel_path, local_path, rec in staged_pairs:
        report = validate_aggregate(
            local_path,
            repo_path=rel_path,
            available_files=available_files,
            run_semantic_checks=True,
            registry_check=True,
            registry_overlay=overlay,
            stage_unknown_registry=True,
        )
        result.validation_reports.append(
            {
                'repo_path': rel_path,
                'valid': report.valid,
                'errors': report.errors,
                'warnings': report.warnings,
            }
        )
        if report.valid:
            result.records.append(rec)
            result.valid_files.append((rel_path, local_path))
        else:
            result.errors.append(f'validation_failed[{rel_path}]: {report.errors[:3]}')

    if publish and result.valid_files and not cfg.dry_run:
        try:
            result.published_count = datastore.publish_records(
                result.valid_files,
                commit_message=f'PDF extraction ({Path(pdf_url_or_path).name}): {len(result.valid_files)} record(s)',
            )
        except Exception as exc:
            result.errors.append(f'hf_publish_error: {exc}')

    return result
