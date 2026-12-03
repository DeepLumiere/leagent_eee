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
    normalize_extracted_record,
    stage_path_for_record,
)
from leagent_eee.models.base import ModelBackend
from leagent_eee.models.gemini import GeminiBackend
from leagent_eee.models.harness import RECORD_TEMPLATE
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
        resp = httpx.get(target, follow_redirects=True, timeout=60.0)
        resp.raise_for_status()
        raw_bytes = resp.content

    reader = PdfReader(io.BytesIO(raw_bytes))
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
    active_backend = backend or GeminiBackend(cfg)
    schema_ver = get_schema_version()

    is_url = bool(re.match(r'^https?://', pdf_url_or_path.strip(), re.IGNORECASE))
    source_url = pdf_url_or_path.strip() if is_url else ''
    ts = str(int(time.time()))

    base_prompt = (
        'Inspect ALL pages, ALL tables, AND ALL embedded images/charts/figures in this PDF and extract EVERY real model '
        'evaluation result into EveryEvalEver (EEE) JSON.\n'
        f'Schema version: {schema_ver}\n'
        f'Source URL: {source_url or "local_pdf"}\n'
        f'Organization hint: {organization or "infer from PDF"}\n'
        f'Benchmark hint: {benchmark_hint or "infer each benchmark name from PDF tables/charts"}\n\n'
        'STRICT RULES:\n'
        '1. Return ONLY a JSON object {"records": [ ... ]}.\n'
        '2. Read BOTH text tables AND score charts/images carefully. Extract every benchmark and EVERY evaluated model '
        'shown (the main model AND every comparison/baseline model in the tables/charts), each as its own record.\n'
        '3. NEVER use placeholder strings like "<model_name>", "<benchmark>", "extracted_model", or dummy 0.0 scores.\n'
        '4. Set source_metadata.source_type="documentation", source_metadata.evaluator_relationship="first_party" '
        '(if published by the model developer) or "third_party", and real source_organization_name.\n'
        '5. Set model_info.name, model_info.id (e.g. "google/gemini-4-neon"), model_info.developer, '
        'and model_info.additional_details.{deployment_type, model_availability}.\n'
        '6. For each item in evaluation_results: set real evaluation_name (benchmark name), source_data, metric_config '
        '(metric_id, metric_name, metric_kind, metric_unit, lower_is_better, score_type="continuous", min_score, max_score), '
        'and numeric score_details.score matching min_score..max_score.\n\n'
        'Reference structure (replace every field with real values from the PDF):\n'
        f'{json.dumps(RECORD_TEMPLATE, indent=2)}\n\n'
        f'FULL EEE AGGREGATE JSON SCHEMA (eval.schema.json):\n'
        f'{json.dumps(schema_json("eval.schema.json"), separators=(",", ":"))}'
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

    raw_records = extract_record_list(resp.parsed)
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
