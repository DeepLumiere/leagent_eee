"""PDF -> EveryEvalEver (EEE) JSON scraper validated against every_eval_ever/schemas."""

from __future__ import annotations

import io
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from every_eval_ever.schema import get_schema_version
from every_eval_ever.validator.validation_core import validate_aggregate
from leagent_eee.config import LeagentConfig
from leagent_eee.extract.eee_normalizer import (
    extract_record_list,
    normalize_extracted_record,
    stage_path_for_record,
)
from leagent_eee.models.base import ModelBackend
from leagent_eee.models.gemini import GeminiBackend
from leagent_eee.models.harness import RECORD_TEMPLATE
from leagent_eee.state.hf_sync import DatastoreSync

_PLACEHOLDER_RE = re.compile(r'<[a-zA-Z0-9_/-]+>')
_MAX_PDF_PAGES = 40
_MAX_PDF_CHARS = 32_000


@dataclass
class PdfScrapeResult:
    source: str
    pages_read: int
    records: list[dict[str, Any]] = field(default_factory=list)
    valid_files: list[tuple[str, Path]] = field(default_factory=list)
    published_count: int = 0
    validation_reports: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def extract_pdf_text(
    pdf_url_or_path: str,
    *,
    max_pages: int = _MAX_PDF_PAGES,
    max_chars: int = _MAX_PDF_CHARS,
) -> tuple[str, int]:
    """Read text from a local PDF path or remote PDF URL."""
    from pypdf import PdfReader

    target = pdf_url_or_path.strip()
    local_path = Path(target)
    if local_path.exists() and local_path.is_file():
        raw_bytes = local_path.read_bytes()
    else:
        resp = httpx.get(target, follow_redirects=True, timeout=45.0)
        resp.raise_for_status()
        raw_bytes = resp.content

    reader = PdfReader(io.BytesIO(raw_bytes))
    pages = reader.pages[:max_pages]
    chunks: list[str] = []
    for idx, page in enumerate(pages, start=1):
        txt = (page.extract_text() or '').strip()
        if txt:
            chunks.append(f'--- Page {idx} ---\n{txt}')
    combined = '\n\n'.join(chunks)
    if not combined.strip():
        raise ValueError(f'PDF at {target!r} yielded no extractable text.')
    return combined[:max_chars], len(pages)


def _has_placeholder_values(obj: Any) -> bool:
    if isinstance(obj, str):
        return bool(_PLACEHOLDER_RE.search(obj))
    if isinstance(obj, list):
        return any(_has_placeholder_values(v) for v in obj)
    if isinstance(obj, dict):
        return any(_has_placeholder_values(v) for v in obj.values())
    return False


def scrape_pdf_to_eee(
    pdf_url_or_path: str,
    *,
    organization: str = '',
    benchmark_hint: str = '',
    config: LeagentConfig | None = None,
    backend: ModelBackend | None = None,
    publish: bool = False,
) -> PdfScrapeResult:
    """Scrape evaluation results from a PDF into validated EEE v0.3.0 JSON records."""
    cfg = config or LeagentConfig.from_env()
    active_backend = backend or GeminiBackend(cfg)
    schema_ver = get_schema_version()

    try:
        pdf_text, pages_read = extract_pdf_text(pdf_url_or_path)
    except Exception as exc:
        return PdfScrapeResult(
            source=pdf_url_or_path,
            pages_read=0,
            errors=[f'pdf_read_error: {exc}'],
        )

    is_url = bool(re.match(r'^https?://', pdf_url_or_path.strip(), re.IGNORECASE))
    source_url = pdf_url_or_path.strip() if is_url else ''
    ts = str(int(time.time()))

    prompt = (
        'Extract ALL real model evaluation results from the PDF below into EveryEvalEver (EEE) JSON.\n'
        f'Schema version: {schema_ver}\n'
        f'Source URL: {source_url or "local_pdf"}\n'
        f'Organization hint: {organization or "infer from PDF"}\n'
        f'Benchmark hint: {benchmark_hint or "infer each benchmark name from PDF"}\n\n'
        'STRICT RULES:\n'
        '1. Return ONLY a JSON object {"records": [ ... ]} with ONE record per evaluated model '
        '(or per model+evaluation_id), containing an array of evaluation_results for all benchmarks/metrics reported for that model.\n'
        '2. NEVER use placeholder strings like "<model_name>", "<benchmark>", "extracted_model", or dummy 0.0 scores. '
        'Only include models and numeric scores explicitly stated in the PDF.\n'
        '3. Set source_metadata.source_type="documentation", source_metadata.evaluator_relationship="first_party" '
        '(if the PDF is by the model developer) or "third_party" otherwise, and real source_organization_name.\n'
        '4. Set model_info.name, model_info.id (e.g. "google/gemini-4-neon"), model_info.developer, '
        'and model_info.additional_details.{deployment_type, model_availability}.\n'
        '5. For each item in evaluation_results: set real evaluation_name, source_data, metric_config '
        '(with accurate metric_id, metric_name, metric_kind, metric_unit, lower_is_better, score_type="continuous", min_score, max_score), '
        'and score_details.score (as a number, matching the scale of min_score..max_score).\n\n'
        'Reference structure (replace every field with real values from the PDF):\n'
        f'{json.dumps(RECORD_TEMPLATE, indent=2)}\n\n'
        'PDF CONTENT:\n'
        f'{pdf_text}'
    )

    try:
        resp = active_backend.generate(
            prompt,
            system='You are a precision scientific data extractor for EveryEvalEver. Output valid JSON only, with zero fabricated or placeholder values.',
            json_schema={'type': 'object'},
        )
    except Exception as exc:
        return PdfScrapeResult(
            source=pdf_url_or_path,
            pages_read=pages_read,
            errors=[f'ai_error: {exc}'],
        )

    if resp.parsed is None:
        return PdfScrapeResult(
            source=pdf_url_or_path,
            pages_read=pages_read,
            errors=[f'ai_non_json: {resp.text[:300]}'],
        )

    raw_records = extract_record_list(resp.parsed)
    if not raw_records:
        return PdfScrapeResult(
            source=pdf_url_or_path,
            pages_read=pages_read,
            errors=['ai_empty_records: model returned 0 records'],
        )

    datastore = DatastoreSync(cfg)
    result = PdfScrapeResult(source=pdf_url_or_path, pages_read=pages_read)
    staged_pairs: list[tuple[str, Path, dict[str, Any]]] = []

    for idx, raw_rec in enumerate(raw_records):
        rec = normalize_extracted_record(
            raw_rec,
            source_url=source_url,
            item_meta={
                'source_organization_name': organization,
                'benchmark_name': benchmark_hint,
            },
            retrieved_timestamp=ts,
            schema_version=schema_ver,
        )
        if _has_placeholder_values(rec):
            result.errors.append(f'record[{idx}]: rejected because it still contained <...> placeholders')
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
            registry_check=False,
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
