"""Structured-first source probing, Google Sheets/CSV URL resolution, and link hunting."""

from __future__ import annotations

import io
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qs, urljoin, urlparse

import httpx

_GSHEET_RE = re.compile(
    r'^https?://docs\.google\.com/spreadsheets/d/([a-zA-Z0-9_-]+)',
    re.IGNORECASE,
)
_HREF_RE = re.compile(r'href=["\']([^"\'#]+)["\']', re.IGNORECASE)
_PLAIN_URL_RE = re.compile(r'https?://[^\s"\'<>()]+', re.IGNORECASE)
_HF_DATASET_RE = re.compile(
    r'https?://huggingface\.co/datasets/([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)',
    re.IGNORECASE,
)
_GITHUB_BLOB_RE = re.compile(
    r'^https?://github\.com/([^/]+)/([^/]+)/blob/([^/]+)/(.*)$',
    re.IGNORECASE,
)

_STRUCTURED_EXTS = ('.csv', '.tsv', '.json', '.jsonl')


@dataclass
class ProbedSource:
    """Result of probing a URL or sheet for structured data before AI scraping."""

    original_url: str
    resolved_url: str
    kind: str  # csv | tsv | json | jsonl | hf_dataset | pdf | html | text
    content: str
    discovered_structured_urls: list[str] = field(default_factory=list)
    used_structured_redirect: bool = False


def resolve_google_sheet_csv_url(url: str) -> str | None:
    """Convert a Google Sheets URL to its direct CSV export URL if applicable."""
    match = _GSHEET_RE.match(url.strip())
    if not match:
        return None
    sheet_id = match.group(1)
    parsed = urlparse(url.strip())
    qs = parse_qs(parsed.query)
    gid = qs.get('gid', [None])[0]
    if not gid and parsed.fragment:
        frag_qs = parse_qs(parsed.fragment)
        gid = frag_qs.get('gid', [None])[0]
    export_url = f'https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv'
    if gid:
        export_url += f'&gid={gid}'
    return export_url


def normalize_github_raw_url(url: str) -> str:
    """Convert a GitHub ``/blob/`` URL to ``raw.githubusercontent.com``."""
    match = _GITHUB_BLOB_RE.match(url.strip())
    if not match:
        return url
    owner, repo, branch, path = match.groups()
    return f'https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{path}'


def find_structured_links_in_text(text: str, base_url: str) -> list[str]:
    """Scan HTML/text for links to structured data (CSV/JSON/Sheets/HF datasets)."""
    candidates: list[str] = []
    for m in _HREF_RE.findall(text):
        candidates.append(urljoin(base_url, m.strip()))
    for m in _PLAIN_URL_RE.findall(text):
        candidates.append(m.rstrip('.,;:)'))

    seen: set[str] = set()
    structured: list[str] = []
    for raw in candidates:
        lower = raw.lower().split('?', 1)[0]
        is_struct = (
            lower.endswith(_STRUCTURED_EXTS)
            or bool(_GSHEET_RE.match(raw))
            or bool(_HF_DATASET_RE.match(raw))
        )
        if is_struct and raw not in seen:
            seen.add(raw)
            structured.append(raw)
    return structured


def _default_http_get(url: str) -> tuple[str, bytes, str]:
    resp = httpx.get(url, follow_redirects=True, timeout=30.0)
    resp.raise_for_status()
    return (
        resp.headers.get('content-type', '').lower(),
        resp.content,
        str(resp.url),
    )


def _strip_html(raw_html: str) -> str:
    text = re.sub(
        r'<script[^>]*>.*?</script>', ' ', raw_html, flags=re.DOTALL | re.IGNORECASE
    )
    text = re.sub(
        r'<style[^>]*>.*?</style>', ' ', text, flags=re.DOTALL | re.IGNORECASE
    )
    text = re.sub(r'<[^>]+>', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


def _detect_kind(url: str, content_type: str, text: str) -> str:
    path_lower = url.lower().split('?', 1)[0]
    if 'pdf' in content_type or path_lower.endswith('.pdf'):
        return 'pdf'
    if path_lower.endswith('.csv') or 'text/csv' in content_type or _GSHEET_RE.match(url):
        return 'csv'
    if path_lower.endswith('.tsv') or 'tab-separated-values' in content_type:
        return 'tsv'
    if path_lower.endswith('.jsonl'):
        return 'jsonl'
    if path_lower.endswith('.json') or 'application/json' in content_type:
        return 'json'
    if _HF_DATASET_RE.match(url):
        return 'hf_dataset'
    if '<html' in text[:500].lower() or 'text/html' in content_type:
        return 'html'
    return 'text'


def probe_source_url(
    url: str,
    *,
    fetcher: Callable[[str], str] | None = None,
    follow_structured_links: bool = True,
) -> ProbedSource:
    """Fetch a URL, resolving Google Sheets / GitHub raw / linked structured data first."""
    target = url.strip()
    gsheet_csv = resolve_google_sheet_csv_url(target)
    if gsheet_csv:
        target = gsheet_csv
    else:
        target = normalize_github_raw_url(target)

    if fetcher is not None:
        raw_text = fetcher(target)
        kind = _detect_kind(target, '', raw_text)
        discovered = (
            find_structured_links_in_text(raw_text, target)
            if kind in {'html', 'text'}
            else []
        )
        if follow_structured_links and kind in {'html', 'text'} and discovered:
            for s_url in discovered:
                s_target = resolve_google_sheet_csv_url(s_url) or normalize_github_raw_url(s_url)
                if s_target.lower().split('?', 1)[0].endswith(_STRUCTURED_EXTS) or _GSHEET_RE.match(s_url):
                    try:
                        s_text = fetcher(s_target)
                        s_kind = _detect_kind(s_target, '', s_text)
                        if s_kind in {'csv', 'tsv', 'json', 'jsonl'}:
                            return ProbedSource(
                                original_url=url,
                                resolved_url=s_target,
                                kind=s_kind,
                                content=s_text,
                                discovered_structured_urls=discovered,
                                used_structured_redirect=True,
                            )
                    except Exception:
                        continue
        cleaned = _strip_html(raw_text) if kind == 'html' else raw_text
        return ProbedSource(
            original_url=url,
            resolved_url=target,
            kind=kind,
            content=cleaned,
            discovered_structured_urls=discovered,
        )

    content_type, raw_bytes, final_url = _default_http_get(target)
    raw_text = raw_bytes.decode('utf-8', errors='replace')
    kind = _detect_kind(final_url, content_type, raw_text)

    if kind == 'pdf':
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or '' for page in reader.pages[:25]]
        extracted = '\n\n'.join(p for p in pages if p.strip())
        discovered = find_structured_links_in_text(extracted, final_url)
        return ProbedSource(
            original_url=url,
            resolved_url=final_url,
            kind='pdf',
            content=extracted,
            discovered_structured_urls=discovered,
        )

    discovered = (
        find_structured_links_in_text(raw_text, final_url)
        if kind in {'html', 'text'}
        else []
    )
    if follow_structured_links and kind in {'html', 'text'} and discovered:
        for s_url in discovered:
            s_target = resolve_google_sheet_csv_url(s_url) or normalize_github_raw_url(s_url)
            if s_target.lower().split('?', 1)[0].endswith(_STRUCTURED_EXTS) or _GSHEET_RE.match(s_url):
                try:
                    s_ct, s_bytes, s_final = _default_http_get(s_target)
                    s_text = s_bytes.decode('utf-8', errors='replace')
                    s_kind = _detect_kind(s_final, s_ct, s_text)
                    if s_kind in {'csv', 'tsv', 'json', 'jsonl'}:
                        return ProbedSource(
                            original_url=url,
                            resolved_url=s_final,
                            kind=s_kind,
                            content=s_text,
                            discovered_structured_urls=discovered,
                            used_structured_redirect=True,
                        )
                except Exception:
                    continue

    cleaned = _strip_html(raw_text) if kind == 'html' else raw_text
    return ProbedSource(
        original_url=url,
        resolved_url=final_url,
        kind=kind,
        content=cleaned,
        discovered_structured_urls=discovered,
    )


def parse_structured_json_records(text: str) -> list[dict[str, Any]]:
    """Parse JSON or JSONL text into a list of raw dicts."""
    stripped = text.strip()
    if not stripped:
        return []
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            if isinstance(parsed.get('records'), list):
                return [r for r in parsed['records'] if isinstance(r, dict)]
            if isinstance(parsed.get('results'), list):
                return [r for r in parsed['results'] if isinstance(r, dict)]
            return [parsed]
        if isinstance(parsed, list):
            return [r for r in parsed if isinstance(r, dict)]
    except json.JSONDecodeError:
        rows: list[dict[str, Any]] = []
        for line in stripped.splitlines():
            line_s = line.strip()
            if not line_s:
                continue
            try:
                obj = json.loads(line_s)
                if isinstance(obj, dict):
                    rows.append(obj)
            except json.JSONDecodeError:
                continue
        return rows
    return []
