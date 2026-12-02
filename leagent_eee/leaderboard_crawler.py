"""Multi-page leaderboard & API endpoint discovery for adapter building."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx

_SCRIPT_JSON_RE = re.compile(
    r'<script[^>]+(?:id=["\']__NEXT_DATA__["\']|type=["\']application/json["\'])[^>]*>(.*?)</script>',
    re.DOTALL | re.IGNORECASE,
)
_HREF_RE = re.compile(r'href=["\']([^"\'#]+)["\']', re.IGNORECASE)
_API_URL_RE = re.compile(
    r'["\']((?:https?://[^"\'\s]+|/[a-zA-Z0-9_./-]+)(?:\.json|\.csv|\.tsv|/api/[a-zA-Z0-9_./?=&-]+))["\']',
    re.IGNORECASE,
)
_PAGINATION_RE = re.compile(r'(?:[?&](?:page|p|offset|cursor)=|/page/\d+)', re.IGNORECASE)
_STYLE_SCRIPT_RE = re.compile(r'<(?:style|script)[^>]*>.*?</(?:style|script)>', re.DOTALL | re.IGNORECASE)
_STRUCTURED_EXTS = ('.csv', '.tsv', '.json', '.jsonl')


class _HtmlTableParser(HTMLParser):
    """Lightweight stdlib HTML table + div-leaderboard row extractor."""

    def __init__(self) -> None:
        super().__init__()
        self.tables: list[list[list[str]]] = []
        self._in_table = False
        self._in_row = False
        self._in_cell = False
        self._cur_table: list[list[str]] = []
        self._cur_row: list[str] = []
        self._cur_cell: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == 'table':
            self._in_table = True
            self._cur_table = []
        elif t == 'tr' and self._in_table:
            self._in_row = True
            self._cur_row = []
        elif t in {'td', 'th'} and self._in_row:
            self._in_cell = True
            self._cur_cell = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {'td', 'th'} and self._in_cell:
            self._in_cell = False
            self._cur_row.append(' '.join(''.join(self._cur_cell).split()))
        elif t == 'tr' and self._in_row:
            self._in_row = False
            if any(c for c in self._cur_row):
                self._cur_table.append(self._cur_row)
        elif t == 'table' and self._in_table:
            self._in_table = False
            if len(self._cur_table) >= 2:
                self.tables.append(self._cur_table)

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cur_cell.append(data)


def _extract_div_leaderboard_rows(html: str) -> list[str]:
    """Extract compact text/attr summaries for div-based leaderboard rows (Webflow/ARIA/etc.)."""
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        return []

    soup = BeautifulSoup(html, 'html.parser')
    for tag in soup(['style', 'script', 'svg', 'noscript']):
        tag.decompose()

    candidates = soup.select('[data-leaderboard-row], [role="listitem"], [role="row"], .w-dyn-item')
    rows: list[str] = []
    seen: set[str] = set()
    for el in candidates:
        # Skip nav/menu listitems that don't contain numeric scores
        text = ' | '.join(s.strip() for s in el.stripped_strings if s.strip())
        if not text or not re.search(r'\d+(?:\.\d+)?', text):
            continue
        extras: list[str] = []
        for img in el.find_all('img', alt=True):
            alt = str(img.get('alt') or '').strip()
            if alt:
                extras.append(f'img_alt={alt}')
        for scored in el.select('[data-score], [data-owner]'):
            for attr in ('data-score', 'data-owner'):
                val = scored.get(attr)
                if val:
                    extras.append(f'{attr}={val}')
        line = f'{text} ({", ".join(extras)})' if extras else text
        if line not in seen:
            seen.add(line)
            rows.append(line)
    return rows


def _extract_body_html_snippet(html: str, max_chars: int = 5000) -> str:
    """Return clean body HTML (without <style>/<script>) centered on leaderboard rows if present."""
    cleaned = _STYLE_SCRIPT_RE.sub('', html)
    body_idx = cleaned.lower().find('<body')
    if body_idx != -1:
        cleaned = cleaned[body_idx:]
    for marker in ('data-leaderboard-row', 'w-dyn-item', '<table', 'leaderboard'):
        idx = cleaned.lower().find(marker)
        if idx != -1:
            start = max(0, idx - 300)
            return cleaned[start : start + max_chars]
    return cleaned[:max_chars]


@dataclass
class LeaderboardDiscovery:
    root_url: str
    source_kind: str  # local_file | direct_structured | html_leaderboard
    pages_crawled: list[str] = field(default_factory=list)
    data_urls: list[str] = field(default_factory=list)
    pagination_urls: list[str] = field(default_factory=list)
    embedded_json_samples: list[str] = field(default_factory=list)
    html_tables: list[list[list[str]]] = field(default_factory=list)
    div_rows: list[str] = field(default_factory=list)
    preview_text: str = ''

    def format_for_prompt(self, max_chars: int = 12_000) -> str:
        parts: list[str] = [
            f'ROOT_URL: {self.root_url}',
            f'SOURCE_KIND: {self.source_kind}',
            f'PAGES_CRAWLED ({len(self.pages_crawled)}): {self.pages_crawled}',
        ]
        if self.data_urls:
            parts.append(f'DISCOVERED_DATA_OR_API_URLS: {self.data_urls[:20]}')
        if self.pagination_urls:
            parts.append(f'PAGINATION_URLS: {self.pagination_urls[:20]}')
        if self.embedded_json_samples:
            parts.append(f'EMBEDDED_JSON_SAMPLE:\n{self.embedded_json_samples[0][:2500]}')
        if self.html_tables:
            sample_tables = [t[:15] for t in self.html_tables[:3]]
            parts.append(f'HTML_TABLES_SAMPLE ({len(self.html_tables)} total):\n{json.dumps(sample_tables, indent=2)}')
        if self.div_rows:
            parts.append(
                f'DIV_LEADERBOARD_ROWS ({len(self.div_rows)} total, sample):\n'
                + '\n'.join(self.div_rows[:25])
            )
        if self.preview_text:
            parts.append(f'HTML_OR_RAW_STRUCTURE_SAMPLE:\n{self.preview_text[:4500]}')
        return '\n\n'.join(parts)[:max_chars]


def _extract_html_tables(html: str) -> list[list[list[str]]]:
    parser = _HtmlTableParser()
    parser.feed(html)
    return parser.tables


def discover_leaderboard_structure(
    source_url_or_path: str,
    *,
    max_pages: int = 5,
    fetcher: Callable[[str], str] | None = None,
) -> LeaderboardDiscovery:
    """Inspect a structured file or multi-page HTML leaderboard to find APIs, pagination, and tables."""
    target = source_url_or_path.strip()
    local_file = Path(target)
    if local_file.exists() and local_file.is_file():
        text = local_file.read_text(encoding='utf-8', errors='replace')
        return LeaderboardDiscovery(
            root_url=str(local_file.resolve()),
            source_kind='local_file',
            pages_crawled=[str(local_file.resolve())],
            preview_text=text[:6000],
        )

    def _default_get(u: str) -> str:
        resp = httpx.get(u, follow_redirects=True, timeout=30.0)
        resp.raise_for_status()
        return resp.text

    fetch_fn = fetcher or _default_get
    first_body = fetch_fn(target)
    lower_path = target.lower().split('?', 1)[0]
    is_html = '<html' in first_body[:800].lower() or '<table' in first_body[:4000].lower()
    if lower_path.endswith(_STRUCTURED_EXTS) or not is_html:
        return LeaderboardDiscovery(
            root_url=target,
            source_kind='direct_structured',
            pages_crawled=[target],
            data_urls=[target],
            preview_text=first_body[:6000],
        )

    discovery = LeaderboardDiscovery(
        root_url=target,
        source_kind='html_leaderboard',
        preview_text=_extract_body_html_snippet(first_body),
    )
    root_host = urlparse(target).netloc.lower()
    queue: list[str] = [target]
    visited: set[str] = set()
    seen_data: set[str] = set()
    seen_pages: set[str] = set()

    while queue and len(discovery.pages_crawled) < max_pages:
        page_url = queue.pop(0)
        if page_url in visited:
            continue
        visited.add(page_url)
        try:
            html = first_body if page_url == target else fetch_fn(page_url)
        except Exception:
            continue

        discovery.pages_crawled.append(page_url)
        discovery.html_tables.extend(_extract_html_tables(html))
        discovery.div_rows.extend(_extract_div_leaderboard_rows(html))

        for m in _SCRIPT_JSON_RE.findall(html):
            snippet = m.strip()
            if snippet and len(discovery.embedded_json_samples) < 3:
                discovery.embedded_json_samples.append(snippet[:3000])

        for raw_href in _HREF_RE.findall(html):
            full = urljoin(page_url, raw_href.strip())
            full_lower = full.lower().split('?', 1)[0]
            if full_lower.endswith(_STRUCTURED_EXTS) or 'docs.google.com/spreadsheets/' in full_lower:
                if full not in seen_data:
                    seen_data.add(full)
                    discovery.data_urls.append(full)
            elif urlparse(full).netloc.lower() == root_host and _PAGINATION_RE.search(full):
                if full not in seen_pages and full not in visited:
                    seen_pages.add(full)
                    discovery.pagination_urls.append(full)
                    queue.append(full)

        for raw_api in _API_URL_RE.findall(html):
            full_api = urljoin(page_url, raw_api.strip())
            if full_api not in seen_data:
                seen_data.add(full_api)
                discovery.data_urls.append(full_api)

    return discovery
