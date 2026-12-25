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

DEFAULT_USER_AGENT = (
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
    'AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36'
)

_SCRIPT_JSON_RE = re.compile(
    r'<script[^>]+(?:id=["\']__NEXT_DATA__["\']|type=["\']application/(?:json|ld\+json)["\'])[^>]*>(.*?)</script>',
    re.DOTALL | re.IGNORECASE,
)
_HREF_RE = re.compile(r'href=["\']([^"\'#]+)["\']', re.IGNORECASE)
_API_URL_RE = re.compile(
    r'["\']((?:https?://[^"\'\s]+|/[a-zA-Z0-9_./-]+)(?:\.json|\.csv|\.tsv|/api/[a-zA-Z0-9_./?=&-]+))["\']',
    re.IGNORECASE,
)
_PAGINATION_RE = re.compile(r'(?:[?&](?:page|p|offset|cursor)=|/page/\d+)', re.IGNORECASE)
_EVAL_HOP_RE = re.compile(
    r'(?:leaderboard|results?|benchmarks?|eval(?:uation)?|scores?|tables?|metrics?|compare|arena)',
    re.IGNORECASE,
)
_STYLE_SCRIPT_RE = re.compile(r'<(?:style|script)[^>]*>.*?</(?:style|script)>', re.DOTALL | re.IGNORECASE)
_STRUCTURED_EXTS = ('.csv', '.tsv', '.json', '.jsonl')
_RELEVANT_LINK_KEYWORDS = (
    'benchmark',
    'leaderboard',
    'result',
    'eval',
    'score',
    'table',
    'data',
    'dataset',
    'github.com',
    'huggingface.co',
    'arxiv.org',
    'paper',
)


@dataclass
class TableInfo:
    """Metadata and rows for a single HTML table discovered on a page."""

    index: int
    page_url: str
    heading: str
    headers: list[str]
    rows: list[list[str]]


class _HtmlTableParser(HTMLParser):
    """Lightweight stdlib HTML table extractor (fallback when bs4 is unavailable)."""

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


def _extract_tables_with_headings(
    html: str,
    page_url: str,
    start_index: int = 0,
) -> tuple[list[list[list[str]]], list[TableInfo]]:
    """Extract all HTML tables along with their nearest heading/caption."""
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        raw_tables = _extract_html_tables(html)
        infos = [
            TableInfo(
                index=start_index + i,
                page_url=page_url,
                heading='',
                headers=t[0] if t else [],
                rows=t,
            )
            for i, t in enumerate(raw_tables)
        ]
        return raw_tables, infos

    soup = BeautifulSoup(html, 'html.parser')
    raw_tables: list[list[list[str]]] = []
    infos: list[TableInfo] = []

    for tbl in soup.find_all('table'):
        rows: list[list[str]] = []
        for tr in tbl.find_all('tr'):
            cells = [' '.join(c.get_text(' ', strip=True).split()) for c in tr.find_all(['th', 'td'])]
            if any(cells):
                rows.append(cells)
        if len(rows) < 2:
            continue

        heading = ''
        caption = tbl.find('caption')
        if caption:
            heading = ' '.join(caption.get_text(' ', strip=True).split())
        if not heading:
            prev_h = tbl.find_previous(['h1', 'h2', 'h3', 'h4'])
            if prev_h:
                heading = ' '.join(prev_h.get_text(' ', strip=True).split())

        idx = start_index + len(raw_tables)
        raw_tables.append(rows)
        infos.append(
            TableInfo(
                index=idx,
                page_url=page_url,
                heading=heading[:160],
                headers=rows[0],
                rows=rows,
            )
        )
    return raw_tables, infos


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


def _extract_related_links(html: str, page_url: str) -> list[dict[str, str]]:
    """Extract relevant anchor links (sibling benchmarks, datasets, GitHub/HF/arXiv)."""
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        return []

    soup = BeautifulSoup(html, 'html.parser')
    links: list[dict[str, str]] = []
    seen: set[str] = set()
    for a in soup.find_all('a', href=True):
        raw_href = str(a.get('href') or '').strip()
        if not raw_href or raw_href.startswith(('#', 'mailto:', 'javascript:', 'tel:')):
            continue
        full = urljoin(page_url, raw_href)
        if full == page_url or full in seen:
            continue
        text = ' '.join(a.get_text(' ', strip=True).split())[:100]
        combined = f'{full.lower()} {text.lower()}'
        if any(kw in combined for kw in _RELEVANT_LINK_KEYWORDS):
            seen.add(full)
            links.append({'text': text, 'url': full})
    return links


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
    related_links: list[dict[str, str]] = field(default_factory=list)
    embedded_json_samples: list[str] = field(default_factory=list)
    html_tables: list[list[list[str]]] = field(default_factory=list)
    tables_info: list[TableInfo] = field(default_factory=list)
    div_rows: list[str] = field(default_factory=list)
    pages_html: dict[str, str] = field(default_factory=dict)
    preview_text: str = ''

    def inspect_table(self, table_index: int, start_row: int = 0, limit: int = 50) -> str:
        """Return full rows for a specific discovered table."""
        if table_index < 0 or table_index >= len(self.tables_info):
            return f'Invalid table_index={table_index}. Available: 0..{max(0, len(self.tables_info) - 1)}'
        info = self.tables_info[table_index]
        end_row = min(len(info.rows), start_row + max(1, limit))
        sliced = info.rows[max(0, start_row) : end_row]
        return (
            f'TABLE {info.index} (heading={info.heading!r}, page={info.page_url}, '
            f'showing rows {start_row}..{end_row - 1} of {len(info.rows)}):\n'
            + json.dumps(sliced, indent=2, ensure_ascii=False)
        )

    def inspect_json(self, index: int = 0, offset: int = 0, limit: int = 4000) -> str:
        """Return a slice of an embedded JSON blob."""
        if index < 0 or index >= len(self.embedded_json_samples):
            return f'Invalid json index={index}. Available: 0..{max(0, len(self.embedded_json_samples) - 1)}'
        blob = self.embedded_json_samples[index]
        end = min(len(blob), max(0, offset) + max(1, limit))
        return f'EMBEDDED_JSON[{index}] ({offset}..{end} of {len(blob)} chars):\n{blob[max(0, offset):end]}'

    def search_html(self, pattern: str, url: str | None = None, max_matches: int = 10) -> str:
        """Search cached HTML pages for a regex/substring and return surrounding context."""
        target_urls = [url] if url and url in self.pages_html else list(self.pages_html.keys())
        if not target_urls:
            return 'No cached HTML pages available.'
        try:
            rx = re.compile(pattern, re.IGNORECASE)
        except re.error:
            rx = re.compile(re.escape(pattern), re.IGNORECASE)

        hits: list[str] = []
        for u in target_urls:
            cleaned = _STYLE_SCRIPT_RE.sub('', self.pages_html[u])
            for m in rx.finditer(cleaned):
                lo = max(0, m.start() - 180)
                hi = min(len(cleaned), m.end() + 260)
                hits.append(f'[{u} @ {m.start()}]: {cleaned[lo:hi]}')
                if len(hits) >= max_matches:
                    return '\n---\n'.join(hits)
        return '\n---\n'.join(hits) if hits else f'No matches for {pattern!r}.'

    def get_html_snippet(self, url: str | None = None, offset: int = 0, limit: int = 4000) -> str:
        """Return a cleaned body HTML slice for a cached page."""
        target = url if url and url in self.pages_html else (self.pages_crawled[0] if self.pages_crawled else '')
        if not target or target not in self.pages_html:
            return f'Page {url!r} not in cache. Available: {list(self.pages_html.keys())}'
        cleaned = _STYLE_SCRIPT_RE.sub('', self.pages_html[target])
        end = min(len(cleaned), max(0, offset) + max(1, limit))
        return f'HTML[{target}] ({offset}..{end} of {len(cleaned)} chars):\n{cleaned[max(0, offset):end]}'

    def format_for_prompt(self, max_chars: int = 16_000) -> str:
        parts: list[str] = [
            f'ROOT_URL: {self.root_url}',
            f'SOURCE_KIND: {self.source_kind}',
            f'PAGES_CRAWLED ({len(self.pages_crawled)}): {self.pages_crawled}',
        ]
        if self.data_urls:
            parts.append(f'DISCOVERED_DATA_OR_API_URLS: {self.data_urls[:20]}')
        if self.pagination_urls:
            parts.append(f'PAGINATION_URLS: {self.pagination_urls[:20]}')
        if self.related_links:
            links_preview = '\n'.join(
                f'  - {lnk["text"] or "(no text)"} -> {lnk["url"]}'
                for lnk in self.related_links[:25]
            )
            parts.append(f'RELATED_LINKS ({len(self.related_links)} total):\n{links_preview}')
        if self.embedded_json_samples:
            blob_lines = [
                f'  [{i}] ({len(b)} chars): {b[:350]}'
                for i, b in enumerate(self.embedded_json_samples[:5])
            ]
            parts.append(f'EMBEDDED_JSON_BLOBS ({len(self.embedded_json_samples)} total):\n' + '\n'.join(blob_lines))
        if self.tables_info:
            table_summaries: list[str] = []
            for info in self.tables_info:
                sample_rows = info.rows[:4]
                table_summaries.append(
                    f'  [Table {info.index}] heading={info.heading!r} | rows={len(info.rows)} | '
                    f'headers={info.headers}\n    sample={json.dumps(sample_rows, ensure_ascii=False)}'
                )
            parts.append(
                f'HTML_TABLES_INVENTORY ({len(self.tables_info)} total tables):\n'
                + '\n'.join(table_summaries)
            )
        elif self.html_tables:
            sample_tables = [t[:15] for t in self.html_tables]
            parts.append(
                f'HTML_TABLES_SAMPLE ({len(self.html_tables)} total):\n{json.dumps(sample_tables, indent=2)}'
            )
        if self.div_rows:
            parts.append(
                f'DIV_LEADERBOARD_ROWS ({len(self.div_rows)} total, sample):\n'
                + '\n'.join(self.div_rows[:25])
            )
        if self.preview_text:
            parts.append(f'HTML_OR_RAW_STRUCTURE_SAMPLE:\n{self.preview_text[:3500]}')
        return '\n\n'.join(parts)[:max_chars]


def _extract_html_tables(html: str) -> list[list[list[str]]]:
    parser = _HtmlTableParser()
    parser.feed(html)
    return parser.tables


def _render_spa_with_playwright(
    url: str,
    *,
    timeout_ms: int = 20_000,
) -> tuple[str, list[tuple[str, str]]]:
    """Best-effort headless Chromium fallback for JS-rendered SPA leaderboards.

    Returns ``(rendered_html, [(api_url, json_text), ...])``.
    Returns ``('', [])`` if Playwright is not installed or rendering fails.
    """
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return '', []

    captured_json: list[tuple[str, str]] = []
    rendered_html = ''
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            try:
                page = browser.new_page(user_agent=DEFAULT_USER_AGENT)

                def _on_response(resp: Any) -> None:
                    try:
                        ct = (resp.headers or {}).get('content-type', '').lower()
                        if 'json' not in ct:
                            return
                        body = resp.text()
                        if body and len(body) <= 500_000:
                            captured_json.append((resp.url, body))
                    except Exception:
                        pass

                page.on('response', _on_response)
                page.goto(url, wait_until='networkidle', timeout=timeout_ms)
                rendered_html = page.content()
            finally:
                browser.close()
    except Exception:
        return rendered_html, captured_json
    return rendered_html, captured_json


def discover_leaderboard_structure(
    source_url_or_path: str,
    *,
    max_pages: int = 8,
    max_depth: int = 4,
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
        resp = httpx.get(
            u,
            headers={'User-Agent': DEFAULT_USER_AGENT},
            follow_redirects=True,
            timeout=30.0,
        )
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
    queue: list[tuple[str, int]] = [(target, 0)]
    visited: set[str] = set()
    seen_data: set[str] = set()
    seen_pages: set[str] = set()
    seen_links: set[str] = set()

    while queue and len(discovery.pages_crawled) < max_pages:
        page_url, depth = queue.pop(0)
        if page_url in visited:
            continue
        visited.add(page_url)
        try:
            html = first_body if page_url == target else fetch_fn(page_url)
        except Exception:
            continue

        discovery.pages_crawled.append(page_url)
        discovery.pages_html[page_url] = html

        raw_tables, infos = _extract_tables_with_headings(
            html, page_url, start_index=len(discovery.html_tables)
        )
        discovery.html_tables.extend(raw_tables)
        discovery.tables_info.extend(infos)
        discovery.div_rows.extend(_extract_div_leaderboard_rows(html))

        new_related: list[dict[str, str]] = []
        for lnk in _extract_related_links(html, page_url):
            if lnk['url'] not in seen_links:
                seen_links.add(lnk['url'])
                discovery.related_links.append(lnk)
                new_related.append(lnk)

        for m in _SCRIPT_JSON_RE.findall(html):
            snippet = m.strip()
            if snippet:
                discovery.embedded_json_samples.append(snippet)

        for raw_href in _HREF_RE.findall(html):
            full = urljoin(page_url, raw_href.strip())
            full_lower = full.lower().split('?', 1)[0]
            if full_lower.endswith(_STRUCTURED_EXTS) or 'docs.google.com/spreadsheets/' in full_lower:
                if full not in seen_data:
                    seen_data.add(full)
                    discovery.data_urls.append(full)
            elif depth < max_depth and urlparse(full).netloc.lower() == root_host and (
                _PAGINATION_RE.search(full) or _EVAL_HOP_RE.search(full)
            ):
                if full not in seen_pages and full not in visited:
                    seen_pages.add(full)
                    discovery.pagination_urls.append(full)
                    queue.append((full, depth + 1))

        # Always follow high-signal multi-hop eval links (APIs, GitHub, HF, leaderboards, results)
        # even when a summary table or data URL already exists on the landing page.
        if depth < max_depth:
            for lnk in new_related:
                u = lnk['url']
                u_host = urlparse(u).netloc.lower()
                combined = f"{u} {lnk.get('text', '')}"
                is_same_host_eval = u_host == root_host and bool(_EVAL_HOP_RE.search(combined))
                is_external_eval = (
                    any(h in u_host for h in ('github.com', 'huggingface.co'))
                    and bool(_EVAL_HOP_RE.search(combined))
                )
                if (is_same_host_eval or is_external_eval) and u not in seen_pages and u not in visited:
                    seen_pages.add(u)
                    queue.append((u, depth + 1))

        for raw_api in _API_URL_RE.findall(html):
            full_api = urljoin(page_url, raw_api.strip())
            if full_api not in seen_data:
                seen_data.add(full_api)
                discovery.data_urls.append(full_api)

    # Tier 2 fallback: JS-rendered SPA leaderboards when static HTML yields no structured data
    if (
        fetcher is None
        and not discovery.html_tables
        and not discovery.div_rows
        and not discovery.embedded_json_samples
        and not discovery.data_urls
    ):
        rendered_html, api_payloads = _render_spa_with_playwright(target)
        if rendered_html:
            discovery.pages_html[target] = rendered_html
            discovery.preview_text = _extract_body_html_snippet(rendered_html)
            raw_tables, infos = _extract_tables_with_headings(rendered_html, target, start_index=0)
            discovery.html_tables.extend(raw_tables)
            discovery.tables_info.extend(infos)
            discovery.div_rows.extend(_extract_div_leaderboard_rows(rendered_html))
        for api_url, body in api_payloads:
            if api_url not in seen_data:
                seen_data.add(api_url)
                discovery.data_urls.append(api_url)
            discovery.embedded_json_samples.append(body[:4000])

    return discovery
