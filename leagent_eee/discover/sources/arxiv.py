"""arXiv Atom XML source reader (Zero AI)."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Any
from urllib.parse import quote_plus

from leagent_eee.discover.core import (
    DiscoveredCandidate,
    ReaderOutput,
    coerce_timeout,
    extract_project_urls,
    fetch_text,
    register_reader,
)

_ATOM_NS = '{http://www.w3.org/2005/Atom}'
_ARXIV_ID_RE = re.compile(r'/abs/([^/]+?)(?:v\d+)?$', re.IGNORECASE)


def _find_child_text(elem: ET.Element, tag: str) -> str:
    node = elem.find(f'{_ATOM_NS}{tag}')
    if node is None:
        node = elem.find(tag)
    if node is not None and node.text:
        return ' '.join(node.text.split())
    return ''


def _find_children(elem: ET.Element, tag: str) -> list[ET.Element]:
    nodes = elem.findall(f'{_ATOM_NS}{tag}')
    if not nodes:
        nodes = elem.findall(tag)
    return nodes


@register_reader('arxiv')
def read_arxiv(
    source_cfg: dict[str, Any],
    seen_state: dict[str, Any],
) -> ReaderOutput:
    """Query arXiv Atom API for configured categories and benchmark/eval keywords."""
    cfg = source_cfg.get('config') or {}
    fetcher = cfg.get('fetcher')
    timeout_s = coerce_timeout(source_cfg.get('timeout_seconds'), 30.0, cap=25.0)

    if cfg.get('url'):
        url = str(cfg['url'])
    else:
        categories = list(
            cfg.get('categories') or ['cs.CL', 'cs.LG', 'cs.AI', 'cs.CV', 'cs.RO']
        )
        keywords = list(
            cfg.get('keywords') or ['ti:benchmark', 'ti:leaderboard', 'abs:leaderboard']
        )
        max_results = int(cfg.get('max_results') or source_cfg.get('max_items') or 50)
        cat_query = ' OR '.join(f'cat:{c}' for c in categories)
        kw_query = ' OR '.join(
            k if ':' in str(k) else f'all:{k}'
            for k in keywords
        )
        if cat_query and kw_query:
            search_query = f'({cat_query}) AND ({kw_query})'
        else:
            search_query = cat_query or kw_query or 'all:benchmark'
        url = (
            'https://export.arxiv.org/api/query'
            f'?search_query={quote_plus(search_query)}'
            f'&sortBy=submittedDate&sortOrder=descending&max_results={max_results}'
        )

    xml_text = fetch_text(url, fetcher=fetcher, timeout=timeout_s)
    if not xml_text.strip():
        return ReaderOutput(candidates=[])

    root = ET.fromstring(xml_text)
    entries = _find_children(root, 'entry')
    candidates: list[DiscoveredCandidate] = []
    latest_pub = str(seen_state.get('cursor') or '')

    for entry in entries:
        raw_id = _find_child_text(entry, 'id')
        title = _find_child_text(entry, 'title')
        if not raw_id or not title:
            continue

        m = _ARXIV_ID_RE.search(raw_id)
        arxiv_id = m.group(1) if m else raw_id.rsplit('/', 1)[-1]
        paper_url = f'https://arxiv.org/abs/{arxiv_id}' if m else raw_id
        summary = _find_child_text(entry, 'summary')
        published = _find_child_text(entry, 'published') or _find_child_text(entry, 'updated')
        if published and published > latest_pub:
            latest_pub = published

        authors = [
            _find_child_text(author_el, 'name')
            for author_el in _find_children(entry, 'author')
        ]
        authors = [a for a in authors if a]

        cats = [
            str(cat_el.attrib.get('term') or '').strip()
            for cat_el in _find_children(entry, 'category')
            if cat_el.attrib.get('term')
        ]

        proj_urls, gh_urls, hf_urls = extract_project_urls(summary)
        candidates.append(
            DiscoveredCandidate(
                source_id='arxiv',
                external_id=arxiv_id,
                kind='paper',
                title=title,
                url=paper_url,
                organization='',
                description=summary,
                published_at=published,
                raw_meta={
                    'arxiv_id': arxiv_id,
                    'authors': authors,
                    'categories': cats,
                    **({'project_urls': proj_urls} if proj_urls else {}),
                    **({'github_urls': gh_urls} if gh_urls else {}),
                    **({'hf_urls': hf_urls} if hf_urls else {}),
                },
            )
        )
        for purl in proj_urls[:2]:
            candidates.append(
                DiscoveredCandidate(
                    source_id='arxiv',
                    external_id=f'{arxiv_id}:proj:{purl}',
                    kind='leaderboard' if ('leaderboard' in purl.lower() or 'leaderboard' in summary.lower()) else 'benchmark',
                    title=f'{title} (Project Site)',
                    url=purl,
                    organization='',
                    description=summary,
                    published_at=published,
                    raw_meta={'arxiv_id': arxiv_id, 'from_paper': paper_url},
                )
            )

    return ReaderOutput(
        candidates=candidates,
        next_cursor=latest_pub or None,
    )
