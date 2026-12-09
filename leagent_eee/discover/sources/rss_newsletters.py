"""RSS 2.0 & Atom 1.0 newsletter reader using stdlib ElementTree (Zero AI)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any

from leagent_eee.discover.core import (
    DiscoveredCandidate,
    ReaderOutput,
    canonicalize_url,
    coerce_timeout,
    fetch_text,
    register_reader,
)

_ATOM_NS = '{http://www.w3.org/2005/Atom}'
_DC_CREATOR = '{http://purl.org/dc/elements/1.1/}creator'


def _text(elem: ET.Element | None) -> str:
    if elem is None:
        return ''
    parts = ''.join(elem.itertext())
    return ' '.join(parts.split())


def _infer_kind(title: str, desc: str, link: str) -> str:
    low = f'{title} {desc} {link}'.lower()
    if 'arxiv.org' in low:
        return 'paper'
    if 'leaderboard' in low or 'arena' in low:
        return 'leaderboard'
    return 'benchmark'


def _parse_feed_xml(
    xml_text: str,
    *,
    feed_url: str,
    default_org: str,
) -> list[DiscoveredCandidate]:
    root = ET.fromstring(xml_text)
    items: list[DiscoveredCandidate] = []

    # RSS 2.0 (<rss><channel><item>)
    rss_items = root.findall('.//item')
    for item in rss_items:
        title = _text(item.find('title'))
        link = _text(item.find('link'))
        guid = _text(item.find('guid'))
        desc = _text(item.find('description'))
        pub = _text(item.find('pubDate'))
        author = _text(item.find('author')) or _text(item.find(_DC_CREATOR))
        if not title or not (link or guid):
            continue
        url = link or guid
        ext_id = guid or canonicalize_url(url) or title
        items.append(
            DiscoveredCandidate(
                source_id='rss_newsletters',
                external_id=ext_id,
                kind=_infer_kind(title, desc, url),
                title=title,
                url=url,
                organization=default_org or author,
                description=desc,
                published_at=pub,
                raw_meta={'feed_url': feed_url, 'format': 'rss'},
            )
        )

    # Atom 1.0 (<feed><entry>)
    atom_entries = root.findall(f'.//{_ATOM_NS}entry')
    if not atom_entries and not rss_items:
        atom_entries = root.findall('.//entry')

    for entry in atom_entries:
        title = _text(entry.find(f'{_ATOM_NS}title')) or _text(entry.find('title'))
        entry_id = _text(entry.find(f'{_ATOM_NS}id')) or _text(entry.find('id'))

        link = ''
        link_nodes = entry.findall(f'{_ATOM_NS}link')
        if not link_nodes:
            link_nodes = entry.findall('link')
        for link_el in link_nodes:
            rel = str(link_el.attrib.get('rel') or 'alternate').lower()
            href = str(link_el.attrib.get('href') or '').strip()
            if href and rel == 'alternate':
                link = href
                break
            if href and not link:
                link = href
        if not link:
            link = _text(entry.find(f'{_ATOM_NS}link')) or _text(entry.find('link'))

        desc = (
            _text(entry.find(f'{_ATOM_NS}summary'))
            or _text(entry.find('summary'))
            or _text(entry.find(f'{_ATOM_NS}content'))
            or _text(entry.find('content'))
        )
        pub = (
            _text(entry.find(f'{_ATOM_NS}published'))
            or _text(entry.find('published'))
            or _text(entry.find(f'{_ATOM_NS}updated'))
            or _text(entry.find('updated'))
        )
        author_el = entry.find(f'{_ATOM_NS}author')
        if author_el is None:
            author_el = entry.find('author')
        author = ''
        if author_el is not None:
            author = _text(author_el.find(f'{_ATOM_NS}name')) or _text(author_el.find('name'))

        if not title or not (link or entry_id):
            continue
        url = link or entry_id
        ext_id = entry_id or canonicalize_url(url) or title
        items.append(
            DiscoveredCandidate(
                source_id='rss_newsletters',
                external_id=ext_id,
                kind=_infer_kind(title, desc, url),
                title=title,
                url=url,
                organization=default_org or author,
                description=desc,
                published_at=pub,
                raw_meta={'feed_url': feed_url, 'format': 'atom'},
            )
        )

    return items


@register_reader('rss_newsletters')
def read_rss_newsletters(
    source_cfg: dict[str, Any],
    seen_state: dict[str, Any],
) -> ReaderOutput:
    """Parse configured RSS 2.0 and Atom 1.0 feeds into discovery candidates."""
    cfg = source_cfg.get('config') or {}
    fetcher = cfg.get('fetcher')
    timeout_s = coerce_timeout(source_cfg.get('timeout_seconds'), 30.0, cap=25.0)
    feeds = list(cfg.get('feeds') or [])
    if not feeds:
        return ReaderOutput(candidates=[])

    candidates: list[DiscoveredCandidate] = []
    last_exc: Exception | None = None
    succeeded = 0

    for feed_spec in feeds:
        if isinstance(feed_spec, dict):
            feed_url = str(feed_spec.get('url') or '').strip()
            default_org = str(feed_spec.get('organization') or feed_spec.get('name') or '').strip()
        else:
            feed_url = str(feed_spec or '').strip()
            default_org = ''
        if not feed_url:
            continue

        try:
            xml_text = fetch_text(feed_url, fetcher=fetcher, timeout=timeout_s)
            candidates.extend(
                _parse_feed_xml(
                    xml_text,
                    feed_url=feed_url,
                    default_org=default_org,
                )
            )
            succeeded += 1
        except Exception as exc:
            last_exc = exc

    if succeeded == 0 and last_exc is not None:
        raise last_exc

    return ReaderOutput(candidates=candidates)
