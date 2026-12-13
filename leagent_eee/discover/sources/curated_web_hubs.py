"""Curated AI lab blogs, benchmark hubs, and standalone leaderboard reader (Zero AI)."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin, urlsplit

from leagent_eee.discover.core import (
    DiscoveredCandidate,
    ReaderOutput,
    canonicalize_url,
    coerce_timeout,
    fetch_text,
    register_reader,
)

DEFAULT_CURATED_HUBS: list[dict[str, Any]] = [
    {
        'url': 'https://labs.scale.com/leaderboard',
        'org': 'Scale AI',
        'mode': 'hub',
        'kind': 'leaderboard',
    },
    {
        'url': 'https://surgehq.ai/benchmarks',
        'org': 'Surge AI',
        'mode': 'hub',
        'kind': 'leaderboard',
    },
    {
        'url': 'https://zapier.com/benchmarks',
        'org': 'Zapier',
        'mode': 'hub',
        'kind': 'benchmark',
    },
    {
        'url': 'https://allenai.org/blog',
        'org': 'AllenAI',
        'mode': 'blog',
        'kind': 'benchmark',
    },
    {
        'url': 'https://www.together.ai/blog',
        'org': 'Together AI',
        'mode': 'blog',
        'kind': 'benchmark',
    },
    {
        'url': 'https://cursor.com/cursorbench',
        'org': 'Cursor',
        'mode': 'direct',
        'kind': 'leaderboard',
        'title': 'CursorBench',
    },
    {
        'url': 'https://deepswe.datacurve.ai/',
        'org': 'Datacurve',
        'mode': 'direct',
        'kind': 'leaderboard',
        'title': 'DeepSWE Leaderboard',
    },
    {
        'url': 'https://agentdojo.spylab.ai/results/',
        'org': 'ETH SpyLab',
        'mode': 'direct',
        'kind': 'leaderboard',
        'title': 'AgentDojo Results',
    },
    {
        'url': 'https://robocurve.org/',
        'org': 'RoboCurve',
        'mode': 'direct',
        'kind': 'leaderboard',
        'title': 'RoboCurve Benchmark',
    },
    {
        'url': 'https://research.nvidia.com/labs/srl/projects/robolab/leaderboard.html',
        'org': 'NVIDIA',
        'mode': 'direct',
        'kind': 'leaderboard',
        'title': 'NVIDIA RoboLab Leaderboard',
    },
    {
        'url': 'https://www.runrehearsals.com/human-behavior-bench',
        'org': 'Rehearsals',
        'mode': 'direct',
        'kind': 'leaderboard',
        'title': 'Human Behavior Bench',
    },
]

_BENCH_LINK_RE = re.compile(
    r'(?:bench|leaderboard|eval|arena|results)',
    re.IGNORECASE,
)


class _AnchorExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[str, str]] = []
        self._href: str | None = None
        self._text: list[str] = []
        self.page_title: str = ''
        self._in_title = False
        self._title_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == 'a':
            attr_map = dict(attrs)
            href = (attr_map.get('href') or '').strip()
            if href and not href.startswith(('#', 'mailto:', 'javascript:')):
                self._href = href
                self._text = []
        elif t == 'title':
            self._in_title = True
            self._title_parts = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == 'a' and self._href is not None:
            label = ' '.join(''.join(self._text).split())
            self.links.append((self._href, label))
            self._href = None
            self._text = []
        elif t == 'title' and self._in_title:
            self._in_title = False
            self.page_title = ' '.join(''.join(self._title_parts).split())

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._text.append(data)
        if self._in_title:
            self._title_parts.append(data)


@register_reader('curated_web_hubs')
def read_curated_web_hubs(
    source_cfg: dict[str, Any],
    seen_state: dict[str, Any],
) -> ReaderOutput:
    """Poll curated AI benchmark hubs, lab blogs, and standalone leaderboards."""
    cfg = source_cfg.get('config') or {}
    fetcher = cfg.get('fetcher')
    timeout_s = coerce_timeout(source_cfg.get('timeout_seconds'), 25.0, cap=25.0)
    hubs = list(cfg.get('hubs') or DEFAULT_CURATED_HUBS)
    max_links_per_hub = int(cfg.get('max_links_per_hub') or 15)

    candidates: list[DiscoveredCandidate] = []
    seen_urls: set[str] = set()

    for hub in hubs:
        if not isinstance(hub, dict):
            continue
        hub_url = str(hub.get('url') or '').strip()
        if not hub_url:
            continue
        org = str(hub.get('org') or '').strip()
        mode = str(hub.get('mode') or 'hub').strip().lower()
        default_kind = str(hub.get('kind') or 'leaderboard').strip().lower()
        hub_title = str(hub.get('title') or '').strip()

        if mode == 'direct':
            canon = canonicalize_url(hub_url)
            if canon and canon not in seen_urls:
                seen_urls.add(canon)
                candidates.append(
                    DiscoveredCandidate(
                        source_id='curated_web_hubs',
                        external_id=canon,
                        kind=default_kind,
                        title=hub_title or canon.rsplit('/', 1)[-1] or org or 'Leaderboard',
                        url=hub_url,
                        organization=org,
                        description=f'Curated AI {default_kind} hosted by {org or urlsplit(canon).netloc}.',
                        raw_meta={'hub_mode': 'direct'},
                    )
                )
            continue

        try:
            html = fetch_text(hub_url, fetcher=fetcher, timeout=timeout_s)
        except Exception:
            continue
        if not html.strip():
            continue

        parser = _AnchorExtractor()
        try:
            parser.feed(html)
        except Exception:
            continue

        hub_host = urlsplit(hub_url).netloc.lower()
        hub_canon = canonicalize_url(hub_url)
        added_from_hub = 0

        for raw_href, label in parser.links:
            abs_url = urljoin(hub_url, raw_href)
            canon = canonicalize_url(abs_url)
            if not canon or canon == hub_canon or canon in seen_urls:
                continue
            link_host = urlsplit(canon).netloc.lower()
            if link_host != hub_host and not link_host.endswith(f'.{hub_host}'):
                continue

            combined = f'{canon} {label}'
            if not _BENCH_LINK_RE.search(combined):
                continue

            seen_urls.add(canon)
            title = label or canon.rsplit('/', 1)[-1].replace('-', ' ').replace('_', ' ').strip()
            kind = 'leaderboard' if 'leaderboard' in combined.lower() or 'arena' in combined.lower() else default_kind
            candidates.append(
                DiscoveredCandidate(
                    source_id='curated_web_hubs',
                    external_id=canon,
                    kind=kind,
                    title=title[:180],
                    url=abs_url,
                    organization=org,
                    description=f'AI {kind} discovered on {org or hub_host}: {title[:140]}',
                    raw_meta={'hub_url': hub_url, 'hub_mode': mode},
                )
            )
            added_from_hub += 1
            if added_from_hub >= max_links_per_hub:
                break

    return ReaderOutput(candidates=candidates)
