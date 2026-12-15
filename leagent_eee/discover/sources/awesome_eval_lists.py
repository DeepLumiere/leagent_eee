"""Curated awesome-list Markdown benchmark tracker reader (Zero AI)."""

from __future__ import annotations

import re
from typing import Any

from leagent_eee.discover.core import (
    DiscoveredCandidate,
    ReaderOutput,
    canonicalize_url,
    coerce_timeout,
    fetch_text,
    register_reader,
)

_MD_LINK_RE = re.compile(r'\[([^\[\]]{3,140})\]\((https?://[^\s\)]+)\)')
_EVAL_KW_RE = re.compile(r'(?:bench|leaderboard|eval|arena|swe|coding|agent|math|mmlu|reasoning)', re.IGNORECASE)
_BAD_PATH_RE = re.compile(
    r'(?:img\.shields\.io|badge|license|contributing|discord|twitter\.com|x\.com|youtube\.com|youtu\.be|colab\.research)',
    re.IGNORECASE,
)


@register_reader('awesome_eval_lists')
def read_awesome_eval_lists(
    source_cfg: dict[str, Any],
    seen_state: dict[str, Any],
) -> ReaderOutput:
    """Extract benchmark and leaderboard URLs from curated Markdown READMEs."""
    cfg = source_cfg.get('config') or {}
    fetcher = cfg.get('fetcher')
    timeout_s = coerce_timeout(source_cfg.get('timeout_seconds'), 25.0, cap=25.0)
    lists = list(cfg.get('lists') or [])
    if not lists:
        return ReaderOutput(candidates=[])
    max_per_list = max(1, int(cfg.get('max_per_list') or 25))

    candidates: list[DiscoveredCandidate] = []
    seen_urls: set[str] = set()

    for entry in lists:
        if not isinstance(entry, dict):
            continue
        list_url = str(entry.get('url') or '').strip()
        org = str(entry.get('org') or '').strip()
        if not list_url:
            continue
        md_text = fetch_text(list_url, fetcher=fetcher, timeout=timeout_s)
        if not md_text.strip():
            continue

        added = 0
        for label, link in _MD_LINK_RE.findall(md_text):
            if _BAD_PATH_RE.search(link) or _BAD_PATH_RE.search(label):
                continue
            canon = canonicalize_url(link)
            if not canon or canon in seen_urls:
                continue
            combined = f'{label} {canon}'
            if not _EVAL_KW_RE.search(combined):
                continue

            seen_urls.add(canon)
            lower = combined.lower()
            if 'arxiv.org/' in canon.lower():
                kind = 'paper'
            elif 'leaderboard' in lower or 'arena' in lower:
                kind = 'leaderboard'
            else:
                kind = 'benchmark'

            candidates.append(
                DiscoveredCandidate(
                    source_id='awesome_eval_lists',
                    external_id=canon,
                    kind=kind,
                    title=' '.join(label.split()),
                    url=link,
                    organization=org,
                    description=f'AI {kind} referenced in {org or list_url}: {label}',
                    raw_meta={'list_url': list_url},
                )
            )
            added += 1
            if added >= max_per_list:
                break

    return ReaderOutput(candidates=candidates)
