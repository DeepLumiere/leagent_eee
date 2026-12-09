"""Pluggable benchmark discovery engine for leagent_eee."""

from leagent_eee.discover.core import (
    DEFAULT_DISCOVER_SOURCES,
    DEFAULT_DISCOVERED_STATE,
    DEFAULT_REVIEWED_STATE,
    READER_REGISTRY,
    SEEN_WINDOW_LIMIT,
    WATCH_TTL_DAYS,
    DiscoveredCandidate,
    DiscoveryRunSummary,
    ReaderOutput,
    SourceReader,
    canonicalize_url,
    load_all_readers,
    register_reader,
    run_discovery,
    score_candidate,
    stageA,
    stageB,
)
from leagent_eee.discover import sources as sources  # noqa: F401 - populates READER_REGISTRY

__all__ = [
    'DEFAULT_DISCOVER_SOURCES',
    'DEFAULT_DISCOVERED_STATE',
    'DEFAULT_REVIEWED_STATE',
    'DiscoveredCandidate',
    'DiscoveryRunSummary',
    'READER_REGISTRY',
    'ReaderOutput',
    'SEEN_WINDOW_LIMIT',
    'SourceReader',
    'WATCH_TTL_DAYS',
    'canonicalize_url',
    'load_all_readers',
    'register_reader',
    'run_discovery',
    'score_candidate',
    'sources',
    'stageA',
    'stageB',
]
