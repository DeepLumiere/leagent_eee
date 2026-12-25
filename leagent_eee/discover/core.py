"""Pluggable two-stage benchmark & evaluation discovery engine (Zero AI)."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from leagent_eee.config import LeagentConfig
from leagent_eee.discover.task_classifier import (
    classify_eval_task,
    is_task_allowed,
)
from leagent_eee.state.hf_sync import StateStore

if TYPE_CHECKING:
    from leagent_eee.registry.catalog_store import CatalogStore
else:
    try:
        from leagent_eee.registry.catalog_store import CatalogStore
    except ImportError:  # pragma: no cover - allows concurrent M1 development
        CatalogStore = None  # type: ignore[assignment,misc]


DEFAULT_USER_AGENT = 'leagent-eee-discover/0.1 (+https://github.com/deeplumiere/leagent_eee)'
SEEN_WINDOW_LIMIT = 2000
WATCH_TTL_DAYS = 14

DEFAULT_DISCOVER_SOURCES: dict[str, Any] = {
    'version': 1,
    'updated_at': '',
    'settings': {
        'allowed_tasks': ['llm'],
        'on_disallowed_task': 'tag_and_ingest',
        'daily_limits': {
            'paper': 10,
            'leaderboard': 5,
        },
        'trusted_eval_hosts': [],
        'blocked_domains': [],
    },
    'sources': [
        {
            'source_id': 'hf_daily_papers',
            'enabled': True,
            'tier': 1,
            'timeout_seconds': 30,
            'max_items': 50,
            'config': {},
        },
        {
            'source_id': 'hf_benchmarks',
            'enabled': True,
            'tier': 1,
            'timeout_seconds': 30,
            'max_items': 50,
            'config': {'tags': ['benchmark', 'evaluation', 'leaderboard']},
        },
        {
            'source_id': 'inspect_evals',
            'enabled': True,
            'tier': 1,
            'timeout_seconds': 30,
            'max_items': 50,
            'config': {'repo': 'UKGovernmentBEIS/inspect_evals'},
        },
        {
            'source_id': 'lm_evaluation_harness',
            'enabled': True,
            'tier': 1,
            'timeout_seconds': 30,
            'max_items': 50,
            'config': {'repo': 'EleutherAI/lm-evaluation-harness'},
        },
        {
            'source_id': 'epoch_ai',
            'enabled': True,
            'tier': 1,
            'timeout_seconds': 30,
            'max_items': 50,
            'config': {'url': 'https://epoch.ai/data/benchmark_data.zip'},
        },
        {
            'source_id': 'arxiv',
            'enabled': True,
            'tier': 1,
            'timeout_seconds': 30,
            'max_items': 50,
            'config': {'categories': ['cs.CL', 'cs.LG', 'cs.AI']},
        },
        {
            'source_id': 'rss_newsletters',
            'enabled': True,
            'tier': 1,
            'timeout_seconds': 30,
            'max_items': 50,
            'config': {'feeds': []},
        },
        {
            'source_id': 'curated_web_hubs',
            'enabled': True,
            'tier': 1,
            'timeout_seconds': 30,
            'max_items': 50,
            'config': {},
        },
        {
            'source_id': 'github_benchmarks',
            'enabled': True,
            'tier': 1,
            'timeout_seconds': 30,
            'max_items': 30,
            'config': {'min_stars': 50},
        },
        {
            'source_id': 'openreview_benchmarks',
            'enabled': True,
            'tier': 1,
            'timeout_seconds': 30,
            'max_items': 50,
            'config': {'limit': 30},
        },
        {
            'source_id': 'eval_frameworks',
            'enabled': True,
            'tier': 1,
            'timeout_seconds': 30,
            'max_items': 50,
            'config': {'max_per_repo': 40},
        },
        {
            'source_id': 'awesome_eval_lists',
            'enabled': True,
            'tier': 1,
            'timeout_seconds': 30,
            'max_items': 40,
            'config': {'max_per_list': 25},
        },
        {
            'source_id': 'web_search',
            'enabled': True,
            'tier': 1,
            'timeout_seconds': 45,
            'max_items': 40,
            'config': {
                'max_queries_per_run': 4,
                'max_results_per_query': 6,
                'search_depth': 'basic',
            },
        },
    ],
}

DEFAULT_DISCOVERED_STATE: dict[str, Any] = {
    'version': 1,
    'updated_at': '',
    'seen': {},
    'catalog': [],
    'watch': [],
    'papers': [],
}

DEFAULT_REVIEWED_STATE: dict[str, Any] = {
    'version': 1,
    'updated_at': '',
    'items': {},
}

_TRACKING_PARAMS = frozenset(
    {
        'fbclid',
        'gclid',
        'yclid',
        'mc_cid',
        'mc_eid',
        'ref',
        'ref_src',
        'si',
        '_hsenc',
        '_hsmi',
    }
)
_ARXIV_ID_RE = re.compile(r'(\d{4}\.\d{4,5})(?:v\d+)?', re.IGNORECASE)
_ARXIV_PDF_PATH_RE = re.compile(r'^/pdf/([^/]+?)(?:\.pdf)?/?$', re.IGNORECASE)
_INLINE_URL_RE = re.compile(r'https?://[^\s<>"\'\)\],;]+', re.IGNORECASE)


def extract_project_urls(
    text: str,
    extra_urls: list[str] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Extract non-blocked ``(project_urls, github_urls, hf_urls)`` from paper text/metadata."""
    raw_urls = list(_INLINE_URL_RE.findall(text or '')) + list(extra_urls or [])
    project_urls: list[str] = []
    github_urls: list[str] = []
    hf_urls: list[str] = []
    seen: set[str] = set()

    for raw in raw_urls:
        cleaned = raw.rstrip('.,;:)')
        canon = canonicalize_url(cleaned)
        if not canon or canon in seen:
            continue
        host = urlsplit(canon).netloc.lower()
        if _host_matches(host, _BLOCKED_DOMAINS) or _host_matches(host, _LOW_SIGNAL_DOMAINS):
            continue
        if host in {'arxiv.org', 'doi.org', 'dx.doi.org', 'creativecommons.org', 'orcid.org'}:
            continue
        if canon.startswith('https://huggingface.co/papers/'):
            continue
        seen.add(canon)
        if host == 'github.com':
            github_urls.append(canon)
        elif host == 'huggingface.co':
            hf_urls.append(canon)
        else:
            project_urls.append(canon)
    return project_urls, github_urls, hf_urls

_STRONG_EVAL_TERMS = (
    'benchmark',
    'leaderboard',
    'evaluation',
    'evals',
    'eval',
    'harness',
    'arena',
    'mmlu',
    'helm',
    'eval-suite',
    'suite',
)
_SECONDARY_EVAL_TERMS = (
    'score',
    'metric',
    'accuracy',
    'pass@',
    'sota',
    'task',
    'reasoning',
    'coding',
    'agent',
    'multimodal',
    'llm',
    'dataset',
)
_NEGATIVE_TERMS = (
    'tutorial',
    'blog',
    'guide',
    'opinion',
    'podcast',
    'weekly',
    'roundup',
    'newsletter',
    'hiring',
    'jobs',
    'course',
    'cheatsheet',
    'crypto',
    'meme',
    'horoscope',
)
_LOW_SIGNAL_DOMAINS = (
    'medium.com',
    'substack.com',
    'towardsdatascience.com',
    'youtube.com',
    'youtu.be',
    'reddit.com',
)
_BLOCKED_DOMAINS = frozenset(
    {
        'pokemon.tv',
        'twitch.tv',
        'tiktok.com',
        'instagram.com',
        'facebook.com',
        'pinterest.com',
        'quora.com',
        'imdb.com',
        'fandom.com',
        'ign.com',
        'espn.com',
        'amazon.com',
        'ebay.com',
        'etsy.com',
        'netflix.com',
        'spotify.com',
    }
)
_OFF_TOPIC_CONCEPT_TERMS = (
    'pokemon',
    'pokémon',
    'anime',
    'tv show',
    'movie',
    'celebrity',
    'recipe',
    'horoscope',
    'casino',
    'gambling',
    'betting',
    'coupon',
    'shopping',
    'esports',
    'fantasy football',
)
_AI_CONCEPT_TERMS = (
    'llm',
    'llms',
    'language model',
    'foundation model',
    'vlm',
    'multimodal',
    'agent',
    'agents',
    'agentic',
    'neural',
    'transformer',
    'reasoning',
    'coding',
    'robotics',
    'benchmark',
    'leaderboard',
    'evaluation',
    'eval',
    'evals',
    'model',
    'models',
    'swe',
    'kernel',
    'ai',
    'ml',
)
_BENCHMARK_INTRO_PHRASES = (
    'we introduce',
    'we propose',
    'we present',
    'we release',
    'new benchmark',
    'benchmark suite',
    'evaluation suite',
    'open-source benchmark',
    'dataset and benchmark',
    'leaderboard',
)
_TRUSTED_EVAL_HOSTS = (
    'huggingface.co',
    'arxiv.org',
    'epoch.ai',
    'github.com',
    'allenai.org',
    'labs.scale.com',
    'scale.com',
    'surgehq.ai',
    'together.ai',
    'cursor.com',
    'zapier.com',
    'spylab.ai',
    'robocurve.org',
    'datacurve.ai',
    'runrehearsals.com',
    'research.nvidia.com',
    'anthropic.com',
    'openai.com',
    'deepmind.google',
    'vals.ai',
    'livebench.ai',
    'lmarena.ai',
    'crfm.stanford.edu',
    'opencompass.org.cn',
    'evalplus.github.io',
    'livecodebench.github.io',
    'vellum.ai',
    'os-world.github.io',
    'matharena.ai',
    'video-mme.github.io',
    'scalingintelligence.stanford.edu',
    'grayswan.ai',
    'mlcommons.org',
    'openreview.net',
)

_BUILTIN_ADAPTER_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ('epoch_ai', ('epoch.ai/data/',)),
    ('livebench', ('livebench.ai',)),
    ('helm', ('crfm.stanford.edu/helm',)),
    ('hfopenllm_v2', ('huggingface.co/spaces/open-llm-leaderboard',)),
    ('arc_agi', ('arcprize.org',)),
    ('bfcl', ('gorilla.cs.berkeley.edu/leaderboard',)),
    ('aider_polyglot', ('aider.chat/docs/leaderboards',)),
    ('artificial_analysis', ('artificialanalysis.ai',)),
    ('vals_ai', ('vals.ai',)),
    ('hal', ('hal.cs.princeton.edu',)),
    ('swe_bench_verified', ('swebench.com',)),
    ('vectara_hallucination_leaderboard', ('huggingface.co/spaces/vectara/leaderboard',)),
    ('rewardbench', ('huggingface.co/spaces/allenai/reward-bench',)),
    ('open_medical_llm', ('huggingface.co/spaces/openlifescienceai/open_medical_llm_leaderboard',)),
)


def is_covered_by_builtin_adapter(
    url: str,
    *,
    known_source_urls: set[str] | None = None,
) -> str:
    """Return adapter key or ``known_source`` if ``url`` is already covered."""
    canon = canonicalize_url(url).lower()
    if not canon:
        return ''
    for adapter_key, needles in _BUILTIN_ADAPTER_PATTERNS:
        if any(needle in canon for needle in needles):
            return f'already_covered_by_adapter:{adapter_key}'
    if known_source_urls and canon in known_source_urls:
        return 'known_source'
    return ''


def canonicalize_url(url: str) -> str:
    """Normalize URL scheme, tracking params, trailing slash, GitHub .git, and arXiv /pdf/."""
    raw = (url or '').strip()
    if not raw:
        return ''
    if raw.startswith('//'):
        raw = 'https:' + raw
    elif '://' not in raw and '.' in raw.split('/')[0]:
        raw = 'https://' + raw

    parts = urlsplit(raw)
    scheme = parts.scheme.lower()
    if scheme in {'http', 'https', ''}:
        scheme = 'https'

    netloc = parts.netloc.lower()
    if netloc.endswith(':80') and scheme == 'https':
        netloc = netloc[:-3]
    elif netloc.endswith(':443'):
        netloc = netloc[:-4]

    path = parts.path or ''

    # Strip trailing slashes first
    if path != '/':
        path = path.rstrip('/')
    else:
        path = ''

    # Normalize arXiv hosts and /pdf/ -> /abs/
    if netloc in {'arxiv.org', 'www.arxiv.org', 'export.arxiv.org'}:
        netloc = 'arxiv.org'
        m_pdf = _ARXIV_PDF_PATH_RE.match(path)
        if m_pdf:
            path = f'/abs/{m_pdf.group(1)}'

    # Normalize GitHub .git suffix
    if netloc in {'github.com', 'www.github.com'}:
        netloc = 'github.com'
        if path.lower().endswith('.git'):
            path = path[:-4]

    # Strip UTM and tracking query params
    kept_params = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not k.lower().startswith('utm_') and k.lower() not in _TRACKING_PARAMS
    ]
    query = urlencode(sorted(kept_params)) if kept_params else ''

    return urlunsplit((scheme, netloc, path, query, ''))


def _compute_candidate_id(canonical_url: str, source_id: str, external_id: str) -> str:
    key = canonical_url or f'{source_id}:{external_id}'
    return hashlib.sha256(key.encode('utf-8')).hexdigest()[:16]


@dataclass
class DiscoveredCandidate:
    """Raw candidate emitted by a Stage A source reader."""

    source_id: str
    external_id: str
    kind: str  # "benchmark" | "leaderboard" | "paper" | "harness_task"
    title: str
    url: str
    organization: str = ''
    description: str = ''
    published_at: str = ''
    raw_meta: dict[str, Any] = field(default_factory=dict)
    candidate_id: str = ''

    def __post_init__(self) -> None:
        if not self.candidate_id:
            self.candidate_id = _compute_candidate_id(
                self.canonical_url,
                self.source_id,
                self.external_id,
            )

    @property
    def canonical_url(self) -> str:
        return canonicalize_url(self.url)


@dataclass
class ReaderOutput:
    """Optional structured return value from a source reader."""

    candidates: list[DiscoveredCandidate]
    next_cursor: str | None = None
    new_seen_ids: list[str] = field(default_factory=list)


@dataclass
class DiscoveryRunSummary:
    """Summary counters and errors for a discovery run."""

    sources_run: int = 0
    sources_failed: int = 0
    stageA_candidates: int = 0
    new_catalog: int = 0
    new_watch: int = 0
    new_papers: int = 0
    known_finds: int = 0
    same_name_conflicts: int = 0
    skipped_reviewed: int = 0
    expired_watch: int = 0
    deferred_task: int = 0
    errors: list[str] = field(default_factory=list)


SourceReader = Callable[
    [dict[str, Any], dict[str, Any]],
    list[DiscoveredCandidate] | ReaderOutput,
]

READER_REGISTRY: dict[str, SourceReader] = {}


def register_reader(source_id: str) -> Callable[[SourceReader], SourceReader]:
    """Decorator registering a Tier 1/2 source reader under ``source_id``."""

    def _decorator(fn: SourceReader) -> SourceReader:
        READER_REGISTRY[source_id] = fn
        return fn

    return _decorator


def load_all_readers() -> dict[str, SourceReader]:
    """Import built-in Tier 1 source modules so ``READER_REGISTRY`` is populated."""
    import leagent_eee.discover.sources  # noqa: F401

    return READER_REGISTRY


def coerce_timeout(
    raw: Any,
    default: float = 30.0,
    *,
    cap: float | None = None,
) -> float:
    """Safely parse a timeout value, falling back to ``default`` on None/invalid/<=0."""
    if raw is None or isinstance(raw, bool):
        val = default
    else:
        try:
            val = float(raw)
        except (TypeError, ValueError):
            val = default
    if not math.isfinite(val) or val <= 0:
        val = default
    if cap is not None:
        val = min(val, cap)
    return val


def fetch_bytes(
    url: str,
    *,
    fetcher: Callable[[str], Any] | None = None,
    timeout: float = 20.0,
    headers: dict[str, str] | None = None,
) -> bytes:
    """Fetch raw bytes from ``url`` via injectable ``fetcher`` or bounded ``httpx``."""
    if fetcher is not None:
        res = fetcher(url)
        if isinstance(res, bytes):
            return res
        if isinstance(res, str):
            return res.encode('utf-8')
        if isinstance(res, (dict, list)):
            return json.dumps(res).encode('utf-8')
        raise TypeError(f'Unsupported fetcher return type: {type(res).__name__}')

    req_headers = {'User-Agent': DEFAULT_USER_AGENT}
    if headers:
        req_headers.update(headers)
    with httpx.Client(
        timeout=timeout,
        headers=req_headers,
        follow_redirects=True,
    ) as client:
        resp = client.get(url)
        resp.raise_for_status()
        return resp.content


def fetch_text(
    url: str,
    *,
    fetcher: Callable[[str], Any] | None = None,
    timeout: float = 20.0,
    headers: dict[str, str] | None = None,
) -> str:
    """Fetch UTF-8 text from ``url`` via injectable ``fetcher`` or ``httpx``."""
    if fetcher is not None:
        res = fetcher(url)
        if isinstance(res, str):
            return res
        if isinstance(res, bytes):
            return res.decode('utf-8', errors='replace')
        if isinstance(res, (dict, list)):
            return json.dumps(res)
        raise TypeError(f'Unsupported fetcher return type: {type(res).__name__}')
    return fetch_bytes(url, timeout=timeout, headers=headers).decode('utf-8', errors='replace')


def fetch_json(
    url: str,
    *,
    fetcher: Callable[[str], Any] | None = None,
    timeout: float = 20.0,
    headers: dict[str, str] | None = None,
) -> Any:
    """Fetch and decode JSON from ``url`` via injectable ``fetcher`` or ``httpx``."""
    if fetcher is not None:
        res = fetcher(url)
        if isinstance(res, (dict, list)):
            return res
        if isinstance(res, bytes):
            return json.loads(res.decode('utf-8'))
        if isinstance(res, str):
            return json.loads(res)
        raise TypeError(f'Unsupported fetcher return type: {type(res).__name__}')
    raw = fetch_bytes(url, timeout=timeout, headers=headers)
    return json.loads(raw.decode('utf-8'))


def _host_matches(host: str, domain_set: frozenset[str] | tuple[str, ...]) -> bool:
    h = (host or '').lower().strip('.')
    if not h:
        return False
    return any(h == d or h.endswith(f'.{d}') for d in domain_set)


_PRODUCT_PITCH_PATH_TOKENS = (
    '/pricing',
    '/book-demo',
    '/request-demo',
    '/contact-sales',
    '/waitlist',
    '/signup',
)
_PRODUCT_PITCH_PHRASES = (
    'book a demo',
    'request a demo',
    'schedule a demo',
    'enterprise pricing',
    'start your free trial',
    'contact sales',
)
_EVAL_KEEP_HINTS = (
    'eval',
    'benchmark',
    'leaderboard',
    'mmlu',
    'swe-bench',
    'arena',
    'arxiv',
)


def is_off_topic_or_blocked(
    url: str,
    title: str = '',
    description: str = '',
) -> str:
    """Return a non-empty rejection reason if ``url``/text is blocked or off-topic."""
    canon_url = canonicalize_url(url).lower()
    host = urlsplit(canon_url).netloc if canon_url else ''
    path = urlsplit(canon_url).path if canon_url else ''
    if _host_matches(host, _BLOCKED_DOMAINS):
        return 'blocked_domain'

    text = f'{title} {description}'.lower()
    words = set(re.findall(r'[a-z0-9@_-]+', text))
    trusted_host = _host_matches(host, _TRUSTED_EVAL_HOSTS)
    if not trusted_host and any(term in words or term in text for term in _OFF_TOPIC_CONCEPT_TERMS):
        return 'off_topic_concept'
    if not trusted_host:
        has_eval_hint = any(h in canon_url or h in text for h in _EVAL_KEEP_HINTS)
        if not has_eval_hint and (
            any(tok in path for tok in _PRODUCT_PITCH_PATH_TOKENS)
            or any(phrase in text for phrase in _PRODUCT_PITCH_PHRASES)
        ):
            return 'product_pitch_or_marketing'
    return ''


def compute_domain_yield_adjustments(reviewed_state: dict[str, Any] | None) -> dict[str, float]:
    """Compute per-host score adjustments from historical review outcomes."""
    items = (reviewed_state or {}).get('items') or {}
    if not isinstance(items, dict):
        return {}
    counts: dict[str, list[int]] = {}  # host -> [accepted, rejected]
    for entry in items.values():
        if not isinstance(entry, dict):
            continue
        raw_url = str(entry.get('canonical_url') or entry.get('url') or '').strip()
        if not raw_url:
            continue
        host = urlsplit(canonicalize_url(raw_url)).netloc.lower()
        if not host:
            continue
        decision = str(entry.get('decision') or '').strip().lower()
        bucket = counts.setdefault(host, [0, 0])
        if decision in {'accepted', 'approved', 'published'}:
            bucket[0] += 1
        elif decision in {'rejected', 'declined'}:
            bucket[1] += 1

    adjustments: dict[str, float] = {}
    for host, (acc, rej) in counts.items():
        total = acc + rej
        if total < 3:
            continue
        acc_rate = acc / total
        rej_rate = rej / total
        if acc_rate >= 0.6:
            adjustments[host] = round(min(0.12, 0.06 + 0.06 * acc_rate), 4)
        elif rej_rate >= 0.8:
            adjustments[host] = round(-min(0.20, 0.20 * rej_rate), 4)
    return adjustments


def check_url_liveness(url: str, *, timeout: float = 8.0) -> bool:
    """Lightweight HTTP liveness & content-type check (returns False for 404/410/binary)."""
    import httpx  # noqa: PLC0415

    if not url or not url.lower().startswith(('http://', 'https://')):
        return False
    bad_prefixes = ('application/zip', 'application/octet-stream', 'image/', 'video/', 'audio/')
    try:
        with httpx.Client(follow_redirects=True, timeout=timeout) as client:
            resp = client.head(url)
            if resp.status_code == 405:
                resp = client.get(url, headers={'Range': 'bytes=0-1023'})
            if resp.status_code in {404, 410} or resp.status_code >= 500:
                return False
            if resp.status_code == 403:
                return False
            ctype = str(resp.headers.get('content-type') or '').lower().split(';', 1)[0].strip()
            if ctype and any(ctype.startswith(bp) for bp in bad_prefixes):
                return False
            return 200 <= resp.status_code < 400
    except Exception:
        return False


def score_candidate(
    cand: DiscoveredCandidate,
    *,
    domain_adjustments: dict[str, float] | None = None,
) -> float:
    """Deterministic zero-AI heuristic score in ``[0.0, 1.0]`` with concept & domain gating."""
    canon_url = canonicalize_url(cand.url).lower()
    host = urlsplit(canon_url).netloc if canon_url else ''

    if is_off_topic_or_blocked(cand.url, cand.title, cand.description):
        return 0.0

    text = f'{cand.title} {cand.description}'.lower()
    words = set(re.findall(r'[a-z0-9@_-]+', text))
    trusted_host = _host_matches(host, _TRUSTED_EVAL_HOSTS)

    kind_base = {
        'leaderboard': 0.45,
        'benchmark': 0.40,
        'harness_task': 0.40,
        'paper': 0.20,
    }.get(cand.kind, 0.30)
    score = kind_base

    if 'huggingface.co/datasets/' in canon_url or 'huggingface.co/spaces/' in canon_url:
        score += 0.20
    elif 'epoch.ai/' in canon_url and 'epoch.ai/data/benchmarks/' not in canon_url and not cand.raw_meta.get('synthetic_url'):
        score += 0.20
    elif 'github.com/' in canon_url:
        score += 0.15
    elif 'arxiv.org/' in canon_url:
        score += 0.10
    elif trusted_host:
        score += 0.20
    elif canon_url:
        score += 0.05

    strong_hits = sum(1 for term in _STRONG_EVAL_TERMS if term in words or term in text)
    if cand.kind == 'paper':
        # Papers need benchmark-introduction / artifact signals, not just mentioning "evaluation"
        intro_hits = sum(1 for phrase in _BENCHMARK_INTRO_PHRASES if phrase in text)
        has_artifact = bool(
            cand.raw_meta.get('project_urls')
            or cand.raw_meta.get('github_urls')
            or cand.raw_meta.get('hf_urls')
            or 'github.com/' in text
            or 'huggingface.co/' in text
        )
        if intro_hits >= 1 and strong_hits >= 1:
            score += 0.20
        elif strong_hits >= 2:
            score += 0.15
        elif strong_hits == 1:
            score += 0.05
        if has_artifact:
            score += 0.10
    else:
        if strong_hits >= 2:
            score += 0.25
        elif strong_hits == 1:
            score += 0.15

    sec_hits = sum(1 for term in _SECONDARY_EVAL_TERMS if term in words or term in text)
    score += min(0.10, sec_hits * 0.05)

    if cand.organization.strip():
        score += 0.05

    upvotes = cand.raw_meta.get('upvotes') or cand.raw_meta.get('likes') or cand.raw_meta.get('stars') or 0
    try:
        if int(upvotes) >= 15:
            score += 0.10
        elif int(upvotes) >= 10:
            score += 0.05
    except (TypeError, ValueError):
        pass

    neg_hits = sum(1 for term in _NEGATIVE_TERMS if term in words)
    if neg_hits >= 2:
        score -= 0.35
    elif neg_hits == 1:
        score -= 0.25

    if _host_matches(host, _LOW_SIGNAL_DOMAINS):
        score -= 0.20

    # Concept gate: require at least one AI/ML concept signal or trusted eval host to promote
    has_ai_concept = trusted_host or any(term in words or term in text for term in _AI_CONCEPT_TERMS)
    if not has_ai_concept:
        score = min(score, 0.40)

    if domain_adjustments and host in domain_adjustments:
        score += domain_adjustments[host]

    return round(max(0.0, min(1.0, score)), 4)


def _utc_now(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts or not isinstance(ts, str):
        return None
    cleaned = ts.strip()
    if not cleaned:
        return None
    if cleaned.endswith('Z'):
        cleaned = cleaned[:-1] + '+00:00'
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _append_seen_ids(
    seen_entry: dict[str, Any],
    new_ids: list[str],
    *,
    limit: int = SEEN_WINDOW_LIMIT,
) -> None:
    existing_list = list(seen_entry.get('seen_ids') or [])
    existing_set = set(existing_list)
    for item_id in new_ids:
        if item_id and item_id not in existing_set:
            existing_list.append(item_id)
            existing_set.add(item_id)
    if len(existing_list) > limit:
        existing_list = existing_list[-limit:]
    seen_entry['seen_ids'] = existing_list


def stageA(
    sources_cfg: list[dict[str, Any]],
    discovered_state: dict[str, Any],
    *,
    reader_overrides: dict[str, SourceReader] | None = None,
    only_sources: set[str] | None = None,
    now: datetime | None = None,
) -> tuple[list[DiscoveredCandidate], dict[str, str]]:
    """Run all enabled Stage A source readers with non-blocking timeouts and seen-ID dedup."""
    load_all_readers()
    now_iso = _utc_now(now).isoformat()
    seen_map: dict[str, Any] = discovered_state.setdefault('seen', {})
    collected: list[DiscoveredCandidate] = []
    errors: dict[str, str] = {}

    for src in sources_cfg:
        if not src.get('enabled', True):
            continue
        source_id = str(src.get('source_id', '')).strip()
        if not source_id:
            continue
        if only_sources is not None and source_id not in only_sources:
            continue

        reader = (reader_overrides or {}).get(source_id) or READER_REGISTRY.get(source_id)
        if reader is None:
            errors[source_id] = f'No reader registered for source_id={source_id!r}'
            continue

        seen_entry = seen_map.setdefault(
            source_id,
            {'cursor': '', 'seen_ids': [], 'last_run_at': ''},
        )
        timeout_s = coerce_timeout(src.get('timeout_seconds'), 30.0)

        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        fut = pool.submit(reader, dict(src), dict(seen_entry))
        try:
            raw_result = fut.result(timeout=timeout_s)
        except concurrent.futures.TimeoutError:
            fut.cancel()
            errors[source_id] = f'Timed out after {timeout_s}s'
            continue
        except Exception as exc:
            errors[source_id] = f'{type(exc).__name__}: {exc}'
            continue
        finally:
            # Never use `with ThreadPoolExecutor(...)` which waits on hung reader threads.
            pool.shutdown(wait=False, cancel_futures=True)

        if isinstance(raw_result, ReaderOutput):
            cands = list(raw_result.candidates)
            next_cursor = raw_result.next_cursor
            extra_seen = list(raw_result.new_seen_ids)
        else:
            cands = list(raw_result)
            next_cursor = None
            extra_seen = []

        max_items = src.get('max_items')
        if isinstance(max_items, int) and not isinstance(max_items, bool) and max_items > 0:
            cands = cands[:max_items]

        existing_seen = set(seen_entry.get('seen_ids') or [])
        batch_seen: list[str] = []
        batch_seen_set: set[str] = set()

        for cand in cands:
            ext_id = str(cand.external_id)
            if ext_id in existing_seen or ext_id in batch_seen_set:
                continue
            collected.append(cand)
            batch_seen.append(ext_id)
            batch_seen_set.add(ext_id)

        _append_seen_ids(seen_entry, batch_seen + extra_seen)
        seen_entry['last_run_at'] = now_iso
        if next_cursor is not None:
            seen_entry['cursor'] = next_cursor

    return collected, errors


def _extract_arxiv_id(cand: DiscoveredCandidate, cand_url: str) -> str:
    raw_id = str(cand.raw_meta.get('arxiv_id') or '').strip()
    if raw_id:
        m = _ARXIV_ID_RE.search(raw_id)
        if m:
            return m.group(1)
    if 'arxiv.org' in cand_url.lower():
        m = _ARXIV_ID_RE.search(cand_url)
        if m:
            return m.group(1)
    return ''


def _benchmark_urls(bm: dict[str, Any]) -> set[str]:
    urls: set[str] = set()
    links = bm.get('links') or {}
    if isinstance(links, dict):
        for val in links.values():
            if isinstance(val, str) and val.strip():
                urls.add(canonicalize_url(val))
    source_data = bm.get('source_data') or {}
    if isinstance(source_data, dict):
        hf_repo = source_data.get('hf_repo')
        if isinstance(hf_repo, str) and hf_repo.strip():
            urls.add(canonicalize_url(f'https://huggingface.co/datasets/{hf_repo.strip()}'))
        sd_urls = source_data.get('url')
        if isinstance(sd_urls, list):
            for u in sd_urls:
                if isinstance(u, str) and u.strip():
                    urls.add(canonicalize_url(u))
    source_meta = bm.get('source_metadata') or {}
    if isinstance(source_meta, dict):
        org_url = source_meta.get('source_organization_url')
        if isinstance(org_url, str) and org_url.strip():
            urls.add(canonicalize_url(org_url))
    return {u for u in urls if u}


def _match_known_benchmark(
    cand: DiscoveredCandidate,
    cand_url: str,
    catalog: CatalogStore | Any,
    source_urls: dict[str, dict[str, Any]],
) -> str | None:
    if cand_url and hasattr(catalog, 'find_benchmark_by_url'):
        bm = catalog.find_benchmark_by_url(cand_url)
        if not bm and cand.url and cand.url != cand_url:
            bm = catalog.find_benchmark_by_url(cand.url)
        if bm:
            return str(bm.get('benchmark_id') or bm.get('evaluation_name') or cand_url)

    arxiv_id = _extract_arxiv_id(cand, cand_url)
    if arxiv_id and hasattr(catalog, 'get_benchmark'):
        bm = catalog.get_benchmark(arxiv_id)
        if bm:
            return str(bm.get('benchmark_id') or arxiv_id)

    if cand_url and hasattr(catalog, 'load_benchmarks'):
        try:
            all_bms = catalog.load_benchmarks() or {}
        except Exception:
            all_bms = {}
        for bm_id, bm in all_bms.items():
            if isinstance(bm, dict) and cand_url in _benchmark_urls(bm):
                return str(bm.get('benchmark_id') or bm_id)

    if cand_url and cand_url in source_urls:
        src_entry = source_urls[cand_url]
        return str(src_entry.get('benchmark_id') or src_entry.get('source_id') or cand_url)

    return None


def _build_candidate_record(
    cand: DiscoveredCandidate,
    *,
    cand_id: str,
    cand_url: str,
    score: float,
    match_status: str,
    matched_benchmark_id: str | None,
    bucket: str,
    status: str,
    now_iso: str,
    expires_at: str | None,
) -> dict[str, Any]:
    return {
        'candidate_id': cand_id,
        'source_id': cand.source_id,
        'external_id': cand.external_id,
        'kind': cand.kind,
        'title': cand.title,
        'url': cand.url,
        'canonical_url': cand_url,
        'organization': cand.organization,
        'description': cand.description,
        'published_at': cand.published_at,
        'score': round(float(score), 4),
        'stage': 'stageB',
        'match_status': match_status,
        'matched_benchmark_id': matched_benchmark_id,
        'bucket': bucket,
        'first_seen_at': now_iso,
        'last_seen_at': now_iso,
        'expires_at': expires_at,
        'status': status,
        'raw_meta': dict(cand.raw_meta),
    }


def _link_sibling_candidates(
    catalog_list: list[dict[str, Any]],
    papers_list: list[dict[str, Any]],
) -> None:
    """Link papers and external project/leaderboard URLs sharing an arXiv ID."""
    cat_by_url: dict[str, dict[str, Any]] = {}
    cat_by_arxiv: dict[str, list[dict[str, Any]]] = {}
    for c in catalog_list:
        cu = canonicalize_url(str(c.get('canonical_url') or c.get('url') or ''))
        if cu:
            cat_by_url[cu] = c
        meta = c.get('raw_meta') or {}
        if isinstance(meta, dict):
            aid = str(meta.get('arxiv_id') or '').strip()
            if aid:
                cat_by_arxiv.setdefault(aid, []).append(c)

    for p in papers_list:
        meta = p.setdefault('raw_meta', {})
        if not isinstance(meta, dict):
            continue
        p_url = canonicalize_url(str(p.get('canonical_url') or p.get('url') or ''))
        aid = str(meta.get('arxiv_id') or '').strip()
        if not aid and 'arxiv.org' in p_url:
            m = _ARXIV_ID_RE.search(p_url)
            if m:
                aid = m.group(1)

        siblings: list[str] = list(meta.get('sibling_urls') or [])
        preferred_lb = ''
        for proj_u in meta.get('project_urls') or []:
            cu = canonicalize_url(str(proj_u))
            if cu and cu != p_url and cu not in siblings:
                siblings.append(cu)
            if cu in cat_by_url and not preferred_lb:
                preferred_lb = cu
        if aid and aid in cat_by_arxiv:
            for c_item in cat_by_arxiv[aid]:
                cu = canonicalize_url(str(c_item.get('canonical_url') or c_item.get('url') or ''))
                if cu and cu not in siblings:
                    siblings.append(cu)
                if cu and not preferred_lb:
                    preferred_lb = cu

        if siblings:
            meta['sibling_urls'] = siblings
        if preferred_lb:
            meta['preferred_leaderboard_url'] = preferred_lb


def stageB(
    candidates: list[DiscoveredCandidate],
    *,
    catalog: CatalogStore | Any,
    discovered_state: dict[str, Any],
    reviewed_state: dict[str, Any],
    now: datetime | None = None,
    stageA_errors: dict[str, str] | None = None,
    sources_run: int = 0,
    check_liveness: bool = False,
    liveness_checker: Callable[[str], bool] | None = None,
    settings: dict[str, Any] | None = None,
) -> DiscoveryRunSummary:
    """Filter, deduplicate, classify, score, and expire discovery candidates."""
    now_dt = _utc_now(now)
    now_iso = now_dt.isoformat()
    eff_settings = settings if isinstance(settings, dict) else {}
    allowed_tasks = eff_settings.get('allowed_tasks') or ['llm']
    on_disallowed_task = str(eff_settings.get('on_disallowed_task') or 'tag_and_ingest').strip().lower()

    catalog_list: list[dict[str, Any]] = discovered_state.setdefault('catalog', [])
    watch_list: list[dict[str, Any]] = discovered_state.setdefault('watch', [])
    papers_list: list[dict[str, Any]] = discovered_state.setdefault('papers', [])
    seen_map: dict[str, Any] = discovered_state.setdefault('seen', {})

    summary = DiscoveryRunSummary(
        sources_run=sources_run,
        sources_failed=len(stageA_errors or {}),
        stageA_candidates=len(candidates),
        errors=[f'{k}: {v}' for k, v in (stageA_errors or {}).items()],
    )

    # 1. Expire 14-day watch items where now >= expires_at
    kept_watch: list[dict[str, Any]] = []
    for item in watch_list:
        exp_dt = _parse_iso(item.get('expires_at'))
        if item.get('status') == 'expired':
            continue
        if exp_dt is not None and now_dt >= exp_dt:
            summary.expired_watch += 1
            src_id = str(item.get('source_id') or '')
            ext_id = str(item.get('external_id') or '')
            if src_id and ext_id:
                seen_entry = seen_map.setdefault(
                    src_id,
                    {'cursor': '', 'seen_ids': [], 'last_run_at': now_iso},
                )
                _append_seen_ids(seen_entry, [ext_id])
            continue
        kept_watch.append(item)
    watch_list[:] = kept_watch

    # 2. Build reviewed filter lookup sets
    reviewed_ids: set[str] = set()
    reviewed_urls: set[str] = set()
    reviewed_items = (reviewed_state or {}).get('items') or {}
    if isinstance(reviewed_items, dict):
        for key, entry in reviewed_items.items():
            if key:
                reviewed_ids.add(str(key))
            if isinstance(entry, dict):
                cid = entry.get('candidate_id')
                if cid:
                    reviewed_ids.add(str(cid))
                for url_field in ('canonical_url', 'url'):
                    u = canonicalize_url(str(entry.get(url_field) or ''))
                    if u:
                        reviewed_urls.add(u)

    # 3. Build cross-source dedup indices over existing buckets
    by_id: dict[str, tuple[str, dict[str, Any]]] = {}
    by_url: dict[str, tuple[str, dict[str, Any]]] = {}

    def _index_bucket(bucket_name: str, items: list[dict[str, Any]]) -> None:
        for it in items:
            cid = str(it.get('candidate_id') or '')
            curl = canonicalize_url(str(it.get('canonical_url') or it.get('url') or ''))
            if cid:
                by_id[cid] = (bucket_name, it)
            if curl:
                by_url[curl] = (bucket_name, it)

    _index_bucket('catalog', catalog_list)
    _index_bucket('papers', papers_list)
    _index_bucket('watch', watch_list)

    # 4. Build known source_registry URL map (if available)
    source_urls: dict[str, dict[str, Any]] = {}
    if hasattr(catalog, 'load_sources'):
        try:
            for src_entry in catalog.load_sources() or []:
                if not isinstance(src_entry, dict):
                    continue
                for u_raw in [src_entry.get('url'), *(src_entry.get('known_eval_urls') or [])]:
                    if isinstance(u_raw, str) and u_raw.strip():
                        cu = canonicalize_url(u_raw)
                        if cu:
                            source_urls[cu] = src_entry
        except Exception:
            pass

    domain_adjustments = compute_domain_yield_adjustments(reviewed_state)
    eff_liveness = liveness_checker or (check_url_liveness if check_liveness else None)
    liveness_cache: dict[str, bool] = {}

    def _is_live(url: str) -> bool:
        if eff_liveness is None or not url:
            return True
        if url not in liveness_cache:
            try:
                liveness_cache[url] = bool(eff_liveness(url))
            except Exception:
                liveness_cache[url] = False
        return liveness_cache[url]

    # 5. Process candidates
    for cand in candidates:
        cand_url = canonicalize_url(cand.url)
        cand_id = cand.candidate_id or _compute_candidate_id(
            cand_url,
            cand.source_id,
            cand.external_id,
        )

        # Reviewed items must never be re-queued
        if cand_id in reviewed_ids or (cand_url and cand_url in reviewed_urls):
            summary.skipped_reviewed += 1
            continue

        # Cross-source deduplication against catalog, papers, watch
        existing_hit = by_id.get(cand_id) or (by_url.get(cand_url) if cand_url else None)
        if existing_hit is not None:
            bucket_name, existing = existing_hit
            existing['last_seen_at'] = now_iso
            if cand.source_id and cand.source_id != existing.get('source_id'):
                meta = existing.setdefault('raw_meta', {})
                also = list(meta.get('also_seen_in') or [])
                if cand.source_id not in also:
                    also.append(cand.source_id)
                meta['also_seen_in'] = also

            if bucket_name == 'watch':
                new_score = max(
                    float(existing.get('score', 0.0)),
                    score_candidate(cand, domain_adjustments=domain_adjustments),
                )
                existing['score'] = round(new_score, 4)
                if cand.kind == 'paper' and new_score >= 0.45:
                    watch_list.remove(existing)
                    existing['bucket'] = 'papers'
                    existing['status'] = 'pending'
                    existing['expires_at'] = None
                    papers_list.append(existing)
                    by_id[cand_id] = ('papers', existing)
                    if cand_url:
                        by_url[cand_url] = ('papers', existing)
                    summary.new_papers += 1
                elif cand.kind != 'paper' and new_score >= 0.65:
                    watch_list.remove(existing)
                    existing['bucket'] = 'catalog'
                    existing['status'] = 'promoted'
                    existing['expires_at'] = None
                    catalog_list.append(existing)
                    by_id[cand_id] = ('catalog', existing)
                    if cand_url:
                        by_url[cand_url] = ('catalog', existing)
                    summary.new_catalog += 1
            continue

        # Known benchmark check (URL / arXiv ID / source_registry)
        known_bm_id = _match_known_benchmark(cand, cand_url, catalog, source_urls)
        if known_bm_id is not None:
            summary.known_finds += 1
            continue

        # Same-name collision check against catalog
        if cand.title.strip() and hasattr(catalog, 'find_benchmarks_by_name'):
            name_matches = catalog.find_benchmarks_by_name(cand.title) or []
            if name_matches:
                matched = name_matches[0]
                matched_urls = _benchmark_urls(matched)
                if cand_url and cand_url in matched_urls:
                    summary.known_finds += 1
                    continue

                matched_id = str(
                    matched.get('benchmark_id')
                    or matched.get('evaluation_name')
                    or cand.title
                )
                cand_score = score_candidate(cand, domain_adjustments=domain_adjustments)
                conflict_rec = _build_candidate_record(
                    cand,
                    cand_id=cand_id,
                    cand_url=cand_url,
                    score=cand_score,
                    match_status='other_with_same_name',
                    matched_benchmark_id=matched_id,
                    bucket='catalog',
                    status='conflict',
                    now_iso=now_iso,
                    expires_at=None,
                )
                catalog_list.append(conflict_rec)
                by_id[cand_id] = ('catalog', conflict_rec)
                if cand_url:
                    by_url[cand_url] = ('catalog', conflict_rec)
                summary.same_name_conflicts += 1
                continue

        # Score and route new candidate
        cand_score = score_candidate(cand, domain_adjustments=domain_adjustments)
        if cand_score >= 0.35 and not _is_live(cand.url):
            continue

        # Classify task/modality and tag raw_meta['task'] for downstream use
        cand_task = classify_eval_task(
            cand.title,
            cand.description,
            cand.url,
            categories=cand.raw_meta.get('categories'),
            explicit_task=cand.raw_meta.get('task'),
        )
        cand.raw_meta['task'] = cand_task
        if not is_task_allowed(cand_task, allowed_tasks) and on_disallowed_task == 'defer':
            if cand_score >= 0.35:
                rec = _build_candidate_record(
                    cand,
                    cand_id=cand_id,
                    cand_url=cand_url,
                    score=cand_score,
                    match_status='new',
                    matched_benchmark_id=None,
                    bucket='watch',
                    status='deferred_task',
                    now_iso=now_iso,
                    expires_at=None,
                )
                watch_list.append(rec)
                by_id[cand_id] = ('watch', rec)
                if cand_url:
                    by_url[cand_url] = ('watch', rec)
                summary.deferred_task += 1
            continue

        if cand.kind == 'paper' and cand_score >= 0.45:
            rec = _build_candidate_record(
                cand,
                cand_id=cand_id,
                cand_url=cand_url,
                score=cand_score,
                match_status='new',
                matched_benchmark_id=None,
                bucket='papers',
                status='pending',
                now_iso=now_iso,
                expires_at=None,
            )
            papers_list.append(rec)
            by_id[cand_id] = ('papers', rec)
            if cand_url:
                by_url[cand_url] = ('papers', rec)
            summary.new_papers += 1
        elif cand_score >= 0.65:
            rec = _build_candidate_record(
                cand,
                cand_id=cand_id,
                cand_url=cand_url,
                score=cand_score,
                match_status='new',
                matched_benchmark_id=None,
                bucket='catalog',
                status='pending',
                now_iso=now_iso,
                expires_at=None,
            )
            catalog_list.append(rec)
            by_id[cand_id] = ('catalog', rec)
            if cand_url:
                by_url[cand_url] = ('catalog', rec)
            summary.new_catalog += 1
        elif cand_score >= 0.35:
            expires_iso = (now_dt + timedelta(days=WATCH_TTL_DAYS)).isoformat()
            rec = _build_candidate_record(
                cand,
                cand_id=cand_id,
                cand_url=cand_url,
                score=cand_score,
                match_status='new',
                matched_benchmark_id=None,
                bucket='watch',
                status='watching',
                now_iso=now_iso,
                expires_at=expires_iso,
            )
            watch_list.append(rec)
            by_id[cand_id] = ('watch', rec)
            if cand_url:
                by_url[cand_url] = ('watch', rec)
            summary.new_watch += 1
        # < 0.35: dropped (external_id already recorded in seen_ids by stageA)

    _link_sibling_candidates(catalog_list, papers_list)
    discovered_state['updated_at'] = now_iso
    return summary


def _make_state_store(config: LeagentConfig) -> StateStore:
    try:
        return StateStore(config, require_auth=not config.dry_run)
    except TypeError:
        return StateStore(config)


def run_discovery(
    config: LeagentConfig,
    *,
    store: StateStore | None = None,
    only_sources: list[str] | None = None,
    reader_overrides: dict[str, SourceReader] | None = None,
    catalog: CatalogStore | Any | None = None,
    now: datetime | None = None,
    check_liveness: bool = False,
    liveness_checker: Callable[[str], bool] | None = None,
) -> DiscoveryRunSummary:
    """Execute full Stage A -> Stage B discovery pipeline and persist ``discover/discovered.json``."""
    load_all_readers()
    state_store = store or _make_state_store(config)
    if not config.dry_run and hasattr(state_store, 'init_repo_layout'):
        state_store.init_repo_layout()

    sources_doc = state_store.read_json(
        'discover/sources.json',
        default=None,
    )
    if not isinstance(sources_doc, dict) or not isinstance(sources_doc.get('sources'), list):
        sources_doc = dict(DEFAULT_DISCOVER_SOURCES)
        sources_doc['updated_at'] = _utc_now(now).isoformat()
        state_store.write_json(
            'discover/sources.json',
            sources_doc,
            commit_message='Initialize discover/sources.json in HF StateStore',
        )
    discovered_state = state_store.read_json(
        'discover/discovered.json',
        default=DEFAULT_DISCOVERED_STATE,
    ) or dict(DEFAULT_DISCOVERED_STATE)
    reviewed_state = state_store.read_json(
        'discover/reviewed.json',
        default=DEFAULT_REVIEWED_STATE,
    ) or dict(DEFAULT_REVIEWED_STATE)

    if catalog is None:
        cs_cls = CatalogStore
        if cs_cls is None:
            from leagent_eee.registry.catalog_store import CatalogStore as cs_cls  # type: ignore[no-redef]
        catalog = cs_cls(state_store)

    sources_cfg = list(sources_doc.get('sources') or [])
    sources_dirty = False
    # Automatically register newly added built-in readers (e.g. web_search) into HF discover/sources.json.
    existing_sids = {str(s.get('source_id') or '').strip() for s in sources_cfg if isinstance(s, dict)}
    for default_src in DEFAULT_DISCOVER_SOURCES['sources']:
        dsid = str(default_src.get('source_id') or '').strip()
        if dsid and dsid not in existing_sids:
            sources_cfg.append(dict(default_src))
            existing_sids.add(dsid)
            sources_dirty = True
    if sources_dirty:
        sources_doc['sources'] = sources_cfg

    settings_cfg = sources_doc.get('settings') if isinstance(sources_doc.get('settings'), dict) else {}
    only_set = set(only_sources) if only_sources else None
    sources_attempted = sum(
        1
        for src in sources_cfg
        if src.get('enabled', True)
        and (only_set is None or src.get('source_id') in only_set)
    )

    candidates, errors = stageA(
        sources_cfg,
        discovered_state,
        reader_overrides=reader_overrides,
        only_sources=only_set,
        now=now,
    )
    summary = stageB(
        candidates,
        catalog=catalog,
        discovered_state=discovered_state,
        reviewed_state=reviewed_state,
        now=now,
        stageA_errors=errors,
        sources_run=sources_attempted,
        check_liveness=check_liveness,
        liveness_checker=liveness_checker,
        settings=settings_cfg,
    )

    # Auto-persist newly discovered org eval hubs from catalog candidates into HF discover/sources.json.
    hubs_entry = next(
        (s for s in sources_cfg if isinstance(s, dict) and s.get('source_id') == 'curated_web_hubs'),
        None,
    )
    if hubs_entry is not None:
        hub_cfg = hubs_entry.setdefault('config', {})
        hubs_list = hub_cfg.setdefault('hubs', [])
        known_hub_urls = {
            canonicalize_url(str(h.get('url') or ''))
            for h in hubs_list
            if isinstance(h, dict) and h.get('url')
        }
        now_iso = _utc_now(now).isoformat()
        for cat_item in discovered_state.get('catalog') or []:
            if not isinstance(cat_item, dict):
                continue
            rm = cat_item.get('raw_meta') if isinstance(cat_item.get('raw_meta'), dict) else {}
            hub_url = canonicalize_url(str(rm.get('suggested_org_hub') or ''))
            if not hub_url or hub_url in known_hub_urls:
                continue
            if float(cat_item.get('score') or 0.0) < 0.65:
                continue
            hubs_list.append(
                {
                    'url': hub_url,
                    'org': str(cat_item.get('organization') or ''),
                    'title': str(cat_item.get('organization') or hub_url),
                    'mode': 'hub',
                    'kind': 'leaderboard',
                    'task': str(rm.get('task') or 'llm'),
                    'auto_discovered': True,
                    'added_at': now_iso,
                }
            )
            known_hub_urls.add(hub_url)
            sources_dirty = True

    if sources_dirty:
        sources_doc['sources'] = sources_cfg
        sources_doc['updated_at'] = _utc_now(now).isoformat()
        state_store.write_json(
            'discover/sources.json',
            sources_doc,
            commit_message='Auto-sync discovery sources & org hubs in HF discover/sources.json',
        )

    state_store.write_json(
        'discover/discovered.json',
        discovered_state,
        commit_message=(
            f'Discovery run: +{summary.new_catalog} catalog, '
            f'+{summary.new_watch} watch, +{summary.new_papers} papers'
        ),
    )
    return summary
