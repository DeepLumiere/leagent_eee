"""Conversion & normalization of structured and unstructured extractions to EEE v0.3.0."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable
from urllib.parse import quote_plus, urlparse
from urllib.request import Request, urlopen

from every_eval_ever.eval_types import EvaluationLog
from every_eval_ever.helpers.eval_card_registry import Registry
from every_eval_ever.helpers.io import (
    datastore_repo_file_path,
    sanitize_filename,
)
from every_eval_ever.schema import get_schema_version
from every_eval_ever.validator.validation_core import validate_aggregate
from leagent_eee.extract.sheet_walker import ExtractedTable
from leagent_eee.registry.overlay import RegistryOverlay
from leagent_eee.state.hf_sync import DatastoreSync, StateStore

if TYPE_CHECKING:
    from leagent_eee.registry.catalog_store import CatalogStore

_KNOWN_DEV_PREFIXES: tuple[tuple[str, str], ...] = (
    ('gpt-oss', 'openai'),
    ('gpt-', 'openai'),
    ('o1-', 'openai'),
    ('o1', 'openai'),
    ('o3-', 'openai'),
    ('o3', 'openai'),
    ('o4-', 'openai'),
    ('o4', 'openai'),
    ('chatgpt', 'openai'),
    ('claude', 'anthropic'),
    ('sonnet', 'anthropic'),
    ('opus', 'anthropic'),
    ('haiku', 'anthropic'),
    ('gemini', 'google'),
    ('gemma', 'google'),
    ('grok', 'xai'),
    ('llama', 'meta-llama'),
    ('qwen', 'Qwen'),
    ('mistral', 'mistralai'),
    ('mixtral', 'mistralai'),
    ('deepseek', 'deepseek-ai'),
    ('phi-', 'microsoft'),
    ('nova', 'amazon'),
    ('command', 'cohere'),
    ('kimi', 'moonshotai'),
    ('glm-', 'zai-org'),
    ('chatglm', 'zai-org'),
    ('minimax', 'MiniMaxAI'),
    ('doubao', 'ByteDance-Seed'),
    ('ouro', 'ByteDance'),
    ('olmo', 'allenai'),
    ('nemotron', 'nvidia'),
    ('yi-', '01-ai'),
    ('falcon', 'tiiuae'),
    ('internvl', 'OpenGVLab'),
    ('llava', 'llava-hf'),
    ('qwq', 'Qwen'),
)

_CLOSED_MODEL_HINTS: tuple[str, ...] = (
    'claude',
    'sonnet',
    'opus',
    'haiku',
    'gpt-4',
    'gpt-5',
    'gpt-3.5',
    'chatgpt',
    'o1',
    'o3',
    'o4',
    'gemini',
    'grok',
    'nova-',
    'nova ',
    'command-',
    'command ',
)
_CLOSED_DEV_HINTS: frozenset[str] = frozenset({'anthropic', 'openai', 'xai'})
_OPEN_MODEL_HINTS: tuple[str, ...] = (
    'gpt-oss',
    'llama',
    'qwen',
    'deepseek',
    'mistral',
    'mixtral',
    'gemma',
    'phi-',
    'phi3',
    'phi4',
    'yi-',
    'falcon',
    'olmo',
    'nemotron',
    'starcoder',
    'codellama',
    'qwq',
)


def infer_model_deployment_and_availability(
    model_name: str,
    model_id: str | None = None,
    developer: str | None = None,
) -> tuple[str, str]:
    """Infer ``(deployment_type, model_availability)`` using EEE schema enums."""
    combined = f'{model_name} {model_id or ""}'.strip().lower()
    dev = (developer or '').strip().lower()

    if any(hint in combined for hint in _OPEN_MODEL_HINTS):
        return 'self_deployed', 'open_weights'

    if any(hint in combined for hint in _CLOSED_MODEL_HINTS) or dev in _CLOSED_DEV_HINTS:
        return 'externally_managed', 'closed_weights'

    return 'unknown', 'unknown'


def _slug_component(
    raw: str,
    fallback: str = 'leagent_eee',
    *,
    max_len: int = 80,
) -> str:
    cleaned = re.sub(r'[^A-Za-z0-9._-]+', '_', raw.strip()).strip('._-')
    sanitized = sanitize_filename(cleaned) if cleaned else ''
    if not sanitized or sanitized.lower() in {'unknown', 'data'}:
        sanitized = fallback
    if len(sanitized.encode('utf-8')) > max_len:
        digest = hashlib.sha1(raw.strip().encode('utf-8', errors='replace')).hexdigest()[:8]
        keep = max(1, max_len - len(digest) - 1)
        prefix = sanitized[:keep].rstrip('._-')
        sanitized = f'{prefix}_{digest}' if prefix else f'{fallback[:keep]}_{digest}'
    return sanitized


def _normalize_score_type(raw: Any) -> str:
    val = str(raw or '').strip().lower()
    if val in {'binary', 'bool', 'boolean'}:
        return 'binary'
    if val in {'levels', 'level', 'ordinal', 'categorical', 'discrete'}:
        return 'levels'
    return 'continuous'


def _parse_finite_score(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        num = float(val)
        return num if math.isfinite(num) else None
    if isinstance(val, str):
        cleaned = val.strip().rstrip('%').strip()
        if not cleaned:
            return None
        try:
            num = float(cleaned)
        except ValueError:
            return None
        return num if math.isfinite(num) else None
    return None


def _score_bounds(score: float) -> tuple[float | str, float | str]:
    if 0.0 <= score <= 1.0:
        return 0.0, 1.0
    if 0.0 <= score <= 100.0:
        return 0.0, 100.0
    if score >= 0.0:
        return 0.0, 'Infinity'
    return '-Infinity', 'Infinity'


_TRAILING_PAREN_RE = re.compile(r'^(?P<base>.+?)\s*\((?P<qual>[^()]+)\)\s*$')
_HF_MODEL_CACHE: dict[str, tuple[str, str] | None] = {}

_PLACEHOLDER_MODEL_EXACT: frozenset[str] = frozenset(
    {
        'ours',
        'our',
        'our model',
        'our method',
        'our approach',
        'our system',
        'proposed',
        'proposed method',
        'proposed model',
        'this paper',
        'this work',
        'baseline',
        'baselines',
        'human',
        'human baseline',
        'human performance',
        'average',
        'avg',
        'mean',
        'overall',
        'random',
        'chance',
        'oracle',
        'upper bound',
        'lower bound',
        'teacher',
        'student',
        'sota',
        'best',
        'extracted_model',
        'unknown',
        'unspecified',
        'none',
        'null',
        'n/a',
        'na',
        'tbd',
        'model',
        'model a',
        'model b',
        'system a',
        'system b',
    }
)
_PLACEHOLDER_MODEL_PREFIXES: tuple[str, ...] = (
    'ours ',
    'ours+',
    'ours-',
    'ours_',
    'our ',
    'w/o ',
    'without ',
    'ablation',
    'proposed ',
    'search only',
)
_PLACEHOLDER_MODEL_RE = re.compile(
    r'^(?:top[-_ ]?\d+[a-z]?|rank[-_ ]?\d+|model[-_ ]?\d+|system[-_ ]?\d+|'
    r'entry[-_ ]?\d+|config[-_ ]?\d+|run[-_ ]?\d+|baseline[-_ ]?\d+)$',
    re.IGNORECASE,
)


def is_placeholder_model_name(raw: str | None) -> bool:
    """Return True if ``raw`` is a relative/generic table label like ``Ours``, ``Baseline``, or ``Top-2a``."""
    text = str(raw or '').strip()
    if not text:
        return True
    full_lower = re.sub(r'\s+', ' ', text).lower()
    if any(full_lower.startswith(pref) for pref in _PLACEHOLDER_MODEL_PREFIXES):
        return True
    if '/' in text:
        text = text.rsplit('/', 1)[-1].strip()
    base, _ = strip_model_qualifiers(text)
    cleaned = re.sub(r'\s+', ' ', (base or text).strip()).lower()
    if not cleaned:
        return True
    if cleaned in _PLACEHOLDER_MODEL_EXACT:
        return True
    if _PLACEHOLDER_MODEL_RE.match(cleaned):
        return True
    return any(cleaned.startswith(pref) for pref in _PLACEHOLDER_MODEL_PREFIXES)


_GENERIC_BENCHMARK_NAMES: frozenset[str] = frozenset(
    {
        'best generalist policy',
        'results',
        'main results',
        'leaderboard',
        'comparison',
        'ablation',
        'ablations',
        'summary',
        'overview',
        'performance comparison',
        'benchmark',
        'evaluation',
        'extracted_benchmark',
        'extracted_leaderboard',
        'paper_benchmark',
    }
)


def validate_benchmark_name(name: str | None) -> str:
    """Return an error reason if ``name`` looks like scraped table/caption junk, else ''."""
    cleaned = ' '.join(str(name or '').split()).strip()
    if not cleaned or len(cleaned) < 2:
        return 'empty_benchmark_name'
    if len(cleaned) > 120:
        return 'benchmark_name_too_long_likely_table_dump'
    if cleaned.lower() in _GENERIC_BENCHMARK_NAMES:
        return 'generic_section_heading_not_benchmark'
    if cleaned.count('OOM') >= 2 or cleaned.count('↑') >= 2 or cleaned.count('↓') >= 2:
        return 'concatenated_table_header_in_benchmark_name'
    if cleaned.endswith('.') and len(cleaned.split()) >= 6:
        return 'sentence_caption_not_benchmark_name'
    if cleaned.lower().startswith(('ablations on ', 'performance comparison ', 'comparison with ')):
        return 'caption_or_ablation_heading_not_benchmark_name'
    return ''


def resolve_evaluator_relationship(
    source_org: str | None,
    model_developer: str | None,
    *,
    explicit_rel: str | None = None,
    catalog: CatalogStore | None = None,
) -> str:
    """Derive ``first_party`` vs ``third_party`` from evaluating org and model developer."""
    generic = {'', 'unknown', 'unspecified', 'none', 'n/a', 'leagent_eee'}
    src_raw = str(source_org or '').strip()
    dev_raw = str(model_developer or '').strip()

    src_canon = (
        (catalog.resolve_organization(src_raw) or src_raw)
        if catalog is not None and src_raw
        else src_raw
    )
    dev_canon = (
        (catalog.resolve_organization(dev_raw) or dev_raw)
        if catalog is not None and dev_raw
        else dev_raw
    )

    src_norm = re.sub(r'[^a-z0-9]+', '', src_canon.lower())
    dev_norm = re.sub(r'[^a-z0-9]+', '', dev_canon.lower())

    if src_canon.lower() not in generic and dev_canon.lower() not in generic and src_norm and dev_norm:
        if src_norm == dev_norm:
            return 'first_party'
        return 'third_party'

    exp = str(explicit_rel or '').strip().lower()
    if exp in _VALID_EVAL_RELS:
        return exp
    return 'third_party'


def strip_model_qualifiers(raw: str) -> tuple[str, str]:
    """Strip trailing parenthetical qualifiers like ``(Frozen, Depth 1)``.

    Returns ``(base_name, qualifier_text)``.
    """
    text = str(raw or '').strip()
    qualifiers: list[str] = []
    while True:
        match = _TRAILING_PAREN_RE.match(text)
        if not match:
            break
        base = match.group('base').strip()
        qual = match.group('qual').strip()
        if not base:
            break
        qualifiers.insert(0, qual)
        text = base
    return text, '; '.join(qualifiers)


def _default_hf_model_search(url: str, timeout: float = 5.0) -> Any:
    req = Request(
        url,
        headers={
            'Accept': 'application/json',
            'User-Agent': 'leagent-eee/0.1',
        },
    )
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8'))


_HF_MIRROR_ORGS = frozenset(
    {'bartowski', 'unsloth', 'lmstudio-community', 'mlx-community', 'quantfactory', 'mradermacher'}
)
_HF_QUANT_SUFFIXES = ('-gguf', '-awq', '-gptq', '-fp8', '-int4', '-int8', '-exl2', '-mlx')
_HF_WEIGHT_EXTS = ('.safetensors', '.bin', '.gguf', '.pt', '.pth', '.onnx', '.msgpack', '.h5')
_HF_CLOSED_LICENSE_HINTS = (
    'proprietary',
    'closed',
    'commercial-only',
    'internal',
    'private',
)
_MODELS_DEV_CACHE: dict[str, Any] | None = None
_HF_META_CACHE: dict[str, HFModelMetadata | None] = {}


@dataclass(frozen=True)
class HFModelMetadata:
    """Evidence-backed metadata for a Hugging Face Hub model repo.

    A model being present on Hugging Face does NOT imply ``open_weights``.
    """

    model_id: str
    developer: str
    gated: bool | str = False
    private: bool = False
    has_weights: bool = False
    license: str = ''
    is_mirror: bool = False
    tags: tuple[str, ...] = ()
    weight_files_sample: tuple[str, ...] = ()


def _is_hf_quant_mirror(mid: str) -> bool:
    org, _, repo = mid.partition('/')
    return org.lower() in _HF_MIRROR_ORGS or repo.lower().endswith(_HF_QUANT_SUFFIXES)


def _extract_hf_model_metadata(item: dict[str, Any]) -> HFModelMetadata | None:
    mid = str(item.get('id') or item.get('modelId') or '').strip()
    if '/' not in mid:
        return None
    org = mid.split('/', 1)[0].strip()
    if not org:
        return None
    gated = item.get('gated', False)
    private = bool(item.get('private', False))
    siblings = item.get('siblings') or []
    weight_files = [
        str(s.get('rfilename') or '')
        for s in siblings
        if isinstance(s, dict)
        and str(s.get('rfilename') or '').lower().endswith(_HF_WEIGHT_EXTS)
    ]
    tags = tuple(str(t).strip().lower() for t in (item.get('tags') or []) if isinstance(t, str))
    card_data = item.get('cardData') if isinstance(item.get('cardData'), dict) else {}
    license_val = str(card_data.get('license') or '').strip().lower()
    if not license_val:
        for t in tags:
            if t.startswith('license:'):
                license_val = t.split(':', 1)[1].strip()
                break
    return HFModelMetadata(
        model_id=mid,
        developer=org,
        gated=gated if isinstance(gated, (bool, str)) else bool(gated),
        private=private,
        has_weights=bool(weight_files),
        license=license_val,
        is_mirror=_is_hf_quant_mirror(mid),
        tags=tags,
        weight_files_sample=tuple(weight_files[:5]),
    )


def classify_hf_model_availability(meta: HFModelMetadata) -> tuple[str, str]:
    """Return ``(deployment_type, model_availability)`` from verified HF metadata.

    Only returns ``open_weights`` when downloadable weights are actually present
    in a non-gated, non-private repo without a proprietary license tag.
    """
    if meta.private:
        return 'externally_managed', 'closed_weights'
    is_gated = bool(meta.gated)
    has_closed_license = any(h in meta.license for h in _HF_CLOSED_LICENSE_HINTS)
    if meta.has_weights and not is_gated and not has_closed_license:
        return 'self_deployed', 'open_weights'
    return 'unknown', 'unknown'


def resolve_hf_model_metadata(
    model_raw: str,
    *,
    hf_fetcher: Callable[[str], Any] | None = None,
    timeout: float = 5.0,
) -> HFModelMetadata | None:
    """Resolve a model name to verified :class:`HFModelMetadata` via HF Hub API."""
    if hf_fetcher is None and (
        os.environ.get('PYTEST_CURRENT_TEST')
        or os.environ.get('LEAGENT_DISABLE_HF_LOOKUP') == '1'
    ):
        return None

    base_name, _ = strip_model_qualifiers(model_raw)
    raw_with_org = base_name.strip()
    if '/' in base_name:
        base_name = base_name.split('/', 1)[1].strip()
    if len(base_name) < 3:
        return None

    cache_key = raw_with_org.lower() if '/' in raw_with_org else base_name.lower()
    if hf_fetcher is None and cache_key in _HF_META_CACHE:
        return _HF_META_CACHE[cache_key]

    fetch = hf_fetcher if hf_fetcher is not None else (lambda u: _default_hf_model_search(u, timeout=timeout))

    if '/' in raw_with_org:
        direct_url = f'https://huggingface.co/api/models/{raw_with_org}'
        try:
            direct_item = fetch(direct_url)
            if isinstance(direct_item, dict):
                meta = _extract_hf_model_metadata(direct_item)
                if meta is not None:
                    if hf_fetcher is None:
                        _HF_META_CACHE[cache_key] = meta
                    return meta
        except Exception:
            pass

    resolved = resolve_hf_model_id(model_raw, hf_fetcher=hf_fetcher, timeout=timeout)
    if resolved is None:
        if hf_fetcher is None:
            _HF_META_CACHE[cache_key] = None
        return None
    mid, org = resolved
    try:
        detail = fetch(f'https://huggingface.co/api/models/{mid}')
        if isinstance(detail, dict):
            meta = _extract_hf_model_metadata(detail)
            if meta is not None:
                if hf_fetcher is None:
                    _HF_META_CACHE[cache_key] = meta
                return meta
    except Exception:
        pass
    fallback_meta = HFModelMetadata(
        model_id=mid,
        developer=org,
        gated=False,
        private=False,
        has_weights=False,
        is_mirror=_is_hf_quant_mirror(mid),
    )
    return fallback_meta


def resolve_hf_model_id(
    model_raw: str,
    *,
    hf_fetcher: Callable[[str], Any] | None = None,
    timeout: float = 5.0,
) -> tuple[str, str] | None:
    """Resolve a model name to ``(canonical_hf_id, developer)`` via HF Hub API."""
    if hf_fetcher is None and (
        os.environ.get('PYTEST_CURRENT_TEST')
        or os.environ.get('LEAGENT_DISABLE_HF_LOOKUP') == '1'
    ):
        return None

    base_name, _ = strip_model_qualifiers(model_raw)
    raw_with_org = base_name.strip()
    if '/' in base_name:
        base_name = base_name.split('/', 1)[1].strip()
    if len(base_name) < 3:
        return None

    cache_key = raw_with_org.lower() if '/' in raw_with_org else base_name.lower()
    if hf_fetcher is None and cache_key in _HF_MODEL_CACHE:
        return _HF_MODEL_CACHE[cache_key]

    fetch = hf_fetcher if hf_fetcher is not None else (lambda u: _default_hf_model_search(u, timeout=timeout))

    # 1. Direct org/repo lookup when org prefix is present (e.g. OpenGVLab/InternVL3_5-8B)
    if '/' in raw_with_org:
        direct_url = f'https://huggingface.co/api/models/{raw_with_org}'
        try:
            direct_item = fetch(direct_url)
            if isinstance(direct_item, dict):
                mid = str(direct_item.get('id') or direct_item.get('modelId') or '').strip()
                if '/' in mid:
                    org = mid.split('/', 1)[0].strip()
                    if org:
                        chosen_direct = (mid, org)
                        if hf_fetcher is None:
                            _HF_MODEL_CACHE[cache_key] = chosen_direct
                        return chosen_direct
        except Exception:
            pass

    # 2. Search HF Hub across normalized query variants (e.g. InternVL3.5-8B <-> InternVL3_5-8B)
    query_variants: list[str] = []
    for qv in (
        base_name,
        base_name.replace('.', '_'),
        base_name.replace(' ', '-'),
    ):
        qv_s = qv.strip()
        if qv_s and qv_s not in query_variants:
            query_variants.append(qv_s)

    base_lower = base_name.lower()
    base_norm = _norm_model_token(base_name)
    exact_matches: list[tuple[int, int, str, str]] = []
    norm_matches: list[tuple[int, int, str, str]] = []

    for qv in query_variants:
        url = (
            'https://huggingface.co/api/models'
            f'?search={quote_plus(qv)}&limit=25&sort=downloads&direction=-1'
        )
        try:
            payload = fetch(url)
        except Exception:
            continue
        if not isinstance(payload, list):
            continue

        for item in payload:
            if not isinstance(item, dict):
                continue
            mid = str(item.get('id') or item.get('modelId') or '').strip()
            if '/' not in mid:
                continue
            org, repo = mid.split('/', 1)
            org = org.strip()
            repo = repo.strip()
            if not org or not repo:
                continue
            downloads = int(item.get('downloads') or 0)
            is_official = 0 if _is_hf_quant_mirror(mid) else 1
            if repo.lower() == base_lower:
                exact_matches.append((is_official, downloads, mid, org))
            elif len(base_norm) >= 4 and _norm_model_token(repo) == base_norm:
                norm_matches.append((is_official, downloads, mid, org))
        if exact_matches or norm_matches:
            break

    chosen: tuple[str, str] | None = None
    if exact_matches:
        exact_matches.sort(key=lambda x: (x[0], x[1]), reverse=True)
        _, _, mid, org = exact_matches[0]
        chosen = (mid, org)
    elif norm_matches:
        norm_matches.sort(key=lambda x: (x[0], x[1]), reverse=True)
        _, _, mid, org = norm_matches[0]
        chosen = (mid, org)

    if hf_fetcher is None:
        _HF_MODEL_CACHE[cache_key] = chosen
    return chosen


def resolve_models_dev_id(
    model_raw: str,
    *,
    developer: str | None = None,
    models_dev_fetcher: Callable[[str], Any] | None = None,
    timeout: float = 5.0,
) -> tuple[str, str, bool] | None:
    """Resolve a model against ``https://models.dev/api.json``.

    Returns ``(canonical_id, developer, open_weights)`` or ``None``.
    """
    global _MODELS_DEV_CACHE
    if models_dev_fetcher is None and (
        os.environ.get('PYTEST_CURRENT_TEST')
        or os.environ.get('LEAGENT_DISABLE_HF_LOOKUP') == '1'
    ):
        return None

    base_name, _ = strip_model_qualifiers(model_raw)
    if not base_name or len(base_name) < 2:
        return None

    if models_dev_fetcher is not None:
        try:
            catalog_data = models_dev_fetcher('https://models.dev/api.json')
        except Exception:
            return None
    else:
        if _MODELS_DEV_CACHE is None:
            try:
                _MODELS_DEV_CACHE = _default_hf_model_search('https://models.dev/api.json', timeout=timeout)
            except Exception:
                _MODELS_DEV_CACHE = {}
        catalog_data = _MODELS_DEV_CACHE

    if not isinstance(catalog_data, dict):
        return None

    raw_lower = base_name.strip().lower()
    raw_tail = raw_lower.split('/', 1)[1] if '/' in raw_lower else raw_lower
    raw_norm = _norm_model_token(raw_tail)
    dev_lower = (developer or '').strip().lower()

    best: tuple[int, str, str, bool] | None = None
    for prov_key, prov_obj in catalog_data.items():
        if not isinstance(prov_obj, dict):
            continue
        models_map = prov_obj.get('models')
        if not isinstance(models_map, dict):
            continue
        prov_id = str(prov_obj.get('id') or prov_key).strip()
        for mid_key, m_obj in models_map.items():
            if not isinstance(m_obj, dict):
                continue
            m_id = str(m_obj.get('id') or mid_key).strip()
            m_name = str(m_obj.get('name') or m_id).strip()
            full_id = m_id if '/' in m_id else f'{prov_id}/{m_id}'
            m_tail = m_id.split('/', 1)[1].lower() if '/' in m_id else m_id.lower()
            score = 0
            if full_id.lower() == raw_lower or m_tail == raw_tail:
                score = 3
            elif m_name.lower() == raw_tail:
                score = 2
            elif len(raw_norm) >= 4 and (_norm_model_token(m_tail) == raw_norm or _norm_model_token(m_name) == raw_norm):
                score = 1
            if score == 0:
                continue
            if dev_lower and (prov_id.lower() == dev_lower or dev_lower in prov_id.lower()):
                score += 1
            open_w = bool(m_obj.get('open_weights', False))
            cand = (score, full_id, prov_id, open_w)
            if best is None or cand[0] > best[0]:
                best = cand

    if best is None:
        return None
    return best[1], best[2], best[3]


_EEE_SEED_MODELS_CACHE: list[dict[str, Any]] | None = None
_EEE_SEED_API_URL = (
    'https://api.github.com/repos/evaleval/eval-entity-registry/contents/seed/models/sources'
)


def _load_eee_github_seed_models(
    *,
    seed_fetcher: Callable[[str], Any] | None = None,
    timeout: float = 5.0,
) -> list[dict[str, Any]]:
    """Fetch fresh model cards from evaleval/eval-entity-registry seed/models/sources."""
    global _EEE_SEED_MODELS_CACHE
    if seed_fetcher is None and (
        os.environ.get('PYTEST_CURRENT_TEST')
        or os.environ.get('LEAGENT_DISABLE_HF_LOOKUP') == '1'
    ):
        return []
    if seed_fetcher is None and _EEE_SEED_MODELS_CACHE is not None:
        return _EEE_SEED_MODELS_CACHE

    fetch = seed_fetcher if seed_fetcher is not None else (lambda u: _default_hf_model_search(u, timeout=timeout))
    cards: list[dict[str, Any]] = []
    try:
        listing = fetch(_EEE_SEED_API_URL)
    except Exception:
        listing = []

    if isinstance(listing, list):
        for entry in listing:
            if not isinstance(entry, dict):
                continue
            dl_url = str(entry.get('download_url') or '').strip()
            name = str(entry.get('name') or '').lower()
            if not dl_url or not name.endswith('.json'):
                continue
            try:
                data = fetch(dl_url)
            except Exception:
                continue
            if isinstance(data, list):
                cards.extend(c for c in data if isinstance(c, dict) and c.get('id'))
            elif isinstance(data, dict):
                if isinstance(data.get('models'), list):
                    cards.extend(c for c in data['models'] if isinstance(c, dict) and c.get('id'))
                elif isinstance(data.get('models'), dict):
                    cards.extend(c for c in data['models'].values() if isinstance(c, dict) and c.get('id'))
                elif data.get('id'):
                    cards.append(data)

    if seed_fetcher is None:
        _EEE_SEED_MODELS_CACHE = cards
    return cards


def resolve_eee_github_seed_model(
    model_raw: str,
    *,
    developer: str | None = None,
    seed_fetcher: Callable[[str], Any] | None = None,
    timeout: float = 5.0,
) -> dict[str, Any] | None:
    """Resolve a model against fresh ``evaleval/eval-entity-registry`` GitHub seed cards."""
    base_name, _ = strip_model_qualifiers(model_raw)
    if not base_name:
        return None
    cards = _load_eee_github_seed_models(seed_fetcher=seed_fetcher, timeout=timeout)
    if not cards:
        return None

    raw_lower = base_name.strip().lower()
    raw_norm = _norm_model_token(base_name)
    dev_lower = (developer or '').strip().lower()

    best: tuple[int, dict[str, Any]] | None = None
    for card in cards:
        cid = str(card.get('id') or '').strip()
        cname = str(card.get('name') or cid).strip()
        cdev = str(card.get('developer') or '').strip()
        aliases = [str(a).strip().lower() for a in (card.get('aliases') or []) if isinstance(a, str)]
        score = 0
        if cid.lower() == raw_lower or cname.lower() == raw_lower:
            score = 3
        elif raw_lower in aliases:
            score = 2
        elif len(raw_norm) >= 4 and (
            _norm_model_token(cid) == raw_norm
            or _norm_model_token(cname) == raw_norm
            or any(_norm_model_token(a) == raw_norm for a in aliases)
        ):
            score = 1
        if score == 0:
            continue
        if dev_lower and (cdev.lower() == dev_lower or dev_lower in cdev.lower()):
            score += 1
        if best is None or score > best[0]:
            best = (score, card)

    if best is None:
        return None
    matched = copy.deepcopy(best[1])
    details = matched.setdefault('additional_details', {})
    if isinstance(details, dict):
        details['eee_github_seed'] = 'true'
    return matched


def _infer_developer(
    model_name: str,
    model_id: str | None = None,
    fallback: str = 'unspecified',
) -> str:
    if isinstance(model_id, str) and '/' in model_id:
        prefix = model_id.split('/', 1)[0].strip()
        if prefix and prefix.lower() != 'unknown':
            return prefix
    lower = model_name.strip().lower()
    for prefix, dev in _KNOWN_DEV_PREFIXES:
        if lower.startswith(prefix):
            return dev
    return fallback


def _org_from_url(source_url: str, fallback: str = 'leagent_eee') -> str:
    if source_url:
        netloc = urlparse(source_url).netloc.strip()
        if netloc:
            return netloc
    return fallback


def _inject_submitter_id(record: dict[str, Any], submitter_uid: str | None) -> None:
    if not submitter_uid:
        return
    sm = record.get('source_metadata')
    if isinstance(sm, dict):
        details = sm.setdefault('additional_details', {})
        if isinstance(details, dict):
            details['submitter_id'] = submitter_uid


def canonical_repo_path(
    record: dict[str, Any],
    *,
    default_collection: str = 'leagent_eee',
) -> str:
    """Compute canonical ``data/<collection>/<developer>/<model>/<uuid4>.json`` POSIX path."""
    results = record.get('evaluation_results')
    raw_collection = ''
    if isinstance(results, list) and results and isinstance(results[0], dict):
        raw_collection = str(results[0].get('evaluation_name') or '').strip()
    if not raw_collection:
        eval_id = str(record.get('evaluation_id') or '').strip()
        if '/' in eval_id:
            raw_collection = eval_id.split('/', 1)[0].strip()
    collection = _slug_component(raw_collection, fallback=default_collection)

    model_info = record.get('model_info')
    if not isinstance(model_info, dict):
        raise ValueError('model_info must be an object to compute datastore path')
    model_id = model_info.get('id')
    developer = model_info.get('developer')
    repo_path = datastore_repo_file_path(
        collection,
        model_id,
        developer,
        f'{uuid.uuid4()}.json',
    )
    for part in repo_path.split('/'):
        if len(part.encode('utf-8')) > 255:
            raise ValueError(
                f'Datastore path component exceeds 255 bytes ({len(part.encode("utf-8"))}): '
                f'{part[:64]!r}...'
            )
    return repo_path


def stage_path_for_record(
    record: dict[str, Any],
    *,
    default_collection: str = 'leagent_eee',
) -> tuple[str, str | None]:
    """Return ``(repo_path, path_error)``; falls back to an invalid-identity path on error."""
    try:
        return canonical_repo_path(record, default_collection=default_collection), None
    except ValueError as exc:
        collection = _slug_component(default_collection, fallback='leagent_eee')
        fallback_path = f'data/{collection}/invalid/invalid/{uuid.uuid4()}.json'
        return fallback_path, str(exc)


def tables_to_eee_records(
    tables: list[ExtractedTable],
    *,
    source_url: str = '',
    item_meta: dict[str, Any] | None = None,
    retrieved_timestamp: str | None = None,
    schema_version: str | None = None,
) -> list[dict[str, Any]]:
    """Convert ``SheetWalker`` ``ExtractedTable`` objects into full EEE v0.3.0 records."""
    meta = item_meta or {}
    ts = retrieved_timestamp or str(int(time.time()))
    ver = schema_version or get_schema_version()
    submitter_uid = meta.get('submitter_uid')
    source_org = (
        str(meta.get('source_organization_name') or '').strip()
        or _org_from_url(source_url)
    )
    records: list[dict[str, Any]] = []

    for tbl in tables:
        if not tbl.rows or not tbl.headers:
            continue

        model_name_col = next(
            (h for h, target in tbl.column_mapping.items() if target == 'model_name'),
            None,
        )
        model_id_col = next(
            (h for h, target in tbl.column_mapping.items() if target == 'model_id'),
            None,
        )
        developer_col = next(
            (h for h, target in tbl.column_mapping.items() if target == 'developer'),
            None,
        )
        eval_name_col = next(
            (h for h, target in tbl.column_mapping.items() if target == 'evaluation_name'),
            None,
        )
        score_cols = [
            h for h, target in tbl.column_mapping.items() if target == 'score'
        ]

        if not model_name_col and not model_id_col:
            for h in tbl.headers:
                if h not in {developer_col, eval_name_col} and h not in score_cols:
                    if any(
                        r.get(h) is not None and _parse_finite_score(r.get(h)) is None
                        for r in tbl.rows
                    ):
                        model_name_col = h
                        break

        if not score_cols:
            excluded = {model_name_col, model_id_col, developer_col, eval_name_col}
            score_cols = [
                h
                for h in tbl.headers
                if h not in excluded
                and any(_parse_finite_score(r.get(h)) is not None for r in tbl.rows)
            ]

        if not score_cols:
            continue

        default_eval_name = (
            str(meta.get('benchmark_name') or '').strip()
            or str(meta.get('title') or '').strip()
            or (tbl.tab_name if tbl.tab_name and tbl.tab_name != 'Sheet1' else '')
            or 'extracted_leaderboard'
        )

        for row in tbl.rows:
            raw_model_name = str(row.get(model_name_col) or '').strip() if model_name_col else ''
            raw_model_id = str(row.get(model_id_col) or '').strip() if model_id_col else ''
            model_name = raw_model_name or raw_model_id
            if not model_name:
                continue

            raw_dev = str(row.get(developer_col) or '').strip() if developer_col else ''
            if not raw_dev or raw_dev.lower() == 'unknown':
                raw_dev = str(meta.get('developer') or '').strip()
            developer = (
                raw_dev
                if raw_dev and raw_dev.lower() != 'unknown'
                else _infer_developer(model_name, raw_model_id)
            )

            if raw_model_id and '/' in raw_model_id:
                model_id = raw_model_id
            else:
                flat_name = sanitize_filename(model_name) or 'model'
                model_id = f'{sanitize_filename(developer)}/{flat_name}'

            row_eval_name = (
                str(row.get(eval_name_col) or '').strip()
                if eval_name_col
                else ''
            ) or default_eval_name

            eval_results: list[dict[str, Any]] = []
            for s_col in score_cols:
                score_val = _parse_finite_score(row.get(s_col))
                if score_val is None:
                    continue
                lo, hi = _score_bounds(score_val)
                bench_name = (
                    row_eval_name
                    if len(score_cols) == 1
                    else s_col
                )
                metric_slug = _slug_component(s_col.lower(), fallback='score')
                source_data = _build_source_data(bench_name, source_url)
                eval_results.append(
                    {
                        'evaluation_name': bench_name,
                        'source_data': source_data,
                        'metric_config': {
                            'metric_id': metric_slug,
                            'metric_name': s_col,
                            'lower_is_better': False,
                            'score_type': 'continuous',
                            'min_score': lo,
                            'max_score': hi,
                        },
                        'score_details': {'score': score_val},
                    }
                )

            if not eval_results:
                continue

            source_meta: dict[str, Any] = {
                'source_type': 'documentation',
                'source_organization_name': source_org,
                'evaluator_relationship': 'third_party',
                'additional_details': {'block_path': tbl.block_path},
            }
            if source_url:
                source_meta['source_organization_url'] = source_url
            if submitter_uid:
                source_meta['additional_details']['submitter_id'] = str(submitter_uid)

            inferred_deploy, inferred_avail = infer_model_deployment_and_availability(
                model_name, model_id, developer
            )
            rec: dict[str, Any] = {
                'schema_version': ver,
                'evaluation_id': f'{eval_results[0]["evaluation_name"]}/{model_id}/{ts}',
                'retrieved_timestamp': ts,
                'source_metadata': source_meta,
                'eval_library': {'name': 'unknown', 'version': 'unknown'},
                'model_info': {
                    'name': model_name,
                    'id': model_id,
                    'developer': developer,
                    'additional_details': {
                        'deployment_type': inferred_deploy,
                        'model_availability': inferred_avail,
                    },
                },
                'evaluation_results': eval_results,
            }
            records.append(rec)

    return records


_ALLOWED_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        'schema_version',
        'evaluation_id',
        'evaluation_timestamp',
        'retrieved_timestamp',
        'source_metadata',
        'eval_library',
        'model_info',
        'evaluation_results',
        'detailed_evaluation_results',
    }
)
_VALID_SOURCE_TYPES = frozenset({'documentation', 'evaluation_run'})
_VALID_EVAL_RELS = frozenset({'first_party', 'third_party', 'collaborative', 'other'})
_VALID_DEPLOY_TYPES = frozenset({'self_deployed', 'externally_managed', 'unknown'})
_VALID_AVAIL_TYPES = frozenset({'open_weights', 'closed_weights', 'unknown'})


def _stringify_details(obj: Any) -> dict[str, str]:
    if not isinstance(obj, dict):
        return {}
    return {str(k): str(v) for k, v in obj.items() if v is not None}


def _build_source_data(bench_name: str, source_url: str) -> dict[str, Any]:
    if source_url:
        hf_match = re.match(
            r'^https?://huggingface\.co/datasets/([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)',
            source_url.strip(),
            re.IGNORECASE,
        )
        if hf_match:
            return {
                'dataset_name': bench_name,
                'source_type': 'hf_dataset',
                'hf_repo': hf_match.group(1),
            }
        return {
            'dataset_name': bench_name,
            'source_type': 'url',
            'url': [source_url],
        }
    return {'dataset_name': bench_name, 'source_type': 'other'}


def normalize_extracted_record(
    raw: dict[str, Any],
    *,
    source_url: str = '',
    item_meta: dict[str, Any] | None = None,
    submitter_uid: str | None = None,
    retrieved_timestamp: str | None = None,
    schema_version: str | None = None,
) -> dict[str, Any]:
    """Normalize an extracted dict into strict EEE v0.3.0 form without fabricating broken records."""
    rec = copy.deepcopy(raw)
    meta = item_meta or {}
    ts = retrieved_timestamp or str(int(time.time()))
    ver = schema_version or get_schema_version()
    effective_uid = submitter_uid or meta.get('submitter_uid')

    # Never leave top-level extra keys (eval.schema.json has additionalProperties: false).
    rec.pop('submitter_id', None)

    # Coerce compact partial LLM/JSON output (e.g. {'evaluation_id': 'robolab/m1/2026', 'score': 88.0})
    # when both model_info and evaluation_results are absent and a finite score is present.
    if 'model_info' not in rec and 'evaluation_results' not in rec and 'score' in rec:
        score_val = _parse_finite_score(rec.pop('score'))
        if score_val is not None:
            eval_id = str(rec.get('evaluation_id') or '').strip()
            parts = [p for p in eval_id.split('/') if p]
            bench_name = (
                str(meta.get('benchmark_name') or '').strip()
                or str(meta.get('title') or '').strip()
                or (parts[0] if parts else 'extracted_benchmark')
            )
            raw_model = (
                str(rec.pop('model_name', '') or rec.pop('model', '') or '').strip()
                or (parts[1] if len(parts) >= 2 else 'extracted_model')
            )
            developer = str(rec.pop('developer', '') or '').strip() or _infer_developer(raw_model)
            model_id = raw_model if '/' in raw_model else f'{developer}/{sanitize_filename(raw_model)}'
            lo, hi = _score_bounds(score_val)
            rec.setdefault('schema_version', ver)
            rec.setdefault('retrieved_timestamp', ts)
            rec['evaluation_id'] = eval_id or f'{bench_name}/{model_id}/{ts}'
            rec['model_info'] = {
                'name': raw_model,
                'id': model_id,
                'developer': developer,
                'additional_details': {
                    'deployment_type': 'unknown',
                    'model_availability': 'unknown',
                },
            }
            rec['evaluation_results'] = [
                {
                    'evaluation_name': bench_name,
                    'source_data': _build_source_data(bench_name, source_url),
                    'metric_config': {
                        'metric_id': 'score',
                        'metric_name': 'score',
                        'lower_is_better': False,
                        'score_type': 'continuous',
                        'min_score': lo,
                        'max_score': hi,
                    },
                    'score_details': {'score': score_val},
                }
            ]

    # Strip unknown top-level keys only after compact coercion
    for key in list(rec.keys()):
        if key not in _ALLOWED_TOP_LEVEL_KEYS:
            rec.pop(key, None)

    # source_metadata compliance
    sm = rec.get('source_metadata')
    if not isinstance(sm, dict):
        sm = {}
        rec['source_metadata'] = sm
    if sm.get('source_type') not in _VALID_SOURCE_TYPES:
        sm['source_type'] = 'documentation'
    if not str(sm.get('source_organization_name') or '').strip():
        sm['source_organization_name'] = (
            str(meta.get('source_organization_name') or '').strip()
            or _org_from_url(source_url)
        )
    if sm.get('evaluator_relationship') not in _VALID_EVAL_RELS:
        sm['evaluator_relationship'] = 'third_party'
    sm['additional_details'] = _stringify_details(sm.get('additional_details'))
    if effective_uid:
        _inject_submitter_id(rec, str(effective_uid))

    # eval_library compliance
    el = rec.get('eval_library')
    if not isinstance(el, dict):
        el = {}
        rec['eval_library'] = el
    el['name'] = str(el.get('name') or 'unknown').strip() or 'unknown'
    el['version'] = str(el.get('version') or 'unknown').strip() or 'unknown'
    if 'additional_details' in el:
        el['additional_details'] = _stringify_details(el.get('additional_details'))

    # model_info compliance
    if isinstance(rec.get('model_info'), dict):
        mi = rec['model_info']
        m_name = str(mi.get('name') or mi.get('id') or 'extracted_model').strip()
        m_id = str(mi.get('id') or '').strip()
        m_dev = str(mi.get('developer') or '').strip()
        if not m_dev or m_dev.lower() == 'unknown':
            m_dev = _infer_developer(m_name, m_id)
        if not m_id:
            m_id = f'{sanitize_filename(m_dev)}/{sanitize_filename(m_name) or "model"}'
        mi['name'] = m_name
        mi['id'] = m_id
        mi['developer'] = m_dev
        details = _stringify_details(mi.get('additional_details'))
        inferred_deploy, inferred_avail = infer_model_deployment_and_availability(
            m_name, m_id, m_dev
        )
        # Never assume hf_resolved alone implies open_weights/self_deployed.
        if details.get('deployment_type') not in _VALID_DEPLOY_TYPES or details.get('deployment_type') == 'unknown':
            details['deployment_type'] = inferred_deploy
        if details.get('model_availability') not in _VALID_AVAIL_TYPES or details.get('model_availability') == 'unknown':
            details['model_availability'] = inferred_avail
        mi['additional_details'] = details

    # evaluation_results compliance
    if isinstance(rec.get('evaluation_results'), list):
        default_bench = (
            str(meta.get('benchmark_name') or '').strip()
            or str(meta.get('title') or '').strip()
            or 'extracted_benchmark'
        )
        for er in rec['evaluation_results']:
            if not isinstance(er, dict):
                continue
            eval_name = str(er.get('evaluation_name') or default_bench).strip() or default_bench
            er['evaluation_name'] = eval_name

            sd = er.get('source_data')
            if not isinstance(sd, dict) or sd.get('source_type') not in {'url', 'hf_dataset', 'other'}:
                er['source_data'] = _build_source_data(eval_name, source_url)
            else:
                sd.setdefault('dataset_name', eval_name)
                if sd.get('source_type') == 'url' and not sd.get('url'):
                    if source_url:
                        sd['url'] = [source_url]
                    else:
                        sd['source_type'] = 'other'
                        sd.pop('url', None)

            sc = er.get('score_details')
            if not isinstance(sc, dict):
                sc = {'score': 0.0}
                er['score_details'] = sc
            parsed_score = _parse_finite_score(sc.get('score'))
            if parsed_score is not None:
                sc['score'] = parsed_score
            if 'details' in sc:
                sc['details'] = _stringify_details(sc.get('details'))

            mc = er.get('metric_config')
            if not isinstance(mc, dict):
                mc = {}
                er['metric_config'] = mc
            if not isinstance(mc.get('lower_is_better'), bool):
                mc['lower_is_better'] = False
            mc['score_type'] = _normalize_score_type(mc.get('score_type'))
            if mc.get('score_type') == 'continuous':
                s_for_bounds = parsed_score if parsed_score is not None else 0.0
                lo, hi = _score_bounds(s_for_bounds)
                if mc.get('min_score') is None:
                    mc['min_score'] = lo
                if mc.get('max_score') is None:
                    mc['max_score'] = hi

    rec['schema_version'] = ver
    raw_ts = str(rec.get('retrieved_timestamp') or '').strip()
    rec['retrieved_timestamp'] = raw_ts if raw_ts.isdigit() else ts
    if not str(rec.get('evaluation_id') or '').strip():
        bench = default_bench if isinstance(rec.get('evaluation_results'), list) else 'eval'
        if isinstance(rec.get('evaluation_results'), list) and rec['evaluation_results']:
            bench = str(rec['evaluation_results'][0].get('evaluation_name') or bench)
        mid = (
            str(rec['model_info'].get('id'))
            if isinstance(rec.get('model_info'), dict) and rec['model_info'].get('id')
            else 'unknown/model'
        )
        rec['evaluation_id'] = f'{bench}/{mid}/{rec["retrieved_timestamp"]}'
    return rec


def canonicalize_with_entity_registry(
    rec: dict[str, Any],
    *,
    registry: Registry | None = None,
    live: bool = False,
) -> dict[str, Any]:
    """Canonicalize org, benchmark, metric, and harness IDs against eval-entity-registry."""
    reg = registry or Registry(enabled=True, live=live)

    if isinstance(rec.get('model_info'), dict):
        mi = rec['model_info']
        dev = mi.get('developer')
        if isinstance(dev, str) and dev.strip():
            org_res = reg.org(dev)
            if org_res.canonical_id:
                mi['developer'] = org_res.canonical_id
        details = _stringify_details(mi.get('additional_details'))
        inferred_deploy, inferred_avail = infer_model_deployment_and_availability(
            str(mi.get('name') or ''),
            str(mi.get('id') or ''),
            str(mi.get('developer') or ''),
        )
        if details.get('deployment_type') not in _VALID_DEPLOY_TYPES or details.get('deployment_type') == 'unknown':
            details['deployment_type'] = inferred_deploy
        if details.get('model_availability') not in _VALID_AVAIL_TYPES or details.get('model_availability') == 'unknown':
            details['model_availability'] = inferred_avail
        mi['additional_details'] = details

    if isinstance(rec.get('eval_library'), dict):
        lib_name = rec['eval_library'].get('name')
        if isinstance(lib_name, str) and lib_name.strip():
            h_res = reg.harness(lib_name)
            if h_res.canonical_id:
                rec['eval_library']['name'] = h_res.canonical_id

    if isinstance(rec.get('evaluation_results'), list):
        for er in rec['evaluation_results']:
            if not isinstance(er, dict):
                continue
            b_name = er.get('evaluation_name')
            if isinstance(b_name, str) and b_name.strip():
                b_res = reg.benchmark(b_name)
                if b_res.canonical_id:
                    er['evaluation_name'] = b_res.canonical_id
            mc = er.get('metric_config')
            if isinstance(mc, dict):
                m_key = str(mc.get('metric_id') or mc.get('metric_name') or '').strip()
                if m_key:
                    m_res = reg.metric(m_key)
                    if m_res.canonical_id:
                        mc['metric_id'] = m_res.canonical_id
                    if isinstance(m_res.record, dict):
                        if 'lower_is_better' in m_res.record and mc.get('lower_is_better') is None:
                            mc['lower_is_better'] = bool(m_res.record['lower_is_better'])
                        if m_res.record.get('min_score') is not None and mc.get('min_score') is None:
                            mc['min_score'] = m_res.record['min_score']
                        if m_res.record.get('max_score') is not None and mc.get('max_score') is None:
                            mc['max_score'] = m_res.record['max_score']
    return rec


def extract_record_list(parsed: Any) -> list[dict[str, Any]]:
    """Unwrap either a single record dict, ``{"records": [...]}``, or a list of dicts."""
    if isinstance(parsed, dict):
        if isinstance(parsed.get('records'), list):
            return [r for r in parsed['records'] if isinstance(r, dict)]
        return [parsed]
    if isinstance(parsed, list):
        return [r for r in parsed if isinstance(r, dict)]
    return []


def structured_json_to_eee_records(
    raw_rows: list[dict[str, Any]],
    *,
    source_url: str = '',
    item_meta: dict[str, Any] | None = None,
    retrieved_timestamp: str | None = None,
    schema_version: str | None = None,
) -> list[dict[str, Any]]:
    """Convert structured JSON/JSONL objects (EEE or flat leaderboard rows) to EEE v0.3.0."""
    if not raw_rows:
        return []
    first = raw_rows[0]
    if 'evaluation_results' in first and 'model_info' in first:
        return [
            normalize_extracted_record(
                row,
                source_url=source_url,
                item_meta=item_meta,
                retrieved_timestamp=retrieved_timestamp,
                schema_version=schema_version,
            )
            for row in raw_rows
        ]
    headers = list(dict.fromkeys(k for row in raw_rows for k in row.keys()))
    from leagent_eee.extract.sheet_walker import ExtractedTable, map_columns_deterministic

    mapping = map_columns_deterministic(headers)
    tbl = ExtractedTable(
        tab_name='JSON',
        block_path='JSON#b0.s0',
        headers=headers,
        rows=raw_rows,
        column_mapping=mapping,
    )
    return tables_to_eee_records(
        [tbl],
        source_url=source_url,
        item_meta=item_meta,
        retrieved_timestamp=retrieved_timestamp,
        schema_version=schema_version,
    )


# ---------------------------------------------------------------------------
# Normalized Registry Resolution, Hydration & Quarantine Rematch (Step 1)
# ---------------------------------------------------------------------------

_QUARANTINE_PATH = 'scores/quarantine.jsonl'


def _norm_model_token(value: str) -> str:
    return re.sub(r'[^a-z0-9]+', '', value.strip().lower())


def _sanitize_json_value(val: Any) -> Any:
    if isinstance(val, float) and not math.isfinite(val):
        return str(val)
    if isinstance(val, dict):
        return {k: _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_sanitize_json_value(v) for v in val]
    return val


def _assert_no_nonfinite_floats(val: Any, path: str) -> None:
    if isinstance(val, float) and not math.isfinite(val):
        raise ValueError(f'{path} must not contain non-finite float {val!r}')
    if isinstance(val, dict):
        for k, v in val.items():
            _assert_no_nonfinite_floats(v, f'{path}.{k}')
    elif isinstance(val, (list, tuple)):
        for i, v in enumerate(val):
            _assert_no_nonfinite_floats(v, f'{path}[{i}]')


def _compute_quarantine_id(thin_score: dict[str, Any], source_url: str = '') -> str:
    from leagent_eee.registry.catalog_store import _canonicalize_url

    bench_key = str(
        thin_score.get('benchmark_id') or thin_score.get('evaluation_name') or ''
    ).strip()
    model_key = str(
        thin_score.get('model_raw')
        or thin_score.get('model_name')
        or thin_score.get('model_id')
        or ''
    ).strip()
    metric_key = str(
        thin_score.get('metric_id') or thin_score.get('metric_name') or 'score'
    ).strip()
    raw_score = thin_score.get('score')
    if raw_score is None:
        score_key = ''
    elif isinstance(raw_score, bool):
        score_key = str(raw_score)
    elif isinstance(raw_score, (int, float)):
        num = float(raw_score)
        score_key = f'{num:.12g}' if math.isfinite(num) else str(num).lower()
    elif isinstance(raw_score, str):
        stripped_score = raw_score.strip()
        try:
            num = float(stripped_score)
            score_key = f'{num:.12g}' if math.isfinite(num) else str(num).lower()
        except ValueError:
            score_key = stripped_score
    else:
        score_key = str(raw_score)
    raw_url = str(source_url or thin_score.get('source_url') or '').strip()
    url_key = _canonicalize_url(raw_url) if raw_url else ''
    payload = json.dumps(
        [bench_key, model_key, metric_key, score_key, url_key],
        ensure_ascii=False,
        separators=(',', ':'),
    )
    digest = hashlib.sha256(payload.encode('utf-8')).hexdigest()[:12]
    return f'q_{digest}'


@dataclass(frozen=True)
class ModelResolution:
    """Outcome of resolving a raw model string against ``registry/models.json``."""

    resolved: bool
    model_id: str | None
    model_card: dict[str, Any] | None
    strategy: str
    setting_alias: str | None = None
    generation_overrides: dict[str, Any] = field(default_factory=dict)


class ModelResolver:
    """Resolves model names/IDs/aliases/settingAliases against :class:`CatalogStore`."""

    def __init__(
        self,
        catalog: CatalogStore,
        *,
        hf_fetcher: Callable[[str], Any] | None = None,
        models_dev_fetcher: Callable[[str], Any] | None = None,
        seed_fetcher: Callable[[str], Any] | None = None,
        enable_hf_lookup: bool = True,
    ) -> None:
        self.catalog = catalog
        self.hf_fetcher = hf_fetcher
        self.models_dev_fetcher = models_dev_fetcher
        self.seed_fetcher = seed_fetcher
        self.enable_hf_lookup = enable_hf_lookup

    def _dev_matches(self, card: dict[str, Any], dev_canon: str | None) -> bool:
        if not dev_canon:
            return True
        card_dev = str(card.get('developer') or '').strip()
        if not card_dev:
            return False
        resolved_card_dev = self.catalog.resolve_organization(card_dev) or card_dev
        return (
            card_dev.lower() == dev_canon.lower()
            or resolved_card_dev.lower() == dev_canon.lower()
        )

    def resolve(
        self,
        model_raw: str,
        developer_raw: str | None = None,
    ) -> ModelResolution:
        if not isinstance(model_raw, str) or not model_raw.strip():
            return ModelResolution(
                resolved=False,
                model_id=None,
                model_card=None,
                strategy='unresolved',
            )

        raw = model_raw.strip()
        raw_lower = raw.lower()
        raw_norm = _norm_model_token(raw)
        models = self.catalog.load_models()

        dev_clean = (
            developer_raw.strip()
            if isinstance(developer_raw, str) and developer_raw.strip()
            else None
        )
        if dev_clean and dev_clean.lower() == 'unknown':
            dev_clean = None
        dev_canon = (
            self.catalog.resolve_organization(dev_clean) or dev_clean
            if dev_clean
            else None
        )

        # 1. Exact id match
        if raw in models:
            card = models[raw]
            return ModelResolution(
                resolved=True,
                model_id=str(card.get('id') or raw),
                model_card=card,
                strategy='exact_id',
            )
        for mid, card in models.items():
            if str(card.get('id') or mid) == raw:
                return ModelResolution(
                    resolved=True,
                    model_id=str(card.get('id') or mid),
                    model_card=card,
                    strategy='exact_id',
                )

        # 2. Case-insensitive / punctuation-normalized id or name match
        for mid, card in models.items():
            cid = str(card.get('id') or mid)
            if cid.lower() == raw_lower:
                return ModelResolution(
                    resolved=True,
                    model_id=cid,
                    model_card=card,
                    strategy='normalized_id',
                )

        if dev_clean and '/' not in raw:
            dev_candidates = {f'{dev_clean}/{raw}'.lower()}
            if dev_canon:
                dev_candidates.add(f'{dev_canon}/{raw}'.lower())
            for mid, card in models.items():
                cid = str(card.get('id') or mid)
                if cid.lower() in dev_candidates:
                    return ModelResolution(
                        resolved=True,
                        model_id=cid,
                        model_card=card,
                        strategy='normalized_id',
                    )

        if raw_norm:
            for mid, card in models.items():
                cid = str(card.get('id') or mid)
                if _norm_model_token(cid) == raw_norm:
                    return ModelResolution(
                        resolved=True,
                        model_id=cid,
                        model_card=card,
                        strategy='normalized_id',
                    )
            if dev_clean and '/' not in raw:
                dev_norms = {_norm_model_token(f'{dev_clean}/{raw}')}
                if dev_canon:
                    dev_norms.add(_norm_model_token(f'{dev_canon}/{raw}'))
                for mid, card in models.items():
                    cid = str(card.get('id') or mid)
                    if _norm_model_token(cid) in dev_norms:
                        return ModelResolution(
                            resolved=True,
                            model_id=cid,
                            model_card=card,
                            strategy='normalized_id',
                        )

        ci_name_matches = [
            (mid, card)
            for mid, card in models.items()
            if str(card.get('name') or '').strip().lower() == raw_lower
        ]
        if ci_name_matches:
            chosen_mid, chosen_card = next(
                ((mid, c) for mid, c in ci_name_matches if self._dev_matches(c, dev_canon)),
                ci_name_matches[0],
            )
            return ModelResolution(
                resolved=True,
                model_id=str(chosen_card.get('id') or chosen_mid),
                model_card=chosen_card,
                strategy='normalized_id',
            )

        if raw_norm:
            norm_name_matches = [
                (mid, card)
                for mid, card in models.items()
                if _norm_model_token(str(card.get('name') or '')) == raw_norm
            ]
            if norm_name_matches:
                chosen_mid, chosen_card = next(
                    ((mid, c) for mid, c in norm_name_matches if self._dev_matches(c, dev_canon)),
                    norm_name_matches[0],
                )
                return ModelResolution(
                    resolved=True,
                    model_id=str(chosen_card.get('id') or chosen_mid),
                    model_card=chosen_card,
                    strategy='normalized_id',
                )

        # 3. Exact or case-insensitive match in card["aliases"]
        exact_alias_matches = [
            (mid, card)
            for mid, card in models.items()
            if any(isinstance(a, str) and a.strip() == raw for a in (card.get('aliases') or []))
        ]
        if exact_alias_matches:
            chosen_mid, chosen_card = next(
                ((mid, c) for mid, c in exact_alias_matches if self._dev_matches(c, dev_canon)),
                exact_alias_matches[0],
            )
            return ModelResolution(
                resolved=True,
                model_id=str(chosen_card.get('id') or chosen_mid),
                model_card=chosen_card,
                strategy='alias',
            )

        ci_alias_matches = [
            (mid, card)
            for mid, card in models.items()
            if any(
                isinstance(a, str) and a.strip().lower() == raw_lower
                for a in (card.get('aliases') or [])
            )
        ]
        if ci_alias_matches:
            chosen_mid, chosen_card = next(
                ((mid, c) for mid, c in ci_alias_matches if self._dev_matches(c, dev_canon)),
                ci_alias_matches[0],
            )
            return ModelResolution(
                resolved=True,
                model_id=str(chosen_card.get('id') or chosen_mid),
                model_card=chosen_card,
                strategy='alias',
            )

        # 4. Exact or case-insensitive match in card["settingAliases"]
        for exact_pass in (True, False):
            sa_matches: list[tuple[str, dict[str, Any], str, dict[str, Any]]] = []
            for mid, card in models.items():
                for sa in card.get('settingAliases') or []:
                    if isinstance(sa, str):
                        sa_str = sa.strip()
                        matched = sa_str == raw if exact_pass else sa_str.lower() == raw_lower
                        if matched:
                            sa_matches.append((mid, card, sa_str, {}))
                    elif isinstance(sa, dict):
                        sa_str = str(sa.get('alias') or '').strip()
                        if not sa_str:
                            continue
                        matched = sa_str == raw if exact_pass else sa_str.lower() == raw_lower
                        if matched:
                            gen_ov = sa.get('generation_config')
                            sa_matches.append(
                                (
                                    mid,
                                    card,
                                    sa_str,
                                    copy.deepcopy(gen_ov) if isinstance(gen_ov, dict) else {},
                                )
                            )
            if sa_matches:
                chosen_mid, chosen_card, chosen_sa, chosen_ov = next(
                    (item for item in sa_matches if self._dev_matches(item[1], dev_canon)),
                    sa_matches[0],
                )
                return ModelResolution(
                    resolved=True,
                    model_id=str(chosen_card.get('id') or chosen_mid),
                    model_card=chosen_card,
                    strategy='setting_alias',
                    setting_alias=chosen_sa,
                    generation_overrides=chosen_ov,
                )

        # 5. Try stripped base name (e.g. "Ouro-2.6B (Frozen, Depth 1)" -> "Ouro-2.6B")
        base_raw, _qualifier = strip_model_qualifiers(raw)
        if base_raw and base_raw != raw:
            base_res = self._resolve_catalog_only(base_raw, dev_clean, dev_canon)
            if base_res.resolved:
                return base_res

        # 6. Fresh evaleval/eval-entity-registry GitHub seed lookup
        if self.enable_hf_lookup:
            seed_card = resolve_eee_github_seed_model(
                base_raw or raw,
                developer=dev_canon or dev_clean,
                seed_fetcher=self.seed_fetcher,
            )
            if seed_card is not None:
                return ModelResolution(
                    resolved=True,
                    model_id=str(seed_card['id']),
                    model_card=seed_card,
                    strategy='eee_github_seed',
                )

        # 7. Hugging Face Hub canonical model lookup (evidence-based availability, NOT blind open_weights)
        if self.enable_hf_lookup:
            hf_meta = resolve_hf_model_metadata(base_raw or raw, hf_fetcher=self.hf_fetcher)
            if hf_meta is not None:
                hf_id, hf_dev = hf_meta.model_id, hf_meta.developer
                eff_deploy, eff_avail = classify_hf_model_availability(hf_meta)
                # Only fall back to name hints when metadata is NOT contradicted by gated/proprietary status.
                has_closed_license = any(h in hf_meta.license for h in _HF_CLOSED_LICENSE_HINTS)
                if (
                    eff_deploy == 'unknown'
                    and eff_avail == 'unknown'
                    and not bool(hf_meta.gated)
                    and not has_closed_license
                    and not hf_meta.private
                ):
                    inferred_deploy, inferred_avail = infer_model_deployment_and_availability(
                        base_raw or raw,
                        hf_id,
                        hf_dev,
                    )
                    eff_deploy = inferred_deploy
                    eff_avail = inferred_avail
                extra_details: dict[str, str] = {
                    'hf_resolved': 'true',
                    'hf_gated': str(hf_meta.gated).lower(),
                    'hf_has_weights': str(hf_meta.has_weights).lower(),
                }
                if hf_meta.license:
                    extra_details['hf_license'] = hf_meta.license
                return ModelResolution(
                    resolved=True,
                    model_id=hf_id,
                    model_card={
                        'id': hf_id,
                        'name': base_raw or raw,
                        'developer': hf_dev,
                        'aliases': [base_raw] if base_raw and base_raw != hf_id else [],
                        'settingAliases': [],
                        'deployment_type': eff_deploy,
                        'model_availability': eff_avail,
                        'additional_details': extra_details,
                    },
                    strategy='hf_hub',
                )

            # 8. models.dev API validation fallback
            md_match = resolve_models_dev_id(
                base_raw or raw,
                developer=dev_canon or dev_clean,
                models_dev_fetcher=self.models_dev_fetcher,
            )
            if md_match is not None:
                md_id, md_dev, md_open_weights = md_match
                return ModelResolution(
                    resolved=True,
                    model_id=md_id,
                    model_card={
                        'id': md_id,
                        'name': base_raw or raw,
                        'developer': md_dev,
                        'aliases': [base_raw] if base_raw and base_raw != md_id else [],
                        'settingAliases': [],
                        'deployment_type': 'self_deployed' if md_open_weights else 'externally_managed',
                        'model_availability': 'open_weights' if md_open_weights else 'closed_weights',
                        'additional_details': {'models_dev_resolved': 'true'},
                    },
                    strategy='models_dev',
                )

        # 7. Never silently fabricate missing model cards
        return ModelResolution(
            resolved=False,
            model_id=None,
            model_card=None,
            strategy='unresolved',
        )

    def _resolve_catalog_only(
        self,
        raw: str,
        dev_clean: str | None,
        dev_canon: str | None,
    ) -> ModelResolution:
        raw_lower = raw.lower()
        raw_norm = _norm_model_token(raw)
        models = self.catalog.load_models()
        for mid, card in models.items():
            cid = str(card.get('id') or mid)
            if cid.lower() == raw_lower or (raw_norm and _norm_model_token(cid) == raw_norm):
                return ModelResolution(
                    resolved=True,
                    model_id=cid,
                    model_card=card,
                    strategy='normalized_id',
                )
            cname = str(card.get('name') or '').strip()
            if cname.lower() == raw_lower or (raw_norm and _norm_model_token(cname) == raw_norm):
                return ModelResolution(
                    resolved=True,
                    model_id=cid,
                    model_card=card,
                    strategy='normalized_id',
                )
        return ModelResolution(
            resolved=False,
            model_id=None,
            model_card=None,
            strategy='unresolved',
        )


@dataclass(frozen=True)
class HydrationResult:
    """Result of hydrating a thin score against registry cards."""

    hydrated: bool
    record: dict[str, Any] | None
    quarantine_entry: dict[str, Any] | None
    reason: str | None = None


def _build_quarantine_entry(
    thin_score: dict[str, Any],
    *,
    reason: str,
    source_url: str,
    adapter_key: str | None,
) -> dict[str, Any]:
    return {
        'quarantine_id': _compute_quarantine_id(thin_score, source_url),
        'reason': reason,
        'status': 'quarantined',
        'quarantined_at': datetime.now(timezone.utc).isoformat(),
        'resolved_at': None,
        'source_url': source_url,
        'adapter_key': adapter_key,
        'thin_score': _sanitize_json_value(copy.deepcopy(thin_score)),
    }


def _merge_generation_configs(
    base: dict[str, Any],
    override: dict[str, Any],
    setting_alias: str | None,
) -> dict[str, Any] | None:
    merged: dict[str, Any] = {}
    for src in (base, override):
        if not isinstance(src, dict):
            continue
        if isinstance(src.get('generation_args'), dict):
            args = merged.setdefault('generation_args', {})
            for k, v in src['generation_args'].items():
                if v is not None:
                    args[k] = copy.deepcopy(v)
        if isinstance(src.get('additional_details'), dict):
            details = merged.setdefault('additional_details', {})
            for k, v in src['additional_details'].items():
                if v is not None:
                    details[str(k)] = str(v)

    if setting_alias:
        details = merged.setdefault('additional_details', {})
        details['setting_alias'] = setting_alias

    return merged if merged else None


def _resolve_metric_config(
    bench_card: dict[str, Any],
    thin_score: dict[str, Any],
    score_val: float,
    catalog: CatalogStore,
) -> dict[str, Any]:
    m_id_hint = str(thin_score.get('metric_id') or '').strip()
    m_name_hint = str(thin_score.get('metric_name') or '').strip()

    chosen: dict[str, Any] | None = None
    metrics_map = bench_card.get('metrics')
    if isinstance(metrics_map, dict):
        for candidate_key in (m_id_hint, m_id_hint.lower(), m_name_hint, m_name_hint.lower()):
            if candidate_key and isinstance(metrics_map.get(candidate_key), dict):
                chosen = copy.deepcopy(metrics_map[candidate_key])
                break
        if chosen is None:
            for m_entry in metrics_map.values():
                if not isinstance(m_entry, dict):
                    continue
                eid = str(m_entry.get('metric_id') or '').strip().lower()
                ename = str(m_entry.get('metric_name') or '').strip().lower()
                if (m_id_hint and eid == m_id_hint.lower()) or (
                    m_name_hint and ename == m_name_hint.lower()
                ):
                    chosen = copy.deepcopy(m_entry)
                    break

    if chosen is None and isinstance(bench_card.get('metric_config'), dict):
        chosen = copy.deepcopy(bench_card['metric_config'])

    if chosen is None:
        chosen = {}

    lookup_key = m_id_hint or m_name_hint or str(chosen.get('metric_id') or chosen.get('metric_name') or '').strip()
    if lookup_key:
        reg_res = catalog.eval_registry.metric(lookup_key)
        if reg_res.resolved and isinstance(reg_res.record, dict):
            reg_rec = reg_res.record
            if not chosen.get('metric_id') and reg_res.canonical_id:
                chosen['metric_id'] = reg_res.canonical_id
            if not chosen.get('metric_name') and reg_rec.get('display_name'):
                chosen['metric_name'] = str(reg_rec['display_name'])
            if 'lower_is_better' not in chosen and 'lower_is_better' in reg_rec:
                chosen['lower_is_better'] = bool(reg_rec['lower_is_better'])
            if not chosen.get('score_type') and reg_rec.get('score_type'):
                chosen['score_type'] = str(reg_rec['score_type'])
            if chosen.get('min_score') is None and reg_rec.get('min_score') is not None:
                chosen['min_score'] = reg_rec['min_score']
            if chosen.get('max_score') is None and reg_rec.get('max_score') is not None:
                chosen['max_score'] = reg_rec['max_score']

    if m_id_hint and not chosen.get('metric_id'):
        chosen['metric_id'] = m_id_hint
    if m_name_hint and not chosen.get('metric_name'):
        chosen['metric_name'] = m_name_hint
    if not chosen.get('metric_id') and not chosen.get('metric_name'):
        chosen['metric_id'] = 'score'
        chosen['metric_name'] = 'Score'

    if not isinstance(chosen.get('lower_is_better'), bool):
        chosen['lower_is_better'] = False
    if not chosen.get('score_type'):
        chosen['score_type'] = 'continuous'

    if chosen.get('score_type') == 'continuous':
        lo, hi = _score_bounds(score_val)
        if chosen.get('min_score') is None:
            chosen['min_score'] = lo
        if chosen.get('max_score') is None:
            chosen['max_score'] = hi

    if 'additional_details' in chosen:
        chosen['additional_details'] = _stringify_details(chosen.get('additional_details'))

    return chosen


def hydrate_thin_score(
    thin_score: dict[str, Any],
    *,
    catalog: CatalogStore,
    resolver: ModelResolver | None = None,
    source_url: str = '',
    adapter_key: str | None = None,
    schema_version: str | None = None,
) -> HydrationResult:
    """Hydrate a thin score row into a validated EEE v0.3.0 record or quarantine entry."""
    if not isinstance(thin_score, dict):
        raise ValueError('thin_score must be a dict')

    eff_source_url = source_url or str(thin_score.get('source_url') or '').strip()
    eff_adapter_key = adapter_key if adapter_key is not None else thin_score.get('adapter_key')

    bench_key = str(thin_score.get('benchmark_id') or '').strip()
    eval_name_hint = str(thin_score.get('evaluation_name') or '').strip()
    bench_card = catalog.get_benchmark(bench_key) if bench_key else None
    if bench_card is None and eval_name_hint:
        bench_card = catalog.get_benchmark(eval_name_hint)
    if bench_card is None:
        return HydrationResult(
            hydrated=False,
            record=None,
            quarantine_entry=_build_quarantine_entry(
                thin_score,
                reason='unknown_benchmark',
                source_url=eff_source_url,
                adapter_key=eff_adapter_key,
            ),
            reason='unknown_benchmark',
        )

    eff_resolver = resolver or ModelResolver(catalog)
    model_raw = str(
        thin_score.get('model_raw')
        or thin_score.get('model_id')
        or thin_score.get('model_name')
        or ''
    ).strip()
    if is_placeholder_model_name(model_raw):
        return HydrationResult(
            hydrated=False,
            record=None,
            quarantine_entry=_build_quarantine_entry(
                thin_score,
                reason='placeholder_model_name',
                source_url=eff_source_url,
                adapter_key=eff_adapter_key,
            ),
            reason='placeholder_model_name',
        )
    developer_raw = thin_score.get('developer_raw')
    m_res = eff_resolver.resolve(
        model_raw,
        str(developer_raw) if developer_raw is not None else None,
    )
    if not m_res.resolved or m_res.model_card is None or not m_res.model_id:
        return HydrationResult(
            hydrated=False,
            record=None,
            quarantine_entry=_build_quarantine_entry(
                thin_score,
                reason='unknown_model',
                source_url=eff_source_url,
                adapter_key=eff_adapter_key,
            ),
            reason='unknown_model',
        )

    score_val = _parse_finite_score(thin_score.get('score'))
    if score_val is None:
        raise ValueError(f'thin_score.score must be a finite number, got {thin_score.get("score")!r}')

    _assert_no_nonfinite_floats(thin_score.get('uncertainty'), 'thin_score.uncertainty')
    _assert_no_nonfinite_floats(thin_score.get('score_details_extra'), 'thin_score.score_details_extra')
    _assert_no_nonfinite_floats(thin_score.get('generation_config'), 'thin_score.generation_config')
    _assert_no_nonfinite_floats(m_res.generation_overrides, 'model.generation_overrides')

    m_card = m_res.model_card
    model_id = str(m_card['id'])
    model_name = str(m_card.get('name') or model_id).strip() or model_id
    raw_dev = str(m_card.get('developer') or '').strip()
    resolved_dev = catalog.resolve_organization(raw_dev) if raw_dev else None
    developer = resolved_dev or raw_dev or _infer_developer(model_name, model_id)

    deploy_type = str(m_card.get('deployment_type') or '').strip()
    avail_type = str(m_card.get('model_availability') or '').strip()
    inferred_deploy, inferred_avail = infer_model_deployment_and_availability(
        model_name, model_id, developer
    )
    if deploy_type not in _VALID_DEPLOY_TYPES:
        deploy_type = inferred_deploy
    if avail_type not in _VALID_AVAIL_TYPES:
        avail_type = inferred_avail

    model_details = _stringify_details(m_card.get('additional_details'))
    # Never assume hf_resolved alone implies open_weights/self_deployed.
    model_details['deployment_type'] = deploy_type
    model_details['model_availability'] = avail_type

    model_info: dict[str, Any] = {
        'name': model_name,
        'id': model_id,
        'developer': developer,
        'additional_details': model_details,
    }
    if isinstance(m_card.get('inference_platform'), str) and m_card['inference_platform'].strip():
        model_info['inference_platform'] = m_card['inference_platform'].strip()
    if isinstance(m_card.get('inference_engine'), dict):
        ie = {
            k: str(v)
            for k, v in m_card['inference_engine'].items()
            if k in {'name', 'version'} and v is not None
        }
        if ie:
            model_info['inference_engine'] = ie

    # Harness / eval_library
    harness_raw = str(thin_score.get('harness') or '').strip()
    harness_card = (
        catalog.get_harness(harness_raw)
        if harness_raw and harness_raw.lower() != 'unknown'
        else None
    )
    if harness_card and isinstance(harness_card.get('eval_library'), dict):
        eval_library = copy.deepcopy(harness_card['eval_library'])
    elif harness_raw and harness_raw.lower() != 'unknown':
        eval_library = {'name': harness_raw, 'version': 'unknown'}
    elif isinstance(bench_card.get('eval_library'), dict):
        eval_library = copy.deepcopy(bench_card['eval_library'])
    else:
        eval_library = {'name': 'unknown', 'version': 'unknown'}

    lib_name = str(eval_library.get('name') or 'unknown').strip() or 'unknown'
    eval_library['name'] = lib_name
    eval_library['version'] = str(eval_library.get('version') or 'unknown').strip() or 'unknown'
    if 'additional_details' in eval_library:
        eval_library['additional_details'] = _stringify_details(eval_library.get('additional_details'))

    # source_metadata
    sm = copy.deepcopy(bench_card.get('source_metadata')) if isinstance(bench_card.get('source_metadata'), dict) else {}
    overrides = thin_score.get('source_metadata_overrides')
    if isinstance(overrides, dict):
        base_details = _stringify_details(sm.get('additional_details'))
        ov_details = _stringify_details(overrides.get('additional_details'))
        for k, v in overrides.items():
            if k != 'additional_details' and v is not None:
                sm[k] = copy.deepcopy(v)
        sm['additional_details'] = {**base_details, **ov_details}

    if sm.get('source_type') not in _VALID_SOURCE_TYPES:
        sm['source_type'] = 'documentation'
    if not str(sm.get('source_organization_name') or '').strip():
        sm['source_organization_name'] = _org_from_url(eff_source_url)
    sm['evaluator_relationship'] = resolve_evaluator_relationship(
        sm.get('source_organization_name'),
        developer,
        explicit_rel=sm.get('evaluator_relationship'),
        catalog=catalog,
    )
    sm['additional_details'] = _stringify_details(sm.get('additional_details'))

    # source_data
    evaluation_name = str(
        bench_card.get('evaluation_name') or eval_name_hint or bench_key
    ).strip()
    links = bench_card.get('links') if isinstance(bench_card.get('links'), dict) else {}
    fallback_url = eff_source_url or str(
        links.get('leaderboard_url') or links.get('paper_url') or ''
    ).strip()
    sd = copy.deepcopy(bench_card.get('source_data')) if isinstance(bench_card.get('source_data'), dict) else {}
    if sd.get('source_type') not in {'url', 'hf_dataset', 'other'}:
        sd = _build_source_data(evaluation_name, fallback_url)
    else:
        sd.setdefault('dataset_name', evaluation_name)
        if sd.get('source_type') == 'url' and not sd.get('url'):
            if fallback_url:
                sd['url'] = [fallback_url]
            else:
                sd['source_type'] = 'other'
                sd.pop('url', None)
    if 'additional_details' in sd:
        sd['additional_details'] = _stringify_details(sd.get('additional_details'))

    metric_config = _resolve_metric_config(bench_card, thin_score, score_val, catalog)

    score_details: dict[str, Any] = {'score': score_val}
    if isinstance(thin_score.get('score_details_extra'), dict) and thin_score['score_details_extra']:
        extra_str = _stringify_details(thin_score['score_details_extra'])
        if extra_str:
            score_details['details'] = extra_str
    if isinstance(thin_score.get('uncertainty'), dict) and thin_score['uncertainty']:
        score_details['uncertainty'] = copy.deepcopy(thin_score['uncertainty'])

    thin_gen = thin_score.get('generation_config')
    gen_cfg = _merge_generation_configs(
        m_res.generation_overrides,
        thin_gen if isinstance(thin_gen, dict) else {},
        m_res.setting_alias,
    )

    result_entry: dict[str, Any] = {
        'evaluation_name': evaluation_name,
        'source_data': sd,
        'metric_config': metric_config,
        'score_details': score_details,
    }
    if gen_cfg is not None:
        result_entry['generation_config'] = gen_cfg

    ver = schema_version or get_schema_version()
    raw_ts = str(thin_score.get('retrieved_timestamp') or '').strip()
    retrieved_ts = raw_ts if raw_ts.isdigit() else str(int(time.time()))

    record: dict[str, Any] = {
        'schema_version': ver,
        'evaluation_id': f'{evaluation_name}/{model_id}/{retrieved_ts}',
        'retrieved_timestamp': retrieved_ts,
        'source_metadata': sm,
        'eval_library': eval_library,
        'model_info': model_info,
        'evaluation_results': [result_entry],
    }
    eval_ts = thin_score.get('evaluation_timestamp')
    if isinstance(eval_ts, str) and eval_ts.strip():
        record['evaluation_timestamp'] = eval_ts.strip()

    EvaluationLog.model_validate(record)
    return HydrationResult(
        hydrated=True,
        record=record,
        quarantine_entry=None,
        reason=None,
    )


def quarantine_score(store: StateStore, quarantine_entry: dict[str, Any]) -> str:
    """Append a quarantine row to ``scores/quarantine.jsonl`` deduplicated by ``quarantine_id``."""
    entry = copy.deepcopy(quarantine_entry)
    qid = str(entry.get('quarantine_id') or '').strip()
    if not qid:
        qid = _compute_quarantine_id(
            entry.get('thin_score') if isinstance(entry.get('thin_score'), dict) else {},
            str(entry.get('source_url') or ''),
        )
        entry['quarantine_id'] = qid

    existing = store.read_jsonl(_QUARANTINE_PATH, skip_invalid=True)
    for row in existing:
        if row.get('quarantine_id') == qid and row.get('status') == 'quarantined':
            return qid

    entry.setdefault('status', 'quarantined')
    entry.setdefault('quarantined_at', datetime.now(timezone.utc).isoformat())
    entry.setdefault('resolved_at', None)
    store.append_jsonl(
        _QUARANTINE_PATH,
        [entry],
        commit_message=f'Quarantine score {qid}',
    )
    return qid


@dataclass
class RematchReport:
    """Summary of rematching ``scores/quarantine.jsonl`` against updated registry cards."""

    total_checked: int
    resolved_count: int
    still_quarantined: int
    failed_count: int
    published_count: int
    valid_files: list[tuple[str, Path]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def rematch_quarantine(
    store: StateStore,
    catalog: CatalogStore,
    datastore: DatastoreSync | None = None,
    *,
    publish: bool = False,
    validate: bool = True,
) -> RematchReport:
    """Re-attempt hydration of quarantined scores and publish valid EEE v0.3.0 records."""
    rows = store.read_jsonl(_QUARANTINE_PATH, skip_invalid=True)
    if not rows:
        return RematchReport(
            total_checked=0,
            resolved_count=0,
            still_quarantined=0,
            failed_count=0,
            published_count=0,
        )

    overlay = RegistryOverlay(store)
    eff_datastore = datastore or DatastoreSync(store.config)
    resolver = ModelResolver(catalog)
    updated_rows = copy.deepcopy(rows)

    total_checked = 0
    still_quarantined = 0
    failed_count = 0
    errors: list[str] = []
    valid_files: list[tuple[str, Path]] = []
    pending_publish: list[tuple[int, str, Path]] = []
    failed_indices: list[int] = []

    for idx, row in enumerate(updated_rows):
        if row.get('status') != 'quarantined':
            continue
        total_checked += 1
        qid = str(row.get('quarantine_id') or f'row_{idx}')
        thin_score = row.get('thin_score')
        source_url = str(row.get('source_url') or '')
        adapter_key = row.get('adapter_key')

        try:
            res = hydrate_thin_score(
                thin_score,
                catalog=catalog,
                resolver=resolver,
                source_url=source_url,
                adapter_key=adapter_key,
            )
        except Exception as exc:
            row['status'] = 'failed'
            row['error'] = str(exc)
            failed_count += 1
            failed_indices.append(idx)
            errors.append(f'{qid}: {exc}')
            continue

        if not res.hydrated or res.record is None:
            still_quarantined += 1
            if res.reason:
                row['reason'] = res.reason
            continue

        repo_path, path_err = stage_path_for_record(res.record)
        staged_path = eff_datastore.stage_record(repo_path, res.record)

        if validate:
            vrep = validate_aggregate(
                staged_path,
                repo_path=repo_path,
                available_files={repo_path},
                run_semantic_checks=True,
                registry_check=True,
                registry_overlay=overlay,
                stage_unknown_registry=False,
            )
            if path_err or not vrep.valid:
                staged_path.unlink(missing_ok=True)
                err_msg = path_err or '; '.join(
                    f"{e.get('loc', '')}: {e.get('msg', '')}".strip(': ')
                    for e in vrep.errors
                )
                row['status'] = 'failed'
                row['error'] = err_msg or 'validation failed'
                failed_count += 1
                failed_indices.append(idx)
                errors.append(f'{qid}: {row["error"]}')
                continue

        valid_files.append((repo_path, staged_path))
        pending_publish.append((idx, repo_path, staged_path))

    published_count = 0
    resolved_indices: list[int] = []

    if pending_publish:
        files_to_publish = [(rp, lp) for _, rp, lp in pending_publish]
        if publish and not store.config.dry_run:
            published_count = eff_datastore.publish_records(
                files_to_publish,
                commit_message=f'Rematch {len(files_to_publish)} quarantined score(s)',
            )
        resolved_indices = [idx for idx, _, _ in pending_publish]

    resolved_ts = datetime.now(timezone.utc).isoformat()
    for idx in resolved_indices:
        updated_rows[idx]['status'] = 'resolved'
        updated_rows[idx]['resolved_at'] = resolved_ts

    if resolved_indices or failed_indices or updated_rows != rows:
        store.write_jsonl(
            _QUARANTINE_PATH,
            updated_rows,
            commit_message=(
                f'Rematch quarantine: {len(resolved_indices)} resolved, '
                f'{still_quarantined} remaining, {failed_count} failed'
            ),
        )

    return RematchReport(
        total_checked=total_checked,
        resolved_count=len(resolved_indices),
        still_quarantined=still_quarantined,
        failed_count=failed_count,
        published_count=published_count,
        valid_files=valid_files,
        errors=errors,
    )
