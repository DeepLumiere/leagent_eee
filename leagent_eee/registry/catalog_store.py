"""Normalized benchmark, model, harness, and source catalog layered over read-only EEE registry."""

from __future__ import annotations

import copy
import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from every_eval_ever.helpers.eval_card_registry import Registry
from leagent_eee.registry.overlay import BUILTIN_SIMILAR_NAMES, RegistryOverlay
from leagent_eee.state.hf_sync import StateStore

_BENCHMARKS_PATH = 'registry/benchmarks.json'
_MODELS_PATH = 'registry/models.json'
_HARNESSES_PATH = 'registry/harnesses.json'
_SOURCES_PATH = 'registry/source_registry.json'
_ORGS_PATH = 'registry_overlay/organizations.json'
_SIMILAR_NAMES_PATH = 'registry_overlay/similar_names.json'

_VALID_DEPLOY_TYPES = frozenset({'self_deployed', 'externally_managed', 'unknown'})
_VALID_AVAIL_TYPES = frozenset({'open_weights', 'closed_weights', 'unknown'})
_VALID_HARNESS_KINDS = frozenset({'reference', 'agent'})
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
_ARXIV_ID_RE = re.compile(
    r'^(?:https?://(?:(?:www|export)\.)?arxiv\.org/(?:abs|pdf)/)?(\d{4}\.\d{4,5})(?:v\d+)?(?:\.pdf)?(?:[?#].*)?$',
    re.IGNORECASE,
)
_ARXIV_PDF_PATH_RE = re.compile(r'^/pdf/([^/]+?)(?:\.pdf)?/?$', re.IGNORECASE)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _norm_key(value: str) -> str:
    if not isinstance(value, str):
        return ''
    return re.sub(r'[^a-z0-9]+', '', value.strip().lower())


def _slugify(value: str) -> str:
    cleaned = re.sub(r'[^a-z0-9._-]+', '-', value.strip().lower()).strip('._-')
    return cleaned


def _extract_arxiv_id(value: str) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    m = _ARXIV_ID_RE.match(value.strip())
    return m.group(1) if m else None


def _canonicalize_url(url: str) -> str:
    if not isinstance(url, str) or not url.strip():
        return ''
    raw = url.strip()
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
    if path != '/':
        path = path.rstrip('/')
    else:
        path = ''

    if netloc in {'arxiv.org', 'www.arxiv.org', 'export.arxiv.org'}:
        netloc = 'arxiv.org'
        m_pdf = _ARXIV_PDF_PATH_RE.match(path)
        if m_pdf:
            path = f'/abs/{m_pdf.group(1)}'
        elif path.startswith('/abs/') and path.lower().endswith('.pdf'):
            path = path[:-4]
    elif netloc in {'github.com', 'www.github.com'}:
        netloc = 'github.com'
        if path.lower().endswith('.git'):
            path = path[:-4]

    kept_params = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not k.lower().startswith('utm_') and k.lower() not in _TRACKING_PARAMS
    ]
    query = urlencode(sorted(kept_params)) if kept_params else ''
    return urlunsplit((scheme, netloc, path, query, ''))


def _stringify_details(obj: Any) -> dict[str, str]:
    if not isinstance(obj, dict):
        return {}
    return {str(k): str(v) for k, v in obj.items() if v is not None}


class CatalogStore:
    """Layered read/write store for benchmarks, models, harnesses, and sources.

    Reads/writes normalized JSON state files in ``deeplumiere/leagent_eee`` via
    :class:`StateStore` and falls back read-only to
    :class:`every_eval_ever.helpers.eval_card_registry.Registry`.
    """

    def __init__(
        self,
        state_store: StateStore,
        *,
        eval_registry: Registry | None = None,
        live_registry: bool = False,
    ) -> None:
        self.store = state_store
        self.eval_registry = eval_registry or Registry(enabled=True, live=live_registry)
        self._overlay = RegistryOverlay(state_store)
        self._benchmarks_doc: dict[str, Any] | None = None
        self._models_doc: dict[str, Any] | None = None
        self._harnesses_doc: dict[str, Any] | None = None
        self._sources_doc: dict[str, Any] | None = None
        self._orgs_cache: dict[str, Any] | None = None
        self._similar_cache: dict[str, Any] | None = None
        self._dirty: set[str] = set()

    def reload(self) -> None:
        """Clear cached JSON documents so subsequent reads pull fresh state."""
        self._benchmarks_doc = None
        self._models_doc = None
        self._harnesses_doc = None
        self._sources_doc = None
        self._orgs_cache = None
        self._similar_cache = None
        self._dirty.clear()

    def _ensure_benchmarks_doc(self) -> dict[str, Any]:
        if self._benchmarks_doc is None:
            doc = self.store.read_json(
                _BENCHMARKS_PATH,
                default={'version': 1, 'updated_at': '', 'benchmarks': {}},
            )
            if not isinstance(doc, dict):
                doc = {'version': 1, 'updated_at': '', 'benchmarks': {}}
            doc.setdefault('version', 1)
            doc.setdefault('updated_at', '')
            if not isinstance(doc.get('benchmarks'), dict):
                doc['benchmarks'] = {}
            self._benchmarks_doc = doc
        return self._benchmarks_doc

    def _ensure_models_doc(self) -> dict[str, Any]:
        if self._models_doc is None:
            doc = self.store.read_json(
                _MODELS_PATH,
                default={'version': 1, 'updated_at': '', 'models': {}},
            )
            if not isinstance(doc, dict):
                doc = {'version': 1, 'updated_at': '', 'models': {}}
            doc.setdefault('version', 1)
            doc.setdefault('updated_at', '')
            if not isinstance(doc.get('models'), dict):
                doc['models'] = {}
            self._models_doc = doc
        return self._models_doc

    def _ensure_harnesses_doc(self) -> dict[str, Any]:
        if self._harnesses_doc is None:
            doc = self.store.read_json(
                _HARNESSES_PATH,
                default={'version': 1, 'updated_at': '', 'harnesses': {}},
            )
            if not isinstance(doc, dict):
                doc = {'version': 1, 'updated_at': '', 'harnesses': {}}
            doc.setdefault('version', 1)
            doc.setdefault('updated_at', '')
            if not isinstance(doc.get('harnesses'), dict):
                doc['harnesses'] = {}
            self._harnesses_doc = doc
        return self._harnesses_doc

    def _ensure_sources_doc(self) -> dict[str, Any]:
        if self._sources_doc is None:
            doc = self.store.read_json(
                _SOURCES_PATH,
                default={'version': 1, 'sources': []},
            )
            if not isinstance(doc, dict):
                doc = {'version': 1, 'sources': []}
            doc.setdefault('version', 1)
            if not isinstance(doc.get('sources'), list):
                doc['sources'] = []
            self._sources_doc = doc
        return self._sources_doc

    def _load_orgs_overlay(self) -> dict[str, Any]:
        if self._orgs_cache is None:
            data = self.store.read_json(_ORGS_PATH, default={})
            self._orgs_cache = data if isinstance(data, dict) else {}
        return self._orgs_cache

    def _load_similar_overlay(self) -> dict[str, Any]:
        if self._similar_cache is None:
            data = self.store.read_json(_SIMILAR_NAMES_PATH, default={})
            self._similar_cache = data if isinstance(data, dict) else {}
        return self._similar_cache

    # ------------------------------------------------------------------
    # Benchmarks
    # ------------------------------------------------------------------

    def load_benchmarks(self) -> dict[str, dict[str, Any]]:
        return self._ensure_benchmarks_doc()['benchmarks']

    def get_benchmark(self, key_or_alias: str) -> dict[str, Any] | None:
        if not isinstance(key_or_alias, str) or not key_or_alias.strip():
            return None
        raw = key_or_alias.strip()
        raw_lower = raw.lower()
        raw_norm = _norm_key(raw)
        raw_arxiv = _extract_arxiv_id(raw)
        raw_url = _canonicalize_url(raw) if '://' in raw else ''

        benchmarks = self.load_benchmarks()
        if raw in benchmarks:
            return benchmarks[raw]

        for bid, card in benchmarks.items():
            if bid.lower() == raw_lower:
                return card
            if str(card.get('benchmark_id') or '').strip().lower() == raw_lower:
                return card

        for card in benchmarks.values():
            eval_name = str(card.get('evaluation_name') or '').strip()
            if eval_name and eval_name.lower() == raw_lower:
                return card

        for card in benchmarks.values():
            for alias in card.get('aliases') or []:
                if str(alias).strip().lower() == raw_lower:
                    return card

        for card in benchmarks.values():
            links = card.get('links')
            if isinstance(links, dict):
                arxiv_id = str(links.get('arxiv_id') or '').strip()
                if arxiv_id and (
                    arxiv_id.lower() == raw_lower
                    or (raw_arxiv and arxiv_id.lower() == raw_arxiv.lower())
                ):
                    return card
                for link_key, link_val in links.items():
                    if link_key == 'arxiv_id' or not isinstance(link_val, str) or not link_val.strip():
                        continue
                    if link_val.strip() == raw:
                        return card
                    if raw_url and _canonicalize_url(link_val) == raw_url:
                        return card

        if raw_norm:
            for bid, card in benchmarks.items():
                if _norm_key(bid) == raw_norm:
                    return card
                if _norm_key(str(card.get('evaluation_name') or '')) == raw_norm:
                    return card
                if any(_norm_key(str(a)) == raw_norm for a in (card.get('aliases') or [])):
                    return card

        similar_canon = self._overlay.resolve_similar_name('benchmarks', raw)
        if similar_canon and similar_canon != raw:
            for bid, card in benchmarks.items():
                if bid.lower() == similar_canon.lower() or str(card.get('evaluation_name') or '').strip().lower() == similar_canon.lower():
                    return card

        reg_res = self.eval_registry.benchmark(raw)
        if reg_res.resolved and reg_res.canonical_id:
            canon_id = reg_res.canonical_id
            for bid, card in benchmarks.items():
                if bid.lower() == canon_id.lower():
                    return card
            rec = dict(reg_res.record or {})
            return {
                'benchmark_id': canon_id,
                'evaluation_name': str(rec.get('display_name') or canon_id),
                'aliases': [raw] if raw != canon_id else [],
                'static': None,
                'review_status': reg_res.review_status,
                'registry_source': 'eval_card_registry',
            }

        return None

    def upsert_benchmark(self, card: dict[str, Any], *, commit: bool = True) -> str:
        if not isinstance(card, dict):
            raise ValueError('Benchmark card must be a dict')
        doc = self._ensure_benchmarks_doc()
        raw_id = str(card.get('benchmark_id') or '').strip()
        eval_name = str(card.get('evaluation_name') or '').strip()
        benchmark_id = raw_id or _slugify(eval_name)
        if not benchmark_id:
            raise ValueError('Benchmark card requires non-empty benchmark_id or evaluation_name')

        static_val = card.get('static')
        if static_val not in (None, 'paper'):
            raise ValueError(f"benchmark.static must be 'paper' or None, got {static_val!r}")

        card_copy = copy.deepcopy(card)
        card_copy['benchmark_id'] = benchmark_id
        card_copy['evaluation_name'] = eval_name or benchmark_id
        card_copy['static'] = static_val
        aliases = card_copy.get('aliases')
        card_copy['aliases'] = [str(a) for a in aliases] if isinstance(aliases, list) else []

        sm = card_copy.get('source_metadata')
        if isinstance(sm, dict) and 'additional_details' in sm:
            sm['additional_details'] = _stringify_details(sm.get('additional_details'))

        doc['benchmarks'][benchmark_id] = card_copy
        doc['updated_at'] = _now_iso()

        if commit:
            self.store.write_json(
                _BENCHMARKS_PATH,
                doc,
                commit_message=f'Upsert benchmark {benchmark_id}',
            )
            self._dirty.discard(_BENCHMARKS_PATH)
        else:
            self._dirty.add(_BENCHMARKS_PATH)
        return benchmark_id

    def find_benchmark_by_url(self, url: str) -> dict[str, Any] | None:
        if not isinstance(url, str) or not url.strip():
            return None
        target_canon = _canonicalize_url(url)
        target_arxiv = _extract_arxiv_id(url)

        for card in self.load_benchmarks().values():
            links = card.get('links')
            if isinstance(links, dict):
                arxiv_id = str(links.get('arxiv_id') or '').strip()
                if target_arxiv and arxiv_id and arxiv_id.lower() == target_arxiv.lower():
                    return card
                for link_key, link_val in links.items():
                    if link_key == 'arxiv_id' or not isinstance(link_val, str) or not link_val.strip():
                        continue
                    if _canonicalize_url(link_val) == target_canon:
                        return card
                    if target_arxiv and _extract_arxiv_id(link_val) == target_arxiv:
                        return card

            sd = card.get('source_data')
            if isinstance(sd, dict):
                if sd.get('source_type') == 'url' and isinstance(sd.get('url'), list):
                    for u in sd['url']:
                        if isinstance(u, str) and _canonicalize_url(u) == target_canon:
                            return card
                if sd.get('source_type') == 'hf_dataset' and sd.get('hf_repo'):
                    hf_url = _canonicalize_url(f"https://huggingface.co/datasets/{sd['hf_repo']}")
                    if hf_url == target_canon:
                        return card

        return None

    def find_benchmarks_by_name(self, name: str) -> list[dict[str, Any]]:
        if not isinstance(name, str) or not name.strip():
            return []
        raw_lower = name.strip().lower()
        raw_norm = _norm_key(name)
        matches: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        benchmarks = self.load_benchmarks()
        for bid, card in benchmarks.items():
            names = [bid, str(card.get('evaluation_name') or '')]
            names.extend(str(a) for a in (card.get('aliases') or []))
            matched = any(
                n.strip().lower() == raw_lower or (raw_norm and _norm_key(n) == raw_norm)
                for n in names
                if n and n.strip()
            )
            if matched and bid not in seen_ids:
                matches.append(card)
                seen_ids.add(bid)

        reg_res = self.eval_registry.benchmark(name.strip())
        if reg_res.resolved and reg_res.canonical_id:
            for bid, card in benchmarks.items():
                if bid.lower() == reg_res.canonical_id.lower() and bid not in seen_ids:
                    matches.append(card)
                    seen_ids.add(bid)

        return matches

    # ------------------------------------------------------------------
    # Models
    # ------------------------------------------------------------------

    def load_models(self) -> dict[str, dict[str, Any]]:
        return self._ensure_models_doc()['models']

    def get_model(self, model_id_or_alias: str) -> dict[str, Any] | None:
        if not isinstance(model_id_or_alias, str) or not model_id_or_alias.strip():
            return None
        raw = model_id_or_alias.strip()
        raw_lower = raw.lower()
        models = self.load_models()

        if raw in models:
            return models[raw]

        for mid, card in models.items():
            if mid.lower() == raw_lower or str(card.get('id') or '').strip().lower() == raw_lower:
                return card

        for card in models.values():
            if str(card.get('name') or '').strip().lower() == raw_lower:
                return card

        for card in models.values():
            for alias in card.get('aliases') or []:
                if str(alias).strip().lower() == raw_lower:
                    return card

        for card in models.values():
            for sa in card.get('settingAliases') or []:
                if isinstance(sa, str) and sa.strip().lower() == raw_lower:
                    return card
                if isinstance(sa, dict) and str(sa.get('alias') or '').strip().lower() == raw_lower:
                    return card

        return None

    def upsert_model(self, card: dict[str, Any], *, commit: bool = True) -> str:
        if not isinstance(card, dict):
            raise ValueError('Model card must be a dict')
        doc = self._ensure_models_doc()
        model_id = str(card.get('id') or '').strip()
        if not model_id:
            raise ValueError("Model card requires non-empty 'id'")

        deploy_type = str(card.get('deployment_type') or 'unknown').strip()
        if deploy_type not in _VALID_DEPLOY_TYPES:
            raise ValueError(
                f'Invalid deployment_type {deploy_type!r}; expected {sorted(_VALID_DEPLOY_TYPES)}'
            )
        avail = str(card.get('model_availability') or 'unknown').strip()
        if avail not in _VALID_AVAIL_TYPES:
            raise ValueError(
                f'Invalid model_availability {avail!r}; expected {sorted(_VALID_AVAIL_TYPES)}'
            )

        raw_dev = str(card.get('developer') or '').strip()
        if not raw_dev and '/' in model_id:
            raw_dev = model_id.split('/', 1)[0].strip()
        resolved_dev = self.resolve_organization(raw_dev) if raw_dev else None
        developer = resolved_dev or raw_dev

        card_copy = copy.deepcopy(card)
        card_copy['id'] = model_id
        card_copy['name'] = str(card_copy.get('name') or model_id).strip() or model_id
        card_copy['developer'] = developer
        card_copy['deployment_type'] = deploy_type
        card_copy['model_availability'] = avail
        card_copy['aliases'] = (
            [str(a) for a in card_copy['aliases']]
            if isinstance(card_copy.get('aliases'), list)
            else []
        )
        card_copy['settingAliases'] = (
            list(card_copy['settingAliases'])
            if isinstance(card_copy.get('settingAliases'), list)
            else []
        )
        card_copy['additional_details'] = _stringify_details(card_copy.get('additional_details'))

        doc['models'][model_id] = card_copy
        doc['updated_at'] = _now_iso()

        if commit:
            self.store.write_json(
                _MODELS_PATH,
                doc,
                commit_message=f'Upsert model {model_id}',
            )
            self._dirty.discard(_MODELS_PATH)
        else:
            self._dirty.add(_MODELS_PATH)
        return model_id

    # ------------------------------------------------------------------
    # Harnesses
    # ------------------------------------------------------------------

    def load_harnesses(self) -> dict[str, dict[str, Any]]:
        return self._ensure_harnesses_doc()['harnesses']

    def get_harness(self, name_or_alias: str) -> dict[str, Any] | None:
        if not isinstance(name_or_alias, str) or not name_or_alias.strip():
            return None
        raw = name_or_alias.strip()
        raw_lower = raw.lower()
        harnesses = self.load_harnesses()

        if raw in harnesses:
            return harnesses[raw]

        for hname, card in harnesses.items():
            if hname.lower() == raw_lower or str(card.get('name') or '').strip().lower() == raw_lower:
                return card

        for card in harnesses.values():
            for alias in card.get('aliases') or []:
                if str(alias).strip().lower() == raw_lower:
                    return card

        similar_data = self._load_similar_overlay()
        h_map = {
            **BUILTIN_SIMILAR_NAMES.get('harnesses', {}),
            **(similar_data.get('harnesses') if isinstance(similar_data.get('harnesses'), dict) else {}),
        }
        for canonical, aliases in h_map.items():
            if canonical.lower() == raw_lower or any(str(a).lower() == raw_lower for a in (aliases or [])):
                if canonical in harnesses:
                    return harnesses[canonical]
                for hname, card in harnesses.items():
                    if hname.lower() == canonical.lower():
                        return card

        reg_res = self.eval_registry.harness(raw)
        if reg_res.resolved and reg_res.canonical_id:
            canon_id = reg_res.canonical_id
            for hname, card in harnesses.items():
                if hname.lower() == canon_id.lower():
                    return card
            rec = dict(reg_res.record or {})
            version = str(rec.get('version') or 'unknown')
            kind = str(rec.get('kind') or 'reference')
            if kind not in _VALID_HARNESS_KINDS:
                kind = 'reference'
            return {
                'name': canon_id,
                'version': version,
                'kind': kind,
                'aliases': [raw] if raw != canon_id else [],
                'eval_library': {'name': canon_id, 'version': version},
                'registry_source': 'eval_card_registry',
            }

        return None

    def upsert_harness(self, card: dict[str, Any], *, commit: bool = True) -> str:
        if not isinstance(card, dict):
            raise ValueError('Harness card must be a dict')
        doc = self._ensure_harnesses_doc()
        name = str(card.get('name') or '').strip()
        if not name or name.lower() == 'unknown':
            raise ValueError("Harness card requires non-empty 'name' != 'unknown'")

        kind = str(card.get('kind') or 'reference').strip()
        if kind not in _VALID_HARNESS_KINDS:
            raise ValueError(f'Invalid harness kind {kind!r}; expected {sorted(_VALID_HARNESS_KINDS)}')

        card_copy = copy.deepcopy(card)
        card_copy['name'] = name
        card_copy['version'] = str(card_copy.get('version') or 'unknown').strip() or 'unknown'
        card_copy['kind'] = kind
        card_copy['aliases'] = (
            [str(a) for a in card_copy['aliases']]
            if isinstance(card_copy.get('aliases'), list)
            else []
        )
        eval_lib = card_copy.get('eval_library')
        if not isinstance(eval_lib, dict):
            eval_lib = {'name': name, 'version': card_copy['version']}
        else:
            eval_lib = copy.deepcopy(eval_lib)
            lib_name = str(eval_lib.get('name') or name).strip()
            if not lib_name or lib_name.lower() == 'unknown':
                lib_name = name
            eval_lib['name'] = lib_name
            eval_lib['version'] = str(eval_lib.get('version') or card_copy['version']).strip() or 'unknown'
            if 'additional_details' in eval_lib:
                eval_lib['additional_details'] = _stringify_details(eval_lib.get('additional_details'))
        card_copy['eval_library'] = eval_lib

        doc['harnesses'][name] = card_copy
        doc['updated_at'] = _now_iso()

        if commit:
            self.store.write_json(
                _HARNESSES_PATH,
                doc,
                commit_message=f'Upsert harness {name}',
            )
            self._dirty.discard(_HARNESSES_PATH)
        else:
            self._dirty.add(_HARNESSES_PATH)
        return name

    # ------------------------------------------------------------------
    # Organizations & Source Registry
    # ------------------------------------------------------------------

    def resolve_organization(self, org_raw: str) -> str | None:
        if not isinstance(org_raw, str) or not org_raw.strip():
            return None
        cleaned = org_raw.strip()
        cleaned_lower = cleaned.lower()

        reg_res = self.eval_registry.org(cleaned)
        if reg_res.resolved and reg_res.canonical_id:
            return reg_res.canonical_id

        orgs = self._load_orgs_overlay()
        for key, entry in orgs.items():
            if not isinstance(entry, dict):
                continue
            canon = str(entry.get('canonical_name') or key).strip()
            if key.lower() == cleaned_lower or canon.lower() == cleaned_lower:
                return canon
            for alias in entry.get('aliases') or []:
                if str(alias).strip().lower() == cleaned_lower:
                    return canon

        similar = self._load_similar_overlay()
        org_map = similar.get('organizations')
        if isinstance(org_map, dict):
            for canon, aliases in org_map.items():
                if str(canon).strip().lower() == cleaned_lower:
                    return str(canon)
                if any(str(a).strip().lower() == cleaned_lower for a in (aliases or [])):
                    return str(canon)

        return self._overlay.resolve_similar_name('organizations', cleaned)

    def load_sources(self) -> list[dict[str, Any]]:
        return self._ensure_sources_doc()['sources']

    def save_sources(self, sources: list[dict[str, Any]]) -> None:
        doc = {'version': 1, 'sources': copy.deepcopy(sources)}
        self._sources_doc = doc
        self.store.write_json(
            _SOURCES_PATH,
            doc,
            commit_message='Update source_registry.json',
        )
        self._dirty.discard(_SOURCES_PATH)

    def save_all(self) -> None:
        if _BENCHMARKS_PATH in self._dirty and self._benchmarks_doc is not None:
            self.store.write_json(
                _BENCHMARKS_PATH,
                self._benchmarks_doc,
                commit_message='Save benchmarks registry',
            )
            self._dirty.discard(_BENCHMARKS_PATH)
        if _MODELS_PATH in self._dirty and self._models_doc is not None:
            self.store.write_json(
                _MODELS_PATH,
                self._models_doc,
                commit_message='Save models registry',
            )
            self._dirty.discard(_MODELS_PATH)
        if _HARNESSES_PATH in self._dirty and self._harnesses_doc is not None:
            self.store.write_json(
                _HARNESSES_PATH,
                self._harnesses_doc,
                commit_message='Save harnesses registry',
            )
            self._dirty.discard(_HARNESSES_PATH)
        if _SOURCES_PATH in self._dirty and self._sources_doc is not None:
            self.store.write_json(
                _SOURCES_PATH,
                self._sources_doc,
                commit_message='Save source_registry.json',
            )
            self._dirty.discard(_SOURCES_PATH)
