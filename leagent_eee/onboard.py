"""AI-assisted source onboarding workflows (paper, leaderboard, organization)."""

from __future__ import annotations

import concurrent.futures
import copy
import hashlib
import json
import re
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from every_eval_ever.schema import get_schema_version
from every_eval_ever.validator.validation_core import validate_aggregate
from leagent_eee.adapter_builder import build_adapter_from_structured_source
from leagent_eee.adapter_verifier import evaluate_onboarding_quality
from leagent_eee.agent.triage import triage_source
from leagent_eee.config import LeagentConfig
from leagent_eee.discover.core import (
    DEFAULT_DISCOVERED_STATE,
    DEFAULT_REVIEWED_STATE,
    DiscoveredCandidate,
    canonicalize_url,
    is_covered_by_builtin_adapter,
    is_off_topic_or_blocked,
    score_candidate,
)
from leagent_eee.discover.source_manager import load_sources_doc
from leagent_eee.discover.task_classifier import (
    classify_eval_task,
    is_task_allowed,
    stamp_task_additional_details,
)
from leagent_eee.extract.eee_normalizer import (
    ModelResolver,
    _infer_developer,
    hydrate_thin_score,
    is_placeholder_model_name,
    quarantine_score,
    stage_path_for_record,
    strip_model_qualifiers,
)
from leagent_eee.leaderboard_crawler import discover_leaderboard_structure
from leagent_eee.models.base import ModelBackend
from leagent_eee.pdf_scraper import scrape_pdf_to_eee
from leagent_eee.registry.catalog_store import CatalogStore
from leagent_eee.registry.overlay import RegistryOverlay
from leagent_eee.state.hf_sync import DatastoreSync, StateStore

_ARXIV_ABS_RE = re.compile(
    r'^https?://(?:www\.)?arxiv\.org/abs/([^/?#]+)',
    re.IGNORECASE,
)
_ARXIV_ID_RE = re.compile(r'(\d{4}\.\d{4,5}(?:v\d+)?)', re.IGNORECASE)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _slugify(value: str, fallback: str = 'benchmark') -> str:
    cleaned = re.sub(r'[^a-z0-9._-]+', '-', value.strip().lower()).strip('._-')
    return cleaned or fallback


def _stringify_details(obj: Any) -> dict[str, str]:
    if not isinstance(obj, dict):
        return {}
    return {str(k): str(v) for k, v in obj.items() if v is not None}


def _extract_arxiv_id(source: str) -> str | None:
    m = _ARXIV_ID_RE.search(source or '')
    return m.group(1) if m else None


def _is_transient_failure(err: str) -> bool:
    """Return True for rate-limit, quota, billing, timeout, or 5xx errors that should be retried."""
    lower = (err or '').lower()
    return any(
        tok in lower
        for tok in (
            '429',
            'too many requests',
            '402',
            'resource_exhausted',
            'payment required',
            'timeout',
            'timed out',
            'connection reset',
            '502 ',
            '503 ',
            '504 ',
            'service unavailable',
            'bad gateway',
            'stream has ended unexpectedly',
        )
    )


def _is_quota_exhausted(err: str) -> bool:
    lower = (err or '').lower()
    return any(tok in lower for tok in ('402', 'resource_exhausted', 'payment required'))


def _ensure_not_every_eval_ever(path: Path) -> None:
    eee_root = (Path(__file__).resolve().parent.parent / 'every_eval_ever').resolve()
    resolved = path.resolve()
    if resolved == eee_root or eee_root in resolved.parents:
        raise ValueError(
            f'Refusing to write inside read-only every_eval_ever/: {path}'
        )


def _mark_reviewed(
    store: StateStore,
    *,
    candidate_id: str | None,
    url: str,
    title: str,
    decision: str,
    reason: str,
    linked_benchmark_id: str | None = None,
) -> str:
    reviewed = store.read_json(
        'discover/reviewed.json',
        default=DEFAULT_REVIEWED_STATE,
    )
    if not isinstance(reviewed, dict):
        reviewed = copy.deepcopy(DEFAULT_REVIEWED_STATE)
    items = reviewed.setdefault('items', {})
    if not isinstance(items, dict):
        items = {}
        reviewed['items'] = items

    canon_url = canonicalize_url(url) if '://' in url else url.strip()
    key = (
        candidate_id.strip()
        if isinstance(candidate_id, str) and candidate_id.strip()
        else f'cand_{hashlib.sha256((canon_url or url or title).encode("utf-8")).hexdigest()[:12]}'
    )
    now_iso = _now_iso()
    items[key] = {
        'candidate_id': key,
        'url': url,
        'canonical_url': canon_url,
        'title': title,
        'decision': decision,
        'reason': reason,
        'reviewed_at': now_iso,
        'reviewed_by': 'leagent_eee',
        'linked_benchmark_id': linked_benchmark_id,
    }
    reviewed['version'] = 1
    reviewed['updated_at'] = now_iso
    store.write_json(
        'discover/reviewed.json',
        reviewed,
        commit_message=f'Mark {key} as {decision} in discover/reviewed.json',
    )
    return key


def _build_benchmark_card_from_record(
    rec: dict[str, Any],
    *,
    benchmark_id: str,
    evaluation_name: str,
    static: str | None,
    adapter_key: str | None = None,
    source_id: str | None = None,
    links: dict[str, str] | None = None,
    last_row_count: int | None = None,
    last_checked: str = '',
    last_synced: str = '',
    task: str = '',
) -> dict[str, Any]:
    sm = copy.deepcopy(rec.get('source_metadata')) if isinstance(rec.get('source_metadata'), dict) else {}
    sm.setdefault('source_type', 'documentation')
    sm.setdefault('source_organization_name', 'unspecified')
    sm.setdefault('evaluator_relationship', 'third_party')
    sm['additional_details'] = _stringify_details(sm.get('additional_details'))
    if task:
        sm['additional_details'].setdefault('task', task)

    el = copy.deepcopy(rec.get('eval_library')) if isinstance(rec.get('eval_library'), dict) else {}
    el_name = str(el.get('name') or 'unknown').strip() or 'unknown'
    el['name'] = el_name
    el['version'] = str(el.get('version') or 'unknown').strip() or 'unknown'
    if 'additional_details' in el:
        el['additional_details'] = _stringify_details(el.get('additional_details'))

    results = rec.get('evaluation_results') if isinstance(rec.get('evaluation_results'), list) else []
    first_er = results[0] if results and isinstance(results[0], dict) else {}
    sd = copy.deepcopy(first_er.get('source_data')) if isinstance(first_er.get('source_data'), dict) else {
        'dataset_name': evaluation_name,
        'source_type': 'other',
    }
    if 'additional_details' in sd:
        sd['additional_details'] = _stringify_details(sd.get('additional_details'))
    if task:
        sd.setdefault('additional_details', {})['task'] = task

    primary_mc = copy.deepcopy(first_er.get('metric_config')) if isinstance(first_er.get('metric_config'), dict) else {
        'metric_id': 'score',
        'metric_name': 'Score',
        'lower_is_better': False,
        'score_type': 'continuous',
        'min_score': 0.0,
        'max_score': 100.0,
    }
    if 'additional_details' in primary_mc:
        primary_mc['additional_details'] = _stringify_details(primary_mc.get('additional_details'))

    metrics_map: dict[str, dict[str, Any]] = {}
    for er in results:
        if not isinstance(er, dict) or not isinstance(er.get('metric_config'), dict):
            continue
        mc = copy.deepcopy(er['metric_config'])
        if 'additional_details' in mc:
            mc['additional_details'] = _stringify_details(mc.get('additional_details'))
        mid = str(mc.get('metric_id') or mc.get('metric_name') or 'score').strip()
        metrics_map[mid] = mc

    clean_links = {k: v for k, v in (links or {}).items() if isinstance(v, str) and v.strip()}

    return {
        'benchmark_id': benchmark_id,
        'evaluation_name': evaluation_name,
        'aliases': [],
        'static': static,
        'adapter_key': adapter_key,
        'source_id': source_id,
        'source_metadata': sm,
        'source_data': sd,
        'metric_config': primary_mc,
        'metrics': metrics_map,
        'eval_library': el,
        'links': clean_links,
        'last_content_hash': '',
        'pending_content_hash': '',
        'last_source_version': '',
        'pending_source_version': '',
        'needs_sync': False,
        'last_checked': last_checked,
        'last_synced': last_synced,
        'last_row_count': last_row_count,
    }


@dataclass
class OnboardPaperResult:
    """Result of onboarding a static paper benchmark."""

    success: bool
    source: str
    benchmark_id: str = ''
    pages_read: int = 0
    hydrated_count: int = 0
    quarantined_count: int = 0
    valid_files: list[tuple[str, Path]] = field(default_factory=list)
    published_count: int = 0
    quarantine_ids: list[str] = field(default_factory=list)
    records: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def onboard_paper(
    source: str,
    *,
    organization: str = '',
    benchmark_hint: str = '',
    task: str = '',
    config: LeagentConfig | None = None,
    backend: ModelBackend | None = None,
    publish: bool = False,
    candidate_id: str | None = None,
    auto_register_models: bool = False,
    min_published_models: int = 1,
    max_quarantine_ratio: float | None = None,
    store: StateStore | None = None,
    catalog: CatalogStore | None = None,
    datastore: DatastoreSync | None = None,
) -> OnboardPaperResult:
    """Onboard a paper PDF/arXiv URL: extract scores, register static='paper' card, hydrate or quarantine."""
    cfg = config or LeagentConfig.from_env()
    eff_store = store or StateStore(cfg, require_auth=not cfg.dry_run)
    eff_store.init_repo_layout()
    eff_catalog = catalog or CatalogStore(eff_store)
    eff_datastore = datastore or DatastoreSync(cfg)
    overlay = RegistryOverlay(eff_store)
    now_iso = _now_iso()

    source_clean = source.strip()
    is_url = bool(re.match(r'^https?://', source_clean, re.IGNORECASE))
    canon_url = canonicalize_url(source_clean) if is_url else source_clean
    arxiv_id = _extract_arxiv_id(source_clean)

    scrape_target = source_clean
    abs_match = _ARXIV_ABS_RE.match(source_clean)
    if abs_match:
        scrape_target = f'https://arxiv.org/pdf/{abs_match.group(1)}.pdf'
    elif (
        is_url
        and arxiv_id
        and 'arxiv.org/pdf/' not in source_clean.lower()
        and ('huggingface.co/papers/' in source_clean.lower() or 'arxiv.org/html/' in source_clean.lower())
    ):
        scrape_target = f'https://arxiv.org/pdf/{arxiv_id}.pdf'

    with tempfile.TemporaryDirectory() as scrape_cache_tmp:
        scrape_cfg = replace(cfg, dry_run=True, local_cache_dir=Path(scrape_cache_tmp))
        scrape_res = scrape_pdf_to_eee(
            scrape_target,
            organization=organization,
            benchmark_hint=benchmark_hint,
            config=scrape_cfg,
            backend=backend,
            publish=False,
        )

    if not scrape_res.records:
        return OnboardPaperResult(
            success=False,
            source=source,
            pages_read=scrape_res.pages_read,
            errors=list(scrape_res.errors) or ['paper_onboarding_produced_zero_records'],
        )

    resolver = ModelResolver(eff_catalog)
    bench_row_counts: dict[str, int] = {}
    bench_cards: dict[str, dict[str, Any]] = {}
    primary_benchmark_id = ''
    primary_eval_name = benchmark_hint.strip()

    valid_files: list[tuple[str, Path]] = []
    hydrated_records: list[dict[str, Any]] = []
    quarantine_ids: list[str] = []
    quarantined_count = 0
    errors: list[str] = list(scrape_res.errors)

    # First pass: build/upsert benchmark cards with static="paper"
    for rec in scrape_res.records:
        results = rec.get('evaluation_results')
        if not isinstance(results, list) or not results:
            continue
        for er in results:
            if not isinstance(er, dict):
                continue
            eval_name = str(er.get('evaluation_name') or benchmark_hint or 'paper_benchmark').strip()
            bid = _slugify(eval_name)
            if not primary_benchmark_id:
                primary_benchmark_id = bid
                primary_eval_name = eval_name

            links: dict[str, str] = {}
            if is_url:
                links['paper_url'] = canon_url
            if arxiv_id:
                links['arxiv_id'] = arxiv_id

            if bid not in bench_cards:
                existing = eff_catalog.load_benchmarks().get(bid)
                if isinstance(existing, dict):
                    card = copy.deepcopy(existing)
                    card['static'] = 'paper'
                    card['last_checked'] = now_iso
                    card.setdefault('links', {}).update(links)
                else:
                    card = _build_benchmark_card_from_record(
                        rec,
                        benchmark_id=bid,
                        evaluation_name=eval_name,
                        static='paper',
                        links=links,
                        last_checked=now_iso,
                        last_synced=now_iso,
                        task=task or classify_eval_task(eval_name, '', canon_url),
                    )
                bench_cards[bid] = card
            else:
                mc = er.get('metric_config')
                if isinstance(mc, dict):
                    mid = str(mc.get('metric_id') or mc.get('metric_name') or 'score').strip()
                    bench_cards[bid].setdefault('metrics', {})[mid] = copy.deepcopy(mc)

    for bid, card in bench_cards.items():
        eff_catalog.upsert_benchmark(card, commit=False)

    # Second pass: resolve models -> hydrate or quarantine -> validate
    for rec in scrape_res.records:
        results = rec.get('evaluation_results')
        if not isinstance(results, list):
            continue
        mi = rec.get('model_info') if isinstance(rec.get('model_info'), dict) else {}
        sm = rec.get('source_metadata') if isinstance(rec.get('source_metadata'), dict) else {}
        el = rec.get('eval_library') if isinstance(rec.get('eval_library'), dict) else {}

        model_id_raw = str(mi.get('id') or '').strip()
        model_name_raw = str(mi.get('name') or model_id_raw).strip()
        dev_raw = str(mi.get('developer') or '').strip()
        base_name, qualifier_text = strip_model_qualifiers(model_name_raw or model_id_raw)
        if '/' in base_name:
            base_name = base_name.split('/', 1)[1].strip() or base_name

        if is_placeholder_model_name(base_name) or is_placeholder_model_name(model_name_raw):
            errors.append(f'skipped placeholder model name: {model_name_raw!r}')
            continue

        # Prefer catalog / HF Hub / known-prefix resolution over LLM-guessed developer
        prefix_dev = _infer_developer(base_name, None, fallback='')
        canon_res = resolver.resolve(base_name, prefix_dev or None)
        if not canon_res.resolved and model_id_raw:
            canon_res = resolver.resolve(model_id_raw, dev_raw or None)

        if canon_res.resolved and canon_res.model_id and isinstance(canon_res.model_card, dict):
            model_lookup = canon_res.model_id
            dev_raw = str(canon_res.model_card.get('developer') or dev_raw).strip()
            if auto_register_models and canon_res.strategy == 'hf_hub':
                eff_catalog.upsert_model(copy.deepcopy(canon_res.model_card), commit=False)
        else:
            if prefix_dev:
                dev_raw = prefix_dev
                model_lookup = f'{dev_raw}/{base_name}' if base_name else (model_id_raw or model_name_raw)
            else:
                model_lookup = model_id_raw or (
                    f'{dev_raw}/{base_name}' if (dev_raw and base_name) else model_name_raw
                )
            # Only auto-register when developer is grounded by a known prefix;
            # unverified models must go to quarantine instead of inheriting the paper org.
            if (
                auto_register_models
                and prefix_dev
                and base_name
                and dev_raw
                and dev_raw.lower() not in {'unknown', 'invalid', 'unspecified', 'none', 'n/a'}
            ):
                m_details = mi.get('additional_details') if isinstance(mi.get('additional_details'), dict) else {}
                reg_id = f'{dev_raw}/{base_name}'
                eff_catalog.upsert_model(
                    {
                        'id': reg_id,
                        'name': base_name,
                        'developer': dev_raw,
                        'aliases': [model_name_raw] if model_name_raw and model_name_raw != reg_id and model_name_raw != base_name else [],
                        'settingAliases': [],
                        'deployment_type': str(m_details.get('deployment_type') or 'unknown'),
                        'model_availability': str(m_details.get('model_availability') or 'unknown'),
                        'additional_details': {
                            k: v
                            for k, v in m_details.items()
                            if k not in {'deployment_type', 'model_availability'}
                        },
                    },
                    commit=False,
                )

        for er in results:
            if not isinstance(er, dict):
                continue
            eval_name = str(er.get('evaluation_name') or benchmark_hint or 'paper_benchmark').strip()
            bid = _slugify(eval_name)
            bench_row_counts[bid] = bench_row_counts.get(bid, 0) + 1

            mc = er.get('metric_config') if isinstance(er.get('metric_config'), dict) else {}
            sc = er.get('score_details') if isinstance(er.get('score_details'), dict) else {}
            metric_id = str(mc.get('metric_id') or mc.get('metric_name') or 'score').strip()
            metric_name = str(mc.get('metric_name') or metric_id).strip()

            gen_cfg = copy.deepcopy(er.get('generation_config')) if isinstance(er.get('generation_config'), dict) else {}
            if qualifier_text:
                gen_details = gen_cfg.setdefault('additional_details', {})
                if isinstance(gen_details, dict) and 'model_variant' not in gen_details:
                    gen_details['model_variant'] = qualifier_text

            thin_score: dict[str, Any] = {
                'benchmark_id': bid,
                'evaluation_name': eval_name,
                'model_raw': model_lookup,
                'developer_raw': dev_raw or None,
                'score': sc.get('score'),
                'metric_id': metric_id,
                'metric_name': metric_name,
                'harness': str(el.get('name') or 'unknown'),
                'evaluation_timestamp': rec.get('evaluation_timestamp'),
                'retrieved_timestamp': rec.get('retrieved_timestamp'),
                'generation_config': gen_cfg or None,
                'uncertainty': sc.get('uncertainty'),
                'score_details_extra': sc.get('details') if isinstance(sc.get('details'), dict) else {},
                'source_metadata_overrides': {
                    k: sm.get(k)
                    for k in (
                        'source_name',
                        'source_type',
                        'source_organization_name',
                        'source_organization_url',
                        'evaluator_relationship',
                        'additional_details',
                    )
                    if sm.get(k) is not None
                },
            }

            h_res = hydrate_thin_score(
                thin_score,
                catalog=eff_catalog,
                resolver=resolver,
                source_url=canon_url if is_url else '',
            )
            if not h_res.hydrated or h_res.record is None:
                if h_res.quarantine_entry is not None:
                    qid = quarantine_score(eff_store, h_res.quarantine_entry)
                    quarantine_ids.append(qid)
                    quarantined_count += 1
                else:
                    errors.append(f'{model_lookup}: hydration failed ({h_res.reason})')
                continue

            eff_task = task or classify_eval_task(eval_name, '', canon_url if is_url else '')
            stamp_task_additional_details(h_res.record, eff_task)

            repo_path, path_err = stage_path_for_record(
                h_res.record,
                default_collection=bid or 'paper',
            )
            staged_path = eff_datastore.stage_record(repo_path, h_res.record)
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
                    for e in vrep.errors[:3]
                )
                errors.append(f'validation_failed[{repo_path}]: {err_msg}')
                continue

            valid_files.append((repo_path, staged_path))
            hydrated_records.append(h_res.record)

    distinct_models = {
        str((r.get('model_info') or {}).get('id') or '')
        for r in hydrated_records
        if isinstance(r, dict)
    } - {''}
    total_attempted = len(valid_files) + quarantined_count
    quarantine_ratio = (quarantined_count / total_attempted) if total_attempted else 1.0
    quality_gate_failed = False
    if valid_files and len(distinct_models) < max(1, int(min_published_models)):
        quality_gate_failed = True
        errors.append(
            f'quality_gate_failed: only {len(distinct_models)} distinct resolved model(s), '
            f'minimum required is {min_published_models}'
        )
    elif (
        valid_files
        and max_quarantine_ratio is not None
        and quarantine_ratio > float(max_quarantine_ratio)
    ):
        quality_gate_failed = True
        errors.append(
            f'quality_gate_failed: quarantine ratio {quarantine_ratio:.2f} exceeds '
            f'max {max_quarantine_ratio:.2f}'
        )

    if quality_gate_failed:
        for _, spath in valid_files:
            spath.unlink(missing_ok=True)
        valid_files = []
        hydrated_records = []
        # Properly discard all uncommitted in-memory benchmark/model mutations.
        eff_catalog.reload()
    else:
        # Only persist benchmark cards AFTER quality gates pass (never pollute catalog with dead papers).
        for bid, cnt in bench_row_counts.items():
            if bid in bench_cards:
                bench_cards[bid]['last_row_count'] = cnt
                eff_catalog.upsert_benchmark(bench_cards[bid], commit=False)
        eff_catalog.save_all()

    published_count = 0
    if publish and not cfg.dry_run and valid_files:
        try:
            published_count = eff_datastore.publish_records(
                valid_files,
                commit_message=(
                    f'Onboard static paper {primary_benchmark_id or "paper"}: '
                    f'{len(valid_files)} record(s)'
                ),
            )
        except Exception as exc:
            errors.append(f'hf_publish_error: {exc}')

    processed_any = (not quality_gate_failed) and bool(valid_files or quarantined_count > 0)
    if processed_any:
        _mark_reviewed(
            eff_store,
            candidate_id=candidate_id,
            url=source_clean,
            title=primary_eval_name or primary_benchmark_id or source_clean,
            decision='accepted',
            reason='onboarded as static paper benchmark',
            linked_benchmark_id=primary_benchmark_id or None,
        )

    return OnboardPaperResult(
        success=processed_any and not any(e.startswith('hf_publish_error') for e in errors),
        source=source,
        benchmark_id=primary_benchmark_id,
        pages_read=scrape_res.pages_read,
        hydrated_count=len(hydrated_records),
        quarantined_count=quarantined_count,
        valid_files=valid_files,
        published_count=published_count,
        quarantine_ids=quarantine_ids,
        records=hydrated_records,
        errors=errors,
    )


@dataclass
class OnboardLeaderboardResult:
    """Result of onboarding a live leaderboard/structured source via AI adapter generation."""

    success: bool
    source: str
    adapter_key: str = ''
    benchmark_id: str = ''
    adapter_path: Path | None = None
    benchmark_card_path: Path | None = None
    status: str = 'pending_review'
    records_count: int = 0
    valid_records_count: int = 0
    published_count: int = 0
    quality_remark: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def onboard_leaderboard(
    source: str,
    *,
    source_name: str,
    organization: str = 'unspecified',
    task: str = '',
    adapter_dir: Path | None = None,
    config: LeagentConfig | None = None,
    backend: ModelBackend | None = None,
    publish: bool = False,
    pr_gate: bool = True,
    candidate_id: str | None = None,
    store: StateStore | None = None,
    catalog: CatalogStore | None = None,
) -> OnboardLeaderboardResult:
    """Onboard a leaderboard: generate adapter + benchmark card in leagent_eee/adapters/ under PR gate."""
    cfg = config or LeagentConfig.from_env()
    eff_adapter_dir = adapter_dir or Path('leagent_eee/adapters')
    _ensure_not_every_eval_ever(eff_adapter_dir)

    eff_store = store or StateStore(cfg, require_auth=not cfg.dry_run)
    eff_store.init_repo_layout()
    eff_catalog = catalog or CatalogStore(eff_store)

    build_res = build_adapter_from_structured_source(
        source,
        collection=source_name,
        organization=organization,
        config=cfg,
        backend=backend,
        save_to_state=not (cfg.dry_run or pr_gate),
        publish_records=publish and not cfg.dry_run and not pr_gate,
        local_adapter_dir=eff_adapter_dir,
        store=eff_store,
    )

    if not build_res.success:
        return OnboardLeaderboardResult(
            success=False,
            source=source,
            adapter_key=build_res.adapter_key,
            records_count=build_res.records_count,
            valid_records_count=len(build_res.valid_files),
            errors=list(build_res.errors) or ['adapter_build_failed'],
        )

    adapter_key = build_res.adapter_key
    sample_rec: dict[str, Any] = {}
    if build_res.valid_files:
        _, sample_path = build_res.valid_files[0]
        if sample_path.exists():
            sample_rec = json.loads(sample_path.read_text(encoding='utf-8'))

    eval_name = source_name.strip() or adapter_key
    results = sample_rec.get('evaluation_results')
    if isinstance(results, list) and results and isinstance(results[0], dict):
        er_name = str(results[0].get('evaluation_name') or '').strip()
        if er_name:
            eval_name = er_name

    # Strict quality remark gate before persisting benchmark card, source_registry, or reviewed.json.
    q_remark = evaluate_onboarding_quality(
        benchmark_name=eval_name,
        records_count=build_res.records_count,
        valid_records_count=len(build_res.valid_files),
        adapter_code=build_res.adapter_code,
        json_files=[p for _, p in build_res.valid_files],
        min_distinct_models=2,
    )
    if not q_remark.passed:
        return OnboardLeaderboardResult(
            success=False,
            source=source,
            adapter_key=adapter_key,
            records_count=build_res.records_count,
            valid_records_count=len(build_res.valid_files),
            quality_remark=q_remark.to_dict(),
            errors=[f'quality_remark_rejected: {"; ".join(q_remark.reasons)}'],
        )

    benchmark_id = _slugify(source_name or eval_name, fallback=adapter_key)
    source_id = f'{adapter_key}_leaderboard'
    now_iso = _now_iso()

    links: dict[str, str] = {}
    if re.match(r'^https?://', source.strip(), re.IGNORECASE):
        links['leaderboard_url'] = canonicalize_url(source)

    eff_task = task or classify_eval_task(eval_name, '', source)
    bench_card = _build_benchmark_card_from_record(
        sample_rec,
        benchmark_id=benchmark_id,
        evaluation_name=eval_name,
        static=None,
        adapter_key=adapter_key,
        source_id=source_id,
        links=links,
        last_row_count=build_res.records_count,
        last_checked=now_iso if not pr_gate else '',
        last_synced=now_iso if (publish and not cfg.dry_run and not pr_gate) else '',
        task=eff_task,
    )

    pkg_dir = eff_adapter_dir / adapter_key
    pkg_dir.mkdir(parents=True, exist_ok=True)
    benchmark_card_path = pkg_dir / 'benchmark.json'
    benchmark_card_path.write_text(
        json.dumps(bench_card, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
        encoding='utf-8',
    )

    source_status = 'pending_review' if pr_gate else 'active'
    canon_source = canonicalize_url(source) if '://' in source else source.strip()
    sources = copy.deepcopy(eff_catalog.load_sources())
    existing_idx = next(
        (
            i
            for i, s in enumerate(sources)
            if isinstance(s, dict)
            and (
                s.get('source_id') == source_id
                or s.get('adapter_key') == adapter_key
                or (canon_source and canonicalize_url(str(s.get('url') or '')) == canon_source)
            )
        ),
        None,
    )
    source_entry: dict[str, Any] = {
        'source_id': source_id,
        'organization': organization or 'unspecified',
        'url': source.strip(),
        'source_kind': 'leaderboard',
        'status': source_status,
        'adapter_key': adapter_key,
        'adapter_origin': 'leagent_eee',
        'benchmark_id': benchmark_id,
        'last_checked': now_iso if not pr_gate else '',
        'last_content_hash': '',
        'pending_content_hash': '',
        'last_source_version': '',
        'pending_source_version': '',
        'needs_sync': False,
        'last_synced': now_iso if (publish and not cfg.dry_run and not pr_gate) else '',
        'last_row_count': build_res.records_count,
        'known_eval_urls': [canon_source] if canon_source else [],
        'notes': f'Onboarded leaderboard adapter ({source_status})',
    }
    if existing_idx is not None:
        prev = sources[existing_idx]
        known_urls = list(dict.fromkeys([*(prev.get('known_eval_urls') or []), *(source_entry['known_eval_urls'])]))
        source_entry['known_eval_urls'] = known_urls
        sources[existing_idx] = source_entry
    else:
        sources.append(source_entry)
    eff_catalog.save_sources(sources)

    if not pr_gate:
        eff_catalog.upsert_benchmark(bench_card, commit=True)

    _mark_reviewed(
        eff_store,
        candidate_id=candidate_id,
        url=source.strip(),
        title=eval_name,
        decision='pending_review' if pr_gate else 'accepted',
        reason=(
            'onboarded leaderboard adapter pending PR review'
            if pr_gate
            else 'onboarded active leaderboard adapter'
        ),
        linked_benchmark_id=benchmark_id,
    )

    published_count = (
        len(build_res.valid_files)
        if (publish and not cfg.dry_run and not pr_gate)
        else 0
    )

    return OnboardLeaderboardResult(
        success=True,
        source=source,
        adapter_key=adapter_key,
        benchmark_id=benchmark_id,
        adapter_path=build_res.saved_adapter_path,
        benchmark_card_path=benchmark_card_path,
        status=source_status,
        records_count=build_res.records_count,
        valid_records_count=len(build_res.valid_files),
        published_count=published_count,
        quality_remark=q_remark.to_dict(),
        errors=[],
    )


@dataclass
class OnboardOrgResult:
    """Result of scanning an organization's eval/blog index for benchmark URLs."""

    success: bool
    org_url: str
    organization: str
    source_id: str = ''
    discovered_urls: list[str] = field(default_factory=list)
    queued_count: int = 0
    errors: list[str] = field(default_factory=list)


def onboard_organization(
    org_url: str,
    *,
    organization: str = '',
    config: LeagentConfig | None = None,
    fetcher: Callable[[str], str] | None = None,
    store: StateStore | None = None,
    catalog: CatalogStore | None = None,
) -> OnboardOrgResult:
    """Crawl an org eval/blog index, deduplicate discovered URLs, update source_registry & discovered.json."""
    cfg = config or LeagentConfig.from_env()
    eff_store = store or StateStore(cfg, require_auth=not cfg.dry_run)
    eff_store.init_repo_layout()
    eff_catalog = catalog or CatalogStore(eff_store)

    eff_org = organization.strip() or urlparse(org_url).netloc or 'unspecified'
    canon_org_url = canonicalize_url(org_url)
    source_id = _slugify(eff_org, fallback='org').replace('-', '_') + '_evals'

    try:
        disc = discover_leaderboard_structure(org_url, max_pages=5, fetcher=fetcher)
    except Exception as exc:
        return OnboardOrgResult(
            success=False,
            org_url=org_url,
            organization=eff_org,
            source_id=source_id,
            errors=[f'crawl_error: {exc}'],
        )

    raw_candidates: list[tuple[str, str]] = []
    for lnk in disc.related_links:
        u = str(lnk.get('url') or '').strip()
        t = str(lnk.get('text') or '').strip()
        if u:
            raw_candidates.append((u, t))
    for du in disc.data_urls:
        if isinstance(du, str) and du.strip():
            raw_candidates.append((du.strip(), ''))

    # Collect existing URLs across source_registry.json, reviewed.json, discovered.json
    sources = copy.deepcopy(eff_catalog.load_sources())
    existing_source_urls: set[str] = set()
    org_entry_idx: int | None = None
    for idx, src in enumerate(sources):
        if not isinstance(src, dict):
            continue
        src_u = canonicalize_url(str(src.get('url') or ''))
        if src_u:
            existing_source_urls.add(src_u)
        if src_u == canon_org_url or src.get('source_id') == source_id:
            org_entry_idx = idx
        for ku in src.get('known_eval_urls') or []:
            cu = canonicalize_url(str(ku))
            if cu:
                existing_source_urls.add(cu)

    reviewed_doc = eff_store.read_json('discover/reviewed.json', default=DEFAULT_REVIEWED_STATE)
    reviewed_urls: set[str] = set()
    if isinstance(reviewed_doc, dict) and isinstance(reviewed_doc.get('items'), dict):
        for entry in reviewed_doc['items'].values():
            if not isinstance(entry, dict):
                continue
            for uf in ('canonical_url', 'url'):
                cu = canonicalize_url(str(entry.get(uf) or ''))
                if cu:
                    reviewed_urls.add(cu)

    discovered_doc = eff_store.read_json('discover/discovered.json', default=DEFAULT_DISCOVERED_STATE)
    if not isinstance(discovered_doc, dict):
        discovered_doc = copy.deepcopy(DEFAULT_DISCOVERED_STATE)
    catalog_bucket: list[dict[str, Any]] = discovered_doc.setdefault('catalog', [])
    existing_disc_urls: set[str] = set()
    for bucket_name in ('catalog', 'watch', 'papers'):
        for item in discovered_doc.get(bucket_name) or []:
            if isinstance(item, dict):
                cu = canonicalize_url(str(item.get('canonical_url') or item.get('url') or ''))
                if cu:
                    existing_disc_urls.add(cu)

    seen_batch: set[str] = set()
    new_urls: list[str] = []
    now_iso = _now_iso()
    queued_count = 0

    for raw_u, link_text in raw_candidates:
        cu = canonicalize_url(raw_u)
        if not cu or cu == canon_org_url or cu in seen_batch:
            continue
        seen_batch.add(cu)
        if cu in existing_source_urls or cu in reviewed_urls:
            continue
        new_urls.append(cu)
        if cu in existing_disc_urls:
            continue

        kind = 'leaderboard' if 'leaderboard' in f'{cu} {link_text}'.lower() else 'benchmark'
        title = link_text or Path(urlparse(cu).path).stem or cu
        cand = DiscoveredCandidate(
            source_id=source_id,
            external_id=cu,
            kind=kind,
            title=title,
            url=cu,
            organization=eff_org,
            description=f'Discovered from organization eval index {org_url}',
        )
        cand_score = max(0.65, score_candidate(cand))
        catalog_bucket.append(
            {
                'candidate_id': cand.candidate_id,
                'source_id': source_id,
                'external_id': cand.external_id,
                'kind': kind,
                'title': title,
                'url': cu,
                'canonical_url': cu,
                'organization': eff_org,
                'description': cand.description,
                'published_at': '',
                'score': round(float(cand_score), 4),
                'stage': 'stageB',
                'match_status': 'new',
                'matched_benchmark_id': None,
                'bucket': 'catalog',
                'first_seen_at': now_iso,
                'last_seen_at': now_iso,
                'expires_at': None,
                'status': 'pending',
                'raw_meta': {'org_index_url': org_url},
            }
        )
        existing_disc_urls.add(cu)
        queued_count += 1

    if org_entry_idx is not None:
        org_entry = sources[org_entry_idx]
        known = list(org_entry.get('known_eval_urls') or [])
        for u in new_urls:
            if u not in known:
                known.append(u)
        org_entry['known_eval_urls'] = known
        org_entry['last_checked'] = now_iso
    else:
        sources.append(
            {
                'source_id': source_id,
                'organization': eff_org,
                'url': org_url,
                'source_kind': 'org_index',
                'status': 'active',
                'adapter_key': None,
                'adapter_origin': None,
                'benchmark_id': None,
                'last_checked': now_iso,
                'last_content_hash': '',
                'pending_content_hash': '',
                'last_source_version': '',
                'pending_source_version': '',
                'needs_sync': False,
                'last_synced': '',
                'last_row_count': None,
                'known_eval_urls': list(new_urls),
                'notes': f'Organization index onboarded from {org_url}',
            }
        )

    eff_catalog.save_sources(sources)
    discovered_doc['updated_at'] = now_iso
    eff_store.write_json(
        'discover/discovered.json',
        discovered_doc,
        commit_message=f'Onboard organization {eff_org}: +{queued_count} discovered URL(s)',
    )

    return OnboardOrgResult(
        success=True,
        org_url=org_url,
        organization=eff_org,
        source_id=source_id,
        discovered_urls=new_urls,
        queued_count=queued_count,
    )


@dataclass
class BatchOnboardItem:
    """Outcome for a single candidate processed by ``onboard_discovered_queue``."""

    candidate_id: str
    kind: str
    url: str
    title: str
    success: bool
    published_count: int = 0
    quarantined_count: int = 0
    benchmark_id: str = ''
    adapter_key: str = ''
    error: str = ''


@dataclass
class BatchOnboardReport:
    """Summary of batch onboarding from ``discover/discovered.json``."""

    limit: int
    kind: str
    total_eligible: int = 0
    processed: int = 0
    succeeded: int = 0
    failed: int = 0
    skipped: int = 0
    published_count: int = 0
    quarantined_count: int = 0
    remaining_catalog: int = 0
    stopped_early: bool = False
    items: list[BatchOnboardItem] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _is_paper_candidate(item: dict[str, Any]) -> bool:
    kind = str(item.get('kind') or '').strip().lower()
    if kind == 'paper':
        return True
    if item.get('arxiv_id'):
        return True
    url = str(item.get('url') or '').lower()
    return any(
        tok in url
        for tok in ('arxiv.org/abs/', 'arxiv.org/pdf/', 'arxiv.org/html/', 'huggingface.co/papers/')
    )


def _is_leaderboard_candidate(item: dict[str, Any]) -> bool:
    kind = str(item.get('kind') or '').strip().lower()
    return kind in {'leaderboard', 'benchmark'} and not _is_paper_candidate(item)


def _unsuitable_queued_reason(
    item: dict[str, Any],
    *,
    known_source_urls: set[str] | None = None,
) -> str:
    url = str(item.get('url') or '').strip()
    lower = url.lower()
    if not lower.startswith(('http://', 'https://')):
        return 'non_http_url'
    raw_meta = item.get('raw_meta')
    if isinstance(raw_meta, dict) and raw_meta.get('synthetic_url') is True:
        return 'non_crawlable_synthetic_url'
    if lower.startswith(('https://epoch.ai/data/benchmarks/', 'http://epoch.ai/data/benchmarks/')):
        return 'non_crawlable_synthetic_url'
    path = urlparse(lower).path
    if path.endswith(('.zip', '.tar.gz', '.tgz', '.gz', '.png', '.jpg', '.jpeg', '.svg', '.mp4', '.whl')):
        return 'non_crawlable_binary_asset'
    blocked_reason = is_off_topic_or_blocked(
        url,
        str(item.get('title') or ''),
        str(item.get('description') or ''),
    )
    if blocked_reason:
        return blocked_reason
    covered_reason = is_covered_by_builtin_adapter(url, known_source_urls=known_source_urls)
    if covered_reason:
        return covered_reason
    return ''


def _select_diverse_batch(eligible: list[dict[str, Any]], limit: int, max_per_host: int = 2) -> list[dict[str, Any]]:
    if limit <= 0 or not eligible:
        return []
    selected: list[dict[str, Any]] = []
    overflow: list[dict[str, Any]] = []
    host_counts: dict[str, int] = {}
    for item in eligible:
        if len(selected) >= limit:
            break
        host = (urlparse(str(item.get('url') or '')).netloc or '').lower()
        count = host_counts.get(host, 0)
        if count < max_per_host:
            selected.append(item)
            host_counts[host] = count + 1
        else:
            overflow.append(item)
    for item in overflow:
        if len(selected) >= limit:
            break
        selected.append(item)
    return selected


def onboard_discovered_queue(
    config: LeagentConfig | None = None,
    *,
    limit: int = 10,
    paper_limit: int | None = None,
    leaderboard_limit: int | None = None,
    max_seconds: int | None = None,
    per_item_timeout_seconds: int | None = None,
    kind: str = 'paper',
    adapter_dir: Path | None = None,
    backend: ModelBackend | None = None,
    publish: bool = True,
    pr_gate: bool = True,
    auto_register_models: bool = False,
    enable_triage: bool = False,
    store: StateStore | None = None,
    catalog: CatalogStore | None = None,
    datastore: DatastoreSync | None = None,
) -> BatchOnboardReport:
    """Process up to ``limit`` top-scored unreviewed candidates from ``discover/discovered.json``."""
    cfg = config or LeagentConfig.from_env()
    eff_store = store or StateStore(cfg, require_auth=not cfg.dry_run)
    eff_store.init_repo_layout()
    eff_catalog = catalog or CatalogStore(eff_store)
    eff_datastore = datastore or DatastoreSync(cfg)

    sources_doc = load_sources_doc(eff_store, persist_if_missing=False)
    settings_cfg = sources_doc.get('settings') if isinstance(sources_doc.get('settings'), dict) else {}
    allowed_tasks = settings_cfg.get('allowed_tasks') or ['llm']
    on_disallowed_task = str(settings_cfg.get('on_disallowed_task') or 'tag_and_ingest').strip().lower()
    daily_limits = settings_cfg.get('daily_limits') if isinstance(settings_cfg.get('daily_limits'), dict) else {}

    norm_kind = (kind or 'paper').strip().lower()
    if norm_kind not in {'paper', 'leaderboard', 'all'}:
        raise ValueError(f'Unsupported kind={kind!r}; expected paper, leaderboard, or all.')

    discovered_doc = eff_store.read_json(
        'discover/discovered.json',
        default=DEFAULT_DISCOVERED_STATE,
    )
    if not isinstance(discovered_doc, dict):
        discovered_doc = copy.deepcopy(DEFAULT_DISCOVERED_STATE)
    catalog_items = [
        item for item in (discovered_doc.get('catalog') or []) if isinstance(item, dict)
    ]
    papers_items = [
        item for item in (discovered_doc.get('papers') or []) if isinstance(item, dict)
    ]

    reviewed_doc = eff_store.read_json(
        'discover/reviewed.json',
        default=DEFAULT_REVIEWED_STATE,
    )
    reviewed_map = (
        reviewed_doc.get('items')
        if isinstance(reviewed_doc, dict) and isinstance(reviewed_doc.get('items'), dict)
        else {}
    )
    reviewed_urls: set[str] = set()
    permanently_reviewed_ids: set[str] = set()
    for r_key, rev in reviewed_map.items():
        if isinstance(rev, dict):
            # Keep `retry_pending` items eligible for future retry runs.
            if str(rev.get('decision') or '').strip().lower() == 'retry_pending':
                continue
            permanently_reviewed_ids.add(str(r_key))
            cu = str(rev.get('canonical_url') or rev.get('url') or '').strip()
            if cu:
                reviewed_urls.add(canonicalize_url(cu) if '://' in cu else cu)

    known_source_urls: set[str] = set()
    for src in eff_catalog.load_sources():
        if isinstance(src, dict):
            s_url = str(src.get('url') or '').strip()
            if s_url and '://' in s_url:
                known_source_urls.add(canonicalize_url(s_url).lower())

    eligible: list[dict[str, Any]] = []
    non_crawlable_items: list[dict[str, Any]] = []
    seen_eligible_ids: set[str] = set()
    for item in [*papers_items, *catalog_items]:
        cid = str(item.get('candidate_id') or '').strip()
        url = str(item.get('url') or '').strip()
        canon_url = canonicalize_url(url) if '://' in url else url
        if not url:
            continue
        if cid and cid in seen_eligible_ids:
            continue
        if (cid and cid in permanently_reviewed_ids) or (canon_url and canon_url in reviewed_urls):
            continue
        skip_reason = _unsuitable_queued_reason(item, known_source_urls=known_source_urls)
        if skip_reason:
            if cid:
                seen_eligible_ids.add(cid)
            non_crawlable_items.append((item, skip_reason))
            continue
        is_paper = _is_paper_candidate(item)
        is_lb = _is_leaderboard_candidate(item)
        if norm_kind == 'paper' and not is_paper:
            continue
        if norm_kind == 'leaderboard' and not is_lb:
            continue
        if norm_kind == 'all' and not (is_paper or is_lb):
            continue

        raw_meta = item.get('raw_meta') if isinstance(item.get('raw_meta'), dict) else {}
        item_task = classify_eval_task(
            str(item.get('title') or ''),
            str(item.get('description') or ''),
            url,
            categories=raw_meta.get('categories'),
            explicit_task=raw_meta.get('task'),
        )
        if isinstance(raw_meta, dict):
            raw_meta['task'] = item_task
        else:
            item['raw_meta'] = {'task': item_task}
        if not is_task_allowed(item_task, allowed_tasks) and on_disallowed_task == 'defer':
            item['status'] = 'deferred_task'
            continue

        if cid:
            seen_eligible_ids.add(cid)
        eligible.append(item)

    def _score_key(c: dict[str, Any]) -> tuple[float, float, int]:
        return (
            float(c.get('stageB_score') or c.get('score') or 0.0),
            float(c.get('stageA_score') or 0.0),
            int(c.get('upvotes') or 0) + int(c.get('stars') or 0),
        )

    if norm_kind == 'all' and (paper_limit is not None or leaderboard_limit is not None):
        eff_p_lim = max(0, int(paper_limit if paper_limit is not None else daily_limits.get('paper', 10)))
        eff_l_lim = max(0, int(leaderboard_limit if leaderboard_limit is not None else daily_limits.get('leaderboard', 5)))
        paper_elig = sorted([c for c in eligible if _is_paper_candidate(c)], key=_score_key, reverse=True)
        lb_elig = sorted([c for c in eligible if _is_leaderboard_candidate(c)], key=_score_key, reverse=True)
        batch = (
            _select_diverse_batch(paper_elig, eff_p_lim, max_per_host=2)
            + _select_diverse_batch(lb_elig, eff_l_lim, max_per_host=2)
        )
    else:
        eligible.sort(key=_score_key, reverse=True)
        batch = _select_diverse_batch(eligible, max(0, int(limit)), max_per_host=2)
    report = BatchOnboardReport(
        limit=max(0, int(limit)),
        kind=norm_kind,
        total_eligible=len(eligible),
        skipped=len(non_crawlable_items),
    )

    processed_ids: set[str] = set()
    processed_urls: set[str] = set()
    started_at = time.monotonic()

    def _run_with_timeout(fn: Callable[[], Any]) -> Any:
        if per_item_timeout_seconds is None or per_item_timeout_seconds <= 0:
            return fn()
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        fut = pool.submit(fn)
        try:
            return fut.result(timeout=float(per_item_timeout_seconds))
        except concurrent.futures.TimeoutError as exc:
            fut.cancel()
            raise TimeoutError(
                f'per_item_timeout_exceeded ({per_item_timeout_seconds}s)'
            ) from exc
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def _flush_discovered_checkpoint() -> None:
        if not (processed_ids or processed_urls):
            report.remaining_catalog = len(catalog_items) + len(papers_items)
            return

        def _keep(entry: dict[str, Any]) -> bool:
            cid_i = str(entry.get('candidate_id') or '').strip()
            u_i = str(entry.get('url') or '').strip()
            cu_i = canonicalize_url(u_i) if '://' in u_i else u_i
            return cid_i not in processed_ids and cu_i not in processed_urls

        remaining_catalog = [entry for entry in catalog_items if _keep(entry)]
        remaining_papers = [entry for entry in papers_items if _keep(entry)]
        discovered_doc['catalog'] = remaining_catalog
        discovered_doc['papers'] = remaining_papers
        discovered_doc['updated_at'] = _now_iso()
        eff_store.write_json(
            'discover/discovered.json',
            discovered_doc,
            commit_message=f'Processed {report.processed} discovered candidate(s) via onboard-queue',
        )
        report.remaining_catalog = len(remaining_catalog) + len(remaining_papers)

    if non_crawlable_items:
        with eff_store.batch(
            f'Reject {len(non_crawlable_items)} non-crawlable discovered candidate(s)'
        ):
            for skipped_item, skip_reason in non_crawlable_items:
                s_cid = str(skipped_item.get('candidate_id') or '').strip()
                s_url = str(skipped_item.get('url') or '').strip()
                s_title = str(skipped_item.get('title') or '').strip()
                _mark_reviewed(
                    eff_store,
                    candidate_id=s_cid or None,
                    url=s_url,
                    title=s_title,
                    decision='rejected',
                    reason=skip_reason,
                )
                if s_cid:
                    processed_ids.add(s_cid)
                s_canon = canonicalize_url(s_url) if '://' in s_url else s_url
                if s_canon:
                    processed_urls.add(s_canon)
            _flush_discovered_checkpoint()
    else:
        report.remaining_catalog = len(catalog_items) + len(papers_items)

    for item in batch:
        if max_seconds is not None and max_seconds > 0 and (time.monotonic() - started_at) >= max_seconds:
            report.stopped_early = True
            break

        cid = str(item.get('candidate_id') or '').strip()
        orig_url = str(item.get('url') or '').strip()
        url = orig_url
        title = str(item.get('title') or '').strip()
        org = str(item.get('org') or item.get('organization') or '').strip()
        raw_meta = item.get('raw_meta') if isinstance(item.get('raw_meta'), dict) else {}
        item_task = str(raw_meta.get('task') or '').strip()
        preferred_lb_url = str(raw_meta.get('preferred_leaderboard_url') or '').strip()
        is_paper = _is_paper_candidate(item)
        if is_paper and preferred_lb_url:
            # Paper has a live linked leaderboard/project URL: prefer adapter onboarding
            url = preferred_lb_url
            is_paper = False
        item_kind = 'paper' if is_paper else 'leaderboard'
        report.processed += 1
        mark_done = True

        with eff_store.batch(
            f'Onboard {item_kind} candidate {cid or title or url}'
        ):
            try:
                if enable_triage and backend is not None:
                    triage_dec = triage_source(
                        url,
                        title=title,
                        description=str(item.get('description') or ''),
                        backend=backend,
                    )
                    if not triage_dec.accepted:
                        report.failed += 1
                        report.errors.append(f'{cid or url}: triage_rejected:{triage_dec.category}: {triage_dec.reason}')
                        _mark_reviewed(
                            eff_store,
                            candidate_id=cid or None,
                            url=url,
                            title=title,
                            decision='rejected',
                            reason=f'triage_rejected:{triage_dec.category}: {triage_dec.reason[:140]}',
                        )
                        report.items.append(
                            BatchOnboardItem(
                                candidate_id=cid,
                                kind=item_kind,
                                url=url,
                                title=title,
                                success=False,
                                error=triage_dec.reason,
                            )
                        )
                        processed_ids.add(cid) if cid else None
                        _flush_discovered_checkpoint()
                        continue
                    if triage_dec.verdict in {'live_leaderboard', 'live_dataset_evals'} and triage_dec.discovered_primary_url:
                        url = triage_dec.discovered_primary_url
                        is_paper = False
                        item_kind = 'leaderboard'
                    if triage_dec.benchmark_name:
                        title = triage_dec.benchmark_name
                if is_paper:
                    res_p = _run_with_timeout(
                        lambda: onboard_paper(
                            url,
                            organization=org,
                            benchmark_hint=title,
                            task=item_task,
                            candidate_id=cid or None,
                            config=cfg,
                            backend=backend,
                            publish=publish,
                            auto_register_models=auto_register_models,
                            min_published_models=2,
                            max_quarantine_ratio=0.6,
                            store=eff_store,
                            catalog=eff_catalog,
                        )
                    )
                    if res_p.success:
                        report.succeeded += 1
                        report.published_count += res_p.published_count
                        report.quarantined_count += res_p.quarantined_count
                        report.items.append(
                            BatchOnboardItem(
                                candidate_id=cid,
                                kind=item_kind,
                                url=url,
                                title=title,
                                success=True,
                                published_count=res_p.published_count,
                                quarantined_count=res_p.quarantined_count,
                                benchmark_id=res_p.benchmark_id,
                            )
                        )
                    else:
                        err = '; '.join(res_p.errors) or 'paper_onboarding_failed'
                        report.failed += 1
                        report.errors.append(f'{cid or url}: {err}')
                        transient = _is_transient_failure(err)
                        if transient:
                            mark_done = False
                        _mark_reviewed(
                            eff_store,
                            candidate_id=cid or None,
                            url=url,
                            title=title,
                            decision='retry_pending' if transient else 'rejected',
                            reason=f'auto_onboard_failed: {err[:160]}',
                        )
                        report.items.append(
                            BatchOnboardItem(
                                candidate_id=cid,
                                kind=item_kind,
                                url=url,
                                title=title,
                                success=False,
                                error=err,
                            )
                        )
                        if _is_quota_exhausted(err):
                            report.stopped_early = True
                            break
                else:
                    sname = title or _slugify(urlparse(url).netloc or 'leaderboard')
                    res_l = _run_with_timeout(
                        lambda: onboard_leaderboard(
                            url,
                            source_name=sname,
                            organization=org or 'unspecified',
                            task=item_task,
                            adapter_dir=adapter_dir,
                            candidate_id=cid or None,
                            config=cfg,
                            backend=backend,
                            publish=publish,
                            pr_gate=pr_gate,
                            store=eff_store,
                            catalog=eff_catalog,
                        )
                    )
                    if res_l.success:
                        report.succeeded += 1
                        report.published_count += res_l.published_count
                        report.items.append(
                            BatchOnboardItem(
                                candidate_id=cid,
                                kind=item_kind,
                                url=url,
                                title=title,
                                success=True,
                                published_count=res_l.published_count,
                                benchmark_id=res_l.benchmark_id,
                                adapter_key=res_l.adapter_key,
                            )
                        )
                    else:
                        err = '; '.join(res_l.errors) or 'leaderboard_onboarding_failed'
                        report.failed += 1
                        report.errors.append(f'{cid or url}: {err}')
                        transient = _is_transient_failure(err)
                        if transient:
                            mark_done = False
                        _mark_reviewed(
                            eff_store,
                            candidate_id=cid or None,
                            url=url,
                            title=title,
                            decision='retry_pending' if transient else 'rejected',
                            reason=f'auto_onboard_failed: {err[:160]}',
                        )
                        report.items.append(
                            BatchOnboardItem(
                                candidate_id=cid,
                                kind=item_kind,
                                url=url,
                                title=title,
                                success=False,
                                error=err,
                            )
                        )
                        if _is_quota_exhausted(err):
                            report.stopped_early = True
                            break
            except Exception as exc:
                err = str(exc)
                report.failed += 1
                report.errors.append(f'{cid or url}: {err}')
                transient = _is_transient_failure(err)
                if transient:
                    mark_done = False
                _mark_reviewed(
                    eff_store,
                    candidate_id=cid or None,
                    url=url,
                    title=title,
                    decision='retry_pending' if transient else 'rejected',
                    reason=f'auto_onboard_exception: {err[:160]}',
                )
                report.items.append(
                    BatchOnboardItem(
                        candidate_id=cid,
                        kind=item_kind,
                        url=url,
                        title=title,
                        success=False,
                        error=err,
                    )
                )
                if _is_quota_exhausted(err):
                    report.stopped_early = True
                    break

            if mark_done:
                if cid:
                    processed_ids.add(cid)
                for u_done in (orig_url, url):
                    canon_u = canonicalize_url(u_done) if '://' in u_done else u_done
                    if canon_u:
                        processed_urls.add(canon_u)
                _flush_discovered_checkpoint()

    return report
