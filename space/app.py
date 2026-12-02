"""Lightweight CPU-only Gradio control plane for leagent_eee (1 daily run cap)."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any

import gradio as gr

try:
    import spaces  # type: ignore[import-not-found]
except ImportError:
    class _SpacesFallback:
        @staticmethod
        def GPU(duration: int = 1):
            def _decorator(fn):
                return fn
            return _decorator

    spaces = _SpacesFallback()  # type: ignore[assignment]

from leagent_eee.config import LeagentConfig
from leagent_eee.models.harness import build_default_harness_context
from leagent_eee.registry.overlay import RegistryOverlay
from leagent_eee.registry.source_registry import SourceRegistry
from leagent_eee.runner import (
    ingest_sheet,
    run_daily_pipeline,
    run_explore_workflow,
    run_specific_link,
)
from leagent_eee.state.hf_sync import StateStore

CONFIG = LeagentConfig.from_env()
HARNESS = build_default_harness_context(
    state_repo_id=CONFIG.state_repo_id,
    datastore_repo_id=CONFIG.datastore_repo_id,
)
DAILY_LOCK_PATH = 'runs/space_daily_lock.json'


def _effective_config(*, commit_to_datastore: bool = True) -> LeagentConfig:
    if commit_to_datastore:
        return CONFIG
    return LeagentConfig(
        hf_token=CONFIG.hf_token,
        gemini_api_key=CONFIG.gemini_api_key,
        gemini_model=CONFIG.gemini_model,
        state_repo_id=CONFIG.state_repo_id,
        datastore_repo_id=CONFIG.datastore_repo_id,
        local_cache_dir=CONFIG.local_cache_dir,
        dry_run=True,
    )


def run_specific_link_ui(
    url: str,
    organization: str = 'unspecified',
    benchmark_name: str = '',
    build_adapter: bool = False,
    save_to_registry: bool = True,
    commit_to_datastore: bool = True,
) -> str:
    """Run structured-first -> adapter -> AI-only-if-needed extraction on one link."""
    if not url or not url.strip():
        return json.dumps({'error': 'URL is required.'}, indent=2)
    cfg = _effective_config(commit_to_datastore=commit_to_datastore)
    summary = run_specific_link(
        url.strip(),
        cfg,
        organization=organization.strip() or 'unspecified',
        benchmark_name=benchmark_name.strip(),
        backend_name='gemini',
        build_adapter=build_adapter,
        save_to_registry=save_to_registry,
    )
    return json.dumps(asdict(summary), indent=2, ensure_ascii=False)


def ingest_sheet_ui(
    sheet_url: str,
    organization: str = 'unspecified',
    benchmark_name: str = '',
    save_to_registry: bool = True,
    commit_to_datastore: bool = True,
) -> str:
    """Ingest a Google Sheet / CSV / TSV URL, fit to EEE schema, and save to registry."""
    if not sheet_url or not sheet_url.strip():
        return json.dumps({'error': 'Sheet URL is required.'}, indent=2)
    cfg = _effective_config(commit_to_datastore=commit_to_datastore)
    summary = ingest_sheet(
        sheet_url.strip(),
        cfg,
        organization=organization.strip() or 'unspecified',
        benchmark_name=benchmark_name.strip(),
        save_to_registry=save_to_registry,
    )
    return json.dumps(asdict(summary), indent=2, ensure_ascii=False)


def add_registry_source_ui(
    organization: str,
    url: str,
    source_kind: str,
    notes: str,
) -> str:
    """Register an organization/eval site/sheet in ``registry/source_registry.json``."""
    if not url or not url.strip():
        return 'Source URL is required.'
    store = StateStore(CONFIG)
    store.init_repo_layout()
    entry = SourceRegistry(store).upsert_source(
        url=url.strip(),
        organization=organization.strip() or 'unspecified',
        source_kind=source_kind,
        notes=notes.strip(),
    )
    return f'Saved {entry.source_id} ({entry.organization}, kind={entry.source_kind}).'


def explore_registry_ui(
    target_orgs_csv: str = '',
    target_sources_csv: str = '',
    include_done: bool = False,
) -> str:
    """Run cheap presence recheck + explore on targeted orgs/sources and push to HF."""
    orgs = [x.strip() for x in target_orgs_csv.split(',') if x.strip()] or None
    srcs = [x.strip() for x in target_sources_csv.split(',') if x.strip()] or None
    res = run_explore_workflow(
        CONFIG,
        target_orgs=orgs,
        target_sources=srcs,
        include_done=include_done,
    )
    return json.dumps(asdict(res), indent=2, ensure_ascii=False)


def run_space_daily_ui(
    target_orgs_csv: str = '',
    build_adapters: bool = True,
    force_override: bool = False,
    now: datetime | None = None,
) -> str:
    """Trigger the daily pipeline on HF Space, capped at 1 automated run per UTC day."""
    current_now = now or datetime.now(timezone.utc)
    if current_now.tzinfo is None:
        current_now = current_now.replace(tzinfo=timezone.utc)
    today = current_now.strftime('%Y-%m-%d')

    store = StateStore(CONFIG)
    store.init_repo_layout()
    lock = store.read_json(DAILY_LOCK_PATH, default={'last_run_date': '', 'runs_today': 0})
    if not force_override and isinstance(lock, dict) and lock.get('last_run_date') == today:
        return json.dumps(
            {
                'skipped': True,
                'reason': f'Daily Space run already completed for {today} (1 run/day limit).',
                'last_run': lock,
            },
            indent=2,
        )

    orgs = [x.strip() for x in target_orgs_csv.split(',') if x.strip()] or None
    summary = run_daily_pipeline(
        CONFIG,
        mode='daily',
        backend_name='gemini',
        target_orgs=orgs,
        build_adapters=build_adapters,
        now=current_now,
    )
    store.write_json(
        DAILY_LOCK_PATH,
        {
            'last_run_date': today,
            'runs_today': 1,
            'last_finished_at': summary.finished_at,
        },
        commit_message=f'Record HF Space daily run lock for {today}',
    )
    return json.dumps(asdict(summary), indent=2, ensure_ascii=False)


def submit_priority_request(
    benchmark_name: str,
    source_url: str,
    source_kind: str,
    notes: str,
    request: gr.Request | None = None,
) -> str:
    """Append manual benchmark request to ``queue/priority_intake.jsonl``."""
    if not benchmark_name.strip() or not source_url.strip():
        return 'Benchmark name and Source URL are required.'

    store = StateStore(CONFIG)
    store.init_repo_layout()
    overlay = RegistryOverlay(store)
    username = getattr(request, 'username', None) if request is not None else None
    submitter_uid = overlay.get_or_create_submitter_uid(username) if username else 'anonymous'

    entry = {
        'benchmark_name': benchmark_name.strip(),
        'url': source_url.strip(),
        'source_kind': source_kind,
        'notes': notes.strip(),
        'submitter_uid': submitter_uid,
        'submitted_at': datetime.now(timezone.utc).isoformat(),
    }
    store.append_jsonl(
        'queue/priority_intake.jsonl',
        [entry],
        commit_message=f'Priority intake: {benchmark_name.strip()}',
    )
    return f'Queued {benchmark_name.strip()} for acquisition (submitter_uid={submitter_uid}).'


def build_demo() -> gr.Blocks:
    with gr.Blocks(title='leagent_eee Control Plane') as demo:
        gr.Markdown(
            f'# leagent_eee Control Plane\n'
            f'Schema: `{HARNESS.schema_version}` | State: `{CONFIG.state_repo_id}` | '
            f'Datastore: `{CONFIG.datastore_repo_id}` (CPU-only, 1 daily run cap)'
        )

        with gr.Tab('Run Specific Link'):
            link_url = gr.Textbox(label='Source URL (webpage, arXiv, GitHub, HF dataset, CSV/JSON)')
            with gr.Row():
                link_org = gr.Textbox(label='Organization', value='unspecified')
                link_bench = gr.Textbox(label='Benchmark Name (optional)')
            with gr.Row():
                link_build = gr.Checkbox(label='Build & save reusable adapter if needed', value=True)
                link_reg = gr.Checkbox(label='Save URL to Source Registry', value=True)
                link_commit = gr.Checkbox(label='Commit valid records to EEE_datastore', value=True)
            link_btn = gr.Button('Run Link (Structured-First)', variant='primary')
            link_out = gr.Code(label='Run Summary', language='json')
            link_btn.click(
                fn=run_specific_link_ui,
                inputs=[link_url, link_org, link_bench, link_build, link_reg, link_commit],
                outputs=[link_out],
                api_name='run_link',
            )

        with gr.Tab('Ingest Sheet'):
            sh_url = gr.Textbox(label='Google Sheet / CSV / TSV URL')
            with gr.Row():
                sh_org = gr.Textbox(label='Organization', value='unspecified')
                sh_bench = gr.Textbox(label='Benchmark Name (optional)')
            with gr.Row():
                sh_reg = gr.Checkbox(label='Save sheet in Registry for future runs', value=True)
                sh_commit = gr.Checkbox(label='Commit valid records to EEE_datastore', value=True)
            sh_btn = gr.Button('Ingest Sheet & Save to Registry', variant='primary')
            sh_out = gr.Code(label='Sheet Ingest Summary', language='json')
            sh_btn.click(
                fn=ingest_sheet_ui,
                inputs=[sh_url, sh_org, sh_bench, sh_reg, sh_commit],
                outputs=[sh_out],
                api_name='ingest_sheet',
            )

        with gr.Tab('Explore & Target Orgs'):
            with gr.Row():
                exp_orgs = gr.Textbox(label='Target Organizations (comma-separated, blank = all active)')
                exp_srcs = gr.Textbox(label='Target Source IDs (comma-separated, optional)')
            exp_done = gr.Checkbox(label='Include sources already marked done', value=False)
            exp_btn = gr.Button('Recheck Presence & Explore', variant='primary')
            exp_out = gr.Code(label='Explore Result', language='json')
            exp_btn.click(
                fn=explore_registry_ui,
                inputs=[exp_orgs, exp_srcs, exp_done],
                outputs=[exp_out],
                api_name='explore_registry',
            )
            gr.Markdown('### Register New Organization / Source')
            reg_org = gr.Textbox(label='Organization Name')
            reg_url = gr.Textbox(label='Source URL')
            reg_kind = gr.Radio(
                ['org_index', 'leaderboard', 'sheet', 'structured', 'unstructured'],
                value='org_index',
                label='Source Kind',
            )
            reg_notes = gr.Textbox(label='Notes', lines=2)
            reg_btn = gr.Button('Save to Source Registry')
            reg_status = gr.Textbox(label='Status', interactive=False)
            reg_btn.click(
                fn=add_registry_source_ui,
                inputs=[reg_org, reg_url, reg_kind, reg_notes],
                outputs=[reg_status],
                api_name='register_source',
            )

        with gr.Tab('Daily Run (1/day)'):
            daily_orgs = gr.Textbox(label='Target Organizations (comma-separated, blank = all active)')
            daily_build = gr.Checkbox(label='Build & save reusable adapters for new sources', value=True)
            daily_btn = gr.Button('Run Daily Pipeline (1/day cap)', variant='primary')
            daily_out = gr.Code(label='Daily Run Summary', language='json')
            daily_btn.click(
                fn=run_space_daily_ui,
                inputs=[daily_orgs, daily_build],
                outputs=[daily_out],
                api_name='run_daily',
            )

    return demo


@spaces.GPU(duration=1)
def _zerogpu_health_stub() -> str:
    """No-op stub to satisfy HF ZeroGPU startup check (0s GPU used by Gemini/structured runs)."""
    return 'ok'


demo = build_demo()

if __name__ == '__main__':
    demo.launch()
