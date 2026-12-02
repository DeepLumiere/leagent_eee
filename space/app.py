"""Minimal Gradio Space for leagent_eee Step 1: PDF -> EEE JSON & Structured -> AI Adapter."""

from __future__ import annotations

import json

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

from every_eval_ever.schema import get_schema_version
from leagent_eee.adapter_builder import build_adapter_from_structured_source
from leagent_eee.config import LeagentConfig
from leagent_eee.pdf_scraper import scrape_pdf_to_eee


def _effective_config(*, commit_to_hf: bool) -> LeagentConfig:
    base = LeagentConfig.from_env()
    if commit_to_hf:
        return base
    return LeagentConfig(
        hf_token=base.hf_token,
        gemini_api_key=base.gemini_api_key,
        gemini_model=base.gemini_model,
        state_repo_id=base.state_repo_id,
        datastore_repo_id=base.datastore_repo_id,
        local_cache_dir=base.local_cache_dir,
        dry_run=True,
    )


def scrape_pdf_ui(
    pdf_url: str,
    organization: str = '',
    benchmark_hint: str = '',
    commit_to_datastore: bool = False,
) -> str:
    """Scrape a PDF URL into validated every_eval_ever/schemas JSON records."""
    if not pdf_url or not pdf_url.strip():
        return json.dumps({'error': 'PDF URL is required.'}, indent=2)
    cfg = _effective_config(commit_to_hf=commit_to_datastore)
    res = scrape_pdf_to_eee(
        pdf_url.strip(),
        organization=organization.strip(),
        benchmark_hint=benchmark_hint.strip(),
        config=cfg,
        publish=commit_to_datastore,
    )
    return json.dumps(
        {
            'source': res.source,
            'pages_read': res.pages_read,
            'valid_records': len(res.valid_files),
            'published_to_hf': res.published_count,
            'datastore_repo_id': cfg.datastore_repo_id,
            'validation_reports': res.validation_reports,
            'errors': res.errors,
            'records': res.records,
        },
        indent=2,
        ensure_ascii=False,
    )


def build_adapter_ui(
    source_url: str,
    collection: str,
    organization: str = 'unspecified',
    commit_to_hf: bool = False,
) -> tuple[str, str]:
    """Generate, run, and validate an every_eval_ever adapter from structured data."""
    if not source_url or not source_url.strip() or not collection or not collection.strip():
        err = json.dumps({'error': 'Source URL and Collection are required.'}, indent=2)
        return err, ''
    cfg = _effective_config(commit_to_hf=commit_to_hf)
    res = build_adapter_from_structured_source(
        source_url.strip(),
        collection=collection.strip(),
        organization=organization.strip() or 'unspecified',
        config=cfg,
        save_to_state=commit_to_hf,
        publish_records=commit_to_hf,
    )
    summary = json.dumps(
        {
            'success': res.success,
            'adapter_key': res.adapter_key,
            'records_count': res.records_count,
            'valid_records': len(res.valid_files),
            'state_repo_path': res.state_repo_path,
            'validation_reports': res.validation_reports,
            'errors': res.errors,
        },
        indent=2,
        ensure_ascii=False,
    )
    return summary, res.adapter_code


def build_demo() -> gr.Blocks:
    cfg = LeagentConfig.from_env()
    with gr.Blocks(title='leagent_eee — Step 1') as demo:
        gr.Markdown(
            f'# leagent_eee (Schema `{get_schema_version()}`)\n'
            f'State: `{cfg.state_repo_id}` | Datastore: `{cfg.datastore_repo_id}`'
        )
        with gr.Tab('PDF → EEE JSON'):
            pdf_in = gr.Textbox(label='PDF URL')
            with gr.Row():
                pdf_org = gr.Textbox(label='Organization Hint (optional)')
                pdf_bench = gr.Textbox(label='Benchmark Hint (optional)')
            pdf_commit = gr.Checkbox(label='Commit valid records to EEE_datastore', value=True)
            pdf_btn = gr.Button('Scrape PDF to Validated EEE JSON', variant='primary')
            pdf_out = gr.Code(label='EEE JSON & Validator Report', language='json')
            pdf_btn.click(
                fn=scrape_pdf_ui,
                inputs=[pdf_in, pdf_org, pdf_bench, pdf_commit],
                outputs=[pdf_out],
                api_name='scrape_pdf',
            )

        with gr.Tab('Structured Data → AI Adapter'):
            adp_url = gr.Textbox(label='CSV / TSV / JSON / Google Sheet URL')
            with gr.Row():
                adp_col = gr.Textbox(label='Collection Slug (e.g. my_benchmark)')
                adp_org = gr.Textbox(label='Organization', value='unspecified')
            adp_commit = gr.Checkbox(label='Save adapter & valid records to HF', value=True)
            adp_btn = gr.Button('Build & Validate Adapter', variant='primary')
            adp_summary = gr.Code(label='Adapter Run & Validation Report', language='json')
            adp_code = gr.Code(label='Generated adapter.py', language='python')
            adp_btn.click(
                fn=build_adapter_ui,
                inputs=[adp_url, adp_col, adp_org, adp_commit],
                outputs=[adp_summary, adp_code],
                api_name='build_adapter',
            )
    return demo


@spaces.GPU(duration=1)
def _zerogpu_health_stub() -> str:
    """No-op stub to satisfy HF ZeroGPU startup check (0s GPU used)."""
    return 'ok'


demo = build_demo()

if __name__ == '__main__':
    demo.launch()
