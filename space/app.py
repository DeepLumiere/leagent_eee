"""Minimal button-triggered Inkling-2-Mini ZeroGPU Gradio Space for leagent_eee."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

import gradio as gr

try:
    import spaces  # type: ignore[import-not-found]
except ImportError:  # Local non-ZeroGPU fallback
    class _SpacesFallback:
        @staticmethod
        def GPU(duration: int = 120):
            def _decorator(fn):
                return fn
            return _decorator

    spaces = _SpacesFallback()  # type: ignore[assignment]

from leagent_eee.config import LeagentConfig
from leagent_eee.models.harness import build_default_harness_context
from leagent_eee.registry.overlay import RegistryOverlay
from leagent_eee.state.hf_sync import DatastoreSync, StateStore

CONFIG = LeagentConfig.from_env()
HARNESS = build_default_harness_context(
    state_repo_id=CONFIG.state_repo_id,
    datastore_repo_id=CONFIG.datastore_repo_id,
)

_MODEL_PIPELINE: Any = None


def _get_inkling_pipeline() -> Any:
    global _MODEL_PIPELINE
    if _MODEL_PIPELINE is None:
        from transformers import pipeline

        model_id = os.environ.get('INKLING_MODEL_ID', 'thinkingmachines/Inkling-2-Mini')
        _MODEL_PIPELINE = pipeline('text-generation', model=model_id, device_map='auto')
    return _MODEL_PIPELINE


@spaces.GPU(duration=120)
def run_inkling_extraction(
    source_input: str,
    harness_json: str = '',
    system_prompt: str = '',
    request: gr.Request | None = None,
) -> str:
    """Button-triggered & gradio_client-callable Inkling-2-Mini extraction."""
    if not source_input or not source_input.strip():
        return json.dumps({'error': 'source_input is required'}, indent=2)

    harness_payload = json.loads(harness_json) if harness_json.strip() else HARNESS.to_payload()
    template_str = json.dumps(harness_payload.get('record_template', HARNESS.record_template), indent=2)
    prompt = (
        f'{system_prompt or "You are an EveryEvalEver v0.3.0 extraction agent."}\n'
        f'Schema version: {harness_payload.get("schema_version", HARNESS.schema_version)}\n'
        f'Template:\n{template_str}\n\n'
        f'Source:\n{source_input}\n\n'
        'Return valid JSON only:'
    )

    pipe = _get_inkling_pipeline()
    outputs = pipe(prompt, max_new_tokens=1024, do_sample=False)
    generated = outputs[0]['generated_text'][len(prompt):].strip()

    # Pseudonymize HF OAuth user if present (never expose HF username in EEE_datastore)
    submitter_uid = None
    username = getattr(request, 'username', None) if request is not None else None
    if username:
        store = StateStore(CONFIG)
        overlay = RegistryOverlay(store)
        submitter_uid = overlay.get_or_create_submitter_uid(username)

    try:
        parsed = json.loads(generated)
        if submitter_uid and isinstance(parsed, dict):
            parsed['submitter_id'] = submitter_uid
        return json.dumps(parsed, indent=2, ensure_ascii=False)
    except json.JSONDecodeError:
        return generated


def submit_priority_request(
    benchmark_name: str,
    source_url: str,
    source_kind: str,
    notes: str,
    request: gr.Request | None = None,
) -> str:
    """Tab 2: Append manual benchmark request to ``queue/priority_intake.jsonl``."""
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
    with gr.Blocks(title='leagent_eee — Inkling-2-Mini') as demo:
        gr.Markdown(
            f'# leagent_eee Inkling-2-Mini\n'
            f'Schema: `{HARNESS.schema_version}` | State: `{CONFIG.state_repo_id}` | '
            f'Test Datastore: `{CONFIG.datastore_repo_id}`'
        )
        with gr.Tab('Run Inkling-2-Mini'):
            src_in = gr.Textbox(label='URL / arXiv ID / Text', lines=6)
            harness_in = gr.Textbox(
                label='Pre-loaded Harness Context (JSON)',
                value=json.dumps(HARNESS.to_payload(), indent=2),
                lines=6,
            )
            sys_in = gr.Textbox(label='System Prompt (optional)', lines=2)
            run_btn = gr.Button('Run Inkling-2-Mini', variant='primary')
            out_json = gr.Code(label='Extracted EEE JSON', language='json')
            run_btn.click(
                fn=run_inkling_extraction,
                inputs=[src_in, harness_in, sys_in],
                outputs=[out_json],
                api_name='run_inkling',
            )

        with gr.Tab('Priority Mini-Form'):
            b_name = gr.Textbox(label='Benchmark Name')
            b_url = gr.Textbox(label='Source URL')
            b_kind = gr.Radio(['structured', 'unstructured'], value='unstructured', label='Source Kind')
            b_notes = gr.Textbox(label='Notes', lines=3)
            sub_btn = gr.Button('Add to Priority Queue', variant='primary')
            sub_status = gr.Textbox(label='Status', interactive=False)
            sub_btn.click(
                fn=submit_priority_request,
                inputs=[b_name, b_url, b_kind, b_notes],
                outputs=[sub_status],
                api_name='submit_priority',
            )
    return demo


if __name__ == '__main__':
    build_demo().launch()
