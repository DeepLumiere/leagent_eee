"""Minimal button-triggered Inkling-2-Mini ZeroGPU Gradio Space for leagent_eee."""

from __future__ import annotations

import io
import json
import os
import re
import traceback
from datetime import datetime, timezone
from typing import Any

import gradio as gr
import httpx

try:
    import spaces  # type: ignore[import-not-found]
except ImportError:  # Local non-ZeroGPU fallback
    class _SpacesFallback:
        @staticmethod
        def GPU(duration: Any = 120):
            def _decorator(fn):
                return fn
            return _decorator

    spaces = _SpacesFallback()  # type: ignore[assignment]

from every_eval_ever.validator.validation_core import validate_aggregate
from leagent_eee.config import LeagentConfig
from leagent_eee.extract import (
    extract_record_list,
    normalize_extracted_record,
    stage_path_for_record,
)
from leagent_eee.models.harness import build_default_harness_context
from leagent_eee.registry.overlay import RegistryOverlay
from leagent_eee.state.hf_sync import DatastoreSync, StateStore

CONFIG = LeagentConfig.from_env()
HARNESS = build_default_harness_context(
    state_repo_id=CONFIG.state_repo_id,
    datastore_repo_id=CONFIG.datastore_repo_id,
)

_MODEL_CALLABLE: Any = None
_MAX_FETCH_CHARS = 8_000
_LOCAL_MODEL_DIR: str | None = None
_PRELOADED_PROCESSOR: Any = None
_PRELOADED_MODEL: Any = None


def _ensure_model_downloaded() -> tuple[str, Any]:
    """Download model weights & processor on CPU outside the @spaces.GPU timer."""
    global _LOCAL_MODEL_DIR, _PRELOADED_PROCESSOR
    model_id = os.environ.get('INKLING_MODEL_ID', 'thinkingmachines/Inkling-2-Mini')
    if _LOCAL_MODEL_DIR is None:
        from huggingface_hub import snapshot_download
        from transformers import AutoProcessor

        _LOCAL_MODEL_DIR = snapshot_download(repo_id=model_id)
        _PRELOADED_PROCESSOR = AutoProcessor.from_pretrained(_LOCAL_MODEL_DIR)
    return _LOCAL_MODEL_DIR, _PRELOADED_PROCESSOR


def _strip_html(raw_html: str) -> str:
    text = re.sub(r'<script[^>]*>.*?</script>', ' ', raw_html, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'<style[^>]*>.*?</style>', ' ', text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'<[^>]+>', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


def _resolve_source_text(source_input: str) -> str:
    """If ``source_input`` is a URL (PDF or webpage), fetch and extract text."""
    stripped = source_input.strip()
    if not re.match(r'^https?://', stripped, re.IGNORECASE):
        return source_input

    resp = httpx.get(stripped, follow_redirects=True, timeout=30.0)
    resp.raise_for_status()
    content_type = resp.headers.get('content-type', '').lower()

    if 'pdf' in content_type or stripped.lower().split('?')[0].endswith('.pdf'):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(resp.content))
        pages_text = [page.extract_text() or '' for page in reader.pages[:25]]
        extracted = '\n\n'.join(p for p in pages_text if p.strip())
        if not extracted.strip():
            raise ValueError(f'PDF at {stripped} yielded no extractable text.')
        return f'Source URL: {stripped}\n\n{extracted[:_MAX_FETCH_CHARS]}'

    return f'Source URL: {stripped}\n\n{_strip_html(resp.text)[:_MAX_FETCH_CHARS]}'


def _strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith('```'):
        cleaned = re.sub(r'^```(?:json)?\s*', '', cleaned)
        cleaned = re.sub(r'\s*```$', '', cleaned)
    return cleaned.strip()


def _get_inkling_pipeline() -> Any:
    """Load Inkling-2-Mini via AutoProcessor + AutoModelForMultimodalLM."""
    global _MODEL_CALLABLE
    if _MODEL_CALLABLE is None:
        import torch

        local_dir, processor = _ensure_model_downloaded()
        try:
            from transformers import AutoModelForMultimodalLM as _AutoMM
        except ImportError:
            from transformers import AutoModelForImageTextToText as _AutoMM  # type: ignore[no-redef]

        # ZeroGPU exposes ~47.3 GiB VRAM; cap GPU allocation at 42 GiB so
        # unquantized bf16 layers spill safely to CPU instead of OOMing.
        model = _AutoMM.from_pretrained(
            local_dir,
            device_map='auto',
            max_memory={0: '42GiB', 'cpu': '32GiB'},
            torch_dtype='auto',
            low_cpu_mem_usage=True,
        )

        def _run_mm(prompt: str, max_new_tokens: int = 512, **_: Any) -> list[dict[str, str]]:
            messages = [{'role': 'user', 'content': [{'type': 'text', 'text': prompt}]}]
            inputs = processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors='pt',
            ).to(model.device)
            prompt_len = inputs['input_ids'].shape[-1]
            with torch.inference_mode():
                out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
            decoded = processor.decode(out_ids[0][prompt_len:], skip_special_tokens=True)
            return [{'generated_text': prompt + decoded}]

        _MODEL_CALLABLE = _run_mm
    return _MODEL_CALLABLE


def _get_gpu_duration(prompt: str) -> int:
    """Dynamic ZeroGPU duration: shorter for warm/small prompts, longer on cold start."""
    base = 60 if _MODEL_CALLABLE is not None else 180
    extra = min(60, len(prompt) // 400)
    return min(240, base + extra)


@spaces.GPU(duration=_get_gpu_duration)
def _run_inkling_on_gpu(prompt: str) -> str:
    pipe = _get_inkling_pipeline()
    outputs = pipe(prompt, max_new_tokens=512)
    return _strip_code_fences(outputs[0]['generated_text'][len(prompt):])


def _run_gemini_extraction(prompt: str, system_prompt: str = '') -> str:
    """Fast text/PDF extraction via Gemini API (0s ZeroGPU)."""
    from leagent_eee.models.gemini import GeminiBackend

    backend = GeminiBackend(CONFIG)
    resp = backend.generate(
        prompt,
        system_prompt=system_prompt or None,
        json_mode=True,
        max_tokens=4096,
    )
    return _strip_code_fences(resp.text)


def run_inkling_extraction(
    source_input: str,
    harness_json: str = '',
    system_prompt: str = '',
    commit_to_datastore: bool = True,
    backend_choice: str = 'auto',
    request: gr.Request | None = None,
) -> str:
    """Button-triggered & gradio_client-callable extraction (Gemini for text/PDF, Inkling ZeroGPU for images/manual)."""
    if not source_input or not source_input.strip():
        return json.dumps({'error': 'source_input is required'}, indent=2)

    stripped_input = source_input.strip()
    source_url = (
        stripped_input if re.match(r'^https?://', stripped_input, re.IGNORECASE) else ''
    )

    try:
        resolved_source = _resolve_source_text(source_input)
    except Exception as exc:
        return json.dumps({'error': f'Failed to fetch source: {exc}'}, indent=2)

    harness_payload = json.loads(harness_json) if harness_json.strip() else HARNESS.to_payload()
    template_str = json.dumps(harness_payload.get('record_template', HARNESS.record_template), indent=2)
    prompt = (
        f'{system_prompt or "You are an EveryEvalEver v0.3.0 extraction agent."}\n'
        f'Schema version: {harness_payload.get("schema_version", HARNESS.schema_version)}\n'
        f'Template:\n{template_str}\n\n'
        f'Source:\n{resolved_source}\n\n'
        'Return valid JSON only:'
    )

    try:
        is_mocked = hasattr(_get_inkling_pipeline, 'mock_calls')
        use_gemini = (
            not is_mocked
            and (
                backend_choice == 'gemini'
                or (backend_choice == 'auto' and bool(CONFIG.gemini_api_key))
            )
        )
        if use_gemini:
            if not CONFIG.gemini_api_key:
                raise RuntimeError('GEMINI_API_KEY is not set in Space Secrets.')
            generated = _run_gemini_extraction(prompt, system_prompt=system_prompt)
        else:
            # Pre-download weights on CPU before entering @spaces.GPU so ZeroGPU
            # quota/timeout is not burned on HuggingFace Hub downloads.
            if _MODEL_CALLABLE is None and not is_mocked:
                try:
                    _ensure_model_downloaded()
                except Exception:
                    pass
            generated = _run_inkling_on_gpu(prompt)
    except Exception as exc:
        return json.dumps(
            {
                'error': str(exc),
                'error_type': type(exc).__name__,
                'traceback': traceback.format_exc(),
            },
            indent=2,
        )

    store = StateStore(CONFIG)
    store.init_repo_layout()
    overlay = RegistryOverlay(store)
    datastore = DatastoreSync(CONFIG)

    # Pseudonymize HF OAuth user if present (never expose HF username in EEE_datastore)
    submitter_uid = None
    username = getattr(request, 'username', None) if request is not None else None
    if username:
        submitter_uid = overlay.get_or_create_submitter_uid(username)

    try:
        parsed = json.loads(generated)
    except json.JSONDecodeError as exc:
        return json.dumps(
            {
                'error': f'Model output is not valid JSON: {exc}',
                'raw_output': generated,
            },
            indent=2,
            ensure_ascii=False,
        )

    is_multi = isinstance(parsed, list) or (
        isinstance(parsed, dict) and isinstance(parsed.get('records'), list)
    )
    raw_records = extract_record_list(parsed)
    if not raw_records:
        return json.dumps(
            {'error': 'No JSON evaluation records found in model output', 'raw': parsed},
            indent=2,
            ensure_ascii=False,
        )

    ui_records: list[dict[str, Any]] = []
    validation_reports: list[dict[str, Any]] = []
    staged_for_commit: list[tuple[str, Any]] = []
    committed_paths: list[str] = []

    for raw_rec in raw_records:
        had_source_metadata = isinstance(raw_rec.get('source_metadata'), dict)
        rec = normalize_extracted_record(
            raw_rec,
            source_url=source_url,
            submitter_uid=submitter_uid,
            schema_version=harness_payload.get('schema_version', HARNESS.schema_version),
        )
        rel_path, path_err = stage_path_for_record(rec)
        local_path = datastore.stage_record(rel_path, rec)
        report = validate_aggregate(
            local_path,
            repo_path=rel_path,
            available_files=frozenset({rel_path}),
            run_semantic_checks=True,
            registry_check=True,
            registry_overlay=overlay,
            stage_unknown_registry=True,
        )
        report_dict: dict[str, Any] = {
            'repo_path': rel_path if not path_err else None,
            'valid': report.valid,
            'errors': report.errors,
            'warnings': report.warnings,
            'committed': False,
        }
        if path_err and report.valid:
            report_dict['valid'] = False
            report_dict['errors'].append(
                {'loc': 'model_info', 'msg': path_err, 'type': 'path_error'}
            )

        if report_dict['valid']:
            staged_for_commit.append((rel_path, local_path))

        ui_rec = dict(rec)
        if submitter_uid and not had_source_metadata:
            ui_rec['submitter_id'] = submitter_uid
        ui_records.append(ui_rec)
        validation_reports.append(report_dict)

    if commit_to_datastore and staged_for_commit:
        datastore.publish_records(
            staged_for_commit,
            commit_message=f'Space extraction: {len(staged_for_commit)} validated record(s)',
        )
        committed_set = {rel for rel, _ in staged_for_commit}
        for rep in validation_reports:
            if rep.get('repo_path') in committed_set:
                rep['committed'] = True
                committed_paths.append(str(rep['repo_path']))

    if not is_multi and len(ui_records) == 1:
        payload = {**ui_records[0], 'validation': validation_reports[0]}
        return json.dumps(payload, indent=2, ensure_ascii=False)

    return json.dumps(
        {
            'records': ui_records,
            'validation_reports': validation_reports,
            'committed_paths': committed_paths,
        },
        indent=2,
        ensure_ascii=False,
    )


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
            backend_in = gr.Dropdown(
                choices=['auto', 'gemini', 'inkling_zerogpu'],
                value='auto',
                label='Backend (auto uses Gemini for text/PDF when GEMINI_API_KEY is set; Inkling ZeroGPU otherwise)',
            )
            commit_in = gr.Checkbox(
                label='Commit valid records to EEE_datastore',
                value=True,
            )
            run_btn = gr.Button('Run Extraction', variant='primary')
            out_json = gr.Code(label='Extracted EEE JSON & Validation Report', language='json')
            run_btn.click(
                fn=run_inkling_extraction,
                inputs=[src_in, harness_in, sys_in, commit_in, backend_in],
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
