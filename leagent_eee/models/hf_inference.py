"""Hugging Face InferenceClient backend using huggingface_hub."""

from __future__ import annotations

import base64
import mimetypes
import time
from pathlib import Path
from typing import Any

from leagent_eee.config import DEFAULT_HF_BILL_TO, DEFAULT_HF_INFERENCE_MODEL, LeagentConfig
from leagent_eee.models.base import ModelBackend, ModelResponse
from leagent_eee.models.gemini import _try_parse_json
from leagent_eee.models.harness import (
    HarnessContext,
    build_default_harness_context,
    render_extraction_prompt,
)


def _extract_message_text(completion: Any) -> str:
    choices = getattr(completion, 'choices', None)
    if choices is None and isinstance(completion, dict):
        choices = completion.get('choices')
    if not choices:
        return ''
    first = choices[0]
    message = getattr(first, 'message', None)
    if message is None and isinstance(first, dict):
        message = first.get('message')
    if message is None:
        return ''
    content = (
        message.get('content')
        if isinstance(message, dict)
        else getattr(message, 'content', None)
    )
    return content or ''


def _extract_usage(completion: Any) -> dict[str, Any]:
    usage = getattr(completion, 'usage', None)
    if usage is None and isinstance(completion, dict):
        usage = completion.get('usage')
    if usage is None:
        return {}
    if isinstance(usage, dict):
        return dict(usage)
    out: dict[str, Any] = {}
    for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
        val = getattr(usage, key, None)
        if val is not None:
            out[key] = val
    return out


class HFInferenceBackend(ModelBackend):
    """ModelBackend implementation backed by ``huggingface_hub.InferenceClient``."""

    name = 'hf_inference'

    def __init__(
        self,
        config: LeagentConfig | None = None,
        *,
        api_key: str | None = None,
        model_id: str | None = None,
        bill_to: str | None = None,
        client: Any | None = None,
    ) -> None:
        cfg = config or LeagentConfig.from_env()
        self.api_key = api_key or cfg.hf_token
        self.model_id = model_id or cfg.hf_inference_model or DEFAULT_HF_INFERENCE_MODEL
        self.bill_to = (bill_to if bill_to is not None else cfg.hf_bill_to) or DEFAULT_HF_BILL_TO
        self._client = client

    def _post_router(
        self,
        messages: list[dict[str, Any]],
        *,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        import httpx  # noqa: PLC0415

        headers: dict[str, str] = {'Content-Type': 'application/json'}
        if self.api_key:
            headers['Authorization'] = f'Bearer {self.api_key}'
        if self.bill_to:
            headers['X-HF-Bill-To'] = self.bill_to
        payload: dict[str, Any] = {
            'model': self.model_id,
            'messages': messages,
            'stream': False,
        }
        if response_format is not None:
            payload['response_format'] = response_format
        with httpx.Client(timeout=120.0) as http_client:
            resp = http_client.post(
                'https://router.huggingface.co/v1/chat/completions',
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
            return resp.json()

    def _complete(
        self,
        messages: list[dict[str, Any]],
        *,
        parse_json: bool = False,
        response_format: dict[str, Any] | None = None,
    ) -> ModelResponse:
        t0 = time.perf_counter()
        if self._client is not None:
            kwargs: dict[str, Any] = {'model': self.model_id, 'messages': messages}
            if response_format is not None:
                kwargs['response_format'] = response_format
            try:
                completion = self._client.chat.completions.create(**kwargs)
            except TypeError:
                # Backward compat with injected mock clients that don't accept response_format.
                kwargs.pop('response_format', None)
                completion = self._client.chat.completions.create(**kwargs)
        else:
            completion = self._post_router(messages, response_format=response_format)
        latency = time.perf_counter() - t0
        text = _extract_message_text(completion)
        parsed = _try_parse_json(text) if parse_json else None
        return ModelResponse(
            text=text,
            model_id=self.model_id,
            backend=self.name,
            parsed=parsed,
            usage=_extract_usage(completion),
            latency_s=latency,
        )

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> ModelResponse:
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({'role': 'system', 'content': system})
        messages.append({'role': 'user', 'content': prompt})
        response_format: dict[str, Any] | None = None
        if json_schema is not None:
            response_format = {'type': 'json_object'}
        return self._complete(
            messages,
            parse_json=json_schema is not None,
            response_format=response_format,
        )

    def extract_to_schema(
        self,
        source_text: str,
        *,
        source_url: str = '',
        harness: HarnessContext | None = None,
        is_new_unstructured: bool = True,
    ) -> ModelResponse:
        ctx = harness or build_default_harness_context()
        prompt = render_extraction_prompt(
            source_text,
            source_url=source_url,
            harness=ctx,
        )
        return self.generate(
            prompt,
            system='Extract EveryEvalEver records strictly as JSON.',
            json_schema=ctx.eval_schema,
        )

    def extract_from_media(
        self,
        media_path: str | Path,
        *,
        prompt: str = '',
        harness: HarnessContext | None = None,
        is_new_unstructured: bool = True,
    ) -> ModelResponse:
        path = Path(media_path)
        if not path.exists():
            raise FileNotFoundError(f'Media file not found: {path}')
        ctx = harness or build_default_harness_context()
        full_prompt = render_extraction_prompt(
            prompt or f'Extract evaluation tables/scores from {path.name}.',
            harness=ctx,
        )

        if path.suffix.lower() == '.pdf':
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            pages = [page.extract_text() or '' for page in reader.pages]
            pdf_text = '\n\n'.join(pages)
            return self.generate(
                f'{full_prompt}\n\nPDF CONTENT:\n{pdf_text}',
                system='Extract EveryEvalEver records strictly as JSON.',
                json_schema=ctx.eval_schema,
            )

        mime_type, _ = mimetypes.guess_type(str(path))
        mime = mime_type or 'application/octet-stream'
        b64 = base64.b64encode(path.read_bytes()).decode('ascii')
        messages: list[dict[str, Any]] = [
            {
                'role': 'user',
                'content': [
                    {'type': 'text', 'text': full_prompt},
                    {'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,{b64}'}},
                ],
            }
        ]
        return self._complete(messages, parse_json=True)
