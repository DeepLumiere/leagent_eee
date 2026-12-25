"""Google Gemini backend using google-genai SDK."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from leagent_eee.config import DEFAULT_GEMINI_MODEL, LeagentConfig
from leagent_eee.models.base import ModelBackend, ModelResponse
from leagent_eee.models.harness import (
    HarnessContext,
    build_default_harness_context,
    render_extraction_prompt,
)


def _is_gemini_compatible_schema(schema: dict[str, Any]) -> bool:
    """Return True if ``schema`` avoids JSON Schema Draft-07 keywords Gemini rejects."""
    if not isinstance(schema, dict) or not schema:
        return False
    # Full eval.schema.json uses $defs/oneOf/additionalProperties/$schema which google-genai rejects directly.
    serialized = json.dumps(schema)
    return not any(tok in serialized for tok in ('"$defs"', '"$ref"', '"oneOf"', '"$schema"'))


def _try_parse_json(text: str) -> dict[str, Any] | list[Any] | None:
    stripped = text.strip()
    if not stripped:
        return None
    if stripped.startswith('```'):
        lines = stripped.splitlines()
        if len(lines) >= 3:
            stripped = '\n'.join(lines[1:-1]).strip()
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, (dict, list)):
            return parsed
    except json.JSONDecodeError:
        for start_ch, end_ch in (('{', '}'), ('[', ']')):
            lo = stripped.find(start_ch)
            hi = stripped.rfind(end_ch)
            if lo != -1 and hi > lo:
                try:
                    parsed = json.loads(stripped[lo : hi + 1])
                    if isinstance(parsed, (dict, list)):
                        return parsed
                except json.JSONDecodeError:
                    continue
        return None
    return None


class GeminiBackend(ModelBackend):
    """ModelBackend implementation backed by ``GEMINI_API_KEY``."""

    name = 'gemini'

    def __init__(
        self,
        config: LeagentConfig | None = None,
        *,
        api_key: str | None = None,
        model_id: str | None = None,
        client: Any | None = None,
    ) -> None:
        cfg = config or LeagentConfig.from_env()
        self.api_key = api_key or cfg.gemini_api_key
        self.model_id = model_id or cfg.gemini_model or DEFAULT_GEMINI_MODEL
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.api_key:
            raise RuntimeError(
                'GEMINI_API_KEY is required for GeminiBackend when no client is injected.'
            )
        from google import genai

        self._client = genai.Client(api_key=self.api_key)
        return self._client

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> ModelResponse:
        client = self._get_client()
        t0 = time.perf_counter()
        config_kwargs: dict[str, Any] = {}
        if system:
            config_kwargs['system_instruction'] = system
        if json_schema is not None:
            config_kwargs['response_mime_type'] = 'application/json'
            if _is_gemini_compatible_schema(json_schema):
                config_kwargs['response_schema'] = json_schema

        if config_kwargs:
            from google.genai import types

            gen_config = types.GenerateContentConfig(**config_kwargs)
            resp = client.models.generate_content(
                model=self.model_id,
                contents=prompt,
                config=gen_config,
            )
        else:
            resp = client.models.generate_content(
                model=self.model_id,
                contents=prompt,
            )

        latency = time.perf_counter() - t0
        text = getattr(resp, 'text', '') or ''
        parsed = _try_parse_json(text) if json_schema is not None else None
        return ModelResponse(
            text=text,
            model_id=self.model_id,
            backend=self.name,
            parsed=parsed,
            latency_s=latency,
        )

    def generate_from_pdf_bytes(
        self,
        pdf_bytes: bytes,
        prompt: str,
        *,
        system: str | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> ModelResponse:
        """Send raw PDF bytes natively to Gemini so tables and multi-page layouts are preserved."""
        from google.genai import types

        client = self._get_client()
        t0 = time.perf_counter()
        pdf_part = types.Part.from_bytes(data=pdf_bytes, mime_type='application/pdf')
        config_kwargs: dict[str, Any] = {}
        if system:
            config_kwargs['system_instruction'] = system
        if json_schema is not None:
            config_kwargs['response_mime_type'] = 'application/json'
            if _is_gemini_compatible_schema(json_schema):
                config_kwargs['response_schema'] = json_schema

        gen_config = types.GenerateContentConfig(**config_kwargs) if config_kwargs else None
        resp = client.models.generate_content(
            model=self.model_id,
            contents=[pdf_part, prompt],
            config=gen_config,
        )
        latency = time.perf_counter() - t0
        text = getattr(resp, 'text', '') or ''
        parsed = _try_parse_json(text) if json_schema is not None else None
        return ModelResponse(
            text=text,
            model_id=self.model_id,
            backend=self.name,
            parsed=parsed,
            latency_s=latency,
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
        client = self._get_client()
        t0 = time.perf_counter()
        uploaded = client.files.upload(file=str(path))
        full_prompt = render_extraction_prompt(
            prompt or f'Extract evaluation tables/scores from {path.name}.',
            harness=ctx,
        )
        resp = client.models.generate_content(
            model=self.model_id,
            contents=[uploaded, full_prompt],
        )
        latency = time.perf_counter() - t0
        text = getattr(resp, 'text', '') or ''
        return ModelResponse(
            text=text,
            model_id=self.model_id,
            backend=self.name,
            parsed=_try_parse_json(text),
            latency_s=latency,
        )
