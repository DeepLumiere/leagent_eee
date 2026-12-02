"""Hugging Face ZeroGPU Inkling-2-Mini backend via gradio_client."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from leagent_eee.config import DEFAULT_INKLING_SPACE, LeagentConfig
from leagent_eee.models.base import ModelBackend, ModelResponse
from leagent_eee.models.gemini import _try_parse_json
from leagent_eee.models.harness import (
    HarnessContext,
    build_default_harness_context,
    render_extraction_prompt,
)


class ZeroGPUBudgetExceededError(RuntimeError):
    """Raised when daily ZeroGPU seconds budget would be exceeded."""


class UnstructuredOnlyGuardError(ValueError):
    """Raised if Inkling-2-Mini is invoked on non-new or structured sources."""


class InklingZeroGPUBackend(ModelBackend):
    """Calls the minimal button-triggered Inkling-2-Mini ZeroGPU Gradio Space.

    Per project policy, Inkling-2-Mini is invoked ONLY when new unstructured
    data is discovered, and receives pre-loaded EEE harness, templates, and
    daemon hooks so it does not prompt from scratch.
    """

    name = 'hf_zerogpu'

    def __init__(
        self,
        config: LeagentConfig | None = None,
        *,
        space_id: str | None = None,
        hf_token: str | None = None,
        client: Any | None = None,
        daily_budget_seconds: int | None = None,
    ) -> None:
        cfg = config or LeagentConfig.from_env()
        self.space_id = space_id or cfg.inkling_space_id or DEFAULT_INKLING_SPACE
        self.hf_token = hf_token or cfg.hf_token
        self.daily_budget_seconds = (
            cfg.zerogpu_daily_budget_seconds
            if daily_budget_seconds is None
            else daily_budget_seconds
        )
        self.seconds_used_today: float = 0.0
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        from gradio_client import Client

        self._client = Client(self.space_id, hf_token=self.hf_token)
        return self._client

    def _check_budget(self, estimated_seconds: float = 30.0) -> None:
        if self.seconds_used_today + estimated_seconds > self.daily_budget_seconds:
            raise ZeroGPUBudgetExceededError(
                f'ZeroGPU daily budget exceeded: used {self.seconds_used_today:.1f}s '
                f'/ {self.daily_budget_seconds}s.'
            )

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> ModelResponse:
        self._check_budget()
        client = self._get_client()
        t0 = time.perf_counter()
        result = client.predict(
            source_input=prompt,
            harness_json=json.dumps(
                build_default_harness_context().to_payload(),
                ensure_ascii=False,
            ),
            system_prompt=system or '',
            api_name='/run_inkling',
        )
        latency = time.perf_counter() - t0
        self.seconds_used_today += max(latency, 1.0)
        text = result if isinstance(result, str) else json.dumps(result)
        return ModelResponse(
            text=text,
            model_id=self.space_id,
            backend=self.name,
            parsed=_try_parse_json(text) if json_schema is not None else None,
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
        if not is_new_unstructured:
            raise UnstructuredOnlyGuardError(
                'Inkling-2-Mini ZeroGPU may only be invoked for new unstructured sources.'
            )
        self._check_budget()
        ctx = harness or build_default_harness_context()
        client = self._get_client()
        t0 = time.perf_counter()
        prompt = render_extraction_prompt(
            source_text,
            source_url=source_url,
            harness=ctx,
        )
        result = client.predict(
            source_input=prompt,
            harness_json=json.dumps(ctx.to_payload(), ensure_ascii=False),
            system_prompt='Use pre-loaded EEE harness and templates.',
            api_name='/run_inkling',
        )
        latency = time.perf_counter() - t0
        self.seconds_used_today += max(latency, 1.0)
        text = result if isinstance(result, str) else json.dumps(result)
        return ModelResponse(
            text=text,
            model_id=self.space_id,
            backend=self.name,
            parsed=_try_parse_json(text),
            latency_s=latency,
        )

    def extract_from_media(
        self,
        media_path: str | Path,
        *,
        prompt: str = '',
        harness: HarnessContext | None = None,
        is_new_unstructured: bool = True,
    ) -> ModelResponse:
        if not is_new_unstructured:
            raise UnstructuredOnlyGuardError(
                'Inkling-2-Mini ZeroGPU may only be invoked for new unstructured sources.'
            )
        path = Path(media_path)
        if not path.exists():
            raise FileNotFoundError(f'Media file not found: {path}')
        self._check_budget()
        ctx = harness or build_default_harness_context()
        client = self._get_client()
        t0 = time.perf_counter()
        from gradio_client import handle_file

        result = client.predict(
            source_input=prompt or f'Extract EEE record from {path.name}',
            media_file=handle_file(str(path)),
            harness_json=json.dumps(ctx.to_payload(), ensure_ascii=False),
            api_name='/run_inkling_media',
        )
        latency = time.perf_counter() - t0
        self.seconds_used_today += max(latency, 1.0)
        text = result if isinstance(result, str) else json.dumps(result)
        return ModelResponse(
            text=text,
            model_id=self.space_id,
            backend=self.name,
            parsed=_try_parse_json(text),
            latency_s=latency,
        )
