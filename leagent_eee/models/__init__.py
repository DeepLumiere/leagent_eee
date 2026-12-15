"""Modular model backend registry for leagent_eee."""

from __future__ import annotations

from typing import Any

from leagent_eee.config import LeagentConfig
from leagent_eee.models.base import ModelBackend, ModelResponse
from leagent_eee.models.gemini import GeminiBackend
from leagent_eee.models.hf_inference import HFInferenceBackend
from leagent_eee.models.harness import (
    ADAPTER_TEMPLATE,
    RECORD_TEMPLATE,
    DaemonHooks,
    HarnessContext,
    build_default_harness_context,
    render_extraction_prompt,
)
from leagent_eee.models.hf_zerogpu import (
    InklingZeroGPUBackend,
    UnstructuredOnlyGuardError,
    ZeroGPUBudgetExceededError,
)


def get_backend(
    name: str | None = None,
    config: LeagentConfig | None = None,
    **kwargs: Any,
) -> ModelBackend:
    """Instantiate a modular ModelBackend by name (``gemini``, ``hf_inference``, or ``hf_zerogpu``)."""
    cfg = config or LeagentConfig.from_env()
    selected = name if name is not None else cfg.model_backend
    normalized = selected.strip().lower()
    if normalized == 'gemini':
        return GeminiBackend(config=cfg, **kwargs)
    if normalized in {
        'hf_inference',
        'hf',
        'huggingface',
        'inference_client',
        'inkling-2-small',
    }:
        return HFInferenceBackend(config=cfg, **kwargs)
    if normalized in {'hf_zerogpu', 'inkling', 'inkling-2-mini'}:
        return InklingZeroGPUBackend(config=cfg, **kwargs)
    raise ValueError(
        f'Unknown model backend {selected!r}; expected "gemini", "hf_inference", or "hf_zerogpu".'
    )


__all__ = [
    'ADAPTER_TEMPLATE',
    'DaemonHooks',
    'GeminiBackend',
    'HFInferenceBackend',
    'HarnessContext',
    'InklingZeroGPUBackend',
    'ModelBackend',
    'ModelResponse',
    'RECORD_TEMPLATE',
    'UnstructuredOnlyGuardError',
    'ZeroGPUBudgetExceededError',
    'build_default_harness_context',
    'get_backend',
    'render_extraction_prompt',
]
