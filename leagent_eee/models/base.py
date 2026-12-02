"""Abstract base interface for modular LLM/VLM backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from leagent_eee.models.harness import HarnessContext


@dataclass(frozen=True)
class ModelResponse:
    """Normalized response returned by any ModelBackend."""

    text: str
    model_id: str
    backend: str
    parsed: dict[str, Any] | list[Any] | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    latency_s: float = 0.0


class ModelBackend(ABC):
    """Modular backend interface for text generation and schema extraction."""

    name: str

    @abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> ModelResponse:
        """Generate text (or structured JSON when ``json_schema`` is given)."""

    @abstractmethod
    def extract_to_schema(
        self,
        source_text: str,
        *,
        source_url: str = '',
        harness: HarnessContext | None = None,
        is_new_unstructured: bool = True,
    ) -> ModelResponse:
        """Extract unstructured text into EEE schema-compliant JSON."""

    @abstractmethod
    def extract_from_media(
        self,
        media_path: str | Path,
        *,
        prompt: str = '',
        harness: HarnessContext | None = None,
        is_new_unstructured: bool = True,
    ) -> ModelResponse:
        """Extract benchmark results from an image/PDF/media file."""
