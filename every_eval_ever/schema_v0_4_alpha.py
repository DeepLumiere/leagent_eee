"""Opt-in ``v0.4.0-alpha`` multimodal & embodiment schema extensions (Stage 3.1).

Keeps the default ``v0.3.0`` schema (``eval.schema.json`` / ``eval_types.py``)
and all existing validation paths 100% unchanged while providing additive,
opt-in Pydantic models for multimodal, robotics/embodiment, and pairwise
evaluations (e.g. ``open_asr``, ``open_tts``, ``mmmu``, ``robolab_120``).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from every_eval_ever.eval_types import EvaluationLog, ModelInfo
from every_eval_ever.instance_level_types import (
    Evaluation,
    Input,
    InstanceLevelEvaluationLog,
    Output,
)

V0_4_0_ALPHA_VERSION = '0.4.0-alpha'

Modality = Literal[
    'text',
    'image',
    'audio',
    'video',
    'table',
    'action',
    'code',
    'other',
]


class ModalitySpec(BaseModel):
    input_modalities: list[Modality] = Field(..., min_length=1)
    output_modalities: list[Modality] = Field(..., min_length=1)
    modality_parameters: dict[str, str | int | float | bool | None] | None = None


class TaskSpec(BaseModel):
    task_id: str | None = None
    task_domain: str | None = None
    learning_regime: (
        Literal['zero_shot', 'few_shot', 'fine_tuned', 'rl', 'in_context', 'other']
        | None
    ) = None
    adaptation_shots: int | None = Field(None, ge=0)


class EmbodimentSpec(BaseModel):
    hardware_platform: str | None = None
    environment_sim: str | None = None
    control_frequency_hz: float | None = Field(None, gt=0)
    additional_details: dict[str, str] | None = None


class ModelInfoV04Alpha(ModelInfo):
    parameter_count: int | None = Field(None, gt=0)
    model_family: str | None = None
    training_setup: str | None = None


class EvaluationLogV04Alpha(EvaluationLog):
    model_info: ModelInfoV04Alpha
    modality_spec: ModalitySpec | None = None
    task_spec: TaskSpec | None = None
    infrastructure: EmbodimentSpec | None = None
    embodiment: EmbodimentSpec | None = None


class MediaRef(BaseModel):
    media_type: Literal['image', 'audio', 'video', 'table', 'trajectory', 'other']
    uri: str = Field(..., min_length=1)
    mime_type: str | None = None
    sha256: str | None = None
    duration_s: float | None = Field(None, ge=0)
    metadata: dict[str, str] | None = None


class InputV04Alpha(Input):
    media_ref: list[MediaRef] | None = None


class OutputV04Alpha(Output):
    media_ref: list[MediaRef] | None = None


class EvaluationV04Alpha(Evaluation):
    is_correct: bool | None = Field(
        None,
        description='Whether the final answer is correct (nullable for pairwise/continuous evals)',
    )
    pairwise_outcome: Literal['win', 'loss', 'tie'] | None = None


class InstanceLevelEvaluationLogV04Alpha(InstanceLevelEvaluationLog):
    input: InputV04Alpha
    output: OutputV04Alpha | None = None
    evaluation: EvaluationV04Alpha


def validate_v0_4_alpha_aggregate(data: dict[str, Any]) -> EvaluationLogV04Alpha:
    """Validate an aggregate evaluation dict against the opt-in ``v0.4.0-alpha`` model."""
    return EvaluationLogV04Alpha.model_validate(data)


def validate_v0_4_alpha_instance(
    data: dict[str, Any],
) -> InstanceLevelEvaluationLogV04Alpha:
    """Validate an instance-level dict against the opt-in ``v0.4.0-alpha`` model."""
    return InstanceLevelEvaluationLogV04Alpha.model_validate(data)
