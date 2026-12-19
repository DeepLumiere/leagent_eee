"""Task/modality classification and policy evaluation for discovery and EEE records."""

from __future__ import annotations

import re
from typing import Any

DEFAULT_ALLOWED_TASKS: tuple[str, ...] = ('llm',)
VALID_DISALLOWED_TASK_POLICIES: frozenset[str] = frozenset({'defer', 'tag_and_ingest'})

_TASK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        'robotics',
        re.compile(
            r'\b(?:robotics?|embodied\s+ai|manipulation|locomotion|teleoperation|humanoid|'
            r'sim[- ]to[- ]real|grasp(?:ing)?|vla|vision[- ]language[- ]action)\b',
            re.IGNORECASE,
        ),
    ),
    (
        'multimodal',
        re.compile(
            r'\b(?:multimodal|multi[- ]modal|vlm|vlms|vision[- ]language|visual[- ]question|'
            r'video[- ]mme|video[- ]qa|text[- ]to[- ]image|text[- ]to[- ]video|image[- ]text|'
            r'ocrbench|gui[- ]agent|computer[- ]use)\b',
            re.IGNORECASE,
        ),
    ),
    (
        'audio',
        re.compile(
            r'\b(?:speech[- ]recognition|asr|text[- ]to[- ]speech|tts|audio[- ]language|'
            r'spoken[- ]dialogue|voice[- ]eval)\b',
            re.IGNORECASE,
        ),
    ),
    (
        'vision',
        re.compile(
            r'\b(?:object[- ]detection|semantic[- ]segmentation|pose[- ]estimation|'
            r'3d[- ]reconstruction|point[- ]cloud|depth[- ]estimation|image[- ]classification)\b',
            re.IGNORECASE,
        ),
    ),
    (
        'llm',
        re.compile(
            r'\b(?:llm|llms|language[- ]model|text[- ]generation|chat|reasoning|coding|'
            r'code[- ]generation|swe[- ]bench|math|mmlu|tool[- ]use|function[- ]calling|'
            r'agentic|instruction[- ]following|rag|qa|nlp|hallucination)\b',
            re.IGNORECASE,
        ),
    ),
)


def classify_eval_task(
    title: str = '',
    description: str = '',
    url: str = '',
    *,
    categories: list[str] | tuple[str, ...] | None = None,
    explicit_task: str | None = None,
) -> str:
    """Classify an evaluation source or benchmark into a normalized task label.

    Returns one of ``'llm'``, ``'multimodal'``, ``'robotics'``, ``'audio'``,
    ``'vision'``, or ``'other'``.
    """
    if explicit_task and str(explicit_task).strip():
        norm = str(explicit_task).strip().lower()
        if norm in {'llm', 'multimodal', 'robotics', 'audio', 'vision', 'other'}:
            return norm

    cat_set = {str(c).strip().lower() for c in (categories or ()) if str(c).strip()}
    text = f'{title} {description} {url}'.strip()

    for task_name, pattern in _TASK_PATTERNS:
        if pattern.search(text):
            return task_name

    if 'cs.ro' in cat_set:
        return 'robotics'
    if 'cs.cv' in cat_set and not (cat_set & {'cs.cl'}):
        return 'vision'
    if 'cs.sd' in cat_set or 'eess.as' in cat_set:
        return 'audio'
    if cat_set & {'cs.cl', 'cs.lg', 'cs.ai'}:
        return 'llm'

    return 'llm' if not text else 'other'


def is_task_allowed(
    task: str,
    allowed_tasks: list[str] | tuple[str, ...] | None = None,
) -> bool:
    """Return True if ``task`` is permitted by ``allowed_tasks`` (or ``'all'`` is set)."""
    eff = [str(t).strip().lower() for t in (allowed_tasks or DEFAULT_ALLOWED_TASKS) if str(t).strip()]
    if not eff or 'all' in eff or '*' in eff:
        return True
    return task.strip().lower() in eff


def stamp_task_additional_details(
    record: dict[str, Any],
    task: str,
) -> dict[str, Any]:
    """Ensure ``additional_details['task'] = task`` is stamped on EEE record metadata."""
    clean_task = (task or 'other').strip().lower() or 'other'

    sm = record.get('source_metadata')
    if isinstance(sm, dict):
        sm_details = sm.setdefault('additional_details', {})
        if isinstance(sm_details, dict) and not sm_details.get('task'):
            sm_details['task'] = clean_task

    results = record.get('evaluation_results')
    if isinstance(results, list):
        for er in results:
            if not isinstance(er, dict):
                continue
            sd = er.get('source_data')
            if isinstance(sd, dict):
                sd_details = sd.setdefault('additional_details', {})
                if isinstance(sd_details, dict) and not sd_details.get('task'):
                    sd_details['task'] = clean_task

    return record
