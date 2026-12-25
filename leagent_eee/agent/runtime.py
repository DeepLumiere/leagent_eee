"""Typed, bounded tool-calling agent runtime with persistent trace logging."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from leagent_eee.models.base import ModelBackend

_JSON_FENCE_RE = re.compile(r'^```(?:json)?\s*(.*?)\s*```$', re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ToolSpec:
    """Declarative specification for a callable agent tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]

    def to_prompt_doc(self) -> dict[str, Any]:
        return {
            'name': self.name,
            'description': self.description,
            'parameters': self.parameters,
        }


@dataclass
class AgentStepRecord:
    """Single recorded step in an agent trace."""

    step: int
    thought: str
    tool: str
    args: dict[str, Any]
    observation: str
    is_final: bool = False
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            'step': self.step,
            'thought': self.thought,
            'tool': self.tool,
            'args': self.args,
            'observation': self.observation,
            'is_final': self.is_final,
            'timestamp': self.timestamp,
        }


@dataclass
class AgentRunResult:
    """Final output and full trace of an :class:`AgentLoop` execution."""

    completed: bool
    final_output: dict[str, Any] | str | None = None
    steps_taken: int = 0
    trace: list[AgentStepRecord] = field(default_factory=list)
    error: str = ''

    def save_trace(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', encoding='utf-8') as f:
            for rec in self.trace:
                f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + '\n')


def parse_tool_envelope(raw_text: str) -> dict[str, Any] | None:
    """Extract a JSON tool-call envelope from raw LLM text."""
    text = (raw_text or '').strip()
    if not text:
        return None
    fence = _JSON_FENCE_RE.match(text)
    if fence:
        text = fence.group(1).strip()
    candidates = [text]
    lo = text.find('{')
    hi = text.rfind('}')
    if lo != -1 and hi > lo and text[lo : hi + 1] != text:
        candidates.append(text[lo : hi + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and (
            isinstance(obj.get('tool'), str)
            or isinstance(obj.get('action'), str)
            or obj.get('final') is True
        ):
            return obj
    return None


class AgentLoop:
    """Provider-agnostic, tool-using agent loop with full observation memory."""

    def __init__(
        self,
        backend: ModelBackend,
        tools: list[ToolSpec],
        *,
        system_prompt: str,
        max_steps: int = 12,
        max_obs_chars: int = 8000,
    ) -> None:
        self.backend = backend
        self.tools = {t.name: t for t in tools}
        self.system_prompt = system_prompt
        self.max_steps = max(1, int(max_steps))
        self.max_obs_chars = max(500, int(max_obs_chars))

    def _format_tools_block(self) -> str:
        docs = [t.to_prompt_doc() for t in self.tools.values()]
        return json.dumps(docs, indent=2, ensure_ascii=False)

    def _render_memory(self, trace: list[AgentStepRecord]) -> str:
        if not trace:
            return '(no steps taken yet)'
        blocks: list[str] = []
        for rec in trace:
            # Older observations stay summarized; recent 4 keep full detail (no dropped steps).
            keep_full = rec.step > max(0, len(trace) - 4)
            obs = rec.observation if keep_full else (
                rec.observation[:1000] + ' ... [truncated]' if len(rec.observation) > 1000 else rec.observation
            )
            blocks.append(
                f'Step {rec.step} | thought={rec.thought!r} | tool={rec.tool} | args={json.dumps(rec.args)}\n'
                f'Observation:\n{obs}'
            )
        return '\n\n'.join(blocks)

    def run(
        self,
        task_prompt: str,
        *,
        final_tool_names: frozenset[str] = frozenset({'finish', 'submit', 'reject_source'}),
        trace_path: Path | None = None,
    ) -> AgentRunResult:
        trace: list[AgentStepRecord] = []
        tools_block = self._format_tools_block()

        for step_num in range(1, self.max_steps + 1):
            remaining = self.max_steps - step_num
            prompt = (
                f'TASK:\n{task_prompt}\n\n'
                f'AVAILABLE TOOLS:\n{tools_block}\n\n'
                f'PROTOCOL (step {step_num}/{self.max_steps}, {remaining} left after this):\n'
                'Return ONLY a single JSON object:\n'
                '- To call a tool: {"thought": "<brief reasoning>", "tool": "<tool_name>", "args": {...}}\n'
                '- To finish: {"thought": "<brief reasoning>", "final": true, "result": {...}}\n\n'
                f'HISTORY:\n{self._render_memory(trace)}'
            )
            try:
                resp = self.backend.generate(
                    prompt,
                    system=self.system_prompt,
                    json_schema={'type': 'object'},
                )
            except Exception as exc:
                result = AgentRunResult(
                    completed=False,
                    steps_taken=step_num - 1,
                    trace=trace,
                    error=f'backend_error: {exc}',
                )
                if trace_path is not None:
                    result.save_trace(trace_path)
                return result

            envelope = parse_tool_envelope(resp.text)
            if envelope is None:
                trace.append(
                    AgentStepRecord(
                        step=step_num,
                        thought='invalid_envelope',
                        tool='_format_error',
                        args={},
                        observation=(
                            'Invalid response: expected a JSON object with either '
                            '{"tool": "...", "args": {...}} or {"final": true, "result": {...}}.'
                        ),
                    )
                )
                continue

            thought = str(envelope.get('thought') or '').strip()
            if envelope.get('final') is True:
                final_val = envelope.get('result', envelope)
                trace.append(
                    AgentStepRecord(
                        step=step_num,
                        thought=thought,
                        tool='_final',
                        args={},
                        observation='completed',
                        is_final=True,
                    )
                )
                result = AgentRunResult(
                    completed=True,
                    final_output=final_val,
                    steps_taken=step_num,
                    trace=trace,
                )
                if trace_path is not None:
                    result.save_trace(trace_path)
                return result

            tool_name = str(envelope.get('tool') or envelope.get('action') or '').strip()
            args = envelope.get('args')
            if not isinstance(args, dict):
                args = {
                    k: v
                    for k, v in envelope.items()
                    if k not in {'thought', 'tool', 'action', 'args', 'final'}
                }

            if tool_name in final_tool_names:
                trace.append(
                    AgentStepRecord(
                        step=step_num,
                        thought=thought,
                        tool=tool_name,
                        args=args,
                        observation='completed_via_final_tool',
                        is_final=True,
                    )
                )
                result = AgentRunResult(
                    completed=True,
                    final_output={'tool': tool_name, 'args': args},
                    steps_taken=step_num,
                    trace=trace,
                )
                if trace_path is not None:
                    result.save_trace(trace_path)
                return result

            spec = self.tools.get(tool_name)
            if spec is None:
                obs = f'Error: unknown tool {tool_name!r}. Available: {sorted(self.tools.keys())}'
            else:
                try:
                    raw_out = spec.handler(**args)
                    obs = raw_out if isinstance(raw_out, str) else json.dumps(raw_out, ensure_ascii=False, indent=2)
                except Exception as exc:
                    obs = f'Error executing {tool_name}: {type(exc).__name__}: {exc}'
            if len(obs) > self.max_obs_chars:
                obs = obs[: self.max_obs_chars] + f'\n... [truncated {len(obs) - self.max_obs_chars} chars]'

            trace.append(
                AgentStepRecord(
                    step=step_num,
                    thought=thought,
                    tool=tool_name,
                    args=args,
                    observation=obs,
                )
            )

        result = AgentRunResult(
            completed=False,
            steps_taken=len(trace),
            trace=trace,
            error='max_steps_exceeded',
        )
        if trace_path is not None:
            result.save_trace(trace_path)
        return result
