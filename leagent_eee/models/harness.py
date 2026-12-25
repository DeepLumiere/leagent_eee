"""Pre-loaded EEE harness, record/adapter templates, and daemon hooks for model backends."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from leagent_eee.schema_access import (
    build_record_skeleton,
    describe_schema_summary,
    get_schema_version,
    schema_json,
)

# Dynamically derived from every_eval_ever/schemas/eval.schema.json (never hardcoded).
RECORD_TEMPLATE: dict[str, Any] = build_record_skeleton('eval.schema.json')

ADAPTER_TEMPLATE = '''\
"""Auto-generated EEE adapter for {benchmark_name}."""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    SourceConversionResult,
    SourceRecordFailure,
    default_failure_report_path,
    fetch_json,
    raw_capture,
    save_evaluation_logs,
    save_failure_report,
)


def emit_source_version() -> str:
    # MUST fetch real upstream state (ETag/Last-Modified/commit SHA/body hash), never a static literal or URL hash.
    raise NotImplementedError("Implement real upstream version token fetching")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="{benchmark_name} EEE adapter")
    parser.add_argument("--output-dir", required=False)
    parser.add_argument("--emit-source-version", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.emit_source_version:
        print(emit_source_version())
        return 0
    if not args.output_dir:
        raise ValueError("--output-dir is required unless --emit-source-version is set")
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    # Build EvaluationLog instances using SCHEMA_VERSION and write via save_evaluation_logs(...).
    # Track failures with SourceConversionResult / SourceRecordFailure / save_failure_report(...).
    raise NotImplementedError("Implement adapter extraction using every_eval_ever.helpers")


if __name__ == "__main__":
    raise SystemExit(main())
'''


def get_adapter_contract_summary() -> str:
    """Return concise reference contract with live ``every_eval_ever.helpers`` signatures."""
    import inspect
    from every_eval_ever import helpers as eee_helpers

    version = get_schema_version()
    helper_names = (
        'require_identity',
        'require_finite_number',
        'get_developer',
        'get_model_id',
        'make_source_metadata',
        'make_metric_config',
        'make_model_info',
        'make_evaluation_result',
        'SourceRecordFailure',
        'SourceConversionResult',
        'EvaluationLogOutput',
        'save_evaluation_logs',
        'save_failure_report',
        'default_failure_report_path',
        'fetch_json',
        'fetch_csv',
    )
    sigs: list[str] = []
    for name in helper_names:
        obj = getattr(eee_helpers, name, None)
        if obj is not None:
            try:
                sigs.append(f'  - {name}{inspect.signature(obj)}')
            except (TypeError, ValueError):
                sigs.append(f'  - {name}')
    sig_block = '\n'.join(sigs)
    all_exports = ', '.join(sorted(getattr(eee_helpers, '__all__', ())))
    return (
        f'Target schema: every_eval_ever/schemas/eval.schema.json (version={version})\n'
        f'ONLY valid imports from `every_eval_ever.helpers`: {all_exports}\n'
        '(Do NOT import `fetch_html` or `parse_args` from `every_eval_ever.helpers` — they do not exist there!)\n'
        'Use `every_eval_ever.eval_types` (`EvaluationLog`, `EvaluationResult`, `EvalLibrary`, `MetricConfig`, '
        '`ModelInfo`, `ScoreDetails`, `SourceDataUrl`, `SourceMetadata`) OR exact helper signatures below '
        '(NEVER guess undocumented kwargs!):\n'
        f'{sig_block}\n'
        'Expose `parse_args(argv=None)` with optional `--output-dir` and `--emit-source-version` '
        '(must return upstream content hash/ETag/SHA, never static literal or URL-only hash).'
    )


@dataclass(frozen=True)
class DaemonHooks:
    """Background runner / daemon callback hooks for Inkling-2-Mini & orchestrator."""

    state_repo_id: str = 'deeplumiere/leagent_eee'
    datastore_repo_id: str = 'deeplumiere/EEE_datastore'
    on_record_extracted_queue: str = 'queue/discovered_backlog.jsonl'
    on_audit_ticket_queue: str = 'audits/improvement_tickets.jsonl'
    on_registry_approval_queue: str = 'registry_overlay/pending_approvals.jsonl'
    auto_validate_with_eee: bool = True


@dataclass(frozen=True)
class HarnessContext:
    """Bundled EEE schema, templates, and daemon hooks passed to model backends."""

    schema_version: str
    eval_schema: dict[str, Any]
    record_template: dict[str, Any] = field(default_factory=lambda: dict(RECORD_TEMPLATE))
    adapter_template: str = ADAPTER_TEMPLATE
    daemon_hooks: DaemonHooks = field(default_factory=DaemonHooks)

    def to_payload(self) -> dict[str, Any]:
        """Serialize harness context for remote Space / API transport."""
        return {
            'schema_version': self.schema_version,
            'eval_schema_keys': list(self.eval_schema.get('properties', {}).keys()),
            'record_template': self.record_template,
            'adapter_template': self.adapter_template,
            'daemon_hooks': {
                'state_repo_id': self.daemon_hooks.state_repo_id,
                'datastore_repo_id': self.daemon_hooks.datastore_repo_id,
                'on_record_extracted_queue': self.daemon_hooks.on_record_extracted_queue,
                'on_audit_ticket_queue': self.daemon_hooks.on_audit_ticket_queue,
                'on_registry_approval_queue': self.daemon_hooks.on_registry_approval_queue,
                'auto_validate_with_eee': self.daemon_hooks.auto_validate_with_eee,
            },
        }


def build_default_harness_context(
    *,
    state_repo_id: str = 'deeplumiere/leagent_eee',
    datastore_repo_id: str = 'deeplumiere/EEE_datastore',
) -> HarnessContext:
    """Load bundled ``eval.schema.json`` and construct a ready-to-use HarnessContext."""
    eval_schema = schema_json('eval.schema.json')
    version = get_schema_version()
    template = dict(RECORD_TEMPLATE)
    template['schema_version'] = version
    return HarnessContext(
        schema_version=version,
        eval_schema=eval_schema,
        record_template=template,
        adapter_template=ADAPTER_TEMPLATE,
        daemon_hooks=DaemonHooks(
            state_repo_id=state_repo_id,
            datastore_repo_id=datastore_repo_id,
        ),
    )


def render_extraction_prompt(
    source_text: str,
    *,
    source_url: str = '',
    harness: HarnessContext | None = None,
) -> str:
    """Build a compact prompt referencing ``every_eval_ever/schemas`` instead of duplicating it."""
    ctx = harness or build_default_harness_context()
    summary = describe_schema_summary('eval.schema.json')
    return (
        'You are an EveryEvalEver (EEE) extraction agent.\n'
        f'Schema source: every_eval_ever/schemas/eval.schema.json (version={ctx.schema_version})\n'
        f'Required top-level keys: {", ".join(summary["required"])}\n'
        f'Allowed top-level keys: {", ".join(summary["top_level_properties"].keys())}\n'
        f'additionalProperties: {summary["additionalProperties"]}\n'
        f'Daemon target datastore: {ctx.daemon_hooks.datastore_repo_id}\n'
        f'Source URL: {source_url or "N/A"}\n\n'
        'Schema structure summary (derived live from eval.schema.json):\n'
        f'{json.dumps(summary, indent=2)}\n\n'
        'Extract all benchmark evaluation results from the source below as valid JSON '
        'conforming to eval.schema.json (single object or list of objects under "records"). '
        'Do NOT invent scores or placeholder models.\n\n'
        f'{source_text}'
    )
