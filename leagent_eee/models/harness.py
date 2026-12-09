"""Pre-loaded EEE harness, record/adapter templates, and daemon hooks for model backends."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from every_eval_ever.schema import get_schema_version, schema_json

RECORD_TEMPLATE: dict[str, Any] = {
    'schema_version': '0.3.0',
    'evaluation_id': '<benchmark>/<developer/model>/<unix_epoch>',
    'evaluation_timestamp': '<YYYY-MM-DDTHH:MM:SSZ>',
    'retrieved_timestamp': '<unix_epoch_seconds_str>',
    'source_metadata': {
        'source_name': '<source_name>',
        'source_type': 'documentation',
        'source_organization_name': '<organization>',
        'source_organization_url': '<url>',
        'evaluator_relationship': 'third_party',
        'additional_details': {
            'benchmark_description': '<concise_summary_of_benchmark_and_methodology>',
            'source_url': '<source_url>',
        },
    },
    'eval_library': {'name': 'leagent_eee', 'version': '0.1.0'},
    'model_info': {
        'name': '<model_name>',
        'id': '<developer/model>',
        'developer': '<developer>',
        'additional_details': {
            'deployment_type': '<self_deployed|externally_managed|unknown>',
            'model_availability': '<open_weights|closed_weights|unknown>',
        },
    },
    'evaluation_results': [
        {
            'evaluation_result_id': '<metric_id>',
            'evaluation_name': '<benchmark_name>',
            'source_data': {
                'dataset_name': '<benchmark_name>',
                'source_type': 'url',
                'url': ['<source_url>'],
                'additional_details': {'subset': '<optional_subset_or_table_name>'},
            },
            'metric_config': {
                'evaluation_description': '<detailed_description_of_what_this_metric_measures>',
                'metric_id': '<canonical_metric_id>',
                'metric_name': '<metric_display_name>',
                'metric_kind': 'accuracy',
                'metric_unit': 'proportion',
                'lower_is_better': False,
                'score_type': 'continuous',
                'min_score': 0.0,
                'max_score': 1.0,
            },
            'score_details': {
                'score': 0.0,
                'details': {'sample_count': '<optional_n>', 'notes': '<optional_context>'},
                'uncertainty': {
                    'confidence_interval': {
                        'lower': 0.0,
                        'upper': 0.0,
                        'confidence_level': 0.95,
                    }
                },
            },
            'generation_config': {
                'additional_details': {'reasoning_effort': '<optional_effort_level>'},
            },
        }
    ],
}

ADAPTER_TEMPLATE = '''\
"""Auto-generated EEE adapter for {benchmark_name}."""
from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path


def emit_source_version() -> str:
    return "{source_version}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="{benchmark_name} EEE adapter")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--emit-source-version", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.emit_source_version:
        print(emit_source_version())
        return 0
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    # Write validated records at <output-dir>/<developer>/<model>/<uuid4>.json
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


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
    """Build a compact, template-grounded extraction prompt."""
    ctx = harness or build_default_harness_context()
    top_keys = ', '.join(ctx.eval_schema.get('properties', {}).keys())
    return (
        'You are an EveryEvalEver (EEE) extraction agent.\n'
        f'Target schema version: {ctx.schema_version}\n'
        f'Allowed top-level schema keys: {top_keys}\n'
        f'Daemon target datastore: {ctx.daemon_hooks.datastore_repo_id}\n'
        f'Source URL: {source_url or "N/A"}\n\n'
        'Use this canonical EEE record template:\n'
        f'{json.dumps(ctx.record_template, indent=2)}\n\n'
        'Extract all benchmark evaluation results from the source below as valid JSON '
        'conforming to the template (single object or list of objects under "records"):\n\n'
        f'{source_text}'
    )
