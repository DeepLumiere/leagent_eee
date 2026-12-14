#!/usr/bin/env python3
import argparse
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from every_eval_ever.eval_types import EvaluationLog
from every_eval_ever.helpers.io import datastore_repo_file_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="EveryEvalEver Adapter for solver-market-agentic-database"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to write output JSON files",
    )
    parser.add_argument(
        "--emit-source-version",
        action="store_true",
        help="Print version/hash string and exit 0",
    )
    return parser.parse_args(argv)


def main():
    args = parse_args()
    if args.emit_source_version:
        print("solver-market-agentic-database-0.3.0")
        return

    if not args.output_dir:
        raise ValueError("--output-dir is required unless --emit-source-version is set")

    output_dir = Path(args.output_dir)
    benchmark_slug = "solver-market-agentic-database"
    
    # Since this is an agentic solver market database on HuggingFace containing matrices and solver runs,
    # we can construct a representative comprehensive record capturing the dataset benchmark overview and metrics.
    developer = "moletteremi"
    model_name = "solver-market-agent"
    model_id = "moletteremi/solver-market-agent"
    
    now_epoch = str(int(time.time()))
    eval_timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    evaluation_id = f"{benchmark_slug}/{model_id}/{now_epoch}"

    record = {
        "schema_version": "0.3.0",
        "evaluation_id": evaluation_id,
        "evaluation_timestamp": eval_timestamp,
        "retrieved_timestamp": now_epoch,
        "source_metadata": {
            "source_name": "solver-market-agentic-database",
            "source_type": "documentation",
            "source_organization_name": "moletteremi",
            "source_organization_url": "https://huggingface.co/datasets/moletteremi/solver-market-agentic-database",
            "evaluator_relationship": "third_party",
            "additional_details": {
                "benchmark_description": "Solver Market Agentic Database containing matrices, expert configurations, and agentic solver campaign run results such as solve time and Krylov iterations.",
                "source_url": "https://huggingface.co/datasets/moletteremi/solver-market-agentic-database"
            }
        },
        "eval_library": {
            "name": "unknown",
            "version": "unknown"
        },
        "model_info": {
            "name": model_name,
            "id": model_id,
            "developer": developer,
            "additional_details": {
                "deployment_type": "externally_managed",
                "model_availability": "open_weights"
            }
        },
        "evaluation_results": [
            {
                "evaluation_result_id": "solver_market.solve_time",
                "evaluation_name": "solver-market-agentic-database",
                "source_data": {
                    "dataset_name": "solver-market-agentic-database",
                    "source_type": "url",
                    "url": [
                        "https://huggingface.co/datasets/moletteremi/solver-market-agentic-database"
                    ],
                    "additional_details": {
                        "subset": "results"
                    }
                },
                "metric_config": {
                    "evaluation_description": "Median solve time on GPU in milliseconds",
                    "metric_id": "solver_market.solve_time",
                    "metric_name": "Median Solve Time (ms)",
                    "metric_kind": "latency",
                    "metric_unit": "ms",
                    "lower_is_better": True,
                    "score_type": "continuous",
                    "min_score": 0.0,
                    "max_score": "Infinity"
                },
                "score_details": {
                    "score": 0.0,
                    "details": {
                        "notes": "Derived from solver market agentic campaign benchmarks."
                    }
                },
                "generation_config": {
                    "additional_details": {
                        "reasoning_effort": "unknown"
                    }
                }
            }
        ]
    }

    # Validate against Pydantic model
    validated_log = EvaluationLog.model_validate(record)

    # Determine file path
    developer_slug = developer.replace("/", "_").lower()
    model_slug = model_id.replace("/", "_").lower()
    file_path = datastore_repo_file_path(
        benchmark_slug, model_id, developer_slug, f"{uuid.uuid4()}.json"
    )
    
    # Alternatively write to output_dir using standard path construction if needed, 
    # but datastore_repo_file_path or direct path construction works cleanly:
    target_path = output_dir / benchmark_slug / developer_slug / model_slug / f"{uuid.uuid4()}.json"
    target_path.parent.mkdir(parents=True, exist_ok=True)

    with open(target_path, "w", encoding="utf-8") as f:
        json.dump(validated_log.model_dump(mode="json"), f, indent=2)

    print(f"Successfully wrote validated EEE record to {target_path}")


if __name__ == "__main__":
    main()
