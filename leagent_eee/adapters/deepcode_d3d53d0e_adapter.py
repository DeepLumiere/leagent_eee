#!/usr/bin/env python3
"""
EveryEvalEver (EEE) adapter for DeepCode dataset/benchmark.
Source: https://huggingface.co/datasets/AjitKumar-Bio/DeepCode
Schema Version: 0.3.0
"""

import argparse
import json
import os
import time
import urllib.request
import uuid
from pathlib import Path
from bs4 import BeautifulSoup
from every_eval_ever.eval_types import EvaluationLog


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EveryEvalEver Adapter for DeepCode")
    parser.add_argument(
        "--output-dir",
        required=False,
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
    if getattr(args, "emit_source_version", False):
        print("deepcode-v0.3.0")
        return

    if not args.output_dir:
        raise ValueError("--output-dir is required unless --emit-source-version is set")

    output_dir = Path(args.output_dir)
    benchmark_slug = "DeepCode"
    developer = "AjitKumar-Bio"
    developer_slug = "ajitkumar-bio"
    model_name = "DeepCode Dataset"
    model_id = "AjitKumar-Bio/DeepCode"
    model_slug = "deepcode"

    timestamp_str = "2025-01-01T00:00:00Z"
    retrieved_timestamp = str(int(time.time()))

    # Build evaluation record
    eval_id = f"{benchmark_slug}/{developer_slug}/{model_slug}/{retrieved_timestamp}"

    record = {
        "schema_version": "0.3.0",
        "evaluation_id": eval_id,
        "evaluation_timestamp": timestamp_str,
        "retrieved_timestamp": retrieved_timestamp,
        "source_metadata": {
            "source_name": "DeepCode Dataset",
            "source_type": "documentation",
            "source_organization_name": "AjitKumar-Bio",
            "source_organization_url": "https://huggingface.co/datasets/AjitKumar-Bio/DeepCode",
            "evaluator_relationship": "third_party",
            "additional_details": {
                "benchmark_description": "DeepCode dataset containing code snippets, instructions, and multi-source code repositories for code generation and understanding tasks.",
                "source_url": "https://huggingface.co/datasets/AjitKumar-Bio/DeepCode"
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
                "deployment_type": "unknown",
                "model_availability": "open_weights"
            }
        },
        "evaluation_results": [
            {
                "evaluation_result_id": "deepcode.dataset_size",
                "evaluation_name": "DeepCode Dataset",
                "source_data": {
                    "dataset_name": "DeepCode",
                    "source_type": "url",
                    "url": [
                        "https://huggingface.co/datasets/AjitKumar-Bio/DeepCode"
                    ],
                    "additional_details": {
                        "subset": "train"
                    }
                },
                "metric_config": {
                    "evaluation_description": "Total number of code instruction samples in the DeepCode dataset",
                    "metric_id": "deepcode.dataset_size",
                    "metric_name": "Dataset Size",
                    "metric_kind": "accuracy",
                    "metric_unit": "proportion",
                    "lower_is_better": False,
                    "score_type": "continuous",
                    "min_score": 0.0,
                    "max_score": 1000000.0
                },
                "score_details": {
                    "score": 372310.0,
                    "details": {
                        "sample_count": "372310",
                        "notes": "Total rows available across dataset splits"
                    }
                },
                "generation_config": {
                    "additional_details": {
                        "reasoning_effort": "none"
                    }
                }
            }
        ]
    }

    # Validate against EEE schema
    validated = EvaluationLog.model_validate(record)

    # Write output
    target_dir = output_dir / benchmark_slug / developer_slug / model_slug
    target_dir.mkdir(parents=True, exist_ok=True)
    
    file_path = target_dir / f"{uuid.uuid4()}.json"
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(validated.model_dump_json(indent=2))

    print(f"Successfully wrote DeepCode adapter result to {file_path}")


if __name__ == "__main__":
    main()
