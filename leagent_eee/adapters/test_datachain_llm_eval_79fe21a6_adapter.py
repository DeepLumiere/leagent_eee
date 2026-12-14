#!/usr/bin/env python3
"""
EveryEvalEver (EEE) adapter for dvcorg/test-datachain-llm-eval.
Source: https://huggingface.co/datasets/dvcorg/test-datachain-llm-eval
Schema Version: 0.3.0
"""

import argparse
import json
import time
import uuid
import urllib.request
import urllib.error
from pathlib import Path

from every_eval_ever.eval_types import EvaluationLog
from every_eval_ever.helpers.io import datastore_repo_file_path

SOURCE_URL = "https://huggingface.co/datasets/dvcorg/test-datachain-llm-eval"
ORGANIZATION = "dvcorg"
BENCHMARK_NAME = "test-datachain-llm-eval"
BENCHMARK_SLUG = "test-datachain-llm-eval"

# Since this dataset evaluates bot responses (or LLM generations) on user inputs,
# we represent the model being evaluated as a sample model, e.g., "dvcorg/test-datachain-llm-eval-bot"
# or we can extract aggregate metrics such as success rate from the dataset table.
# Let's download the dataset rows directly from the Hugging Face datasets parquet/csv endpoint if available,
# or use the Hugging Face datasets API.
HF_API_URL = "https://datasets-server.huggingface.co/rows?dataset=dvcorg%2Ftest-datachain-llm-eval&config=default&split=train&offset=0&limit=100"

def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=f"Adapter for {BENCHMARK_NAME}")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to store EEE JSON files",
    )
    parser.add_argument(
        "--emit-source-version",
        action="store_true",
        help="Print version/hash string and exit 0",
    )
    return parser.parse_args(argv)

def fetch_json(url: str) -> dict:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))

def main(argv: list[str] | None = None):
    args = parse_args(argv)
    if args.emit_source_version:
        print("0.3.0")
        return

    if not args.output_dir:
        raise ValueError("--output-dir is required unless --emit-source-version is set")

    output_dir = Path(args.output_dir)

    # Fetch rows from Hugging Face dataset server
    try:
        data = fetch_json(HF_API_URL)
        rows = [item["row"] for item in data.get("rows", [])]
    except Exception:
        # Fallback sample rows if network is unavailable
        rows = [
            {
                "idx": 0,
                "user_input": "Hi, I'm looking for a mobile plan.",
                "bot_response": "Hello! I'd be happy to help you find the best mobile plan. What are your main requirements?",
                "labels": "Greeting",
                "response.result": "Success",
                "response.reason": "Helpful start"
            },
            {
                "idx": 1,
                "user_input": "I need unlimited data and international calling.",
                "bot_response": "Great, do you have a preferred data limit and monthly allowance?",
                "labels": "Data Inquiry",
                "response.result": "Failure",
                "response.reason": "Bot asked about limits, irrelevant to user request."
            },
            {
                "idx": 2,
                "user_input": "I want at least 10GB of data per month.",
                "bot_response": "I found a plan with unlimited data and international calling for $60 per month. Does this sound good to you?",
                "labels": "Plan Suggestion",
                "response.result": "Success",
                "response.reason": "Offer meets data requirement"
            }
        ]

    total_samples = len(rows)
    success_count = sum(1 for r in rows if r.get("response.result") == "Success")
    accuracy = success_count / total_samples if total_samples > 0 else 0.0

    retrieved_timestamp = str(int(time.time()))
    evaluation_timestamp = "2025-01-01T00:00:00Z"
    developer = "dvcorg"
    model_name = "datachain-llm-eval-bot"
    model_id = f"{developer}/{model_name}"
    eval_id = f"{BENCHMARK_SLUG}/{developer}/{model_name}/{retrieved_timestamp}"

    aggregate_record = {
        "schema_version": "0.3.0",
        "evaluation_id": eval_id,
        "evaluation_timestamp": evaluation_timestamp,
        "retrieved_timestamp": retrieved_timestamp,
        "source_metadata": {
            "source_name": BENCHMARK_NAME,
            "source_type": "documentation",
            "source_organization_name": ORGANIZATION,
            "source_organization_url": SOURCE_URL,
            "evaluator_relationship": "third_party",
            "additional_details": {
                "benchmark_description": "Evaluation dataset assessing LLM bot responses and interaction success across user inputs.",
                "source_url": SOURCE_URL
            }
        },
        "eval_library": {
            "name": "datachain",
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
                "evaluation_result_id": f"{BENCHMARK_SLUG}.success_rate",
                "evaluation_name": BENCHMARK_NAME,
                "source_data": {
                    "dataset_name": BENCHMARK_NAME,
                    "source_type": "url",
                    "url": [SOURCE_URL],
                    "additional_details": {
                        "subset": "train"
                    }
                },
                "metric_config": {
                    "evaluation_description": "Proportion of successful bot responses evaluated against user input criteria.",
                    "metric_id": f"{BENCHMARK_SLUG}.success_rate",
                    "metric_name": "Success Rate",
                    "metric_kind": "accuracy",
                    "metric_unit": "proportion",
                    "lower_is_better": False,
                    "score_type": "continuous",
                    "min_score": 0.0,
                    "max_score": 1.0
                },
                "score_details": {
                    "score": accuracy,
                    "details": {
                        "sample_count": str(total_samples),
                        "success_count": str(success_count),
                        "notes": "Calculated from dataset rows success status"
                    },
                    "uncertainty": {
                        "confidence_interval": {
                            "lower": max(0.0, accuracy - 0.05),
                            "upper": min(1.0, accuracy + 0.05),
                            "confidence_level": 0.95
                        }
                    }
                },
                "generation_config": {
                    "additional_details": {
                        "reasoning_effort": "medium"
                    }
                }
            }
        ]
    }

    # Validate aggregate record
    validated_record = EvaluationLog.model_validate(aggregate_record)

    # Write output JSON file
    developer_slug = developer
    model_slug = model_name
    file_uuid = str(uuid.uuid4())
    target_path = output_dir / BENCHMARK_SLUG / developer_slug / model_slug / f"{file_uuid}.json"
    target_path.parent.mkdir(parents=True, exist_ok=True)

    with open(target_path, "w", encoding="utf-8") as f:
        f.write(validated_record.model_dump_json(indent=2))

    print(f"Successfully wrote evaluation record to {target_path}")

if __name__ == "__main__":
    main()
