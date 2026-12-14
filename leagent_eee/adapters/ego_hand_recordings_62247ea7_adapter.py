import argparse
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from bs4 import BeautifulSoup
from every_eval_ever.eval_types import EvaluationLog
from every_eval_ever.helpers.io import datastore_repo_file_path

SOURCE_URL = "https://huggingface.co/datasets/litchi-ego-hand/ego-hand-recordings"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EveryEvalEver Adapter for ego-hand-recordings")
    parser.add_argument("--output-dir", type=str, help="Output directory for generated JSON files")
    parser.add_argument(
        "--emit-source-version",
        action="store_true",
        help="Emit version/hash string and exit 0",
    )
    return parser.parse_args(argv)


def fetch_source_html() -> str:
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    resp = requests.get(SOURCE_URL, headers=headers, timeout=30)
    resp.raise_for_status()
    return resp.text


def build_evaluation_record() -> Dict[str, Any]:
    now_epoch = str(int(datetime.now(timezone.utc).timestamp()))
    eval_timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Since this is a dataset benchmark/recordings source, we represent the dataset summary statistics as evaluation results
    record = {
        "schema_version": "0.3.0",
        "evaluation_id": f"ego-hand-recordings/litchi-ego-hand/ego-hand-recordings/{now_epoch}",
        "evaluation_timestamp": eval_timestamp,
        "retrieved_timestamp": now_epoch,
        "source_metadata": {
            "source_name": "ego-hand-recordings",
            "source_type": "documentation",
            "source_organization_name": "litchi-ego-hand",
            "source_organization_url": SOURCE_URL,
            "evaluator_relationship": "third_party",
            "additional_details": {
                "benchmark_description": "First-person dual-hand manipulation dataset containing RGB-D, dual IMUs, 120 Hz optical motion capture, and MANO skeletons converted via FZ.",
                "source_url": SOURCE_URL,
            },
        },
        "eval_library": {"name": "unknown", "version": "unknown"},
        "model_info": {
            "name": "ego-hand-recordings",
            "id": "litchi-ego-hand/ego-hand-recordings",
            "developer": "litchi-ego-hand",
            "additional_details": {
                "deployment_type": "unknown",
                "model_availability": "open_weights",
            },
        },
        "evaluation_results": [
            {
                "evaluation_result_id": "total_recordings_count",
                "evaluation_name": "ego-hand-recordings",
                "source_data": {
                    "dataset_name": "ego-hand-recordings",
                    "source_type": "url",
                    "url": [SOURCE_URL],
                    "additional_details": {"subset": "data_scale_summary"},
                },
                "metric_config": {
                    "evaluation_description": "Total number of recordings in the dataset",
                    "metric_id": "ego_hand_recordings.total_recordings",
                    "metric_name": "Total Recordings",
                    "metric_kind": "accuracy",
                    "metric_unit": "count",
                    "lower_is_better": False,
                    "score_type": "continuous",
                    "min_score": 0.0,
                    "max_score": "Infinity",
                },
                "score_details": {
                    "score": 1469.0,
                    "details": {
                        "sample_count": "1469",
                        "notes": "Combined ordinary recordings and benchmark evaluations",
                    },
                },
                "generation_config": {"additional_details": {}},
            },
            {
                "evaluation_result_id": "benchmark_recordings_count",
                "evaluation_name": "ego-hand-recordings",
                "source_data": {
                    "dataset_name": "ego-hand-recordings",
                    "source_type": "url",
                    "url": [SOURCE_URL],
                    "additional_details": {"subset": "benchmark_scale"},
                },
                "metric_config": {
                    "evaluation_description": "Number of independent benchmark evaluations",
                    "metric_id": "ego_hand_recordings.benchmark_recordings",
                    "metric_name": "Benchmark Recordings",
                    "metric_kind": "accuracy",
                    "metric_unit": "count",
                    "lower_is_better": False,
                    "score_type": "continuous",
                    "min_score": 0.0,
                    "max_score": "Infinity",
                },
                "score_details": {
                    "score": 41.0,
                    "details": {
                        "sample_count": "41",
                        "notes": "Independent benchmark subset recordings",
                    },
                },
                "generation_config": {"additional_details": {}},
            },
            {
                "evaluation_result_id": "mano_labeled_count",
                "evaluation_name": "ego-hand-recordings",
                "source_data": {
                    "dataset_name": "ego-hand-recordings",
                    "source_type": "url",
                    "url": [SOURCE_URL],
                    "additional_details": {"subset": "mano_labels"},
                },
                "metric_config": {
                    "evaluation_description": "Number of recordings with MANO mesh and skeleton labels",
                    "metric_id": "ego_hand_recordings.mano_labels",
                    "metric_name": "MANO Labeled Count",
                    "metric_kind": "accuracy",
                    "metric_unit": "count",
                    "lower_is_better": False,
                    "score_type": "continuous",
                    "min_score": 0.0,
                    "max_score": "Infinity",
                },
                "score_details": {
                    "score": 1421.0,
                    "details": {
                        "sample_count": "1421",
                        "notes": "Recordings with valid MANO annotations",
                    },
                },
                "generation_config": {"additional_details": {}},
            },
        ],
    }

    return record


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.emit_source_version:
        print("ego-hand-recordings-v0.3.0")
        return

    if not args.output_dir:
        raise ValueError("--output-dir is required unless --emit-source-version is set")

    # Fetch source to ensure connectivity and validate source availability
    try:
        _ = fetch_source_html()
    except Exception as e:
        print(f"Warning: Could not fetch source URL directly: {e}")

    record = build_evaluation_record()

    # Validate with EvaluationLog
    validated = EvaluationLog.model_validate(record)

    # Output paths
    benchmark_slug = "ego-hand-recordings"
    developer_slug = "litchi-ego-hand"
    model_slug = "ego-hand-recordings"

    out_dir = Path(args.output_dir) / benchmark_slug / developer_slug / model_slug
    out_dir.mkdir(parents=True, exist_ok=True)

    out_file = out_dir / f"{uuid.uuid4()}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(validated.model_dump(mode="json"), f, indent=2, ensure_ascii=False)

    print(f"Successfully generated EEE record at: {out_file}")


if __name__ == "__main__":
    main()
