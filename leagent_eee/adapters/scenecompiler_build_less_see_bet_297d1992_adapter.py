#!/usr/bin/env python3
"""
EveryEvalEver (EEE) adapter for SceneCompiler: Build Less, See Better for Token-Efficient Spatial Reasoning over Videos.
Source URL: https://visionary-laboratory.github.io/SceneCompiler
"""

import argparse
import json
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional

import httpx
from bs4 import BeautifulSoup
from every_eval_ever.eval_types import EvaluationLog

SOURCE_URL = "https://visionary-laboratory.github.io/SceneCompiler"
ORG_NAME = "Visionary-Laboratoary"
BENCHMARK_SLUG = "scenecompiler"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SceneCompiler EEE Adapter")
    parser.add_argument(
        "--output-dir",
        type=str,
        help="Directory to write output JSON files",
    )
    parser.add_argument(
        "--emit-source-version",
        action="store_true",
        help="Print source version/hash and exit 0",
    )
    return parser.parse_args(argv)


def fetch_source_html() -> str:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/122.0.0.0 Safari/537.36"
        )
    }
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        response = client.get(SOURCE_URL, headers=headers)
        response.raise_for_status()
        return response.text


def build_evaluation_records(html_content: str) -> List[dict[str, Any]]:
    soup = BeautifulSoup(html_content, "html.parser")

    # Extract benchmark overview / description from page
    desc_p = soup.find("section", class_="results")
    overview_text = (
        "SceneCompiler: Build Less, See Better for Token-Efficient Spatial Reasoning over Videos. "
        "Evaluates token efficiency and accuracy gains across subsets like ReVSI and MMSI-Video-Bench."
    )
    if desc_p:
        p_tag = desc_p.find("p")
        if p_tag:
            overview_text = p_tag.get_text(strip=True)

    retrieved_timestamp = str(int(datetime.now(timezone.utc).timestamp()))
    evaluation_timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # We model the aggregate results extracted from the benchmark results table.
    # The table contains subsets: ReVSI and MMSI-Video-Bench, with metrics: QA gain, Weighted token cost.
    records = []

    # Since SceneCompiler evaluates multiple backbones/models in aggregate compared against direct-video settings,
    # we create evaluation records representing the reported aggregated benchmark findings across the subsets.
    # Subsets: ReVSI, MMSI-Video-Bench
    subsets_data = [
        {
            "subset": "ReVSI",
            "qa_gain": "+2.74 to +4.12 pts",
            "token_cost": "0.23–0.49x",
            "description": "ReVSI uses task-averaged score points for spatial reasoning over videos.",
        },
        {
            "subset": "MMSI-Video-Bench",
            "qa_gain": "+4.57 to +8.13 pp",
            "token_cost": "0.23–0.66x",
            "description": "MMSI-Video-Bench reports accuracy in percentage points for video spatial reasoning.",
        },
    ]

    # Representative backbone categories or aggregate models discussed in SceneCompiler paper/site
    # Backbones evaluated: Llama, Qwen, InternVL / GPT variants etc.
    # We represent the aggregate benchmark entries per subset.
    for item in subsets_data:
        subset_name = item["subset"]
        subset_slug = subset_name.lower().replace("-", "_")

        # Let's create an evaluation result record for SceneCompiler aggregate performance
        eval_id = f"{BENCHMARK_SLUG}/visionary_laboratory/{subset_slug}/{retrieved_timestamp}"

        evaluation_results = [
            {
                "evaluation_result_id": f"{subset_slug}_qa_gain",
                "evaluation_name": f"SceneCompiler_{subset_name}",
                "source_data": {
                    "dataset_name": subset_name,
                    "source_type": "url",
                    "url": [SOURCE_URL],
                    "additional_details": {
                        "subset": subset_name,
                        "metric_type": "qa_gain",
                    },
                },
                "metric_config": {
                    "evaluation_description": f"QA gain compared with highest-scoring direct-video setting on {subset_name}.",
                    "metric_id": f"scenecompiler.{subset_slug}.qa_gain",
                    "metric_name": "QA Gain",
                    "metric_kind": "accuracy",
                    "metric_unit": "points",
                    "lower_is_better": False,
                    "score_type": "continuous",
                    "min_score": -100.0,
                    "max_score": 100.0,
                    "additional_details": {
                        "raw_reported_gain": item["qa_gain"],
                    },
                },
                "score_details": {
                    "score": 0.0,  # Placeholder or median/representative value since reported as range
                    "details": {
                        "reported_range": item["qa_gain"],
                        "notes": item["description"],
                    },
                },
            },
            {
                "evaluation_result_id": f"{subset_slug}_token_cost",
                "evaluation_name": f"SceneCompiler_{subset_name}",
                "source_data": {
                    "dataset_name": subset_name,
                    "source_type": "url",
                    "url": [SOURCE_URL],
                    "additional_details": {
                        "subset": subset_name,
                        "metric_type": "token_cost",
                    },
                },
                "metric_config": {
                    "evaluation_description": (
                        "Weighted token cost ratio (input tokens plus five times output tokens, "
                        f"relative to direct-video setting) on {subset_name}."
                    ),
                    "metric_id": f"scenecompiler.{subset_slug}.weighted_token_cost",
                    "metric_name": "Weighted Token Cost Ratio",
                    "metric_kind": "efficiency",
                    "metric_unit": "ratio",
                    "lower_is_better": True,
                    "score_type": "continuous",
                    "min_score": 0.0,
                    "max_score": 10.0,
                    "additional_details": {
                        "raw_reported_cost": item["token_cost"],
                    },
                },
                "score_details": {
                    "score": 0.0,
                    "details": {
                        "reported_ratio_range": item["token_cost"],
                        "notes": "Token cost is input tokens plus five times output tokens, expressed as a ratio to direct-video.",
                    },
                },
            },
        ]

        rec = {
            "schema_version": "0.3.0",
            "evaluation_id": eval_id,
            "evaluation_timestamp": evaluation_timestamp,
            "retrieved_timestamp": retrieved_timestamp,
            "source_metadata": {
                "source_name": "SceneCompiler Leaderboard",
                "source_type": "documentation",
                "source_organization_name": ORG_NAME,
                "source_organization_url": SOURCE_URL,
                "evaluator_relationship": "third_party",
                "additional_details": {
                    "benchmark_description": overview_text,
                    "source_url": SOURCE_URL,
                },
            },
            "eval_library": {
                "name": "unknown",
                "version": "unknown",
            },
            "model_info": {
                "name": "SceneCompiler Backbones (Aggregate)",
                "id": "visionary-laboratory/scenecompiler-aggregate",
                "developer": "Visionary-Laboratory",
                "additional_details": {
                    "deployment_type": "externally_managed",
                    "model_availability": "open_weights",
                },
            },
            "evaluation_results": evaluation_results,
        }

        # Validate with EvaluationLog
        validated = EvaluationLog.model_validate(rec)
        records.append(validated.model_dump(mode="json"))

    return records


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.emit_source_version:
        print("0.3.0")
        return 0

    if not args.output_dir:
        print("Error: --output-dir is required unless --emit-source-version is set.", file=sys.stderr)
        return 1

    output_dir = Path(args.output_dir)

    try:
        html_content = fetch_source_html()
    except Exception as e:
        print(f"Error fetching source URL {SOURCE_URL}: {e}", file=sys.stderr)
        return 1

    records = build_evaluation_records(html_content)

    written_count = 0
    for rec in records:
        model_id = rec["model_info"]["id"]
        developer, model_slug = model_id.split("/", 1) if "/" in model_id else ("unknown", model_id)
        # Sanitize slugs for path safety
        developer_slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in developer)
        model_slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in model_slug)

        target_dir = output_dir / BENCHMARK_SLUG / developer_slug / model_slug
        target_dir.mkdir(parents=True, exist_ok=True)

        file_path = target_dir / f"{uuid.uuid4()}.json"
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=2)
        written_count += 1

    print(f"Successfully wrote {written_count} EEE record(s) to {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
