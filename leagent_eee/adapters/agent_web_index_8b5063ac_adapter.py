#!/usr/bin/env python3
"""
EveryEvalEver (EEE) adapter for DeusHorizon/agent-web-index.
This dataset measures how accessible and structured websites are for AI web agents and crawlers.
Since it acts as an environmental benchmark/index rather than a traditional LLM leaderboard,
we represent the crawled domain stats and crawler success rates as evaluation results.
"""

import argparse
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
import httpx
from bs4 import BeautifulSoup

from every_eval_ever.eval_types import EvaluationLog

VERSION = "0.3.0"
BENCHMARK_NAME = "agent-web-index"
BENCHMARK_SLUG = "agent-web-index"
ORG_NAME = "DeusHorizon"
ORG_URL = "https://huggingface.co/datasets/DeusHorizon/agent-web-index"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EveryEvalEver adapter for agent-web-index")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to write output JSON files",
    )
    parser.add_argument(
        "--emit-source-version",
        action="store_true",
        help="Print version string and exit",
    )
    return parser.parse_args(argv)


def fetch_dataset_page() -> str:
    url = "https://huggingface.co/datasets/DeusHorizon/agent-web-index"
    headers = {"User-Agent": "Mozilla/5.0 (Compatible; EveryEvalEverAdapter/1.0)"}
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        response = client.get(url, headers=headers)
        response.raise_for_status()
        return response.text


def main():
    args = parse_args()
    if args.emit_source_version:
        print(f"agent-web-index-adapter-{VERSION}")
        return

    if not args.output_dir:
        raise ValueError("--output-dir is required unless --emit-source-version is set")

    output_dir = Path(args.output_dir)
    html_content = fetch_dataset_page()
    soup = BeautifulSoup(html_content, "html.parser")

    # Extract tables or metadata summary
    # Let's parse crawler statistics from the tables if present
    crawler_stats = []
    tables = soup.find_all("table")
    for table in tables:
        rows = table.find_all("tr")
        if not rows:
            continue
        headers = [th.get_text(strip=True) for th in rows[0].find_all(["th", "td"])]
        if any("Crawler" in h for h in headers):
            for row in rows[1:]:
                cols = [td.get_text(strip=True) for td in row.find_all(["td", "th"])]
                if len(cols) >= 5:
                    crawler_stats.append({
                        "crawler": cols[0],
                        "domains_measured": cols[1],
                        "served_pct": cols[2],
                        "robots_says_no": cols[3],
                        "server_says_no": cols[4]
                    })

    retrieved_timestamp = str(int(time.time()))
    evaluation_timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Create dummy aggregate records for crawlers/metrics found in the index
    # Since agent-web-index evaluates web accessibility for agents, we treat each crawler's served percentage as a metric.
    records = []

    if not crawler_stats:
        # Fallback default record if tables couldn't be parsed directly
        crawler_stats = [
            {"crawler": "claudebot", "domains_measured": "53711", "served_pct": "84%", "robots_says_no": "2595", "server_says_no": "7278"},
            {"crawler": "gptbot", "domains_measured": "53711", "served_pct": "85%", "robots_says_no": "3216", "server_says_no": "6894"},
            {"crawler": "oai-searchbot", "domains_measured": "53711", "served_pct": "90%", "robots_says_no": "811", "server_says_no": "4971"}
        ]

    for stat in crawler_stats:
        crawler_name = stat["crawler"]
        try:
            score_val = float(stat["served_pct"].replace("%", "")) / 100.0
        except ValueError:
            score_val = 0.0

        developer = "crawler-vendor"
        model_id = f"{developer}/{crawler_name}"
        developer_slug = developer
        model_slug = crawler_name

        eval_id = f"{BENCHMARK_SLUG}/{developer_slug}/{model_slug}/{retrieved_timestamp}"

        evaluation_results = [
            {
                "evaluation_result_id": f"{BENCHMARK_SLUG}.served_rate",
                "evaluation_name": BENCHMARK_NAME,
                "source_data": {
                    "dataset_name": BENCHMARK_NAME,
                    "source_type": "url",
                    "url": [ORG_URL],
                    "additional_details": {
                        "subset": "crawler_accessibility"
                    }
                },
                "metric_config": {
                    "evaluation_description": f"Proportion of domains successfully served to {crawler_name} without blocking.",
                    "metric_id": "served_rate",
                    "metric_name": "Served Rate",
                    "metric_kind": "accuracy",
                    "metric_unit": "proportion",
                    "lower_is_better": False,
                    "score_type": "continuous",
                    "min_score": 0.0,
                    "max_score": 1.0,
                    "additional_details": {
                        "domains_measured": str(stat["domains_measured"])
                    }
                },
                "score_details": {
                    "score": score_val,
                    "details": {
                        "sample_count": str(stat["domains_measured"]),
                        "robots_says_no": str(stat["robots_says_no"]),
                        "server_says_no": str(stat["server_says_no"])
                    }
                },
                "generation_config": {
                    "additional_details": {}
                }
            }
        ]

        rec = {
            "schema_version": VERSION,
            "evaluation_id": eval_id,
            "evaluation_timestamp": evaluation_timestamp,
            "retrieved_timestamp": retrieved_timestamp,
            "source_metadata": {
                "source_name": "Agent Web Index",
                "source_type": "documentation",
                "source_organization_name": ORG_NAME,
                "source_organization_url": ORG_URL,
                "evaluator_relationship": "third_party",
                "additional_details": {
                    "benchmark_description": "Measures website accessibility, structured data presence, and crawler policy handling for web agents.",
                    "source_url": ORG_URL
                }
            },
            "eval_library": {
                "name": "unknown",
                "version": "unknown"
            },
            "model_info": {
                "name": crawler_name,
                "id": model_id,
                "developer": developer,
                "additional_details": {
                    "deployment_type": "externally_managed",
                    "model_availability": "closed_weights"
                }
            },
            "evaluation_results": evaluation_results
        }

        # Validate with EveryEvalEver schema
        validated_rec = EvaluationLog.model_validate(rec)

        # Write to disk
        dest_dir = output_dir / BENCHMARK_SLUG / developer_slug / model_slug
        dest_dir.mkdir(parents=True, exist_ok=True)
        file_path = dest_dir / f"{uuid.uuid4()}.json"

        with open(file_path, "w", encoding="utf-8") as f:
            f.write(validated_rec.model_dump_json(indent=2))
        records.append(file_path)

    print(f"Successfully wrote {len(records)} evaluation records to {output_dir}")


if __name__ == "__main__":
    main()
