#!/usr/bin/env python3
"""EveryEvalEver adapter script for BOXBOX: Recursive Harness Self-Improvement
for Long-Running Performance Optimization (Microsoft Research).

Source: https://johan-27b.github.io/boxbox-website
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import uuid
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from bs4 import BeautifulSoup
from every_eval_ever.eval_types import EvaluationLog

SOURCE_URL = "https://johan-27b.github.io/boxbox-website"
ORGANIZATION = "Microsoft Research"
COLLECTION = "BOXBOX"
SCHEMA_VERSION = "0.3.0"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="EveryEvalEver adapter for BOXBOX benchmark"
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


def compute_source_version(html_content: str) -> str:
    hasher = hashlib.sha256()
    hasher.update(html_content.encode("utf-8"))
    return f"boxbox-v0.3.0-{hasher.hexdigest()[:12]}"


def fetch_source_html() -> str:
    req = urllib.request.Request(
        SOURCE_URL,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        },
    )
    with urllib.request.urlopen(req) as resp:
        return resp.read().decode("utf-8")


def clean_number(val_str: str) -> float | None:
    cleaned = re.sub(r"[^\d.-]", "", val_str)
    if not cleaned:
        return None
    try:
        if "." in cleaned:
            return float(cleaned)
        return float(cleaned)
    except ValueError:
        return None


def get_model_info_for_name(method_name: str, setting: str = "") -> dict:
    combined = f"{setting} {method_name}".lower()
    
    # Defaults
    developer = "Microsoft"
    model_id = "microsoft/boxbox-harness"
    model_name = method_name
    availability = "open_weights"
    deployment_type = "self_deployed"

    if "grok" in combined:
        developer = "xAI"
        model_id = "xai/grok-4.6"
        model_name = "Grok 4.6"
        availability = "closed_weights"
        deployment_type = "externally_managed"
    elif "gpt" in combined or "o1" in combined or "o3" in combined:
        developer = "OpenAI"
        model_id = "openai/gpt-5.6-luna" if "gpt-5.6" in combined else "openai/gpt-4o"
        model_name = "GPT-5.6 Luna" if "gpt-5.6" in combined else "GPT"
        availability = "closed_weights"
        deployment_type = "externally_managed"
    elif "claude" in combined:
        developer = "Anthropic"
        model_id = "anthropic/claude-3-5-sonnet"
        model_name = "Claude"
        availability = "closed_weights"
        deployment_type = "externally_managed"
    elif "boxbox" in combined or "harness" in combined:
        developer = "Microsoft Research"
        model_id = f"microsoft/{method_name.lower().replace(' ', '-').replace('(', '').replace(')', '')}"
        model_name = method_name
        availability = "open_weights"
        deployment_type = "self_deployed"
    else:
        developer = "Microsoft"
        model_id = f"microsoft/{method_name.lower().replace(' ', '-').replace('(', '').replace(')', '')}"
        model_name = method_name

    return {
        "name": model_name,
        "id": model_id,
        "developer": developer,
        "additional_details": {
            "deployment_type": deployment_type,
            "model_availability": availability,
        },
    }


def parse_tables(soup: BeautifulSoup) -> list[dict]:
    parsed_tables = []
    tables = soup.find_all("table")
    for idx, table in enumerate(tables):
        caption = ""
        caption_tag = table.find("caption")
        if caption_tag:
            caption = caption_tag.get_text(strip=True)
        else:
            parent = table.find_parent()
            if parent:
                heading = parent.find(["h3", "h4", "p", "caption"])
                if heading:
                    caption = heading.get_text(strip=True)

        headers = []
        header_row = table.find("thead")
        if header_row:
            headers = [th.get_text(strip=True) for th in header_row.find_all(["th", "td"])]
        if not headers:
            first_row = table.find("tr")
            if first_row:
                headers = [th.get_text(strip=True) for th in first_row.find_all(["th", "td"])]

        rows = []
        for tr in table.find_all("tr"):
            cells = [td.get_text(strip=True) for td in tr.find_all(["th", "td"])]
            if cells and cells != headers:
                rows.append(cells)

        parsed_tables.append({
            "table_index": idx,
            "caption": caption,
            "headers": headers,
            "rows": rows,
        })
    return parsed_tables


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        html = fetch_source_html()
    except Exception as e:
        print(f"Error fetching source URL: {e}", file=sys.stderr)
        return 1

    if args.emit_source_version:
        print(compute_source_version(html))
        return 0

    if not args.output_dir:
        print("Error: --output-dir is required unless --emit-source-version is specified.", file=sys.stderr)
        return 1

    soup = BeautifulSoup(html, "html.parser")
    tables_data = parse_tables(soup)

    now_utc = datetime.now(timezone.utc)
    eval_timestamp = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    retrieved_timestamp = str(int(now_utc.timestamp()))

    benchmark_slug = "boxbox"
    records_written = 0

    # Process tables into EEE JSON records
    for t_idx, table in enumerate(tables_data):
        caption = table["caption"] or f"Table {t_idx}"
        headers = table["headers"]
        rows = table["rows"]

        if not headers or not rows:
            continue

        # Determine sub-benchmark or split name from caption or table index
        # To satisfy expected path depth: <output-dir>/<benchmark_slug>/<developer_slug>/<model_slug>/<uuid4>.json
        # benchmark_slug must be 'boxbox' (or we can use sub-splits if needed, but let's keep benchmark_slug = 'boxbox')
        
        is_setting_table = any("Setting" in h for h in headers)
        is_task_table = any("Task" in h for h in headers) or "EdgeBench" in caption

        for r_idx, row in enumerate(rows):
            if len(row) < len(headers):
                row = row + [""] * (len(headers) - len(row))

            if is_setting_table and len(row) >= 4:
                setting = row[0]
                method = row[1]
                speedup = clean_number(row[2])
                cost = clean_number(row[3])

                model_info = get_model_info_for_name(method, setting)
                developer_slug = model_info["developer"].lower().replace(" ", "-").replace("/", "-")
                model_slug = model_info["name"].lower().replace(" ", "-").replace(".", "-").replace("/", "-")
                eval_id = f"{benchmark_slug}/{model_info['id']}/{retrieved_timestamp}"

                eval_results = []
                if speedup is not None:
                    eval_results.append({
                        "evaluation_result_id": f"speedup_at_4h_{r_idx}",
                        "evaluation_name": "BOXBOX PerfRace-Bench Model Comparison",
                        "source_data": {
                            "dataset_name": "PerfRace-Bench",
                            "source_type": "url",
                            "url": [SOURCE_URL],
                            "additional_details": {"table_caption": caption, "setting": setting}
                        },
                        "metric_config": {
                            "evaluation_description": "Harmonic mean of task-level geometric mean speedups over 4-hour budget",
                            "metric_id": "boxbox.speedup_at_4h",
                            "metric_name": "Speedup@4h",
                            "metric_kind": "speedup",
                            "metric_unit": "multiplier",
                            "lower_is_better": False,
                            "score_type": "continuous",
                            "min_score": 0.0,
                            "max_score": "Infinity"
                        },
                        "score_details": {
                            "score": speedup,
                            "details": {"method": method, "setting": setting}
                        }
                    })

                if cost is not None:
                    eval_results.append({
                        "evaluation_result_id": f"avg_cost_{r_idx}",
                        "evaluation_name": "BOXBOX PerfRace-Bench Model Comparison",
                        "source_data": {
                            "dataset_name": "PerfRace-Bench",
                            "source_type": "url",
                            "url": [SOURCE_URL],
                            "additional_details": {"table_caption": caption, "setting": setting}
                        },
                        "metric_config": {
                            "evaluation_description": "Mean cumulative cost per test run at the four-hour endpoint",
                            "metric_id": "boxbox.avg_cost",
                            "metric_name": "Avg. Cost",
                            "metric_kind": "cost",
                            "metric_unit": "usd",
                            "lower_is_better": True,
                            "score_type": "continuous",
                            "min_score": 0.0,
                            "max_score": "Infinity"
                        },
                        "score_details": {
                            "score": cost,
                            "details": {"method": method, "setting": setting}
                        }
                    })

                if eval_results:
                    record_dict = {
                        "schema_version": SCHEMA_VERSION,
                        "evaluation_id": eval_id,
                        "evaluation_timestamp": eval_timestamp,
                        "retrieved_timestamp": retrieved_timestamp,
                        "source_metadata": {
                            "source_name": "BOXBOX Website Leaderboard",
                            "source_type": "documentation",
                            "source_organization_name": ORGANIZATION,
                            "source_organization_url": "https://microsoft.com",
                            "evaluator_relationship": "first_party",
                            "additional_details": {
                                "benchmark_description": "Recursive Harness Self-Improvement for Long-Running Performance Optimization",
                                "source_url": SOURCE_URL
                            }
                        },
                        "eval_library": {"name": "unknown", "version": "unknown"},
                        "model_info": model_info,
                        "evaluation_results": eval_results
                    }

                    validated = EvaluationLog.model_validate(record_dict)
                    out_path = Path(args.output_dir) / benchmark_slug / developer_slug / model_slug / f"{uuid.uuid4()}.json"
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    out_path.write_text(validated.model_dump_json(indent=2), encoding="utf-8")
                    records_written += 1

            elif is_task_table:
                if len(row) >= 3:
                    task_name = row[0]
                    if "Frozen" in task_name or "Task" in task_name:
                        continue
                    
                    try:
                        scores = [clean_number(x) for x in row[1:] if clean_number(x) is not None]
                        if not scores:
                            continue
                        
                        for m_idx, (method, score_val) in enumerate([("Frozen Harness", scores[0]), ("BOXBOX (Ours)", scores[1] if len(scores) > 1 else scores[0])]):
                            model_info = get_model_info_for_name(method)
                            developer_slug = model_info["developer"].lower().replace(" ", "-").replace("/", "-")
                            model_slug = model_info["name"].lower().replace(" ", "-").replace(".", "-").replace("/", "-")
                            eval_id = f"{benchmark_slug}/{model_info['id']}/{retrieved_timestamp}-{r_idx}-{m_idx}"

                            eval_results = [{
                                "evaluation_result_id": f"task_score_{r_idx}_{m_idx}",
                                "evaluation_name": f"EdgeBench Task: {task_name}",
                                "source_data": {
                                    "dataset_name": "EdgeBench",
                                    "source_type": "url",
                                    "url": [SOURCE_URL],
                                    "additional_details": {"task": task_name}
                                },
                                "metric_config": {
                                    "evaluation_description": f"Native task score for {task_name}",
                                    "metric_id": f"boxbox.edgebench.{task_name.lower().replace(' ', '_')}",
                                    "metric_name": f"Task Score ({task_name})",
                                    "metric_kind": "score",
                                    "metric_unit": "points",
                                    "lower_is_better": False,
                                    "score_type": "continuous",
                                    "min_score": 0.0,
                                    "max_score": "Infinity"
                                },
                                "score_details": {
                                    "score": score_val,
                                    "details": {"task": task_name, "method": method}
                                }
                            }]

                            record_dict = {
                                "schema_version": SCHEMA_VERSION,
                                "evaluation_id": eval_id,
                                "evaluation_timestamp": eval_timestamp,
                                "retrieved_timestamp": retrieved_timestamp,
                                "source_metadata": {
                                    "source_name": "BOXBOX Website Leaderboard",
                                    "source_type": "documentation",
                                    "source_organization_name": ORGANIZATION,
                                    "source_organization_url": "https://microsoft.com",
                                    "evaluator_relationship": "first_party",
                                    "additional_details": {
                                        "benchmark_description": "Recursive Harness Self-Improvement for Long-Running Performance Optimization",
                                        "source_url": SOURCE_URL
                                    }
                                },
                                "eval_library": {"name": "unknown", "version": "unknown"},
                                "model_info": model_info,
                                "evaluation_results": eval_results
                            }

                            validated = EvaluationLog.model_validate(record_dict)
                            out_path = Path(args.output_dir) / benchmark_slug / developer_slug / model_slug / f"{uuid.uuid4()}.json"
                            out_path.parent.mkdir(parents=True, exist_ok=True)
                            out_path.write_text(validated.model_dump_json(indent=2), encoding="utf-8")
                            records_written += 1
                    except Exception:
                        continue

            else:
                if len(row) >= 4:
                    method = row[0]
                    speedup = clean_number(row[1])
                    cost = clean_number(row[2])
                    speedup_per_cost = clean_number(row[3])

                    model_info = get_model_info_for_name(method)
                    developer_slug = model_info["developer"].lower().replace(" ", "-").replace("/", "-")
                    model_slug = model_info["name"].lower().replace(" ", "-").replace(".", "-").replace("/", "-")
                    eval_id = f"{benchmark_slug}/{model_info['id']}/{retrieved_timestamp}-{t_idx}-{r_idx}"

                    eval_results = []
                    if speedup is not None:
                        eval_results.append({
                            "evaluation_result_id": f"speedup_at_4h_{t_idx}_{r_idx}",
                            "evaluation_name": caption or "BOXBOX Main Results",
                            "source_data": {
                                "dataset_name": "PerfRace-Bench",
                                "source_type": "url",
                                "url": [SOURCE_URL],
                                "additional_details": {"table_caption": caption}
                            },
                            "metric_config": {
                                "evaluation_description": "Harmonic mean of task-level geometric mean speedups over 4-hour budget",
                                "metric_id": "boxbox.speedup_at_4h",
                                "metric_name": "Speedup@4h",
                                "metric_kind": "speedup",
                                "metric_unit": "multiplier",
                                "lower_is_better": False,
                                "score_type": "continuous",
                                "min_score": 0.0,
                                "max_score": "Infinity"
                            },
                            "score_details": {
                                "score": speedup,
                                "details": {"method": method}
                            }
                        })

                    if cost is not None:
                        eval_results.append({
                            "evaluation_result_id": f"avg_cost_{t_idx}_{r_idx}",
                            "evaluation_name": caption or "BOXBOX Main Results",
                            "source_data": {
                                "dataset_name": "PerfRace-Bench",
                                "source_type": "url",
                                "url": [SOURCE_URL],
                                "additional_details": {"table_caption": caption}
                            },
                            "metric_config": {
                                "evaluation_description": "Mean cumulative cost per test run at the four-hour endpoint",
                                "metric_id": "boxbox.avg_cost",
                                "metric_name": "Avg. Cost",
                                "metric_kind": "cost",
                                "metric_unit": "usd",
                                "lower_is_better": True,
                                "score_type": "continuous",
                                "min_score": 0.0,
                                "max_score": "Infinity"
                            },
                            "score_details": {
                                "score": cost,
                                "details": {"method": method}
                            }
                        })

                    if speedup_per_cost is not None:
                        eval_results.append({
                            "evaluation_result_id": f"speedup_per_dollar_{t_idx}_{r_idx}",
                            "evaluation_name": caption or "BOXBOX Main Results",
                            "source_data": {
                                "dataset_name": "PerfRace-Bench",
                                "source_type": "url",
                                "url": [SOURCE_URL],
                                "additional_details": {"table_caption": caption}
                            },
                            "metric_config": {
                                "evaluation_description": "Mean of task-level speedup divided by mean model cost",
                                "metric_id": "boxbox.speedup_per_dollar",
                                "metric_name": "Speedup/$",
                                "metric_kind": "efficiency",
                                "metric_unit": "ratio",
                                "lower_is_better": False,
                                "score_type": "continuous",
                                "min_score": 0.0,
                                "max_score": "Infinity"
                            },
                            "score_details": {
                                "score": speedup_per_cost,
                                "details": {"method": method}
                            }
                        })

                    if eval_results:
                        record_dict = {
                            "schema_version": SCHEMA_VERSION,
                            "evaluation_id": eval_id,
                            "evaluation_timestamp": eval_timestamp,
                            "retrieved_timestamp": retrieved_timestamp,
                            "source_metadata": {
                                "source_name": "BOXBOX Website Leaderboard",
                                "source_type": "documentation",
                                "source_organization_name": ORGANIZATION,
                                "source_organization_url": "https://microsoft.com",
                                "evaluator_relationship": "first_party",
                                "additional_details": {
                                    "benchmark_description": "Recursive Harness Self-Improvement for Long-Running Performance Optimization",
                                    "source_url": SOURCE_URL
                                }
                            },
                            "eval_library": {"name": "unknown", "version": "unknown"},
                            "model_info": model_info,
                            "evaluation_results": eval_results
                        }

                        validated = EvaluationLog.model_validate(record_dict)
                        out_path = Path(args.output_dir) / benchmark_slug / developer_slug / model_slug / f"{uuid.uuid4()}.json"
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        out_path.write_text(validated.model_dump_json(indent=2), encoding="utf-8")
                        records_written += 1

    print(f"Successfully wrote {records_written} evaluation records to {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
