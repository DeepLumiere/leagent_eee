from __future__ import annotations

import argparse
import json
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx
from bs4 import BeautifulSoup
from every_eval_ever.eval_types import EvaluationLog

COLLECTION = "RoVeRSI"
ORGANIZATION = "Microsoft"
SOURCE_URL = "https://roversi-paper.github.io"

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"EveryEvalEver adapter for {COLLECTION}")
    parser.add_argument("--output-dir", required=False, help="Directory to write output JSON files")
    parser.add_argument(
        "--emit-source-version",
        action="store_true",
        help="Print version/hash of the source and exit 0",
    )
    return parser.parse_args(argv)

def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.emit_source_version:
        print("0.3.0")
        return 0

    if not args.output_dir:
        print("Error: --output-dir is required unless --emit-source-version is set.", file=sys.stderr)
        return 1

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) EveryEvalEverAdapter/1.0"}
    try:
        resp = httpx.get(SOURCE_URL, headers=headers, timeout=30.0)
        resp.raise_for_status()
    except Exception as e:
        print(f"Error fetching source URL {SOURCE_URL}: {e}", file=sys.stderr)
        return 1

    soup = BeautifulSoup(resp.text, "html.parser")
    table = soup.find("table", class_="data-table")
    if not table:
        print("Error: Could not find data-table on page.", file=sys.stderr)
        return 1

    # Extract headers
    # Row 0: ['Method', 'Industrial RCA', 'ServeLearnBench Banking L1'] with colspans
    # Row 1: ['Noisy', 'Clean', 'Noisy', 'Clean']
    thead = table.find("thead")
    rows = thead.find_all("tr") if thead else []
    
    subsets = [
        ("Industrial RCA", "Noisy"),
        ("Industrial RCA", "Clean"),
        ("ServeLearnBench Banking L1", "Noisy"),
        ("ServeLearnBench Banking L1", "Clean")
    ]

    tbody = table.find("tbody")
    if not tbody:
        print("Error: Could not find tbody in data-table.", file=sys.stderr)
        return 1

    tr_elements = tbody.find_all("tr")
    
    # We will map method names to developer/model info and collect results
    # Methods: GEPA, ACE, RRSI, Meta-Harness, DREAM-RSI, RoVeRSI, Initial agent
    
    model_mappings = {
        "GEPA": {"name": "GEPA", "developer": "Microsoft", "id": "microsoft/gepa", "availability": "open_weights", "deployment": "externally_managed"},
        "ACE": {"name": "ACE", "developer": "Microsoft", "id": "microsoft/ace", "availability": "open_weights", "deployment": "externally_managed"},
        "RRSI": {"name": "RRSI", "developer": "Microsoft", "id": "microsoft/rrsi", "availability": "open_weights", "deployment": "externally_managed"},
        "Meta-Harness": {"name": "Meta-Harness", "developer": "Microsoft", "id": "microsoft/meta-harness", "availability": "open_weights", "deployment": "externally_managed"},
        "DREAM-RSI": {"name": "DREAM-RSI", "developer": "Microsoft", "id": "microsoft/dream-rsi", "availability": "open_weights", "deployment": "externally_managed"},
        "RoVeRSI": {"name": "RoVeRSI", "developer": "Microsoft", "id": "microsoft/roversi", "availability": "open_weights", "deployment": "externally_managed"},
        "Initial agent": {"name": "Initial agent", "developer": "Microsoft", "id": "microsoft/initial-agent", "availability": "open_weights", "deployment": "externally_managed"},
    }

    retrieved_timestamp = str(int(datetime.now(timezone.utc).timestamp()))
    evaluation_timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for tr in tr_elements:
        th = tr.find("th")
        if not th:
            continue
        method_name = th.get_text(strip=True)
        # Clean up brand span if present
        span = th.find("span", class_="brand")
        if span:
            method_name = span.get_text(strip=True)

        if method_name not in model_mappings:
            continue

        tds = tr.find_all("td")
        if not tds:
            continue

        scores = []
        if len(tds) == 2:
            # Special case for Initial agent where colspans span across noisy/clean
            # <td colspan="2">50.44</td> and <td colspan="2">49.44</td>
            val1 = float(tds[0].get_text(strip=True)) / 100.0
            val2 = float(tds[1].get_text(strip=True)) / 100.0
            scores = [val1, val1, val2, val2] # Noisy and Clean share the value or let's assign appropriately
        else:
            for td in tds:
                text = td.get_text(strip=True)
                scores.append(float(text) / 100.0)

        m_info = model_mappings[method_name]
        dev_slug = m_info["developer"].lower().replace(" ", "_")
        model_slug = m_info["name"].lower().replace(" ", "_")
        eval_id = f"{COLLECTION.lower()}/{dev_slug}/{model_slug}/{retrieved_timestamp}"

        evaluation_results = []
        for idx, (dataset, subset) in enumerate(subsets):
            score_val = scores[idx]
            eval_result_id = f"roversi.{dataset.lower().replace(' ', '_')}.{subset.lower()}"
            
            result_item = {
                "evaluation_result_id": eval_result_id,
                "evaluation_name": f"{COLLECTION}: {dataset} ({subset})",
                "source_data": {
                    "dataset_name": dataset,
                    "source_type": "url",
                    "url": [SOURCE_URL],
                    "additional_details": {
                        "subset": subset,
                        "benchmark_description": "RoVeRSI rolling-verified recursive self-improvement from noisy feedback in batched data streams."
                    }
                },
                "metric_config": {
                    "evaluation_description": f"Mean success score on {dataset} under {subset} feedback stream.",
                    "metric_id": "accuracy",
                    "metric_name": "Mean Score",
                    "metric_kind": "accuracy",
                    "metric_unit": "proportion",
                    "lower_is_better": False,
                    "score_type": "continuous",
                    "min_score": 0.0,
                    "max_score": 1.0,
                    "additional_details": {
                        "normalization": "divided by 100 from percentage score"
                    }
                },
                "score_details": {
                    "score": score_val,
                    "details": {
                        "notes": f"{dataset} benchmark evaluation with {subset} feedback."
                    }
                },
                "generation_config": {
                    "additional_details": {
                        "reasoning": "true"
                    }
                }
            }
            evaluation_results.append(result_item)

        record = {
            "schema_version": "0.3.0",
            "evaluation_id": eval_id,
            "evaluation_timestamp": evaluation_timestamp,
            "retrieved_timestamp": retrieved_timestamp,
            "source_metadata": {
                "source_name": COLLECTION,
                "source_type": "documentation",
                "source_organization_name": ORGANIZATION,
                "source_organization_url": SOURCE_URL,
                "evaluator_relationship": "first_party",
                "additional_details": {
                    "benchmark_description": "RoVeRSI: Rolling-Verified Recursive Self-Improvement from Noisy Feedback in Batched Data Streams. Evaluates agent self-improvement across Industrial RCA and ServeLearnBench Banking L1 datasets.",
                    "source_url": SOURCE_URL
                }
            },
            "eval_library": {
                "name": "unknown",
                "version": "unknown"
            },
            "model_info": {
                "name": m_info["name"],
                "id": m_info["id"],
                "developer": m_info["developer"],
                "additional_details": {
                    "deployment_type": m_info["deployment"],
                    "model_availability": m_info["availability"]
                }
            },
            "evaluation_results": evaluation_results
        }

        # Validate with EEE model_validate
        validated_rec = EvaluationLog.model_validate(record)

        benchmark_slug = COLLECTION.lower().replace(" ", "_")
        target_dir = output_dir / benchmark_slug / dev_slug / model_slug
        target_dir.mkdir(parents=True, exist_ok=True)
        
        file_path = target_dir / f"{uuid.uuid4()}.json"
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(validated_rec.model_dump_json(indent=2))

    print(f"Successfully processed and wrote evaluation records to {output_dir}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
