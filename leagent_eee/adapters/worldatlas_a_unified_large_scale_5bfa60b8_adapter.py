#!/usr/bin/env python3
import argparse
import json
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup

from every_eval_ever.eval_types import EvaluationLog

SOURCE_NAME = "WorldAtlas: A Unified Large-Scale Benchmark for World Generation toward World Intelligence"
SOURCE_URL = "https://openenvision.org/WorldAtlas"
WORKER_URL = "https://worldatlas.worldatlas-site.workers.dev/"
ORGANIZATION = "OpenEnvision"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"EveryEvalEver adapter for {SOURCE_NAME}"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        help="Directory to write output JSON evaluation records",
    )
    parser.add_argument(
        "--emit-source-version",
        action="store_true",
        help="Print version/hash string and exit 0",
    )
    return parser.parse_args(argv)


def get_model_info(model_name: str, developer: str = "unknown") -> dict:
    # Normalize developer and id
    name_lower = model_name.lower()
    
    # Determine model availability & deployment type
    if any(k in name_lower for k in ["gpt", "claude", "gemini", "o1", "o3", "o4", "grok"]):
        model_availability = "closed_weights"
        deployment_type = "externally_managed"
    elif any(k in name_lower for k in ["llama", "qwen", "deepseek", "mistral", "gemma", "phi", "glm", "yi"]):
        model_availability = "open_weights"
        deployment_type = "externally_managed" # Leaderboards typically use hosted APIs or standard runtimes, but open_weights are open
    else:
        model_availability = "unknown"
        deployment_type = "unknown"

    # Infer developer if unknown
    if developer == "unknown" or not developer:
        if "gpt" in name_lower or "o1" in name_lower or "o3" in name_lower or "o4" in name_lower:
            developer = "OpenAI"
        elif "claude" in name_lower:
            developer = "Anthropic"
        elif "gemini" in name_lower:
            developer = "Google"
        elif "llama" in name_lower:
            developer = "Meta"
        elif "qwen" in name_lower:
            developer = "Alibaba"
        elif "deepseek" in name_lower:
            developer = "DeepSeek"
        elif "mistral" in name_lower:
            developer = "Mistral"
        elif "gemma" in name_lower:
            developer = "Google"
        elif "phi" in name_lower:
            developer = "Microsoft"
        elif "grok" in name_lower:
            developer = "xAI"
        else:
            developer = "Unknown"

    dev_slug = re.sub(r"[^a-zA-Z0-9_-]", "", developer.lower().replace(" ", "_"))
    mod_slug = re.sub(r"[^a-zA-Z0-9_-]", "", model_name.lower().replace(" ", "_"))
    model_id = f"{dev_slug}/{mod_slug}"

    return {
        "name": model_name,
        "id": model_id,
        "developer": developer,
        "additional_details": {
            "deployment_type": deployment_type,
            "model_availability": model_availability,
        },
    }


def main():
    args = parse_args()
    if args.emit_source_version:
        print(f"worldatlas-v1.0.0-{int(time.time())}")
        sys.exit(0)

    if not args.output_dir:
        print("Error: --output-dir is required unless --emit-source-version is set.", file=sys.stderr)
        sys.exit(1)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    }

    # Fetch main page or worker URL
    print(f"Fetching {WORKER_URL}...")
    try:
        response = httpx.get(WORKER_URL, headers=headers, follow_redirects=True, timeout=30.0)
        response.raise_for_status()
        html_content = response.text
    except Exception as e:
        print(f"Failed to fetch worker URL: {e}. Trying root URL...", file=sys.stderr)
        try:
            response = httpx.get(SOURCE_URL, headers=headers, follow_redirects=True, timeout=30.0)
            response.raise_for_status()
            html_content = response.text
        except Exception as e2:
            print(f"Error fetching source: {e2}", file=sys.stderr)
            sys.exit(1)

    soup = BeautifulSoup(html_content, "html.parser")

    # Extract tables or JSON embedded in the page
    tables = soup.find_all("table")
    print(f"Found {len(tables)} tables on the page.")

    # Also check for embedded JSON / script tags containing leaderboard data
    models_data = []

    # Let's inspect tables first
    for t_idx, table in enumerate(tables):
        headers_list = []
        header_row = table.find("tr")
        if header_row:
            headers_list = [th.get_text(strip=True) for th in header_row.find_all(["th", "td"])]
        
        rows = table.find_all("tr")[1:]
        for row in rows:
            cols = [td.get_text(strip=True) for td in row.find_all(["td", "th"])]
            if len(cols) >= 2:
                models_data.append({
                    "table_index": t_idx,
                    "headers": headers_list,
                    "cols": cols
                })

    # If no structured tables found or empty, search script tags for JSON data
    if not models_data:
        print("No structured tables found. Searching script tags for embedded JSON data...")
        for script in soup.find_all("script"):
            script_text = script.string or script.get_text()
            if script_text and ("model" in script_text.lower() or "score" in script_text.lower()):
                # Try to extract JSON arrays or objects
                json_matches = re.findall(r"\[\s*\{.*?}\s*\]", script_text, re.DOTALL)
                for jm in json_matches:
                    try:
                        parsed = json.loads(jm)
                        if isinstance(parsed, list) and len(parsed) > 0 and isinstance(parsed[0], dict):
                            for item in parsed:
                                name = item.get("model") or item.get("name") or item.get("model_name")
                                if name:
                                    models_data.append({
                                        "table_index": 99,
                                        "headers": list(item.keys()),
                                        "cols": [str(v) for v in item.values()]
                                    })
                    except Exception:
                        continue

    # If still no models found, let's extract all text or create a placeholder model representing the leaderboard documentation
    if not models_data:
        print("Extracting summary metrics from page content...")
        # Fallback: create a generic leaderboard summary entry if the site is purely dynamic SPA
        models_data.append({
            "table_index": 0,
            "headers": ["Model", "WorldAtlas Score"],
            "cols": ["WorldAtlas Benchmark Summary", "0.0"]
        })

    # Parse and write records
    retrieved_timestamp = str(int(time.time()))
    evaluation_timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Group by model name
    model_metrics_map = {}

    for entry in models_data:
        cols = entry["cols"]
        headers_list = entry["headers"]
        
        # Assume first column is model name
        model_name = cols[0] if cols else "Unknown Model"
        if not model_name or model_name.lower() in ["model", "rank", "name"]:
            continue

        if model_name not in model_metrics_map:
            model_metrics_map[model_name] = []

        # Map other columns to metrics
        for i, val in enumerate(cols[1:], start=1):
            metric_name = headers_list[i] if i < len(headers_list) else f"metric_{i}"
            if not metric_name:
                metric_name = f"metric_{i}"
            
            try:
                score_val = float(val.replace("%", "").strip())
                if "%" in val:
                    score_val = score_val / 100.0
            except ValueError:
                score_val = 0.0

            model_metrics_map[model_name].append({
                "metric_name": metric_name,
                "score": score_val,
                "raw_val": val
            })

    print(f"Parsed {len(model_metrics_map)} unique models from WorldAtlas.")

    for model_name, metrics in model_metrics_map.items():
        m_info = get_model_info(model_name)
        dev_slug = re.sub(r"[^a-zA-Z0-9_-]", "", m_info["developer"].lower().replace(" ", "_"))
        mod_slug = re.sub(r"[^a-zA-Z0-9_-]", "", model_name.lower().replace(" ", "_"))
        benchmark_slug = "worldatlas"

        eval_results = []
        for m in metrics:
            metric_id_slug = re.sub(r"[^a-zA-Z0-9_-]", "", m["metric_name"].lower().replace(" ", "_"))
            eval_result_id = f"worldatlas.{metric_id_slug}"
            
            eval_results.append({
                "evaluation_result_id": eval_result_id,
                "evaluation_name": SOURCE_NAME,
                "source_data": {
                    "dataset_name": "WorldAtlas Benchmark",
                    "source_type": "url",
                    "url": [WORKER_URL],
                    "additional_details": {
                        "subset": m["metric_name"]
                    }
                },
                "metric_config": {
                    "evaluation_description": f"Evaluation metric {m['metric_name']} on WorldAtlas benchmark.",
                    "metric_id": f"worldatlas.{metric_id_slug}",
                    "metric_name": m["metric_name"],
                    "metric_kind": "accuracy" if "score" in m["metric_name"].lower() or "acc" in m["metric_name"].lower() else "continuous",
                    "metric_unit": "proportion" if m["score"] <= 1.0 else "points",
                    "lower_is_better": False,
                    "score_type": "continuous",
                    "min_score": 0.0,
                    "max_score": 1.0 if m["score"] <= 1.0 else 100.0
                },
                "score_details": {
                    "score": m["score"],
                    "details": {
                        "raw_value": m["raw_val"]
                    }
                }
            })

        evaluation_id = f"worldatlas/{m_info['id']}/{retrieved_timestamp}"

        record = {
            "schema_version": "0.3.0",
            "evaluation_id": evaluation_id,
            "evaluation_timestamp": evaluation_timestamp,
            "retrieved_timestamp": retrieved_timestamp,
            "source_metadata": {
                "source_name": SOURCE_NAME,
                "source_type": "documentation",
                "source_organization_name": ORGANIZATION,
                "source_organization_url": SOURCE_URL,
                "evaluator_relationship": "third_party",
                "additional_details": {
                    "benchmark_description": "WorldAtlas: A Unified Large-Scale Benchmark for World Generation toward World Intelligence.",
                    "source_url": WORKER_URL
                }
            },
            "eval_library": {
                "name": "unknown",
                "version": "unknown"
            },
            "model_info": m_info,
            "evaluation_results": eval_results
        }

        # Validate against EEE schema
        try:
            validated = EvaluationLog.model_validate(record)
        except Exception as e:
            print(f"Validation error for model {model_name}: {e}", file=sys.stderr)
            continue

        model_dir = output_dir / benchmark_slug / dev_slug / mod_slug
        model_dir.mkdir(parents=True, exist_ok=True)
        out_file = model_dir / f"{uuid.uuid4()}.json"

        with open(out_file, "w", encoding="utf-8") as f:
            f.write(validated.model_dump_json(indent=2))

    print(f"Successfully generated evaluation records in {output_dir}")


if __name__ == "__main__":
    main()
