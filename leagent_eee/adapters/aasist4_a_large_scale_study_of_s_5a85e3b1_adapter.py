import argparse
import hashlib
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin
from bs4 import BeautifulSoup
import httpx

from every_eval_ever.eval_types import EvaluationLog

SOURCE_URL = "https://bitmanagerai-speech-lab.github.io/aasist4_release/"
ORGANIZATION = "BitmanagerAI Speech Lab"
BENCHMARK_SLUG = "aasist4"
SCHEMA_VERSION = "0.3.0"

def get_source_version() -> str:
    """Fetch the source page and compute a version hash."""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    resp = httpx.get(SOURCE_URL, headers=headers, timeout=30.0, follow_redirects=True)
    resp.raise_for_status()
    h = hashlib.sha256(resp.content).hexdigest()[:16]
    return f"sha256:{h}"

def clean_model_name(name: str) -> tuple[str, str, str, str]:
    """Derive developer, model id, and metadata from system name."""
    name_clean = name.strip()
    # Normalize some common models
    if "AASIST4" in name_clean:
        developer = "BitmanagerAI Speech Lab"
        model_id = "bitmanagerai-speech-lab/aasist4"
        deployment = "externally_managed"
        availability = "open_weights"
    elif "AntiDeepfake" in name_clean or "DF Arena" in name_clean or "XLSR" in name_clean or "AI4TRUST" in name_clean or "XLS-R" in name_clean:
        dev_slug = name_clean.lower().replace(" ", "-").replace("+", "-").replace("†", "")
        developer = "Various"
        model_id = f"speech-deepfake/{dev_slug}"
        deployment = "externally_managed"
        availability = "open_weights"
    else:
        dev_slug = name_clean.lower().replace(" ", "-").replace("+", "-").replace("†", "")
        developer = "Various"
        model_id = f"speech-deepfake/{dev_slug}"
        deployment = "externally_managed"
        availability = "open_weights"
    return developer, model_id, deployment, availability

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AASIST4 EveryEvalEver Adapter")
    parser.add_argument("--output-dir", type=str, help="Directory to write output JSON files")
    parser.add_argument("--emit-source-version", action="store_true", help="Print source version and exit")
    return parser.parse_args(argv)

def main(argv: list[str] | None = None):
    args = parse_args(argv)
    if args.emit_source_version:
        print(get_source_version())
        return

    if not args.output_dir:
        raise ValueError("--output-dir is required unless --emit-source-version is set")

    output_dir = Path(args.output_dir)
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    resp = httpx.get(SOURCE_URL, headers=headers, timeout=30.0, follow_redirects=True)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    retrieved_timestamp = str(int(datetime.now(timezone.utc).timestamp()))
    evaluation_timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # We will aggregate results by model name
    model_results: dict[str, list[dict]] = {}
    model_meta: dict[str, dict] = {}

    # Extract all tables
    tables = soup.find_all("table")
    
    # We inspect headers and rows across all tables
    for table_idx, table in enumerate(tables):
        heading = ""
        prev = table.find_previous(["h2", "h3", "h4", "caption"])
        if prev:
            heading = prev.get_text(strip=True)
        else:
            heading = f"Table {table_idx}"

        headers_list = []
        thead = table.find("thead")
        if thead:
            headers_list = [th.get_text(strip=True) for th in thead.find_all(["th", "td"])]
        
        tbody = table.find("tbody")
        if not tbody:
            tbody = table

        rows = tbody.find_all("tr")
        if not rows and thead:
            rows = table.find_all("tr")[1:]
        elif not rows:
            rows = table.find_all("tr")

        for row in rows:
            cols = row.find_all(["td", "th"])
            if not cols:
                continue
            col_texts = [c.get_text(strip=True) for c in cols]
            if "System" in col_texts or "Test set" in col_texts or "Dialect family" in col_texts or "Country" in col_texts or "Component" in col_texts or "Factor changed" in col_texts:
                continue

            # Parse based on table structure
            if len(col_texts) >= 2 and table_idx in [0, 1]:
                sys_name = col_texts[0]
                val_str = col_texts[-1]
                try:
                    val = float(val_str)
                except ValueError:
                    continue
                
                if sys_name not in model_results:
                    dev, mid, dep, avail = clean_model_name(sys_name)
                    model_meta[sys_name] = {"developer": dev, "id": mid, "deployment": dep, "availability": avail, "name": sys_name}
                    model_results[sys_name] = []

                metric_id = f"{BENCHMARK_SLUG}.eer_percent"
                metric_name = "Equal Error Rate (EER, %)"
                eval_desc = f"Equal Error Rate (EER, %) on {heading}"
                
                model_results[sys_name].append({
                    "evaluation_result_id": str(uuid.uuid4()),
                    "evaluation_name": f"AASIST4 - {heading}",
                    "source_data": {
                        "dataset_name": heading,
                        "source_type": "url",
                        "url": [SOURCE_URL],
                        "additional_details": {"table_index": str(table_idx)}
                    },
                    "metric_config": {
                        "evaluation_description": eval_desc,
                        "metric_id": metric_id,
                        "metric_name": metric_name,
                        "metric_kind": "eer",
                        "metric_unit": "percent",
                        "lower_is_better": True,
                        "score_type": "continuous",
                        "min_score": 0.0,
                        "max_score": 100.0
                    },
                    "score_details": {
                        "score": val,
                        "details": {"table_heading": heading, "subset": sys_name}
                    }
                })

            elif table_idx == 3:
                if not headers_list:
                    continue
                sys_name = col_texts[0]
                if not sys_name or sys_name in ["System", "Test set"]:
                    continue

                if sys_name not in model_results:
                    dev, mid, dep, avail = clean_model_name(sys_name)
                    model_meta[sys_name] = {"developer": dev, "id": mid, "deployment": dep, "availability": avail, "name": sys_name}
                    model_results[sys_name] = []

                for col_idx in range(1, min(len(col_texts), len(headers_list))):
                    test_set_name = headers_list[col_idx]
                    val_str = col_texts[col_idx]
                    if val_str in ["–", "-", "", "None"]:
                        continue
                    try:
                        val = float(val_str)
                    except ValueError:
                        continue

                    metric_id = f"{BENCHMARK_SLUG}.{test_set_name.lower().replace(' ', '_').replace('-', '_')}_eer"
                    metric_name = f"EER (%) - {test_set_name}"
                    eval_desc = f"Equal Error Rate on test set {test_set_name}"

                    model_results[sys_name].append({
                        "evaluation_result_id": str(uuid.uuid4()),
                        "evaluation_name": f"AASIST4 - {test_set_name}",
                        "source_data": {
                            "dataset_name": test_set_name,
                            "source_type": "url",
                            "url": [SOURCE_URL],
                            "additional_details": {"test_set": test_set_name}
                        },
                        "metric_config": {
                            "evaluation_description": eval_desc,
                            "metric_id": metric_id,
                            "metric_name": metric_name,
                            "metric_kind": "eer",
                            "metric_unit": "percent",
                            "lower_is_better": True,
                            "score_type": "continuous",
                            "min_score": 0.0,
                            "max_score": 100.0
                        },
                        "score_details": {
                            "score": val,
                            "details": {"test_set": test_set_name, "system": sys_name}
                        }
                    })

            elif table_idx in [5, 6, 7, 8]:
                if len(headers_list) < 3:
                    continue
                subset_name = col_texts[0]
                trials_info = col_texts[1] if len(col_texts) > 1 else ""
                
                system_headers = headers_list[2:-2] if len(headers_list) > 4 else headers_list[2:]
                for sys_idx, sys_name in enumerate(system_headers):
                    col_idx = 2 + sys_idx
                    if col_idx >= len(col_texts):
                        break
                    val_str = col_texts[col_idx]
                    if val_str in ["–", "-", "", "None"]:
                        continue
                    try:
                        val = float(val_str)
                    except ValueError:
                        continue

                    if sys_name not in model_results:
                        dev, mid, dep, avail = clean_model_name(sys_name)
                        model_meta[sys_name] = {"developer": dev, "id": mid, "deployment": dep, "availability": avail, "name": sys_name}
                        model_results[sys_name] = []

                    metric_id = f"{BENCHMARK_SLUG}.track.{subset_name.lower().replace(' ', '_')}.eer"
                    metric_name = f"EER (%) - {heading} - {subset_name}"
                    eval_desc = f"Equal Error Rate for {subset_name} under {heading}"

                    model_results[sys_name].append({
                        "evaluation_result_id": str(uuid.uuid4()),
                        "evaluation_name": f"AASIST4 - {heading} - {subset_name}",
                        "source_data": {
                            "dataset_name": f"{heading} - {subset_name}",
                            "source_type": "url",
                            "url": [SOURCE_URL],
                            "additional_details": {"trials": trials_info, "subset": subset_name}
                        },
                        "metric_config": {
                            "evaluation_description": eval_desc,
                            "metric_id": metric_id,
                            "metric_name": metric_name,
                            "metric_kind": "eer",
                            "metric_unit": "percent",
                            "lower_is_better": True,
                            "score_type": "continuous",
                            "min_score": 0.0,
                            "max_score": 100.0
                        },
                        "score_details": {
                            "score": val,
                            "details": {"trials": trials_info, "subset": subset_name, "track": heading}
                        }
                    })

    if "AASIST4" not in model_results:
        model_meta["AASIST4"] = {
            "developer": "BitmanagerAI Speech Lab",
            "id": "bitmanagerai-speech-lab/aasist4",
            "deployment": "externally_managed",
            "availability": "open_weights",
            "name": "AASIST4"
        }
        model_results["AASIST4"] = []

    # Write one JSON file per model
    for sys_name, results in model_results.items():
        if not results:
            continue
        meta = model_meta.get(sys_name, {
            "developer": "Various",
            "id": f"speech-deepfake/{sys_name.lower().replace(' ', '-')}",
            "deployment": "externally_managed",
            "availability": "open_weights",
            "name": sys_name
        })

        developer_slug = meta["developer"].lower().replace(" ", "-").replace("/", "-")
        model_slug = meta["id"].split("/")[-1].lower().replace(" ", "-").replace("/", "-")
        benchmark_slug = BENCHMARK_SLUG

        eval_id = f"{benchmark_slug}/{meta['id']}/{retrieved_timestamp}"

        evaluation_log = {
            "schema_version": SCHEMA_VERSION,
            "evaluation_id": eval_id,
            "evaluation_timestamp": evaluation_timestamp,
            "retrieved_timestamp": retrieved_timestamp,
            "source_metadata": {
                "source_name": "AASIST4: A Large-Scale Study of Speech Deepfake Detection across Foundation Models, Data and Benchmarks",
                "source_type": "documentation",
                "source_organization_name": ORGANIZATION,
                "source_organization_url": SOURCE_URL,
                "evaluator_relationship": "third_party",
                "additional_details": {
                    "benchmark_description": "AASIST4 is a comprehensive study and benchmark suite evaluating speech deepfake detection across foundation models, data, and diverse acoustic/dialect conditions.",
                    "source_url": SOURCE_URL
                }
            },
            "eval_library": {
                "name": "unknown",
                "version": "unknown"
            },
            "model_info": {
                "name": meta["name"],
                "id": meta["id"],
                "developer": meta["developer"],
                "additional_details": {
                    "deployment_type": meta["deployment"],
                    "model_availability": meta["availability"]
                }
            },
            "evaluation_results": results
        }

        validated_log = EvaluationLog.model_validate(evaluation_log)

        target_dir = output_dir / benchmark_slug / developer_slug / model_slug
        target_dir.mkdir(parents=True, exist_ok=True)
        file_path = target_dir / f"{uuid.uuid4()}.json"

        with open(file_path, "w", encoding="utf-8") as f:
            f.write(validated_log.model_dump_json(indent=2))

if __name__ == "__main__":
    main()
