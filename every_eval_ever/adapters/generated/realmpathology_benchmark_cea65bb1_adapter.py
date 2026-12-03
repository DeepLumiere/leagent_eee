#!/usr/bin/env python3
import argparse
import hashlib
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from every_eval_ever.eval_types import EvaluationLog

SOURCE_URL = "https://www.micro1.ai/benchmark/realm-pathology"
BENCHMARK_NAME = "RealmPathology Benchmark"
BENCHMARK_SLUG = "realm-pathology"
ORG_NAME = "Micro1"
ORG_URL = "https://www.micro1.ai"

def slugify(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r'[^a-z0-9]+', '-', text)
    return text.strip('-')

def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=f"EEE Adapter for {BENCHMARK_NAME}")
    parser.add_argument("--output-dir", type=str, help="Directory to store EEE JSON files")
    parser.add_argument("--emit-source-version", action="store_true", help="Print source version hash and exit")
    return parser.parse_args(argv)

def get_source_version() -> str:
    # Compute deterministic hash of the source URL and benchmark name
    h = hashlib.sha256(f"{SOURCE_URL}-{BENCHMARK_NAME}".encode("utf-8")).hexdigest()
    return f"v1.0.0-{h[:12]}"

def main(argv: list[str] | None = None):
    args = parse_args(argv)
    if args.emit_source_version:
        print(get_source_version())
        return

    if not args.output_dir:
        raise ValueError("--output-dir is required unless --emit-source-version is provided")

    output_dir = Path(args.output_dir)
    
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) EveryEvalEverAdapter/1.0"}
    resp = httpx.get(SOURCE_URL, headers=headers, timeout=30.0)
    resp.raise_for_status()
    html_content = resp.text

    soup = BeautifulSoup(html_content, "html.parser")
    tables = soup.find_all("table")
    
    # We are interested in Table 1 (Performance summary), Table 3 (Where the points go), Table 4 (Report knowledge), Table 7 (Reading effort)
    # Let's parse all tables from soup using our inventory logic or generic table parser.
    
    parsed_tables = []
    for t in tables:
        rows = []
        for tr in t.find_all("tr"):
            cols = [td.get_text(strip=True) for td in tr.find_all(["th", "td"])]
            if cols:
                rows.append(cols)
        parsed_tables.append(rows)

    # Let's map model names to their collected metrics across tables
    # Table 1: Performance summary: ['Model', 'Effort', 'Mean', '95% CI', 'Best of 3', 'Pass@3', 'Perfect', 'Tasks won']
    # Table 3: Where the points go: ['Model', 'Extraction', 'Classification', 'Interpretation', 'Management', 'Communication']
    # Table 4: Report knowledge versus guideline knowledge: ['Model', 'In the report (n=478)', 'Needs outside knowledge (n=294)', 'Numeric (n=175)', 'Textual (n=597)']
    # Table 7: Reading effort, not just score: ['Model', 'Turns', 'Tool calls', 'Minutes', 'Reasoning tokens (k)']

    model_data = {}

    def get_or_create_model(model_name: str):
        if model_name not in model_data:
            model_data[model_name] = {
                "name": model_name,
                "id": f"{slugify(model_name.split()[0])}/{slugify(model_name)}",
                "developer": model_name.split()[0],
                "results": []
            }
        return model_data[model_name]

    # Parse Table 1
    if len(parsed_tables) > 1:
        t1 = parsed_tables[1]
        headers_t1 = t1[0]
        for row in t1[1:]:
            if len(row) < len(headers_t1):
                continue
            m_name = row[0]
            m_entry = get_or_create_model(m_name)
            effort = row[1]
            mean_score = float(row[2])
            ci_str = row[3] # e.g. "0.742 to 0.817"
            ci_lower, ci_upper = None, None
            if " to " in ci_str:
                try:
                    parts = ci_str.split(" to ")
                    ci_lower = float(parts[0])
                    ci_upper = float(parts[1])
                except ValueError:
                    pass

            best_of_3 = float(row[4])
            pass_at_3 = float(row[5])
            perfect_pct = row[6]
            tasks_won_pct = row[7]

            m_entry["results"].append({
                "id": "realm-pathology.mean",
                "name": "Mean Task Score",
                "desc": "Mean of task means across anatomic pathology report interpretation tasks.",
                "kind": "accuracy",
                "unit": "proportion",
                "score": mean_score,
                "min": 0.0,
                "max": 1.0,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
                "details": {"reasoning_effort": effort, "perfect_percentage": perfect_pct, "tasks_won_percentage": tasks_won_pct}
            })

            m_entry["results"].append({
                "id": "realm-pathology.best_of_3",
                "name": "Best of 3",
                "desc": "Best score achieved across 3 rollouts per task.",
                "kind": "accuracy",
                "unit": "proportion",
                "score": best_of_3,
                "min": 0.0,
                "max": 1.0,
                "details": {"reasoning_effort": effort}
            })

            m_entry["results"].append({
                "id": "realm-pathology.pass_at_3",
                "name": "Pass@3",
                "desc": "Pass rate across 3 rollouts per task.",
                "kind": "pass_rate",
                "unit": "proportion",
                "score": pass_at_3,
                "min": 0.0,
                "max": 1.0,
                "details": {"reasoning_effort": effort}
            })

    # Parse Table 3 (Where the points go: Extraction, Classification, Interpretation, Management, Communication)
    if len(parsed_tables) > 3:
        t3 = parsed_tables[3]
        headers_t3 = t3[0]
        for row in t3[1:]:
            if len(row) < len(headers_t3):
                continue
            m_name = row[0]
            m_entry = get_or_create_model(m_name)
            for i, cat in enumerate(["Extraction", "Classification", "Interpretation", "Management", "Communication"], start=1):
                if i < len(row):
                    val_str = row[i].rstrip("%")
                    try:
                        val = float(val_str) / 100.0
                        m_entry["results"].append({
                            "id": f"realm-pathology.category.{slugify(cat)}",
                            "name": f"Category: {cat}",
                            "desc": f"Score on {cat} rubric criteria in pathology report interpretation.",
                            "kind": "accuracy",
                            "unit": "proportion",
                            "score": val,
                            "min": 0.0,
                            "max": 1.0
                        })
                    except ValueError:
                        pass

    # Parse Table 4 (Report knowledge vs guideline knowledge)
    if len(parsed_tables) > 4:
        t4 = parsed_tables[4]
        headers_t4 = t4[0]
        for row in t4[1:]:
            if len(row) < len(headers_t4):
                continue
            m_name = row[0]
            m_entry = get_or_create_model(m_name)
            metrics_map = [
                ("in_report", "In the report (n=478)", "Performance on tasks where information is in the report"),
                ("outside_knowledge", "Needs outside knowledge (n=294)", "Performance on tasks requiring outside clinical/guideline knowledge"),
                ("numeric", "Numeric (n=175)", "Performance on numeric findings"),
                ("textual", "Textual (n=597)", "Performance on textual findings")
            ]
            for idx, (m_id, m_name_col, m_desc) in enumerate(metrics_map, start=1):
                if idx < len(row):
                    try:
                        val = float(row[idx])
                        m_entry["results"].append({
                            "id": f"realm-pathology.knowledge.{m_id}",
                            "name": m_name_col,
                            "desc": m_desc,
                            "kind": "accuracy",
                            "unit": "proportion",
                            "score": val,
                            "min": 0.0,
                            "max": 1.0
                        })
                    except ValueError:
                        pass

    # Parse Table 7 (Reading effort)
    if len(parsed_tables) > 7:
        t7 = parsed_tables[7]
        headers_t7 = t7[0]
        for row in t7[1:]:
            if len(row) < len(headers_t7):
                continue
            m_name = row[0]
            m_entry = get_or_create_model(m_name)
            effort_metrics = [
                ("turns", "Turns", "Average turns per task", "count", 1.0),
                ("tool_calls", "Tool Calls", "Average tool calls per task", "count", 1.0),
                ("minutes", "Minutes", "Average duration in minutes per task", "ms", 60000.0), # or store as minutes unit
                ("reasoning_tokens_k", "Reasoning Tokens (k)", "Average reasoning tokens in thousands", "tokens", 1000.0)
            ]
            for idx, (m_id, m_name_col, m_desc, m_unit, scale) in enumerate(effort_metrics, start=1):
                if idx < len(row):
                    try:
                        val = float(row[idx])
                        # For minutes and tokens, keep appropriate unit or custom unit
                        unit_str = "count" if m_unit == "count" else "tokens" if m_unit == "tokens" else "minutes"
                        m_entry["results"].append({
                            "id": f"realm-pathology.effort.{m_id}",
                            "name": f"Effort: {m_name_col}",
                            "desc": m_desc,
                            "kind": "other",
                            "unit": unit_str,
                            "score": val,
                            "min": 0.0,
                            "max": "Infinity"
                        })
                    except ValueError:
                        pass

    retrieved_timestamp = str(int(datetime.now(timezone.utc).timestamp()))
    evaluation_timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for model_name, m_data in model_data.items():
        if not m_data["results"]:
            continue

        developer_slug = slugify(m_data["developer"])
        model_slug = slugify(model_name)
        eval_id = f"{BENCHMARK_SLUG}/{developer_slug}/{model_slug}/{retrieved_timestamp}"

        evaluation_results = []
        for r in m_data["results"]:
            res_id = f"{eval_id}/{r['id']}"
            
            uncertainty_dict = {}
            if r.get("ci_lower") is not None and r.get("ci_upper") is not None:
                uncertainty_dict["confidence_interval"] = {
                    "lower": r["ci_lower"],
                    "upper": r["ci_upper"],
                    "confidence_level": 0.95
                }

            details_dict = {}
            if "details" in r:
                for k, v in r["details"].items():
                    details_dict[k] = str(v)

            gen_config = {}
            if "details" in r and "reasoning_effort" in r["details"]:
                gen_config["additional_details"] = {"reasoning_effort": str(r["details"]["reasoning_effort"])}

            score_details = {
                "score": r["score"],
                "details": details_dict
            }
            if uncertainty_dict:
                score_details["uncertainty"] = uncertainty_dict

            metric_config = {
                "evaluation_description": r["desc"],
                "metric_id": r["id"],
                "metric_name": r["name"],
                "metric_kind": r["kind"],
                "metric_unit": r["unit"],
                "lower_is_better": False,
                "score_type": "continuous",
                "min_score": r["min"],
                "max_score": r["max"]
            }

            eval_res = {
                "evaluation_result_id": res_id,
                "evaluation_name": BENCHMARK_NAME,
                "source_data": {
                    "dataset_name": BENCHMARK_NAME,
                    "source_type": "url",
                    "url": [SOURCE_URL],
                    "additional_details": {
                        "subset": r["name"]
                    }
                },
                "metric_config": metric_config,
                "score_details": score_details
            }
            if gen_config:
                eval_res["generation_config"] = gen_config

            evaluation_results.append(eval_res)

        record = {
            "schema_version": "0.3.0",
            "evaluation_id": eval_id,
            "evaluation_timestamp": evaluation_timestamp,
            "retrieved_timestamp": retrieved_timestamp,
            "source_metadata": {
                "source_name": BENCHMARK_NAME,
                "source_type": "documentation",
                "source_organization_name": ORG_NAME,
                "source_organization_url": ORG_URL,
                "evaluator_relationship": "third_party",
                "additional_details": {
                    "benchmark_description": "RealmPathology Benchmark tests whether frontier models can read a real anatomic pathology report and produce structured interpretations a tumor board can act on.",
                    "source_url": SOURCE_URL
                }
            },
            "eval_library": {
                "name": "every_eval_ever_adapter",
                "version": "1.0.0"
            },
            "model_info": {
                "name": model_name,
                "id": m_data["id"],
                "developer": m_data["developer"],
                "additional_details": {
                    "deployment_type": "unknown",
                    "model_availability": "unknown"
                }
            },
            "evaluation_results": evaluation_results
        }

        # Validate with EvaluationLog
        validated_log = EvaluationLog.model_validate(record)

        # Save to file
        model_out_dir = output_dir / BENCHMARK_SLUG / developer_slug / model_slug
        model_out_dir.mkdir(parents=True, exist_ok=True)
        file_path = model_out_dir / f"{uuid.uuid4()}.json"

        with open(file_path, "w", encoding="utf-8") as f:
            f.write(validated_log.model_dump_json(indent=2))

if __name__ == "__main__":
    main()
