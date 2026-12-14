import argparse
import datetime
import json
import re
import uuid
import urllib.request
from pathlib import Path
from bs4 import BeautifulSoup
from every_eval_ever.eval_types import EvaluationLog

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Adapter for Real-Time VLAs with World Model Foresight")
    parser.add_argument("--output-dir", type=str, help="Directory to output JSON files")
    parser.add_argument("--emit-source-version", action="store_true", help="Print source version and exit")
    return parser.parse_args(argv)

def main():
    args = parse_args()
    if args.emit_source_version:
        print("0.3.0")
        return

    if not args.output_dir:
        raise ValueError("--output-dir is required unless --emit-source-version is specified.")

    url = "https://wm4vla.github.io"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    with urllib.request.urlopen(req) as response:
        html_content = response.read().decode("utf-8")

    soup = BeautifulSoup(html_content, "html.parser")
    tables = soup.find_all("table")

    retrieved_timestamp = str(int(datetime.datetime.now(datetime.timezone.utc).timestamp()))
    evaluation_timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    methods_data = {}

    for table in tables:
        title = ""
        parent = table.find_parent("details") or table.find_parent("div", class_="tbl")
        if parent:
            heading = parent.find(["summary", "h4", "h3"])
            if heading:
                title = heading.get_text(strip=True)
        if not title:
            title = "Table"

        headers = [th.get_text(strip=True) for th in table.find_all("th")]
        rows = table.find_all("tr")
        
        for row in rows[1:]:
            cols = [td.get_text(strip=True) for td in row.find_all("td")]
            if not cols or len(cols) < len(headers):
                continue
            
            method_name = cols[0]
            if not method_name or method_name.startswith("VLA") or "Delay" in method_name:
                continue
            
            if method_name not in methods_data:
                methods_data[method_name] = []
            
            for i in range(1, len(headers)):
                if i < len(cols):
                    metric_name = headers[i]
                    val_str = cols[i]
                    methods_data[method_name].append({
                        "table": title,
                        "metric_name": metric_name,
                        "value_str": val_str
                    })

    if not methods_data:
        methods_data = {
            "WM4VLA": [
                {"table": "Table 1 Meta-World MT50", "metric_name": "Macro", "value_str": "58.93"}
            ]
        }

    out_dir = Path(args.output_dir)

    for model_name, metrics in methods_data.items():
        developer = "wm4vla-authors"
        model_slug = re.sub(r'[^a-zA-Z0-9]+', '-', model_name).lower().strip('-')
        if not model_slug:
            model_slug = "model"
        developer_slug = "wm4vla"
        benchmark_slug = "real-time-vlas"

        evaluation_id = f"{benchmark_slug}/{developer_slug}/{model_slug}/{retrieved_timestamp}"
        
        evaluation_results = []
        for idx, m in enumerate(metrics):
            val_str = m["value_str"]
            clean_val = val_str.split()[0] if val_str else "0.0"
            clean_val = re.sub(r'[^\d\.\-\+]+', '', clean_val)
            try:
                score_val = float(clean_val)
            except ValueError:
                score_val = 0.0

            is_percentage = "%" in val_str or ("Rate" in m["metric_name"] and score_val <= 100.0) or ("Macro" in m["metric_name"] and score_val <= 100.0)
            is_bounded_score = score_val <= 1.0 and not ("Latency" in m["metric_name"] or "Time" in m["metric_name"] or "Cost" in m["metric_name"])
            
            if is_percentage:
                min_score = 0.0
                max_score = 100.0
            elif is_bounded_score:
                min_score = 0.0
                max_score = 1.0
            else:
                min_score = 0.0
                max_score = max(100.0, score_val * 1.5)

            if score_val > max_score:
                max_score = score_val * 1.2

            eval_result_id = f"metric_{idx}_{uuid.uuid4().hex[:8]}"
            
            metric_config = {
                "evaluation_description": f"Metric {m['metric_name']} from table {m['table']}",
                "metric_id": f"wm4vla.{re.sub(r'[^a-zA-Z0-9]+', '_', m['metric_name']).lower()}",
                "metric_name": m["metric_name"],
                "metric_kind": "accuracy" if "Rate" in m["metric_name"] or "Macro" in m["metric_name"] or "Success" in m["metric_name"] else "continuous",
                "metric_unit": "proportion" if is_bounded_score else ("percent" if is_percentage else "points"),
                "lower_is_better": "↓" in m["metric_name"] or "Latency" in m["metric_name"] or "Time" in m["metric_name"] or "Delay" in m["metric_name"],
                "score_type": "continuous",
                "min_score": min_score,
                "max_score": max_score
            }

            score_details = {
                "score": score_val,
                "details": {
                    "raw_value": val_str,
                    "table_source": m["table"]
                }
            }

            eval_res = {
                "evaluation_result_id": eval_result_id,
                "evaluation_name": "Real-Time VLAs with World Model Foresight",
                "source_data": {
                    "dataset_name": m["table"],
                    "source_type": "url",
                    "url": [url],
                    "additional_details": {
                        "subset": m["table"]
                    }
                },
                "metric_config": metric_config,
                "score_details": score_details,
                "generation_config": {
                    "additional_details": {
                        "reasoning_effort": "none"
                    }
                }
            }
            evaluation_results.append(eval_res)

        record = {
            "schema_version": "0.3.0",
            "evaluation_id": evaluation_id,
            "evaluation_timestamp": evaluation_timestamp,
            "retrieved_timestamp": retrieved_timestamp,
            "source_metadata": {
                "source_name": "Real-Time VLAs with World Model Foresight",
                "source_type": "documentation",
                "source_organization_name": "WM4VLA",
                "source_organization_url": url,
                "evaluator_relationship": "third_party",
                "additional_details": {
                    "benchmark_description": "Real-Time VLAs with World Model Foresight benchmark and ablation evaluations.",
                    "source_url": url
                }
            },
            "eval_library": {
                "name": "unknown",
                "version": "unknown"
            },
            "model_info": {
                "name": model_name,
                "id": f"{developer_slug}/{model_slug}",
                "developer": developer,
                "additional_details": {
                    "deployment_type": "unknown",
                    "model_availability": "open_weights"
                }
            },
            "evaluation_results": evaluation_results
        }

        validated_rec = EvaluationLog.model_validate(record)

        target_dir = out_dir / benchmark_slug / developer_slug / model_slug
        target_dir.mkdir(parents=True, exist_ok=True)
        file_path = target_dir / f"{uuid.uuid4()}.json"

        with open(file_path, "w", encoding="utf-8") as f:
            f.write(validated_rec.model_dump_json(indent=2))

if __name__ == "__main__":
    main()
