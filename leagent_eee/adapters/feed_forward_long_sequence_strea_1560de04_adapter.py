import argparse
import hashlib
import json
import re
import sys
import time
import uuid
from pathlib import Path
from bs4 import BeautifulSoup
import httpx

from every_eval_ever.eval_types import EvaluationLog

SOURCE_URL = "https://cvlab-kaist.github.io/ReMemSplat"
SOURCE_NAME = "ReMemSplat: Feed-Forward Long Sequence Streaming 3D Gaussian Splatting with Token Memory Retrieval"
ORGANIZATION = "KAIST CV Lab"

def fetch_page() -> str:
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    with httpx.Client(follow_redirects=True, timeout=30.0) as client:
        resp = client.get(SOURCE_URL, headers=headers)
        resp.raise_for_status()
        return resp.text

def parse_html_tables(html_content: str):
    soup = BeautifulSoup(html_content, "html.parser")
    tables = soup.find_all("table")
    
    parsed_tables = []
    for idx, table in enumerate(tables):
        heading = ""
        prev = table.find_previous(["h2", "h3", "p", "div"])
        if prev:
            heading = prev.get_text(strip=True)
            
        rows_data = []
        trs = table.find_all("tr")
        
        header_rows = []
        body_rows = []
        for tr in trs:
            if tr.find_all("th") and not body_rows:
                header_rows.append(tr)
            else:
                body_rows.append(tr)
                
        col_headers = []
        if header_rows:
            if len(header_rows) == 2:
                r0_cells = []
                for th in header_rows[0].find_all(["th", "td"]):
                    cs = int(th.get("colspan", 1))
                    txt = th.get_text(separator=" ", strip=True)
                    for _ in range(cs):
                        r0_cells.append(txt)
                r1_cells = []
                for th in header_rows[1].find_all(["th", "td"]):
                    cs = int(th.get("colspan", 1))
                    txt = th.get_text(separator=" ", strip=True)
                    for _ in range(cs):
                        r1_cells.append(txt)
                
                for i in range(max(len(r0_cells), len(r1_cells))):
                    p = r0_cells[i] if i < len(r0_cells) else ""
                    c = r1_cells[i] if i < len(r1_cells) else ""
                    if p and c and p != c:
                        col_headers.append(f"{p} - {c}")
                    else:
                        col_headers.append(c or p)
            else:
                for th in header_rows[0].find_all(["th", "td"]):
                    cs = int(th.get("colspan", 1))
                    txt = th.get_text(separator=" ", strip=True)
                    for _ in range(cs):
                        col_headers.append(txt)
        
        for tr in body_rows:
            cols = [td.get_text(separator=" ", strip=True) for td in tr.find_all(["td", "th"])]
            if cols:
                rows_data.append(cols)
                
        parsed_tables.append({
            "table_index": idx,
            "heading": heading,
            "headers": col_headers,
            "rows": rows_data
        })
    return parsed_tables

def get_developer(model_name: str) -> str:
    lower = model_name.lower()
    if any(k in lower for k in ["depthsplat", "zpressor", "yonosplat", "c3g", "tokengs", "zipsplat", "rememsplat"]):
        return "kaist"
    if "splatam" in lower:
        return "thirdparty"
    return "unspecified"

def get_hf_id(model_name: str) -> str:
    clean = re.sub(r'[^a-zA-Z0-9_-]', '', model_name)
    return f"cvlab-kaist/{clean}"

def generate_records() -> list[dict]:
    html = fetch_page()
    tables = parse_html_tables(html)
    
    retrieved_timestamp = str(int(time.time()))
    records = []
    
    model_metrics = {}
    
    for t in tables:
        heading = t["heading"]
        headers = t["headers"]
        rows = t["rows"]
        
        subset_name = heading if heading else f"table_{t['table_index']}"
        
        for row in rows:
            if not row or len(row) < 2:
                continue
            model_name = row[0]
            if not model_name or model_name in ["Method", "Per-scene optimization"]:
                continue
                
            values = row[1:]
            
            for i, val in enumerate(values):
                if not val or val.upper() in ["OOM", "-"]:
                    continue
                
                metric_name = headers[i + 1] if (i + 1) < len(headers) else f"metric_{i}"
                if not metric_name:
                    metric_name = f"metric_{i}"
                
                try:
                    score_val = float(val)
                except ValueError:
                    continue
                
                lower_is_better = "LPIPS" in metric_name.upper() or "↓" in metric_name
                metric_kind = "accuracy"
                if "PSNR" in metric_name.upper() or "↑" in metric_name:
                    metric_kind = "accuracy"
                elif "SSIM" in metric_name.upper():
                    metric_kind = "accuracy"
                elif "LPIPS" in metric_name.upper():
                    metric_kind = "error"
                    lower_is_better = True
                elif "#G" in metric_name.upper():
                    metric_kind = "count"
                    lower_is_better = True

                metric_id = f"rememsplat.{subset_name.lower().replace(' ', '_')}.{metric_name.lower().replace(' ', '_').replace('↑','').replace('↓','')}"
                
                if model_name not in model_metrics:
                    model_metrics[model_name] = []
                    
                model_metrics[model_name].append({
                    "evaluation_result_id": str(uuid.uuid4()),
                    "evaluation_name": f"ReMemSplat - {subset_name}",
                    "source_data": {
                        "dataset_name": subset_name,
                        "source_type": "url",
                        "url": [SOURCE_URL],
                        "additional_details": {
                            "subset": subset_name
                        }
                    },
                    "metric_config": {
                        "evaluation_description": f"Evaluation metric {metric_name} on {subset_name}",
                        "metric_id": metric_id,
                        "metric_name": metric_name,
                        "metric_kind": metric_kind,
                        "metric_unit": "proportion" if "SSIM" in metric_name else "points",
                        "lower_is_better": lower_is_better,
                        "score_type": "continuous",
                        "min_score": 0.0,
                        "max_score": "Infinity"
                    },
                    "score_details": {
                        "score": score_val,
                        "details": {
                            "raw_value": val
                        }
                    },
                    "generation_config": {
                        "additional_details": {}
                    }
                })

    for model_name, results in model_metrics.items():
        developer = get_developer(model_name)
        model_id = get_hf_id(model_name)
        eval_id = f"rememsplat/{model_id.replace('/', '_')}/{retrieved_timestamp}"
        
        record = {
            "schema_version": "0.3.0",
            "evaluation_id": eval_id,
            "retrieved_timestamp": retrieved_timestamp,
            "source_metadata": {
                "source_name": SOURCE_NAME,
                "source_type": "documentation",
                "source_organization_name": ORGANIZATION,
                "source_organization_url": SOURCE_URL,
                "evaluator_relationship": "third_party",
                "additional_details": {
                    "benchmark_description": "Feed-Forward Long Sequence Streaming 3D Gaussian Splatting with Token Memory Retrieval benchmark evaluation results across multiple datasets and view counts.",
                    "source_url": SOURCE_URL
                }
            },
            "eval_library": {
                "name": "unknown",
                "version": "unknown"
            },
            "model_info": {
                "name": model_name,
                "id": model_id,
                "developer": developer,
                "additional_details": {
                    "deployment_type": "unknown",
                    "model_availability": "open_weights"
                }
            },
            "evaluation_results": results
        }
        
        try:
            validated = EvaluationLog.model_validate(record)
            records.append(validated.model_dump(mode="json"))
        except Exception as e:
            print(f"Validation error for model {model_name}: {e}", file=sys.stderr)
            
    return records

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EveryEvalEver Adapter for ReMemSplat")
    parser.add_argument("--output-dir", type=str, help="Output directory for JSON records")
    parser.add_argument("--emit-source-version", action="store_true", help="Emit source version and exit")
    return parser.parse_args(argv)

def main(argv: list[str] | None = None):
    args = parse_args(argv)
    if args.emit_source_version:
        print("0.3.0")
        sys.exit(0)
        
    if not args.output_dir:
        print("Error: --output-dir is required unless --emit-source-version is specified.", file=sys.stderr)
        sys.exit(1)
        
    output_dir = Path(args.output_dir)
    records = generate_records()
    
    for rec in records:
        model_info = rec["model_info"]
        dev = model_info["developer"].lower().strip()
        mid = model_info["id"].split("/")[-1].lower().strip()
        benchmark_slug = "rememsplat"
        developer_slug = dev.replace(" ", "_")
        model_slug = mid.replace(" ", "_")
        
        target_dir = output_dir / benchmark_slug / developer_slug / model_slug
        target_dir.mkdir(parents=True, exist_ok=True)
        
        file_path = target_dir / f"{uuid.uuid4()}.json"
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=2)
            
    print(f"Successfully wrote {len(records)} evaluation records to {output_dir}")

if __name__ == "__main__":
    main()
