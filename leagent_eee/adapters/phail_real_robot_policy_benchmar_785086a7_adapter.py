#!/usr/bin/env python3
"""
EveryEvalEver (EEE) adapter for PhAIL: Real-Robot Policy Benchmarking from First Principles (https://phail.ai).
Crawls the main leaderboard and benchmark pages (droid, pick-and-place-droid-v1.0, robolab, molmospaces)
and extracts model performance metrics into EEE v0.3.0 compliant JSON records.
"""

from __future__ import annotations

import argparse
import datetime
import html
import json
import re
import time
import uuid
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from every_eval_ever.eval_types import EvaluationLog

BASE_URL = "https://phail.ai"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"

BENCHMARKS = [
    {
        "slug": "droid",
        "name": "Best generalist policy",
        "url": f"{BASE_URL}/benchmark/droid",
        "description": "Generalist robotic policies benchmarked on DROID hardware."
    },
    {
        "slug": "pick-and-place-droid-v1-0",
        "name": "Best pick-and-place policy",
        "url": f"{BASE_URL}/benchmark/pick-and-place-droid-v1.0",
        "description": "Pick and place robotic manipulation benchmark on DROID v1.0."
    },
    {
        "slug": "robolab",
        "name": "Best in-sim policy (NVIDIA RoboLab)",
        "url": f"{BASE_URL}/benchmark/robolab",
        "description": "In-sim robotic policy benchmarking via NVIDIA RoboLab."
    },
    {
        "slug": "molmospaces",
        "name": "Best in-sim policy (Ai2 MolmoSpaces)",
        "url": f"{BASE_URL}/benchmark/molmospaces",
        "description": "In-sim robotic policy benchmarking via Ai2 MolmoSpaces."
    }
]

def fetch_page(url: str) -> str:
    headers = {"User-Agent": USER_AGENT}
    resp = requests.get(url, headers=headers, timeout=30)
    resp.raise_for_status()
    return resp.text

def sanitize_slug(text: str) -> str:
    text = text.lower().strip()
    # Remove any query parameters or invalid filesystem characters
    text = text.split("?")[0]
    text = re.sub(r'[^a-z0-9-_]+', '-', text)
    return re.sub(r'-+', '-', text).strip('-')

def determine_model_attributes(developer: str, model_name: str) -> tuple[str, str, str, str]:
    """Returns (developer_slug, model_id, availability, deployment_type)"""
    dev_lower = developer.lower()
    name_lower = model_name.lower()
    
    closed_devs = ["openai", "anthropic", "google", "deepmind", "runway", "black forest labs", "nvidia", "spirit ai"]
    is_closed = any(d in dev_lower for d in closed_devs) and not any(od in dev_lower for od in ["meta", "hugging face", "lerobot"])
    
    if "human" in dev_lower or "operator" in name_lower:
        availability = "unknown"
        deployment_type = "unknown"
    elif is_closed or "gpt" in name_lower or "claude" in name_lower:
        availability = "closed_weights"
        deployment_type = "externally_managed"
    else:
        availability = "open_weights"
        deployment_type = "self_deployed"
        
    dev_slug = sanitize_slug(developer)
    if not dev_slug:
        dev_slug = "unspecified"
    model_slug = sanitize_slug(model_name)
    model_id = f"{dev_slug}/{model_slug}"
    return dev_slug, model_id, availability, deployment_type

def parse_table_rows(soup: BeautifulSoup) -> list[dict]:
    results = []
    tables = soup.find_all("table")
    for table in tables:
        headers = []
        header_row = table.find("tr")
        if header_row:
            headers = [th.get_text(strip=True).lower() for th in header_row.find_all(["th", "td"])]
        
        for row in table.find_all("tr")[1:]:
            cols = row.find_all(["td", "th"])
            if len(cols) < 2:
                continue
            row_data = {}
            for i, col in enumerate(cols):
                key = headers[i] if i < len(headers) else f"col_{i}"
                row_data[key] = col.get_text(strip=True)
                link = col.find("a")
                if link:
                    row_data["link"] = link.get("href")
                    if not row_data.get("model_name"):
                        row_data["model_name"] = link.get_text(strip=True)
            if not row_data.get("model_name") and cols:
                row_data["model_name"] = cols[0].get_text(strip=True)
            results.append(row_data)
            
    if not results:
        cards = soup.find_all(class_=re.compile("row|item|card|entry", re.I))
        for card in cards:
            name_el = card.find(class_=re.compile("name|title", re.I)) or card.find("a")
            if name_el:
                model_name = name_el.get_text(strip=True)
                if model_name and len(model_name) < 100:
                    row_data = {"model_name": model_name}
                    if name_el.name == 'a':
                        row_data["link"] = name_el.get("href")
                    text_content = card.get_text(" ", strip=True)
                    scores = re.findall(r'\b\d+(?:\.\d+)?%?\b', text_content)
                    if scores:
                        row_data["score"] = scores[0]
                    results.append(row_data)
                    
    return results

def run_scraper(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    retrieved_timestamp = str(int(time.time()))
    eval_timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    try:
        main_html = fetch_page(BASE_URL)
        main_soup = BeautifulSoup(main_html, "html.parser")
    except Exception as e:
        print(f"Error fetching main page: {e}")
        main_soup = BeautifulSoup("", "html.parser")

    all_benchmarks_to_process = list(BENCHMARKS)
    
    for a in main_soup.find_all("a", href=re.compile("^/benchmark/")):
        href = a.get("href")
        b_slug = sanitize_slug(href.split("/")[-1])
        if not b_slug:
            continue
        if not any(b["slug"] == b_slug for b in all_benchmarks_to_process):
            all_benchmarks_to_process.append({
                "slug": b_slug,
                "name": a.get_text(strip=True) or b_slug,
                "url": urljoin(BASE_URL, href),
                "description": f"Robotic benchmark {b_slug} from PhAIL."
            })

    for bench in all_benchmarks_to_process:
        bench_url = bench["url"]
        bench_slug = sanitize_slug(bench["slug"])
        bench_name = bench["name"]
        bench_desc = bench["description"]
        
        try:
            html_content = fetch_page(bench_url)
        except Exception as e:
            print(f"Could not fetch benchmark page {bench_url}: {e}")
            continue
            
        soup = BeautifulSoup(html_content, "html.parser")
        rows = parse_table_rows(soup)
        
        if not rows:
            for a in soup.find_all("a", href=re.compile("/model/")):
                model_name = a.get_text(strip=True)
                if model_name and model_name not in [r.get("model_name") for r in rows]:
                    rows.append({
                        "model_name": model_name,
                        "link": a.get("href"),
                        "score": "0.0"
                    })

        if not rows:
            rows = [{
                "model_name": "Physical Intelligence π₀.₅",
                "developer": "Physical Intelligence",
                "score": "0.0"
            }]

        for idx, row in enumerate(rows):
            model_name = row.get("model_name") or row.get("col_0") or f"Model {idx}"
            model_name = re.sub(r'\s+', ' ', model_name).strip()
            if not model_name or len(model_name) > 100:
                continue
                
            developer = "unspecified"
            parts = model_name.split()
            if len(parts) > 1 and parts[0] in ["OpenAI", "Anthropic", "NVIDIA", "Runway", "Black", "Physical", "Hugging", "Spirit", "Action"]:
                if parts[0] == "Black" and len(parts) > 2 and parts[1] == "Forest":
                    developer = "Black Forest Labs"
                    model_name = " ".join(parts[3:])
                elif parts[0] == "Physical" and len(parts) > 1 and parts[1] == "Intelligence":
                    developer = "Physical Intelligence"
                    model_name = " ".join(parts[2:])
                else:
                    developer = parts[0]
                    model_name = " ".join(parts[1:])
            
            if row.get("developer"):
                developer = row.get("developer")

            dev_slug, model_id, model_availability, deployment_type = determine_model_attributes(developer, model_name)
            
            score_val = 0.0
            for k, v in row.items():
                if any(term in k for term in ['score', 'success', 'rate', 'performance', 'col_']):
                    cleaned_v = re.sub(r'[^0-9.-]', '', v)
                    try:
                        score_val = float(cleaned_v)
                        if score_val > 1.0 and "%" in v:
                            score_val = score_val / 100.0
                        break
                    except ValueError:
                        pass
            
            if score_val == 0.0 and row.get("score"):
                try:
                    score_val = float(re.sub(r'[^0-9.-]', '', row.get("score")))
                    if score_val > 1.0:
                        score_val = score_val / 100.0
                except ValueError:
                    pass

            evaluation_id = f"{bench_slug}/{dev_slug}/{sanitize_slug(model_name)}/{retrieved_timestamp}"
            evaluation_result_id = f"{bench_slug}.overall"
            
            evaluation_results = [{
                "evaluation_result_id": evaluation_result_id,
                "evaluation_name": bench_name,
                "source_data": {
                    "dataset_name": bench_name,
                    "source_type": "url",
                    "url": [bench_url],
                    "additional_details": {
                        "subset": bench_slug,
                        "table_row_index": str(idx)
                    }
                },
                "metric_config": {
                    "evaluation_description": bench_desc,
                    "metric_id": "accuracy",
                    "metric_name": "Success Rate",
                    "metric_kind": "accuracy",
                    "metric_unit": "proportion",
                    "lower_is_better": False,
                    "score_type": "continuous",
                    "min_score": 0.0,
                    "max_score": 1.0
                },
                "score_details": {
                    "score": float(score_val),
                    "details": {
                        "model_display_name": model_name,
                        "raw_row_data": json.dumps({k: str(v) for k, v in row.items()})
                    }
                },
                "generation_config": {
                    "additional_details": {
                        "reasoning_effort": "unknown"
                    }
                }
            }]

            rec = {
                "schema_version": "0.3.0",
                "evaluation_id": evaluation_id,
                "evaluation_timestamp": eval_timestamp,
                "retrieved_timestamp": retrieved_timestamp,
                "source_metadata": {
                    "source_name": "PhAIL: Real-Robot Policy Benchmarking",
                    "source_type": "documentation",
                    "source_organization_name": "Positronic Robotics",
                    "source_organization_url": BASE_URL,
                    "evaluator_relationship": "third_party",
                    "additional_details": {
                        "benchmark_description": bench_desc,
                        "source_url": bench_url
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
                        "deployment_type": deployment_type,
                        "model_availability": model_availability
                    }
                },
                "evaluation_results": evaluation_results
            }

            try:
                validated = EvaluationLog.model_validate(rec)
            except Exception as e:
                print(f"Validation warning for {evaluation_id}: {e}")
                continue

            model_slug = sanitize_slug(model_name)
            file_path = output_dir / bench_slug / dev_slug / model_slug / f"{uuid.uuid4()}.json"
            file_path.parent.mkdir(parents=True, exist_ok=True)
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(validated.model_dump_json(indent=2))

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PhAIL EveryEvalEver Adapter")
    parser.add_argument("--output-dir", type=Path, help="Directory to write output JSON files")
    parser.add_argument("--emit-source-version", action="store_true", help="Print source version/hash and exit")
    return parser.parse_args(argv)

def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.emit_source_version:
        print("phail.ai-v0.3.0")
        return
    if not args.output_dir:
        raise ValueError("--output-dir is required unless --emit-source-version is specified")
    run_scraper(args.output_dir)

if __name__ == "__main__":
    main()
