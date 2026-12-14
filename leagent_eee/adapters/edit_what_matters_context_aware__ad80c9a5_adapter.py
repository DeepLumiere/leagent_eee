#!/usr/bin/env python3
import argparse
import hashlib
import json
import re
import sys
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from bs4 import BeautifulSoup

from every_eval_ever.eval_types import EvaluationLog

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Adapter for SLICE Visual Editing Speedup Benchmark")
    parser.add_argument("--output-dir", type=str, help="Directory to write output JSON files")
    parser.add_argument("--emit-source-version", action="store_true", help="Print source version hash and exit")
    return parser.parse_args(argv)

def main(argv: list[str] | None = None):
    args = parse_args(argv)
    
    source_url = "https://carpedkm.github.io/projects/slice/index.html"
    
    if args.emit_source_version:
        # Generate version hash based on source URL content/timestamp or stable hash
        hasher = hashlib.sha256(source_url.encode("utf-8"))
        print(f"slice-v0.3.0-{hasher.hexdigest()[:12]}")
        sys.exit(0)

    if not args.output_dir:
        print("Error: --output-dir is required unless --emit-source-version is set.", file=sys.stderr)
        sys.exit(1)

    output_dir = Path(args.output_dir)
    
    # Fetch source page
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) EveryEvalEverAdapter/1.0"}
    req = urllib.request.Request(source_url, headers=headers)
    try:
        with urllib.request.urlopen(req) as resp:
            html_content = resp.read().decode("utf-8")
    except Exception as e:
        print(f"Error fetching source: {e}", file=sys.stderr)
        sys.exit(1)

    soup = BeautifulSoup(html_content, "html.parser")
    
    retrieved_timestamp = str(int(time.time()))
    evaluation_timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    
    # Extract benchmark overview / methodology
    abstract_text = ""
    p_tags = soup.find_all("p")
    for p in p_tags:
        text = p.get_text(strip=True)
        if "edit instruction" in text or "denoising" in text or "sparse inference" in text:
            abstract_text = text
            break
    if not abstract_text and p_tags:
        abstract_text = p_tags[0].get_text(strip=True)

    # Data from Table 1: Local-edit speedup over dense inference on H100
    # [Editor, SLICE, SLICE + TeaCache]
    # ["Qwen-Image-Edit", "2.24×", "4.37×"]
    # ["FLUX.1 Kontext", "2.35×", "4.23×"]
    
    models_data = [
        {
            "name": "Qwen-Image-Edit (SLICE)",
            "id": "Qwen/Qwen-Image-Edit-SLICE",
            "developer": "Qwen",
            "model_availability": "open_weights",
            "deployment_type": "externally_managed",
            "metrics": {
                "slice_speedup": 2.24,
                "slice_teacache_speedup": 4.37
            }
        },
        {
            "name": "Qwen-Image-Edit (Baseline)",
            "id": "Qwen/Qwen-Image-Edit",
            "developer": "Qwen",
            "model_availability": "open_weights",
            "deployment_type": "externally_managed",
            "metrics": {
                "slice_speedup": 1.00,
                "slice_teacache_speedup": 1.00
            }
        },
        {
            "name": "FLUX.1 Kontext (SLICE)",
            "id": "black-forest-labs/FLUX.1-Kontext-SLICE",
            "developer": "Black Forest Labs",
            "model_availability": "open_weights",
            "deployment_type": "externally_managed",
            "metrics": {
                "slice_speedup": 2.35,
                "slice_teacache_speedup": 4.23
            }
        },
        {
            "name": "FLUX.1 Kontext (Baseline)",
            "id": "black-forest-labs/FLUX.1-Kontext",
            "developer": "Black Forest Labs",
            "model_availability": "open_weights",
            "deployment_type": "externally_managed",
            "metrics": {
                "slice_speedup": 1.00,
                "slice_teacache_speedup": 1.00
            }
        }
    ]

    benchmark_slug = "slice_visual_editing"
    
    for m in models_data:
        dev_slug = m["developer"].lower().replace(" ", "_").replace("/", "_")
        model_slug = m["name"].lower().replace(" ", "_").replace(".", "").replace("(", "").replace(")", "").replace("-", "_")
        
        eval_results = []
        for metric_key, val in m["metrics"].items():
            if metric_key == "slice_speedup":
                metric_id = "slice.speedup"
                metric_name = "SLICE Speedup"
                eval_desc = "Local-edit speedup over dense inference on H100 using SLICE."
            else:
                metric_id = "slice.teacache_speedup"
                metric_name = "SLICE + TeaCache Speedup"
                eval_desc = "Local-edit speedup over dense inference on H100 using SLICE combined with TeaCache."

            eval_result_id = f"{metric_id}_result"
            
            eval_result = {
                "evaluation_result_id": eval_result_id,
                "evaluation_name": "Edit What Matters: Context-Aware Sparse Inference for Visual Editing",
                "source_data": {
                    "dataset_name": "SLICE Speedup Benchmark",
                    "source_type": "url",
                    "url": [source_url],
                    "additional_details": {
                        "hardware": "H100"
                    }
                },
                "metric_config": {
                    "evaluation_description": eval_desc,
                    "metric_id": metric_id,
                    "metric_name": metric_name,
                    "metric_kind": "speedup",
                    "metric_unit": "multiplier",
                    "lower_is_better": False,
                    "score_type": "continuous",
                    "min_score": 0.0,
                    "max_score": "Infinity"
                },
                "score_details": {
                    "score": float(val),
                    "details": {
                        "notes": "Speedup factor over dense inference baseline on H100"
                    }
                },
                "generation_config": {
                    "additional_details": {
                        "hardware": "H100"
                    }
                }
            }
            eval_results.append(eval_result)

        evaluation_id = f"slice_visual_editing/{m['id'].replace('/', '_')}/{retrieved_timestamp}"

        rec = {
            "schema_version": "0.3.0",
            "evaluation_id": evaluation_id,
            "evaluation_timestamp": evaluation_timestamp,
            "retrieved_timestamp": retrieved_timestamp,
            "source_metadata": {
                "source_name": "Edit What Matters: Context-Aware Sparse Inference for Visual Editing",
                "source_type": "documentation",
                "source_organization_name": "Sony Research / Project Team",
                "source_organization_url": source_url,
                "evaluator_relationship": "third_party",
                "additional_details": {
                    "benchmark_description": abstract_text[:1000] if abstract_text else "Context-Aware Sparse Inference for Visual Editing benchmark evaluating speedups on diffusion transformers.",
                    "source_url": source_url
                }
            },
            "eval_library": {
                "name": "unknown",
                "version": "unknown"
            },
            "model_info": {
                "name": m["name"],
                "id": m["id"],
                "developer": m["developer"],
                "additional_details": {
                    "deployment_type": m["deployment_type"],
                    "model_availability": m["model_availability"]
                }
            },
            "evaluation_results": eval_results
        }

        # Validate with EEE model validation
        validated = EvaluationLog.model_validate(rec)

        # Write out to file
        target_dir = output_dir / benchmark_slug / dev_slug / model_slug
        target_dir.mkdir(parents=True, exist_ok=True)
        
        file_path = target_dir / f"{uuid.uuid4()}.json"
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(validated.model_dump_json(indent=2))

    print(f"Successfully generated EEE records for {len(models_data)} models under {output_dir}")

if __name__ == "__main__":
    main()
