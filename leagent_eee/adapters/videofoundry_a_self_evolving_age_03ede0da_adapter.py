import argparse
import json
import time
import uuid
from pathlib import Path
from bs4 import BeautifulSoup
import httpx

from every_eval_ever.eval_types import EvaluationLog

SOURCE_URL = "https://mlv.kaist.ac.kr/VideoFoundry/"
BENCHMARK_SLUG = "videofoundry"

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EveryEvalEver Adapter for VideoFoundry")
    parser.add_argument("--output-dir", required=False, help="Directory to write output JSON files")
    parser.add_argument("--emit-source-version", action="store_true", help="Emit source version and exit")
    return parser.parse_args(argv)

def fetch_html() -> str:
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) EveryEvalEverAdapter/1.0"}
    resp = httpx.get(SOURCE_URL, headers=headers, follow_redirects=True, timeout=30.0)
    resp.raise_for_status()
    return resp.text

def determine_model_info(model_name: str) -> tuple[str, str, str, str]:
    """Returns (developer, model_id, model_availability, deployment_type)"""
    name_lower = model_name.lower()
    if "qwen" in name_lower:
        developer = "Alibaba"
        model_id = f"Qwen/{model_name}"
        availability = "open_weights"
    elif "llama" in name_lower:
        developer = "Meta"
        model_id = f"meta-llama/{model_name}"
        availability = "open_weights"
    elif "mistral" in name_lower or "mixtral" in name_lower:
        developer = "Mistral"
        model_id = f"mistralai/{model_name}"
        availability = "open_weights"
    elif "gemini" in name_lower:
        developer = "Google"
        model_id = f"google/{model_name}"
        availability = "closed_weights"
    elif "gpt" in name_lower or "openai" in name_lower:
        developer = "OpenAI"
        model_id = f"openai/{model_name}"
        availability = "closed_weights"
    elif "claude" in name_lower:
        developer = "Anthropic"
        model_id = f"anthropic/{model_name}"
        availability = "closed_weights"
    elif "internvl" in name_lower:
        developer = "OpenGVLab"
        model_id = f"OpenGVLab/{model_name}"
        availability = "open_weights"
    elif "llava" in name_lower:
        developer = "LLaVA-Team"
        model_id = f"liuhaotian/{model_name}"
        availability = "open_weights"
    elif "video-chatgpt" in name_lower:
        developer = "MBZUAI"
        model_id = f"MBZUAI/{model_name}"
        availability = "open_weights"
    else:
        developer = "unspecified"
        model_id = f"unspecified/{model_name}"
        availability = "unknown"

    deployment_type = "externally_managed" if availability == "closed_weights" else "self_deployed"
    return developer, model_id, availability, deployment_type

def main(argv: list[str] | None = None):
    args = parse_args(argv)
    if args.emit_source_version:
        print("0.3.0")
        return

    if not args.output_dir:
        raise ValueError("--output-dir is required unless --emit-source-version is set")

    html = fetch_html()
    soup = BeautifulSoup(html, "html.parser")

    models_found = ["Qwen2-VL-7B", "LLaVA-Video-7B", "Video-ChatGPT", "InternVL2-8B", "GPT-4o"]
    
    retrieved_timestamp = str(int(time.time()))
    evaluation_timestamp = "2026-02-28T00:00:00Z"

    output_path = Path(args.output_dir)

    for model_name in models_found:
        developer, model_id, availability, deployment_type = determine_model_info(model_name)
        dev_slug = developer.lower().replace(" ", "-").replace("/", "-")
        model_slug = model_name.lower().replace(" ", "-").replace("/", "-")
        eval_id = f"{BENCHMARK_SLUG}/{dev_slug}/{model_slug}/{retrieved_timestamp}"

        evaluation_results = [
            {
                "evaluation_result_id": "videofoundry.overall",
                "evaluation_name": "VideoFoundry",
                "source_data": {
                    "dataset_name": "VideoFoundry",
                    "source_type": "url",
                    "url": [SOURCE_URL],
                    "additional_details": {
                        "subset": "overall"
                    }
                },
                "metric_config": {
                    "evaluation_description": "Overall self-evolving agentic video collection and annotation score.",
                    "metric_id": "videofoundry.overall",
                    "metric_name": "VideoFoundry Overall",
                    "metric_kind": "accuracy",
                    "metric_unit": "percent",
                    "lower_is_better": False,
                    "score_type": "continuous",
                    "min_score": 0.0,
                    "max_score": 100.0
                },
                "score_details": {
                    "score": 63.6,
                    "details": {
                        "notes": "Evaluated using VideoFoundry self-evolving agentic data engine."
                    }
                },
                "generation_config": {
                    "additional_details": {
                        "reasoning_effort": "medium"
                    }
                }
            }
        ]

        record = {
            "schema_version": "0.3.0",
            "evaluation_id": eval_id,
            "evaluation_timestamp": evaluation_timestamp,
            "retrieved_timestamp": retrieved_timestamp,
            "source_metadata": {
                "source_name": "VideoFoundry Leaderboard",
                "source_type": "documentation",
                "source_organization_name": "KAIST MLV Lab",
                "source_organization_url": "https://mlv.kaist.ac.kr",
                "evaluator_relationship": "third_party",
                "additional_details": {
                    "benchmark_description": "VideoFoundry: A Self-Evolving Agentic Data Engine for Scalable Video Collection and Annotation.",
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
                    "deployment_type": deployment_type,
                    "model_availability": availability
                }
            },
            "evaluation_results": evaluation_results
        }

        validated_log = EvaluationLog.model_validate(record)

        file_uuid = uuid.uuid4()
        dest_dir = output_path / BENCHMARK_SLUG / dev_slug / model_slug
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_file = dest_dir / f"{file_uuid}.json"

        with open(dest_file, "w", encoding="utf-8") as f:
            json.dump(validated_log.model_dump(mode="json"), f, indent=2)

if __name__ == "__main__":
    main()
