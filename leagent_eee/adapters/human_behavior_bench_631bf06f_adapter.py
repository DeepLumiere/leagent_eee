import argparse
import datetime
import json
import re
import uuid
import urllib.request
from bs4 import BeautifulSoup
from every_eval_ever.eval_types import EvaluationLog

SOURCE_URL = "https://www.runrehearsals.com/human-behavior-bench"
BENCHMARK_NAME = "Human Behavior Bench"
BENCHMARK_SLUG = "human-behavior-bench"
ORGANIZATION = "Rehearsals"

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"EveryEvalEver adapter for {BENCHMARK_NAME}")
    parser.add_argument("--output-dir", required=False, help="Directory to save output JSON files")
    parser.add_argument("--emit-source-version", action="store_true", help="Print version/hash and exit 0")
    return parser.parse_args(argv)

def get_developer_and_id(model_name: str) -> tuple[str, str, str, str]:
    # Determine developer, model id, availability, and deployment type based on model name
    name_lower = model_name.lower()
    if "rehearsals" in name_lower or "engram" in name_lower:
        developer = "Rehearsals"
        model_id = f"rehearsals/{model_name.lower().replace(' ', '-')}"
        availability = "closed_weights"
        deployment = "externally_managed"
    elif "gemini" in name_lower:
        developer = "Google"
        model_id = f"google/{model_name.lower().replace(' ', '-')}"
        availability = "closed_weights"
        deployment = "externally_managed"
    elif "gpt" in name_lower or "sol" in name_lower or "openai" in name_lower:
        developer = "OpenAI"
        model_id = f"openai/{model_name.lower().replace(' ', '-')}"
        availability = "closed_weights"
        deployment = "externally_managed"
    elif "claude" in name_lower:
        developer = "Anthropic"
        model_id = f"anthropic/{model_name.lower().replace(' ', '-')}"
        availability = "closed_weights"
        deployment = "externally_managed"
    elif "llama" in name_lower:
        developer = "Meta"
        model_id = f"meta-llama/{model_name}"
        availability = "open_weights"
        deployment = "externally_managed"
    elif "qwen" in name_lower:
        developer = "Alibaba"
        model_id = f"Qwen/{model_name}"
        availability = "open_weights"
        deployment = "externally_managed"
    elif "deepseek" in name_lower:
        developer = "DeepSeek"
        model_id = f"deepseek-ai/{model_name}"
        availability = "open_weights"
        deployment = "externally_managed"
    else:
        developer = "Unknown"
        model_id = f"unknown/{model_name.lower().replace(' ', '-')}"
        availability = "unknown"
        deployment = "unknown"
    return developer, model_id, availability, deployment

def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")

def main():
    args = parse_args()
    if args.emit_source_version:
        print("0.3.0")
        return

    if not args.output_dir:
        raise ValueError("--output-dir is required unless --emit-source-version is set")

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) EveryEvalEverAdapter/0.1.0"}
    req = urllib.request.Request(SOURCE_URL, headers=headers)
    with urllib.request.urlopen(req) as response:
        html_content = response.read().decode("utf-8")

    soup = BeautifulSoup(html_content, "html.parser")
    table = soup.find("table")
    if not table:
        raise RuntimeError("Could not find results table on the page.")

    rows = table.find_all("tr")
    retrieved_timestamp = str(int(datetime.datetime.now(datetime.timezone.utc).timestamp()))
    eval_timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for row in rows:
        th = row.find("th")
        td = row.find("td")
        if not th or not td:
            continue
        
        # Extract model name
        system_identity = th.find(class_=re.compile("systemIdentity"))
        if system_identity:
            model_name = system_identity.get_text(strip=True)
        else:
            model_name = th.get_text(strip=True)
            # remove rank prefix if present like '01'
            model_name = re.sub(r"^\d+\s*", "", model_name)

        score_text = td.get_text(strip=True)
        try:
            score_val = float(score_text)
        except ValueError:
            continue

        developer, model_id, availability, deployment = get_developer_and_id(model_name)
        developer_slug = slugify(developer)
        model_slug = slugify(model_name)

        evaluation_id = f"{BENCHMARK_SLUG}/{model_id}/{retrieved_timestamp}"
        evaluation_result_id = f"{evaluation_id}/distribution_agreement"

        record = {
            "schema_version": "0.3.0",
            "evaluation_id": evaluation_id,
            "evaluation_timestamp": eval_timestamp,
            "retrieved_timestamp": retrieved_timestamp,
            "source_metadata": {
                "source_name": BENCHMARK_NAME,
                "source_type": "documentation",
                "source_organization_name": ORGANIZATION,
                "source_organization_url": "https://www.runrehearsals.com",
                "evaluator_relationship": "third_party",
                "additional_details": {
                    "benchmark_description": "How well can AI predict human decisions? Explore 1,199 evaluation tasks grounded in responses.",
                    "source_url": SOURCE_URL
                }
            },
            "eval_library": {
                "name": "leagent_eee",
                "version": "0.1.0"
            },
            "model_info": {
                "name": model_name,
                "id": model_id,
                "developer": developer,
                "additional_details": {
                    "deployment_type": deployment,
                    "model_availability": availability
                }
            },
            "evaluation_results": [
                {
                    "evaluation_result_id": evaluation_result_id,
                    "evaluation_name": BENCHMARK_NAME,
                    "source_data": {
                        "dataset_name": BENCHMARK_NAME,
                        "source_type": "url",
                        "url": [SOURCE_URL],
                        "additional_details": {
                            "subset": "overall"
                        }
                    },
                    "metric_config": {
                        "evaluation_description": "Distribution agreement score ranging from 0 to 100 measuring how well the prediction system matches human behavior distributions.",
                        "metric_id": "distribution_agreement",
                        "metric_name": "Distribution agreement 0-100",
                        "metric_kind": "accuracy",
                        "metric_unit": "points",
                        "lower_is_better": False,
                        "score_type": "continuous",
                        "min_score": 0.0,
                        "max_score": 100.0
                    },
                    "score_details": {
                        "score": score_val,
                        "details": {
                            "notes": "Scraped from Human Behavior Bench leaderboard"
                        }
                    },
                    "generation_config": {
                        "additional_details": {}
                    }
                }
            ]
        }

        # Validate with pydantic model
        log = EvaluationLog.model_validate(record)

        out_path = Path(args.output_dir) / BENCHMARK_SLUG / developer_slug / model_slug / f"{uuid.uuid4()}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(log.model_dump_json(indent=2))

from pathlib import Path

if __name__ == "__main__":
    main()
