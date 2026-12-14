import argparse
import datetime
import json
import os
import uuid
import sys
from pathlib import Path

from every_eval_ever.eval_types import (
    EvaluationLog,
    SourceMetadata,
    EvalLibrary,
    ModelInfo,
    EvaluationResult,
    SourceDataUrl,
    MetricConfig,
    ScoreDetails,
    GenerationConfig,
)

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Adapter for transformers-gh-memory dataset")
    parser.add_argument("--output-dir", type=str, help="Directory to store output JSON files")
    parser.add_argument("--emit-source-version", action="store_true", help="Emit source version and exit")
    return parser.parse_args(argv)

def main(argv: list[str] | None = None):
    args = parse_args(argv)
    if getattr(args, "emit_source_version", False):
        print("0.3.0")
        sys.exit(0)

    if not args.output_dir:
        print("Error: --output-dir is required", file=sys.stderr)
        sys.exit(1)

    output_dir = Path(args.output_dir)
    benchmark_slug = "transformers-gh-memory"
    developer_slug = "dacorvo"
    model_slug = "transformers-gh-memory-dataset"
    
    evaluation_id = f"{benchmark_slug}/{developer_slug}/{model_slug}/1734180000"
    retrieved_timestamp = "1734180000"
    evaluation_timestamp = "2026-12-14T00:00:00Z"
    
    source_url = "https://huggingface.co/datasets/dacorvo/transformers-gh-memory"

    source_metadata = SourceMetadata(
        source_name="transformers-gh-memory",
        source_type="documentation",
        source_organization_name="dacorvo",
        source_organization_url=source_url,
        evaluator_relationship="third_party",
        additional_details={
            "benchmark_description": "Memory and discussion threads dataset from Hugging Face transformers GitHub repository containing issues, PRs, comments, and reviews.",
            "source_url": source_url
        }
    )

    eval_library = EvalLibrary(
        name="unknown",
        version="unknown"
    )

    model_info = ModelInfo(
        name="transformers-gh-memory Dataset",
        id=f"{developer_slug}/{model_slug}",
        developer=developer_slug,
        additional_details={
            "deployment_type": "unknown",
            "model_availability": "open_weights"
        }
    )

    source_data = SourceDataUrl(
        dataset_name="transformers-gh-memory",
        source_type="url",
        url=[source_url],
        additional_details={
            "subset": "provenance"
        }
    )

    metric_config = MetricConfig(
        evaluation_description="Total number of chunks indexed in the transformers GitHub memory dataset.",
        metric_id="transformers_gh_memory.chunks",
        metric_name="Chunks Count",
        metric_kind="accuracy",
        metric_unit="count",
        lower_is_better=False,
        score_type="continuous",
        min_score=0.0,
        max_score=1e12
    )

    score_details = ScoreDetails(
        score=1582541.0,
        details={
            "embedding_model": "BAAI/bge-small-en-v1.5",
            "updated_date": "2026-12-14",
            "notes": "Total chunks extracted from GitHub threads."
        }
    )

    generation_config = GenerationConfig(
        additional_details={
            "reasoning_effort": "unknown"
        }
    )

    eval_result = EvaluationResult(
        evaluation_result_id="chunks_count",
        evaluation_name="transformers-gh-memory",
        source_data=source_data,
        metric_config=metric_config,
        score_details=score_details,
        generation_config=generation_config
    )

    eval_log = EvaluationLog(
        schema_version="0.3.0",
        evaluation_id=evaluation_id,
        evaluation_timestamp=evaluation_timestamp,
        retrieved_timestamp=retrieved_timestamp,
        source_metadata=source_metadata,
        eval_library=eval_library,
        model_info=model_info,
        evaluation_results=[eval_result]
    )

    target_dir = output_dir / benchmark_slug / developer_slug / model_slug
    target_dir.mkdir(parents=True, exist_ok=True)
    
    file_path = target_dir / f"{uuid.uuid4()}.json"
    validated_data = eval_log.model_dump(mode="json")
    
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(validated_data, f, indent=2)

    print(f"Successfully wrote evaluation record to {file_path}")

if __name__ == "__main__":
    main()
