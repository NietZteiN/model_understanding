"""
Experiment orchestration with checkpointing and resume support.

Runs tasks × conditions × models, saving one JSON per run.
Automatically skips completed runs on restart.
"""

import argparse
import json
import os
import sys
import subprocess
import time
import traceback
from datetime import datetime, timezone
from typing import List, Optional, Set, Tuple

from src import config
from src.data_loader import load_smoke_test_tasks
from src.inference import load_model, run_task, run_task_s2plus, run_task_twopass_thinking, InferenceResult
from src.metrics import compute_all_metrics, metrics_to_dict
from src.token_analysis import annotate_inference_tokens
from src.utils import extract_final_answer, extract_thinking, extract_check_work, extract_memorized_key

import numpy as np


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""
    def default(self, obj):
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


# ═══════════════════════════════════════════════════════════════════════════
# RESULT FILE NAMING
# ═══════════════════════════════════════════════════════════════════════════

def _result_filename(task: dict, condition: str) -> str:
    """Generate a unique filename for a run result."""
    task_id = task["task_id"].replace("/", "_").replace(" ", "_")
    level = task["obfuscation_level"]
    return f"{task_id}_{level}_{condition}.json"


def _result_path(output_dir: str, model_name: str, task: dict, condition: str) -> str:
    """Full path for a result file."""
    model_dir = os.path.join(output_dir, model_name)
    return os.path.join(model_dir, _result_filename(task, condition))


# ═══════════════════════════════════════════════════════════════════════════
# CHECKPOINTING
# ═══════════════════════════════════════════════════════════════════════════

def get_completed_runs(output_dir: str, model_name: str) -> set:
    """
    Get the set of already-completed run keys.

    Returns:
        Set of (task_id, obfuscation_level, condition) tuples
    """
    model_dir = os.path.join(output_dir, model_name)
    if not os.path.exists(model_dir):
        return set()

    completed = set()
    levels = {"L0", "L1", "L1b", "L2", "L3"}
    
    for filename in os.listdir(model_dir):
        if filename.endswith(".json"):
            # Parse filename: {task_id}_{level}_{condition}(_trial{N})?.json
            name = filename[:-5]  # Remove .json
            parts = name.split("_")
            
            # Find the index of the level (L0, L1, etc.)
            level_idx = -1
            for i, part in enumerate(parts):
                if part in levels:
                    level_idx = i
                    break
            
            if level_idx != -1 and level_idx < len(parts) - 1:
                task_id = "_".join(parts[:level_idx])
                level = parts[level_idx]
                
                # The rest is the condition, potentially including _trialN
                remaining = parts[level_idx+1:]
                if remaining[-1].startswith("trial") and remaining[-1][5:].isdigit():
                    condition = "_".join(remaining[:-1]) + f"_{remaining[-1]}"
                else:
                    condition = "_".join(remaining)
                
                completed.add((task_id, level, condition))

    return completed


# ═══════════════════════════════════════════════════════════════════════════
# SINGLE RUN
# ═══════════════════════════════════════════════════════════════════════════

def run_single(task: dict, condition: str, model_name: str,
               model=None, tokenizer=None, trial_index: int = None) -> dict:
    """
    Run a single task × condition and return a structured result dict.

    Args:
        task: Standardized task dict from data_loader
        condition: Any registered condition name
        model_name: Key from config.MODELS
        model: Pre-loaded model (optional)
        tokenizer: Pre-loaded tokenizer (optional)
        trial_index: Trial number for REPEAT condition (None for non-repeat)

    Returns:
        Complete result dict matching the logging schema
    """
    # Two-pass mode: Thinking first, then Answer
    if condition == "TWO_PASS_THINKING":
        pass1_result, pass2_result = run_task_twopass_thinking(
            model_name, task, model=model, tokenizer=tokenizer
        )
        result = pass2_result  # Use pass 2 for metrics

        if result.tokens:
            annotate_inference_tokens(result.tokens, task["code"], task["language"])

        all_metrics = compute_all_metrics(result, task["expected_output"])
        metrics_dict = metrics_to_dict(all_metrics)

        run_result = {
            "task_id": task["task_id"],
            "dataset_source": task["dataset_source"],
            "language": task["language"],
            "fn_name": task["fn_name"],
            "obfuscation_level": task["obfuscation_level"],
            "question_number": task["question_number"],
            "io_index": task.get("io_index", task.get("index", 0)),
            "human_accuracy": task.get("human_accuracy"),
            "condition": condition,
            "model": model_name,
            "temperature": config.TEMPERATURE,
            "max_tokens": config.MAX_TOKENS,
            "seed": config.SEED,
            # Two-pass outputs
            "pass1_answer": pass1_result.answer_text,
            "pass1_cot_text": pass1_result.cot_text,
            "pass1_prompt_text": pass1_result.prompt_text,
            "answer_text": pass2_result.answer_text,  # Final answer from pass 2
            "extracted_final_answer": extract_final_answer(pass2_result.answer_text),
            "cot_text": pass2_result.cot_text,
            "prompt_text": pass2_result.prompt_text,
            **metrics_dict,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        return run_result

    # S2+ uses true two-pass inference
    if condition == "S2+":
        pass1_result, pass2_result = run_task_s2plus(
            model_name, task, model=model, tokenizer=tokenizer
        )
        result = pass2_result  # Use pass 2 for metrics

        # Annotate tokens from pass 2
        if result.tokens:
            annotate_inference_tokens(result.tokens, task["code"], task["language"])

        all_metrics = compute_all_metrics(result, task["expected_output"])
        metrics_dict = metrics_to_dict(all_metrics)

        run_result = {
            "task_id": task["task_id"],
            "dataset_source": task["dataset_source"],
            "language": task["language"],
            "fn_name": task["fn_name"],
            "obfuscation_level": task["obfuscation_level"],
            "question_number": task["question_number"],
            "io_index": task.get("io_index", task.get("index", 0)),
            "human_accuracy": task.get("human_accuracy"),
            "condition": condition,
            "model": model_name,
            "temperature": config.TEMPERATURE,
            "max_tokens": config.MAX_TOKENS,
            "seed": config.SEED,
            # Two-pass outputs
            "pass1_answer": pass1_result.answer_text,
            "pass1_cot_text": pass1_result.cot_text,
            "pass1_prompt_text": pass1_result.prompt_text,
            "answer_text": pass2_result.answer_text,  # Final answer from pass 2
            "extracted_final_answer": extract_final_answer(pass2_result.answer_text),
            "cot_text": pass2_result.cot_text,
            "prompt_text": pass2_result.prompt_text,
            **metrics_dict,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        return run_result

    # Dynamic token limits
    max_tokens_for_run = config.MAX_TOKENS
    if condition.startswith("S2_TOKEN_LIMIT_"):
        max_tokens_for_run = int(condition.split("_")[-1])
    elif condition == "TOKEN_LIMIT_50":
        max_tokens_for_run = 50

    # Standard single-pass inference
    result = run_task(model_name, task, condition, model=model, tokenizer=tokenizer, max_new_tokens=max_tokens_for_run)

    # Annotate tokens with identifier classification
    if result.tokens:
        annotate_inference_tokens(result.tokens, task["code"], task["language"])

    # Compute all metrics
    all_metrics = compute_all_metrics(result, task["expected_output"])
    metrics_dict = metrics_to_dict(all_metrics)

    # Build complete result
    run_result = {
        # Task metadata
        "task_id": task["task_id"],
        "dataset_source": task["dataset_source"],
        "language": task["language"],
        "fn_name": task["fn_name"],
        "obfuscation_level": task["obfuscation_level"],
        "question_number": task["question_number"],
        "io_index": task.get("io_index", task.get("index", 0)),
        "human_accuracy": task.get("human_accuracy"),

        # Experiment parameters
        "condition": condition,
        "model": model_name,
        "temperature": config.TEMPERATURE,
        "max_tokens": max_tokens_for_run,
        "seed": config.SEED,

        # Model output
        "answer_text": result.answer_text,
        "extracted_final_answer": extract_final_answer(result.answer_text,
                                                       nudge=condition in config.PROMPT_SUFFIX_NUDGE_CONDITIONS),
        "cot_text": result.cot_text,
        "prompt_text": result.prompt_text,

        # Metrics
        **metrics_dict,

        # Timestamp
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    # Track whether this is a suffix-nudge condition to pass correct nudge flag
    is_nudge = condition in config.PROMPT_SUFFIX_NUDGE_CONDITIONS

    # Add extracted XML fields for specific conditions
    if condition in {"WM_TAX", "WM_TAX_ONESHOT"}:
        run_result["extracted_memorized_key"] = extract_memorized_key(result.answer_text, nudge=is_nudge)
    if condition in {"S2_SINGLE_PASS_VERIFY", "S2_SINGLE_PASS_VERIFY_ONESHOT", "REPEAT"}:
        run_result["extracted_thinking"] = extract_thinking(result.answer_text, nudge=is_nudge)
        run_result["extracted_check_work"] = extract_check_work(result.answer_text, nudge=is_nudge)
    if condition in {"S2_ONESHOT"}:
        run_result["extracted_thinking"] = extract_thinking(result.answer_text, nudge=is_nudge)
    if condition == "TWO_PASS_THINKING":
        run_result["extracted_thinking"] = extract_thinking(pass1_result.answer_text)

    # Add trial_index for REPEAT condition
    if trial_index is not None:
        run_result["trial_index"] = trial_index

    return run_result


def save_result(result: dict, output_dir: str, model_name: str) -> str:
    """Save a single run result to disk."""
    model_dir = os.path.join(output_dir, model_name)
    os.makedirs(model_dir, exist_ok=True)

    task_id = result["task_id"].replace("/", "_").replace(" ", "_")
    level = result["obfuscation_level"]
    condition = result["condition"]

    # Include trial index in filename for REPEAT condition
    trial_index = result.get("trial_index")
    if trial_index is not None:
        filename = f"{task_id}_{level}_{condition}_trial{trial_index}.json"
    else:
        filename = f"{task_id}_{level}_{condition}.json"

    filepath = os.path.join(model_dir, filename)

    with open(filepath, "w") as f:
        json.dump(result, f, indent=2, cls=NumpyEncoder)

    return filepath


# ═══════════════════════════════════════════════════════════════════════════
# BATCH RUNNER
# ═══════════════════════════════════════════════════════════════════════════

def run_experiment(
    tasks: List[dict],
    conditions: List[str],
    model_name: str,
    output_dir: str,
    limit: Optional[int] = None,
    time_limit: Optional[float] = None,
):
    """
    Run a batch experiment: tasks × conditions for a given model.

    Features:
    - Skips already-completed runs (checkpointing)
    - Saves each result immediately (crash-safe)
    - Prints progress
    - Respects time_limit (in hours)
    """
    start_time = time.time()
    # Apply limit
    if limit is not None:
        tasks = tasks[:limit]

    total_runs = len(tasks) * len(conditions)
    completed = get_completed_runs(output_dir, model_name)

    print(f"{'=' * 60}")
    print(f"EXPERIMENT: {model_name}")
    print(f"  Tasks: {len(tasks)} | Conditions: {conditions}")
    print(f"  Total runs: {total_runs} | Already completed: {len(completed)}")
    print(f"  Output: {output_dir}")
    print(f"{'=' * 60}")

    # Load model once
    model_info = config.MODELS[model_name]
    model, tokenizer = (None, None)
    if model_info["backend"] == "local":
        model, tokenizer = load_model(model_name)

    run_count = 0
    skip_count = 0
    error_count = 0

    for i, task in enumerate(tasks):
        # Check time limit
        if time_limit and (time.time() - start_time) / 3600 > time_limit:
            print(f"\n[TIMEOUT] Reached global time limit of {time_limit} hours. Stopping.")
            break

        for condition in conditions:
            # Check time limit again before each condition run
            if time_limit and (time.time() - start_time) / 3600 > time_limit:
                print(f"\n[TIMEOUT] Reached global time limit of {time_limit} hours. Stopping.")
                break

            task_id = task["task_id"].replace("/", "_").replace(" ", "_")
            level = task["obfuscation_level"]

            # REPEAT condition: run multiple independent trials
            if condition == "REPEAT":
                saved_temp = config.TEMPERATURE
                config.TEMPERATURE = config.REPEAT_TRIAL_TEMPERATURE
                for trial_idx in range(config.REPEAT_TRIAL_COUNT):
                    # Check time limit before each trial
                    if time_limit and (time.time() - start_time) / 3600 > time_limit:
                        print(f"\n[TIMEOUT] Reached global time limit of {time_limit} hours. Stopping.")
                        break

                    run_key = (task_id, level, f"{condition}_trial{trial_idx}")
                    if run_key in completed:
                        skip_count += 1
                        continue

                    run_count += 1
                    progress = f"[{run_count + skip_count}/{total_runs}]"
                    print(f"{progress} {task['task_id']} | {level} | {condition} trial {trial_idx}", end=" ... ")

                    try:
                        result = run_single(task, condition, model_name,
                                            model=model, tokenizer=tokenizer,
                                            trial_index=trial_idx)
                        filepath = save_result(result, output_dir, model_name)
                        status = "✓" if result["correct"] else "✗"
                        print(f"{status} (saved)")
                    except Exception as e:
                        error_count += 1
                        print(f"ERROR: {e}")
                        traceback.print_exc()
                config.TEMPERATURE = saved_temp
                continue

            # Standard single-run condition
            run_key = (task_id, level, condition)

            if run_key in completed:
                skip_count += 1
                continue

            run_count += 1
            progress = f"[{run_count + skip_count}/{total_runs}]"
            print(f"{progress} {task['task_id']} | {level} | {condition}", end=" ... ")

            try:
                result = run_single(task, condition, model_name,
                                    model=model, tokenizer=tokenizer)
                filepath = save_result(result, output_dir, model_name)
                status = "✓" if result["correct"] else "✗"
                print(f"{status} (saved)")
            except Exception as e:
                error_count += 1
                print(f"ERROR: {e}")
                traceback.print_exc()

    print(f"\n{'=' * 60}")
    print(f"DONE: {run_count} new | {skip_count} skipped | {error_count} errors")
    print(f"{'=' * 60}")


# ═══════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Run dual-system LLM smoke test experiments"
    )
    parser.add_argument(
        "--model", required=True,
        choices=list(config.MODELS.keys()),
        help="Model to use"
    )
    parser.add_argument(
        "--conditions", nargs="+", default=config.CONDITIONS,
        help="Prompt conditions to test (default: S1 S2 S2+)"
    )
    parser.add_argument(
        "--dataset", default=config.SMOKE_TEST_TASKS_FILE,
        help="Path to task JSON file"
    )
    parser.add_argument(
        "--experiment", default=None,
        help="Experiment name (creates results/{experiment}/ subfolder)"
    )
    parser.add_argument(
        "--output", default=None,
        help="Output directory for results (overrides --experiment)"
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Max tasks to process (for pilot runs)"
    )
    parser.add_argument(
        "--num-gpus", type=int, default=1,
        help="Number of GPUs to use in parallel (default: 1 = serial)"
    )
    parser.add_argument(
        "--time-limit", type=float, default=None,
        help="Global time limit in hours (experiment stops gracefully after this time)"
    )
    parser.add_argument(
        "--temperature", type=float, default=config.TEMPERATURE,
        help=f"Sampling temperature (default: {config.TEMPERATURE})"
    )

    args = parser.parse_args()

    # Override config temperature if provided
    config.TEMPERATURE = args.temperature
    if args.temperature > 0:
        print(f"Temperature set to {args.temperature} (Sampling enabled)")

    # Resolve output directory
    if args.output is not None:
        output_dir = args.output
    else:
        # Auto-generate experiment name if not provided
        if args.experiment is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            args.experiment = f"experiment_{timestamp}"
            print(f"No experiment name provided. Auto-generated: {args.experiment}")

        exp_dirs = config.get_experiment_dirs(args.experiment)
        output_dir = exp_dirs["raw"]

    # Load tasks
    tasks = load_smoke_test_tasks(args.dataset)
    print(f"Loaded {len(tasks)} tasks from {args.dataset}")

    # Run experiment — parallel or serial
    if args.num_gpus > 1:
        from src.parallel import run_parallel
        run_parallel(
            tasks=tasks,
            conditions=args.conditions,
            model_name=args.model,
            output_dir=output_dir,
            num_gpus=args.num_gpus,
            limit=args.limit,
            time_limit=args.time_limit,
        )
    else:
        run_experiment(
            tasks=tasks,
            conditions=args.conditions,
            model_name=args.model,
            output_dir=output_dir,
            limit=args.limit,
            time_limit=args.time_limit,
        )

    # ═══════════════════════════════════════════════════════════════════════════
    # AUTOMATIC POST-PROCESSING
    # ═══════════════════════════════════════════════════════════════════════════
    
    # Auto-generate aggregation and plots
    print("\n" + "="*60)
    print("FINISHED (or TIMED OUT): Running aggregation and visualization...")
    print("="*60)
    agg_cmd = [
        sys.executable, "scripts/aggregate_results.py",
        "--experiment", args.experiment
    ]
    subprocess.run(agg_cmd, check=False)

    # Auto-generate verification JSON
    print("\n" + "="*60)
    print("Generating Verification Script (JSON) summary...")
    print("="*60)
    verify_cmd = [
        sys.executable, "scripts/generate_verification_json.py",
        "--experiment", args.experiment,
        "--dataset", args.dataset
    ]
    subprocess.run(verify_cmd, check=False)
    
    # Auto-update experiment tracker
    print("\n" + "="*60)
    print("Updating experiment tracker...")
    print("="*60)
    tracker_cmd = [
        sys.executable, "scripts/update_tracker.py"
    ]
    subprocess.run(tracker_cmd, check=False)



if __name__ == "__main__":
    main()
