"""
Unified dataset loading and task selection for the Dual-System LLM Smoke Test.

Loads any of the 5 dataset sources into a standardized task dict format.
Implements the tiered task selection strategy for the smoke test.
"""

import json
import os
import glob
from typing import List, Dict, Optional

from src import config


# ═══════════════════════════════════════════════════════════════════════════
# UNIFIED TASK SCHEMA
# ═══════════════════════════════════════════════════════════════════════════
#
# Every function returns List[dict] where each dict has:
# {
#     "task_id":                str,   e.g. "JavaScript/63"
#     "dataset_source":         str,   e.g. "humaneval_js"
#     "language":               str,   "python" | "javascript"
#     "fn_name":                str,   function name
#     "code":                   str,   the code snippet
#     "input":                  str,   input value(s)
#     "expected_output":        str,   gold answer
#     "obfuscation_level":      str,   "L0" | "L1" | "L1b" | "L2" | "L3"
#     "question_number":        int,   unique question index
#     "io_index":               int,   which IO pair for this question
#     "human_accuracy":         float | None,   if human data available
#     "cyclomatic_complexity":  int   | None,   if metadata available
#     "code_length":            int   | None,   character count of code
# }


def _load_json(path: str) -> list:
    """Load a JSON file, returning a list of dicts."""
    with open(path, "r") as f:
        return json.load(f)


def _detect_language(source: str) -> str:
    """Infer language from dataset source name."""
    if "js" in source or "javascript" in source:
        return "javascript"
    return "python"


def _standardize_task(raw: dict, source: str, language: str) -> dict:
    """Convert a raw dataset entry to the unified schema."""
    return {
        "task_id": raw.get("task_id", f"{language}/{raw.get('question_number', '?')}"),
        "dataset_source": source,
        "language": language,
        "fn_name": raw.get("fn_name", ""),
        "code": raw.get("code", ""),
        "input": str(raw.get("input", raw.get("inputs", ""))),
        "expected_output": str(raw.get("expected_output", raw.get("outputs", ""))),
        "obfuscation_level": raw.get("obfuscation_level", "L0"),
        "question_number": raw.get("question_number", 0),
        "io_index": raw.get("io_index", 0),
        "human_accuracy": None,
        "cyclomatic_complexity": raw.get("cyclomatic_complexity", None),
        "code_length": len(raw.get("code", "")),
    }


# ═══════════════════════════════════════════════════════════════════════════
# DATASET LOADERS
# ═══════════════════════════════════════════════════════════════════════════

def load_dataset(source: str, level: str) -> List[dict]:
    """
    Load a model-evaluation dataset at a specific obfuscation level.

    Args:
        source: One of "cruxeval_python", "humaneval_js", "humaneval_python"
        level:  One of "L0", "L1", "L1b", "L2", "L3"

    Returns:
        List of standardized task dicts
    """
    base_dir = config.DATASET_PATHS[source]
    pattern = config.DATASET_FILE_PATTERNS[source]
    filename = pattern.format(level=level)
    filepath = os.path.join(base_dir, filename)

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset file not found: {filepath}")

    raw_data = _load_json(filepath)
    language = _detect_language(source)

    tasks = []
    for item in raw_data:
        task = _standardize_task(item, source, language)
        task["obfuscation_level"] = level  # Ensure level matches request
        tasks.append(task)

    return tasks


def load_human_dataset(language: str) -> List[dict]:
    """
    Load the human-experiment dataset (the problems shown to human participants).

    Args:
        language: "javascript" or "python"

    Returns:
        List of standardized task dicts with human_accuracy populated
    """
    if language == "javascript":
        return _load_javascript_human()
    elif language == "python":
        return _load_python_human()
    else:
        raise ValueError(f"Unknown language: {language}")


def _load_javascript_human() -> List[dict]:
    """Load the 10-problem JavaScript human dataset across all obfuscation levels."""
    base_dir = config.DATASET_PATHS["javascript_human"]
    tasks = []

    # Load IO files for each level
    for level in config.OBFUSCATION_LEVELS:
        io_file = os.path.join(base_dir, f"javascript_io_{level}.json")
        if not os.path.exists(io_file):
            continue

        raw_data = _load_json(io_file)
        for item in raw_data:
            task = _standardize_task(item, "javascript_human", "javascript")
            task["obfuscation_level"] = level
            tasks.append(task)

    # Try to enrich with human results data
    results_file = os.path.join(base_dir, "10_javascript_with_obfs_dec_17th_with_results.json")
    if os.path.exists(results_file):
        results_data = _load_json(results_file)
        _enrich_with_human_results(tasks, results_data)

    return tasks


def _load_python_human() -> List[dict]:
    """Load the ~13-problem Python human dataset across all obfuscation levels."""
    base_dir = config.DATASET_PATHS["python_human"]
    survey_dir = os.path.join(base_dir, "survey")
    tasks = []

    # Load IO files from survey directory
    for level in config.OBFUSCATION_LEVELS:
        io_file = os.path.join(survey_dir, f"python_io_dataset_{level}.json")
        if not os.path.exists(io_file):
            # Try alternate naming
            io_file = os.path.join(survey_dir, f"python_io_{level}_from_qsf.json")
        if not os.path.exists(io_file):
            continue

        raw_data = _load_json(io_file)
        for item in raw_data:
            task = _standardize_task(item, "python_human", "python")
            task["obfuscation_level"] = level
            tasks.append(task)

    return tasks


def _enrich_with_human_results(tasks: List[dict], results_data) -> None:
    """Enrich task dicts with human accuracy data where available."""
    # Build lookup from question_number to human accuracy
    accuracy_lookup = {}
    if isinstance(results_data, list):
        for item in results_data:
            qn = item.get("question_number")
            acc = item.get("human_accuracy") or item.get("accuracy")
            if qn is not None and acc is not None:
                accuracy_lookup[qn] = acc

    for task in tasks:
        qn = task["question_number"]
        if qn in accuracy_lookup:
            task["human_accuracy"] = accuracy_lookup[qn]


# ═══════════════════════════════════════════════════════════════════════════
# TASK SELECTION
# ═══════════════════════════════════════════════════════════════════════════

def select_smoke_test_tasks(
    n: int = config.SMOKE_TEST_TOTAL_TASKS,
    levels: List[str] = None,
) -> List[dict]:
    """
    Select the smoke test task set using the tiered strategy.

    Tier 1: Human-overlap tasks (10 JS + 10 Python) — highest priority
    Tier 2: Extended HumanEval — fill to N

    Args:
        n: Target number of unique questions (default 60)
        levels: Which obfuscation levels to include (default: L0, L1b, L2)

    Returns:
        List of standardized task dicts
    """
    if levels is None:
        levels = ["L0", "L1b", "L2"]

    tasks = []
    seen_questions = set()

    # ── Tier 1: Human-overlap tasks ──
    for language in ["javascript", "python"]:
        try:
            human_tasks = load_human_dataset(language)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"Warning: Could not load {language} human dataset: {e}")
            continue

        # Filter to requested levels and deduplicate by question
        for task in human_tasks:
            if task["obfuscation_level"] in levels:
                key = (task["language"], task["question_number"], task["obfuscation_level"])
                if key not in seen_questions:
                    seen_questions.add(key)
                    tasks.append(task)

    # Count unique questions so far
    unique_questions = set(
        (t["language"], t["question_number"]) for t in tasks
    )

    # ── Tier 2: Extended HumanEval (fill to N unique questions) ──
    remaining = n - len(unique_questions)
    if remaining > 0:
        for source in ["humaneval_python", "humaneval_js"]:
            if remaining <= 0:
                break
            for level in levels:
                if remaining <= 0:
                    break
                try:
                    dataset_tasks = load_dataset(source, level)
                except FileNotFoundError:
                    continue

                for task in dataset_tasks:
                    q_key = (task["language"], task["question_number"])
                    if q_key not in unique_questions:
                        unique_questions.add(q_key)
                        tasks.append(task)
                        remaining -= 1
                        if remaining <= 0:
                            break

    return tasks


def save_smoke_test_tasks(tasks: List[dict], path: str = None) -> str:
    """
    Save the selected smoke test tasks to a JSON file.

    Args:
        tasks: List of task dicts
        path: Output path (default: data/smoke_test_tasks.json)

    Returns:
        Path to saved file
    """
    if path is None:
        path = config.SMOKE_TEST_TASKS_FILE

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(tasks, f, indent=2)

    print(f"Saved {len(tasks)} tasks to {path}")
    unique_q = set((t["language"], t["question_number"]) for t in tasks)
    print(f"  Unique questions: {len(unique_q)}")
    print(f"  By source: ", end="")
    sources = {}
    for t in tasks:
        sources[t["dataset_source"]] = sources.get(t["dataset_source"], 0) + 1
    print(", ".join(f"{k}: {v}" for k, v in sorted(sources.items())))

    return path


def load_smoke_test_tasks(path: str = None) -> List[dict]:
    """Load tasks from a JSON file, standardizing them if necessary."""
    if path is None:
        path = config.SMOKE_TEST_TASKS_FILE
    
    raw_data = _load_json(path)
    
    # Always standardize to ensure schema consistency
    standardized = []
    for item in raw_data:
        lang = item.get("language", "unknown").lower()
        source = item.get("dataset_source", "raw_file")
        standardized.append(_standardize_task(item, source, lang))
    
    return standardized


def get_task_metadata(task: dict) -> dict:
    """
    Retrieve additional metadata for a task (cyclomatic complexity, PAC, etc.).

    Currently only available for javascript_human tasks.
    """
    metadata = {
        "cyclomatic_complexity": task.get("cyclomatic_complexity"),
        "code_length": task.get("code_length"),
        "human_accuracy": task.get("human_accuracy"),
    }
    return {k: v for k, v in metadata.items() if v is not None}


# ═══════════════════════════════════════════════════════════════════════════
# UTILITIES
# ═══════════════════════════════════════════════════════════════════════════

def list_available_datasets() -> dict:
    """List all available dataset files, organized by source."""
    available = {}
    for source, base_dir in config.DATASET_PATHS.items():
        if not os.path.exists(base_dir):
            available[source] = {"status": "missing", "files": []}
            continue
        files = sorted(glob.glob(os.path.join(base_dir, "*.json")))
        available[source] = {
            "status": "ok",
            "files": [os.path.basename(f) for f in files],
            "count": len(files),
        }
    return available


def print_dataset_summary():
    """Print a summary of available datasets."""
    available = list_available_datasets()
    print("=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)
    for source, info in available.items():
        status = "✓" if info["status"] == "ok" else "✗"
        print(f"  {status} {source}: {info.get('count', 0)} JSON files")
        for f in info.get("files", []):
            print(f"      {f}")
    print("=" * 60)
