import os
import json
import re
from datetime import datetime

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
TRACKER_FILE = os.path.join(RESULTS_DIR, 'experiment_tracker.json')

def load_existing_tracker():
    """Load existing json to preserve manual notes."""
    if os.path.exists(TRACKER_FILE):
        try:
            with open(TRACKER_FILE, 'r') as f:
                data = json.load(f)
                if isinstance(data, list):
                    return {item['name']: item.get('notes', '') for item in data}
                elif isinstance(data, dict) and 'experiments' in data:
                    return {item['name']: item.get('notes', '') for item in data['experiments']}
        except Exception as e:
            print(f"Warning: Could not load existing tracker: {e}")
    return {}

def find_dataset_from_log(experiment_name):
    """Search for dataset source in log files."""
    log_files = [
        os.path.join(RESULTS_DIR, "token_experiment.log"),
        os.path.join(RESULTS_DIR, experiment_name, "experiment.log")
    ]
    
    for log_path in log_files:
        if os.path.exists(log_path):
            try:
                # Use grep-like search in the log
                with open(log_path, 'r') as f:
                    content = f.read()
                    # Pattern for "Loaded X gold answers from data/..."
                    match = re.search(r"Loaded \d+ gold answers from (data/[\w\./-]+)", content)
                    if match:
                        return os.path.join(PROJECT_ROOT, match.group(1))
            except Exception:
                pass
    return None

def resolve_dataset_paths(experiment_name, dataset_tags):
    """Map internal dataset source tags to their actual corresponding file paths using multi-tier logic."""
    resolved = set()
    
    # fullexp_* experiments use tasks_unified_50.json
    if experiment_name.startswith("fullexp_") or experiment_name.startswith("tasks_unified_50_"):
        tasks_path = os.path.join(DATA_DIR, "paper_sets", "tasks_unified_50.json")
        if os.path.exists(tasks_path):
            resolved.add(os.path.abspath(tasks_path))

    # full_human_experiment_v2_* experiments use full_human_experiment_v2.json
    if experiment_name.startswith("full_human_experiment_v2_"):
        v2_path = os.path.join(DATA_DIR, "full_human_experiment_v2.json")
        if os.path.exists(v2_path):
            resolved.add(os.path.abspath(v2_path))
    
    # Tier 1: Experiment Name Match
    # Check if a file named {experiment_name}.json exists in data or data/paper_sets
    name_check_paths = [
        os.path.join(DATA_DIR, f"{experiment_name}.json"),
        os.path.join(DATA_DIR, "paper_sets", f"{experiment_name}.json"),
        os.path.join(DATA_DIR, f"{experiment_name.replace('humanexp_', 'full_human_experiment')}.json")
    ]
    for p in name_check_paths:
        if os.path.exists(p):
            resolved.add(os.path.abspath(p))
            break
            
    # Tier 2: Log Analysis
    log_path = find_dataset_from_log(experiment_name)
    if log_path:
        resolved.add(os.path.abspath(log_path))

    # Tier 3: Pre-defined mapping for internal tags
    mapping = {
        "javascript_human_rich": "data/javascript_human/10_javascript_with_obfs_dec_17th_with_results.json",
        "python_aligned_L0": "data/python_human/aligned_13_problems/python_io_dataset_L0.json",
        "python_aligned_L1": "data/python_human/aligned_13_problems/python_io_dataset_L1.json",
        "python_aligned_L2": "data/python_human/aligned_13_problems/python_io_dataset_L2.json",
        "python_aligned_L3": "data/python_human/aligned_13_problems/python_io_dataset_L3.json",
        "python_survey_L0": "data/python_human/survey/python_io_dataset_L0.json",
        "python_survey_L1": "data/python_human/survey/python_io_dataset_L1.json",
        "python_survey_L1b": "data/python_human/survey/python_io_dataset_L1b.json",
        "python_survey_L2": "data/python_human/survey/python_io_dataset_L2.json",
        "python_survey_L3": "data/python_human/survey/python_io_dataset_L3.json"
    }
    
    for tag in dataset_tags:
        if tag in mapping:
            full_path = os.path.join(PROJECT_ROOT, mapping[tag])
            resolved.add(os.path.abspath(full_path))
        else:
            # Fallback check in data/
            test_path = os.path.join(DATA_DIR, f"{tag}.json")
            if os.path.exists(test_path):
                resolved.add(os.path.abspath(test_path))
            else:
                # If it's a generic tag and we've found nothing better, keep the tag
                if not resolved:
                    resolved.add(tag)
                
    return ", ".join(sorted(list(resolved)))

def update_tracker():
    existing_notes = load_existing_tracker()
    experiments = []
    
    for item in sorted(os.listdir(RESULTS_DIR)):
        fullpath = os.path.join(RESULTS_DIR, item)
        if os.path.isdir(fullpath) and ('humanexp' in item or 'fullexp' in item or 'tasks_unified_50' in item or 'full_human_experiment' in item or 'variety' in item or 'human' in item or 'smoke' in item or 'extended_conditions' in item or 'token_limits_experiment' in item or 'experiment_' in item):
            models = []
            raw_dir = os.path.join(fullpath, 'raw')
            if os.path.isdir(raw_dir):
                models = sorted([m for m in os.listdir(raw_dir) if os.path.isdir(os.path.join(raw_dir, m))])
            
            prompt_types = set()
            datasets = set()
            total_duration = 0.0
            duration_count = 0
            
            # Exhaustive scan of a few files per model to catch multiple dataset sources
            for model in models:
                model_dir = os.path.join(raw_dir, model)
                json_files = [f for f in os.listdir(model_dir) if f.endswith('.json')]
                
                # Group by Prefix (Language_Level) to ensure we sample across all types
                groups = {}
                for f in json_files:
                    parts = f.split('_')
                    if len(parts) >= 3:
                        prefix = "_".join(parts[:3]) # e.g. JavaScript_0_L0
                        if prefix not in groups:
                            groups[prefix] = []
                        groups[prefix].append(f)
                
                # Sample 1 from each group
                for prefix, files in groups.items():
                    sample_file = files[0]
                    parts = sample_file.replace('.json', '').split('_')
                    if len(parts) >= 4:
                        condition = '_'.join(parts[3:])
                        prompt_types.add(condition)
                    
                    filepath = os.path.join(model_dir, sample_file)
                    try:
                        with open(filepath, 'r') as jf:
                            data = json.load(jf)
                            source = data.get("dataset_source")
                            if source and source not in ["raw_file", "None"]:
                                datasets.add(source)
                    except Exception:
                        pass
                
            # Metrics from verification.json
            count = 0
            v_file = os.path.join(fullpath, 'verification.json')
            if os.path.exists(v_file):
                try:
                    with open(v_file, 'r') as vf:
                        data = json.load(vf)
                        count = len(data)
                        for entry in data:
                            time_ms = entry.get("generation_time_ms")
                            if time_ms and time_ms != "N/A":
                                total_duration += float(time_ms) / 1000.0
                                duration_count += 1
                except Exception:
                    pass
            
            # Fallback if verification.json missing
            if count == 0:
                # Estimate count from number of raw files
                for model in models:
                    model_dir = os.path.join(raw_dir, model)
                    if os.path.exists(model_dir):
                        count += len([f for f in os.listdir(model_dir) if f.endswith('.json')])

            mtime = datetime.fromtimestamp(os.path.getmtime(fullpath)).strftime('%Y-%m-%d')
            avg_runtime = round(total_duration / duration_count, 2) if duration_count > 0 else 0.0
            
            # Estimated total runtime calculation (hours)
            estimated_total_runtime_hours = round((avg_runtime * count) / 3600, 2)
            
            # Accuracy resolution
            dataset_str = resolve_dataset_paths(item, datasets)
                
            experiments.append({
                'name': item,
                'date': mtime,
                'datasets': dataset_str,
                'models': models,
                'prompt_types': sorted(list(prompt_types)),
                'prompt_count': len(prompt_types),
                'record_count': count,
                'avg_runtime_seconds': avg_runtime,
                'estimated_total_runtime_hours': estimated_total_runtime_hours,
                'notes': existing_notes.get(item, "")
            })

    # Sort experiments by date (newest first), then by name
    experiments.sort(key=lambda x: (x['date'], x['name']), reverse=True)

    # Model Summary
    model_summary = {}
    for exp in experiments:
        for model in exp['models']:
            if model not in model_summary:
                model_summary[model] = {"avg_runtime_seconds": 0.0, "runtimes": [], "experiments_included": 0}
            if exp['avg_runtime_seconds'] > 0:
                model_summary[model]["runtimes"].append(exp['avg_runtime_seconds'])
            model_summary[model]["experiments_included"] += 1
            
    for model, stats in model_summary.items():
        if stats["runtimes"]:
            stats["avg_runtime_seconds"] = round(sum(stats["runtimes"]) / len(stats["runtimes"]), 2)
        else:
            stats["avg_runtime_seconds"] = 0.0
        del stats["runtimes"]

    output_data = {"model_summary": model_summary, "experiments": experiments}
    with open(TRACKER_FILE, 'w') as f:
        json.dump(output_data, f, indent=2)
    print(f"Successfully updated {TRACKER_FILE} with {len(experiments)} experiments.")

if __name__ == '__main__':
    update_tracker()

