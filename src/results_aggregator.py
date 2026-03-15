"""
Results processing and aggregation.

Reads raw per-run JSON files and produces analysis-ready DataFrames and CSVs.
"""

import json
import os
import glob
from typing import List, Optional

import pandas as pd

from src import config


# ═══════════════════════════════════════════════════════════════════════════
# LOADING RAW RESULTS
# ═══════════════════════════════════════════════════════════════════════════

def load_all_results(raw_dir: str = None) -> pd.DataFrame:
    """
    Load all raw JSON result files into a single DataFrame.

    Args:
        raw_dir: Path to results/raw/ (default from config)

    Returns:
        DataFrame with one row per run, flattened metrics
    """
    if raw_dir is None:
        raw_dir = config.RAW_RESULTS_DIR

    # Load manual overrides if they exist
    manual_labels = {}
    
    # Check for the experiment-specific verification file (YAML preferred, then JSON)
    # If raw_dir ends in 'raw', the experiment name is the parent folder
    # results/{experiment}/raw -> experiment = os.path.basename(os.path.dirname(raw_dir))
    # Check for the experiment-specific verification file inside the experiment folder
    # results/{experiment}/raw -> experiment_dir = results/{experiment}
    experiment_dir = os.path.dirname(raw_dir)
    
    # 1. Look in experiment folder (New Standard)
    local_verification_file = os.path.join(experiment_dir, "verification.json")
    
    experiment_name = os.path.basename(experiment_dir)
    # 2. Look in data folder (Legacy / Global overrides)
    yaml_verification_file = os.path.join(config.DATA_DIR, f"verification_{experiment_name}.yaml")
    json_verification_file = os.path.join(config.DATA_DIR, f"verification_{experiment_name}.json")
    
    if os.path.exists(local_verification_file):
        try:
            with open(local_verification_file, "r") as f:
                data = json.load(f)
                manual_labels = {}
                for item in data:
                    if "id" not in item: continue
                    if isinstance(item.get("extracted_answer"), list):
                        item["extracted_answer"] = "\n".join(item["extracted_answer"])
                    manual_labels[item["id"]] = item
            print(f"Loaded {len(manual_labels)} manual labels from {local_verification_file}")
        except Exception as e:
            print(f"Warning: Could not load manual labels from {local_verification_file}: {e}")
            
    elif os.path.exists(yaml_verification_file):
        try:
            import yaml
            with open(yaml_verification_file, "r") as f:
                data = yaml.safe_load(f)
                # Map by ID for easy lookup
                manual_labels = {item["id"]: item for item in data if "id" in item}
            print(f"Loaded {len(manual_labels)} manual labels from {yaml_verification_file}")
        except Exception as e:
            print(f"Warning: Could not load manual labels from {yaml_verification_file}: {e}")
            
    elif os.path.exists(json_verification_file):
        try:
            with open(json_verification_file, "r") as f:
                data = json.load(f)
                manual_labels = {}
                for item in data:
                    if "id" not in item: continue
                    # Handle extracted_answer which might be a list of strings now for wrapping
                    if isinstance(item.get("extracted_answer"), list):
                        item["extracted_answer"] = "\n".join(item["extracted_answer"])
                    manual_labels[item["id"]] = item
            print(f"Loaded {len(manual_labels)} manual labels from {json_verification_file}")
        except Exception as e:
            print(f"Warning: Could not load manual labels from {json_verification_file}: {e}")
            
    # Fallback to the old manual_labels.json if it exists (for backward compatibility)
    elif os.path.exists(config.MANUAL_LABELS_FILE):
        try:
            with open(config.MANUAL_LABELS_FILE, "r") as f:
                manual_labels = json.load(f)
            print(f"Loaded {len(manual_labels)} manual labels from {config.MANUAL_LABELS_FILE}")
        except Exception as e:
            print(f"Warning: Could not load manual labels from {config.MANUAL_LABELS_FILE}: {e}")

    rows = []
    json_files = glob.glob(os.path.join(raw_dir, "**", "*.json"), recursive=True)

    for filepath in sorted(json_files):
        try:
            with open(filepath, "r") as f:
                data = json.load(f)
            row = _flatten_result(data, manual_labels)
            row["_source_file"] = os.path.relpath(filepath, raw_dir)
            rows.append(row)
        except (json.JSONDecodeError, KeyError) as e:
            print(f"Warning: Could not load {filepath}: {e}")

    if not rows:
        print(f"No results found in {raw_dir}")
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    print(f"Loaded {len(df)} results from {raw_dir}")
    
    # Report on manual overrides
    n_manual = df["manual_extraction"].sum() if "manual_extraction" in df.columns else 0
    if n_manual > 0:
        print(f"Applied {n_manual} manual overrides")

    return df


def _flatten_result(data: dict, manual_labels: dict = None) -> dict:
    """Flatten a nested result dict into a single-level dict for DataFrame."""
    if manual_labels is None:
        manual_labels = {}

    flat = {}

    # Identify the run key
    task_id = data.get("task_id")
    level = data.get("obfuscation_level")
    condition = data.get("condition")
    model = data.get("model")
    
    # Standard ID: {model}_{task_id}_{level}_{condition}
    # This matches the default behavior of run_experiment scripts usually
    run_id = f"{model}_{task_id}_{level}_{condition}"
    
    # Generated Verification ID (Sanitized)
    # Matches logic in scripts/generate_verification_json.py
    clean_task_id = str(task_id).replace("/", "_")
    sanitized_id = f"{model}_{clean_task_id}"
    if str(level) not in clean_task_id:
        sanitized_id += f"_{level}"
    if str(condition) not in clean_task_id:
        sanitized_id += f"_{condition}"
    
    # Legacy key format for old manual_labels.json: {model}/{task_id}_{level}_{condition}
    legacy_key = f"{model}/{task_id}_{level}_{condition}"
    
    # Check for override in any format (Sanitized > Standard > Legacy)
    manual_entry = (manual_labels.get(sanitized_id) or 
                    manual_labels.get(run_id) or 
                    manual_labels.get(legacy_key))
    is_manual = manual_entry is not None

    # Top-level fields
    for key in ["task_id", "dataset_source", "language", "fn_name",
                 "obfuscation_level", "question_number", "io_index",
                 "human_accuracy", "condition", "model", "correct",
                 "answer_text", "timestamp"]:
        flat[key] = data.get(key)
        
    # Standardize language if missing
    if not flat.get("language") and task_id:
        # e.g., JavaScript/136_L1 -> javascript
        lang_guess = str(task_id).split("/")[0].lower()
        if lang_guess in ["javascript", "python"]:
            flat["language"] = lang_guess
        
    # Auto-detect status from raw data
    raw_correct = data.get("correct", False)
    raw_answer = data.get("answer_text", "") or ""
    has_final_answer = "<final_answer>" in raw_answer
    
    cot_data = data.get("cot", {})
    cot_tokens = cot_data.get("cot_token_count", 0) or 0
    token_limit = cot_data.get("max_new_tokens", getattr(config, "MAX_TOKENS", 2048))
    token_limit_reached = cot_tokens >= token_limit

    if raw_correct:
        flat["status"] = "correct"
    elif token_limit_reached and not has_final_answer:
        flat["status"] = "time"
    elif not has_final_answer:
        flat["status"] = "format"
    else:
        flat["status"] = "incorrect"
    
    # Ensure raw correctness follows the status logic
    flat["correct"] = (flat["status"] == "correct")

    # Apply override
    if is_manual:
        # Check new taxonomy field first
        if "MANUAL_STATUS_OVERRIDE" in manual_entry:
            flat["status"] = str(manual_entry["MANUAL_STATUS_OVERRIDE"]).lower()
            flat["correct"] = (flat["status"] == "correct")
        # Fallback to legacy field
        elif "MANUAL_CORRECT_OVERRIDE" in manual_entry:
            flat["correct"] = manual_entry["MANUAL_CORRECT_OVERRIDE"]
            flat["status"] = "correct" if flat["correct"] else "incorrect"
        elif "correct" in manual_entry:
            flat["correct"] = manual_entry["correct"]
            flat["status"] = "correct" if flat["correct"] else "incorrect"
            
        if manual_entry.get("extracted_answer"):
             # If user provided a specific extracted answer, use it
             pass
             
    flat["manual_extraction"] = is_manual

    # Spike metrics
    spike = data.get("spike", {})
    flat["atom_spike_rate"] = spike.get("atom_spike_rate")
    flat["identifier_spike_fraction"] = spike.get("identifier_spike_fraction")
    flat["spike_count"] = spike.get("spike_count")
    flat["identifier_spike_count"] = spike.get("identifier_spike_count")
    flat["median_ppl"] = spike.get("median_ppl")
    flat["mad_ppl"] = spike.get("mad_ppl")

    # Entropy decay metrics
    entropy = data.get("entropy_decay", {})
    flat["decay_rho"] = entropy.get("decay_rho")
    flat["decay_p_value"] = entropy.get("decay_p_value")
    flat["delta_volatility"] = entropy.get("delta_volatility")
    flat["smooth_decay"] = entropy.get("smooth_decay")
    flat["mean_entropy"] = entropy.get("mean_entropy")

    # CoT metrics
    cot = data.get("cot", {})
    flat["cot_token_count"] = cot.get("cot_token_count")
    flat["cot_char_count"] = cot.get("cot_char_count")
    flat["generation_time_ms"] = cot.get("generation_time_ms")
    if flat.get("generation_time_ms") is not None:
        try:
            flat["generation_time_s"] = float(flat["generation_time_ms"]) / 1000.0
        except (ValueError, TypeError):
            flat["generation_time_s"] = None
    else:
        flat["generation_time_s"] = None

    # UID metrics
    uid = data.get("uid") or {}
    flat["uid_variance"] = uid.get("uid_variance")
    flat["uid_std_dev"] = uid.get("uid_std_dev")
    flat["uid_gini"] = uid.get("uid_gini")
    flat["uid_shannon_evenness"] = uid.get("uid_shannon_evenness")
    flat["uid_spike_count"] = uid.get("uid_spike_count")
    flat["uid_fall_count"] = uid.get("uid_fall_count")
    flat["uid_local_smoothness"] = uid.get("uid_local_smoothness")
    flat["uid_n_steps"] = uid.get("uid_n_steps")
    
    id_seq = uid.get("uid_id_sequence", [])
    flat["uid_mean_step_entropy"] = sum(id_seq) / len(id_seq) if id_seq else 0.0

    # New default metrics
    flat["loss"] = data.get("loss")
    flat["perplexity_score"] = data.get("perplexity_score")
    flat["self_certainty"] = data.get("self_certainty")
    flat["logprob_score"] = data.get("logprob_score")

    return flat


# ═══════════════════════════════════════════════════════════════════════════
# SUMMARY TABLE
# ═══════════════════════════════════════════════════════════════════════════

def compute_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the N=60 summary table: mean metrics per condition × obfuscation level.

    This produces the table from the research plan (Section 9.2).
    """
    if df.empty:
        return df

    group_cols = ["obfuscation_level", "condition"]
    agg_cols = {
        "correct": "mean",
        "cot_token_count": "mean",
        "smooth_decay": "mean",
        "atom_spike_rate": "mean",
        "identifier_spike_fraction": "mean",
        "decay_rho": "mean",
        "delta_volatility": "mean",
        "mean_entropy": "mean",
        "generation_time_ms": "mean",
        "uid_variance": "mean",
        "uid_gini": "mean",
        "uid_shannon_evenness": "mean",
        "loss": "mean",
        "perplexity_score": "mean",
        "self_certainty": "mean",
        "logprob_score": "mean",
    }

    # Only aggregate columns that exist
    agg_cols = {k: v for k, v in agg_cols.items() if k in df.columns}

    summary = df.groupby(group_cols).agg(agg_cols).round(4)
    summary["n"] = df.groupby(group_cols).size()

    return summary.reset_index()


def compute_model_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """Compare metrics across models."""
    if df.empty:
        return df

    group_cols = ["model", "obfuscation_level", "condition"]
    summary = df.groupby(group_cols).agg({
        "correct": ["mean", "count"],
        "cot_token_count": "mean",
        "smooth_decay": "mean",
        "atom_spike_rate": "mean",
    }).round(4)

    return summary.reset_index()


# ═══════════════════════════════════════════════════════════════════════════
# SELF-CONSISTENCY (Experiment C)
# ═══════════════════════════════════════════════════════════════════════════

def compute_self_consistency(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute self-consistency metrics for repeated runs.

    For Experiment C, where the same task is run multiple times.
    """
    if df.empty:
        return df

    group_cols = ["task_id", "obfuscation_level", "condition", "model"]
    consistency = df.groupby(group_cols).agg(
        n_runs=("correct", "count"),
        agreement_rate=("correct", "mean"),      # Fraction with same answer
        answer_variance=("correct", "std"),
        mean_decay_rho=("decay_rho", "mean"),
        std_decay_rho=("decay_rho", "std"),
        mean_spike_rate=("atom_spike_rate", "mean"),
        std_spike_rate=("atom_spike_rate", "std"),
    ).round(4)

    return consistency.reset_index()


# ═══════════════════════════════════════════════════════════════════════════
# HUMAN COMPARISON
# ═══════════════════════════════════════════════════════════════════════════

def compute_human_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compare model performance to human performance on overlapping tasks.

    Only includes tasks with human_accuracy populated.
    """
    human_df = df[df["human_accuracy"].notna()].copy()

    if human_df.empty:
        print("No human comparison data available")
        return human_df

    summary = human_df.groupby(["task_id", "obfuscation_level"]).agg(
        human_accuracy=("human_accuracy", "first"),
        model_accuracy=("correct", "mean"),
        n_conditions=("condition", "nunique"),
    ).round(4)

    return summary.reset_index()


# ═══════════════════════════════════════════════════════════════════════════
# EXPORT
# ═══════════════════════════════════════════════════════════════════════════

def export_for_notebook(df: pd.DataFrame, path: str, format: str = "csv"):
    """
    Export a DataFrame for notebook consumption.

    Args:
        df: DataFrame to export
        path: Output file path
        format: "csv" or "parquet"
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)

    if format == "parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)

    print(f"Exported {len(df)} rows to {path}")


def generate_all_processed_outputs(raw_dir: str = None,
                                   processed_dir: str = None):
    """
    One-shot: load raw results and generate all processed outputs.
    """
    if raw_dir is None:
        raw_dir = config.RAW_RESULTS_DIR
    if processed_dir is None:
        processed_dir = config.PROCESSED_RESULTS_DIR

    os.makedirs(processed_dir, exist_ok=True)

    # Load all results
    df = load_all_results(raw_dir)
    if df.empty:
        print("No results to process")
        return

    # Summary table
    summary = compute_summary_table(df)
    export_for_notebook(summary, os.path.join(processed_dir, "smoke_test_summary.csv"))

    # Self-consistency
    consistency = compute_self_consistency(df)
    if not consistency.empty:
        export_for_notebook(consistency, os.path.join(processed_dir, "self_consistency.csv"))

    # Human comparison
    human = compute_human_comparison(df)
    if not human.empty:
        export_for_notebook(human, os.path.join(processed_dir, "human_comparison.csv"))

    # Full flattened results (for notebooks that want everything)
    export_for_notebook(df, os.path.join(processed_dir, "all_results.csv"))

    # Save details JSONL (reallocation style)
    save_details_jsonl(df, processed_dir)

    # Save human-readable logs
    save_human_readable_log(df, processed_dir)

    # Generate global stats and extremal traces
    generate_global_stats_and_extremes(df, processed_dir)

    print(f"\nAll processed outputs saved to {processed_dir}")


def generate_global_stats_and_extremes(df: pd.DataFrame, output_dir: str):
    """
    Generate global_uid_stats.json and extremal_traces_summary.txt.
    """
    if df.empty:
        return
        
    metrics = [
        "uid_mean_step_entropy", "uid_variance", "uid_std_dev", 
        "uid_gini", "uid_shannon_evenness", "uid_spike_count", 
        "uid_fall_count", "uid_local_smoothness"
    ]
    
    # 1. Global Metrics Summary
    stats_out = {"Total": {}, "Correct": {}, "Incorrect": {}, "By_Obfuscation": {}}
    
    # Total
    for m in metrics:
        if m in df.columns:
            stats_out["Total"][m] = float(df[m].mean())
            
    # By Correctness
    if "correct" in df.columns:
        corr_df = df[df["correct"] == True]
        incorr_df = df[df["correct"] == False]
        for m in metrics:
            if m in df.columns:
                stats_out["Correct"][m] = float(corr_df[m].mean()) if len(corr_df) > 0 else 0.0
                stats_out["Incorrect"][m] = float(incorr_df[m].mean()) if len(incorr_df) > 0 else 0.0
                
    # By Obfuscation
    if "obfuscation_level" in df.columns:
        for lvl in df["obfuscation_level"].dropna().unique():
            lvl_str = str(lvl)
            stats_out["By_Obfuscation"][lvl_str] = {"Total": {}, "Correct": {}, "Incorrect": {}}
            lvl_df = df[df["obfuscation_level"] == lvl]
            corr_lvl_df = lvl_df[lvl_df["correct"] == True] if "correct" in df.columns else pd.DataFrame()
            incorr_lvl_df = lvl_df[lvl_df["correct"] == False] if "correct" in df.columns else pd.DataFrame()
            
            for m in metrics:
                if m in df.columns:
                    stats_out["By_Obfuscation"][lvl_str]["Total"][m] = float(lvl_df[m].mean())
                    stats_out["By_Obfuscation"][lvl_str]["Correct"][m] = float(corr_lvl_df[m].mean()) if len(corr_lvl_df) > 0 else 0.0
                    stats_out["By_Obfuscation"][lvl_str]["Incorrect"][m] = float(incorr_lvl_df[m].mean()) if len(incorr_lvl_df) > 0 else 0.0

    json_path = os.path.join(output_dir, "global_uid_stats.json")
    with open(json_path, "w") as f:
        json.dump(stats_out, f, indent=4)
    print(f"Saved: {json_path}")
    
    # 2. Extremal Traces Summary
    extremes_path = os.path.join(output_dir, "extremal_traces_summary.txt")
    with open(extremes_path, "w") as f:
        f.write("EXTREMAL TRACES SUMMARY\n")
        f.write("=======================\n\n")
        
        if "uid_variance" in df.columns:
            valid_var = df.dropna(subset=["uid_variance"])
            if not valid_var.empty:
                highest_var_idx = valid_var["uid_variance"].idxmax()
                lowest_var_idx = valid_var["uid_variance"].idxmin()
                h_val = valid_var.loc[highest_var_idx]
                l_val = valid_var.loc[lowest_var_idx]
                
                f.write(f"Highest Variance: {h_val['uid_variance']:.4f}\n")
                f.write(f"  Task: {h_val.get('task_id')} | Level: {h_val.get('obfuscation_level')} | Cond: {h_val.get('condition')} | Model: {h_val.get('model')}\n\n")
                
                f.write(f"Lowest Variance: {l_val['uid_variance']:.4f}\n")
                f.write(f"  Task: {l_val.get('task_id')} | Level: {l_val.get('obfuscation_level')} | Cond: {l_val.get('condition')} | Model: {l_val.get('model')}\n\n")

        if "uid_local_smoothness" in df.columns:
            valid_smooth = df.dropna(subset=["uid_local_smoothness"])
            if not valid_smooth.empty:
                highest_sm_idx = valid_smooth["uid_local_smoothness"].idxmax()
                lowest_sm_idx = valid_smooth["uid_local_smoothness"].idxmin()
                h_sm = valid_smooth.loc[highest_sm_idx]
                l_sm = valid_smooth.loc[lowest_sm_idx]
                
                f.write(f"Highest Irregularity (Max Smoothness Score): {h_sm['uid_local_smoothness']:.2f}\n")
                f.write(f"  Task: {h_sm.get('task_id')} | Level: {h_sm.get('obfuscation_level')} | Cond: {h_sm.get('condition')} | Model: {h_sm.get('model')}\n\n")
                
                f.write(f"Lowest Irregularity (Min Smoothness Score): {l_sm['uid_local_smoothness']:.2f}\n")
                f.write(f"  Task: {l_sm.get('task_id')} | Level: {l_sm.get('obfuscation_level')} | Cond: {l_sm.get('condition')} | Model: {l_sm.get('model')}\n\n")
    print(f"Saved: {extremes_path}")


def save_details_jsonl(df: pd.DataFrame, output_dir: str):
    """
    Save results as JSONL files, split by obfuscation level.
    Matches the 'reallocation' project format: details_{level}.jsonl
    """
    if df.empty:
        return

    # Ensure we use the NumpyEncoder for safety, though loaded data should be clean
    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            try:
                import numpy as np
                if isinstance(obj, (np.bool_,)): return bool(obj)
                if isinstance(obj, (np.integer,)): return int(obj)
                if isinstance(obj, (np.floating,)): return float(obj)
                if isinstance(obj, np.ndarray): return obj.tolist()
            except ImportError:
                pass
            return super().default(obj)

    # Group by obfuscation_level and save
    if "obfuscation_level" in df.columns:
        for level, group in df.groupby("obfuscation_level"):
            # Sanitize level text for filename
            safe_level = str(level).replace("/", "_").replace(" ", "")
            filename = f"details_{safe_level}.jsonl"
            path = os.path.join(output_dir, filename)
            
            records = group.to_dict("records")
            with open(path, "w") as f:
                for r in records:
                    json.dump(r, f, cls=NumpyEncoder)
                    f.write("\n")
            print(f"Saved {len(records)} rows to {path}")
    else:
        # Fallback if no obfuscation_level column
        path = os.path.join(output_dir, "details_all.jsonl")
        records = df.to_dict("records")
        with open(path, "w") as f:
            for r in records:
                json.dump(r, f, cls=NumpyEncoder)
                f.write("\n")
        print(f"Saved {len(records)} rows to {path}")


def save_human_readable_log(df: pd.DataFrame, output_dir: str):
    """
    Save results as human-readable text files, split by obfuscation level.
    Matches the 'reallocation' project's orig_processing.log format.
    """
    if df.empty:
        return

    def format_example(row, index, total):
        # Extract fields with safe defaults
        code = row.get("code", "")
        # If code is missing/nan, try to look it up or just leave empty
        if pd.isna(code): code = ""
        
        inp = row.get("input", "") # Flattened input might need more logic depending on structure
        # If input is not directly available, we might skip it or try to fetch it from task_id if possible
        # For now, we'll try to get it from the row if present, or just show task_id
        
        expected = row.get("expected", "")
        prediction = row.get("answer_text", "")
        
        status = row.get("status", "Unknown").upper()
        correct = row.get("correct", False)
        loss = row.get("loss")
        ppl = row.get("perplexity_score")
        
        # New Stats
        cot_len = row.get("cot_token_count", "N/A")
        # Fallback for answer length if not in metrics (using whitespace approximation if needed)
        ans_text = str(prediction)
        ans_len_tokens = row.get("answer_token_count")
        if pd.isna(ans_len_tokens): 
             ans_len_tokens = len(ans_text.split())
        
        gen_time = row.get("generation_time_ms", "N/A")
        uid_var = row.get("uid_variance", "N/A")
        
        # Format metrics
        loss_str = f"{loss:.4f}" if loss is not None and not pd.isna(loss) else "N/A"
        ppl_str = f"{ppl:.2f}" if ppl is not None and not pd.isna(ppl) else "N/A"
        uid_str = f"{uid_var:.4f}" if uid_var is not None and not pd.isna(uid_var) and uid_var != "N/A" else "N/A"
        
        # Construct the block
        lines = []
        lines.append(f"Example {index + 1}/{total}")
        lines.append(f"Task ID: {row.get('task_id', 'Unknown')}")
        lines.append(f"Condition: {row.get('condition', 'Unknown')} | Level: {row.get('obfuscation_level', 'Unknown')}")
        lines.append("Code:")
        lines.append("```python") # Assuming python/js, but markdown fence is safe
        lines.append(str(code))
        lines.append("```")
        lines.append("```")
        
        promt = row.get("prompt_text", "")
        if promt and not pd.isna(promt):
             lines.append("Prompt (Truncated if > 500 chars):")
             # Truncate prompt in text logs to avoid massive files, full prompt is in markdown/json
             p_trunc = str(promt)
             if len(p_trunc) > 500: p_trunc = p_trunc[:500] + "..."
             lines.append(f"{p_trunc}")
        else:
             lines.append(f"Input: {inp}") 
             
        lines.append(f"Expected: {expected}")
        lines.append("Predicted (Truncated):")
        lines.append(str(prediction)[:500] + "..." if len(str(prediction)) > 500 else str(prediction))
        lines.append(f"Status: {status} | Correct: {correct} | Loss: {loss_str} | PPL: {ppl_str}")
        lines.append(f"Trace: {cot_len} tokens | Answer: {ans_len_tokens} tokens | Time: {gen_time}ms | UID Var: {uid_str}")
        lines.append("-" * 80)
        return "\n".join(lines)

    # Group by obfuscation_level and save
    if "obfuscation_level" in df.columns:
        for level, group in df.groupby("obfuscation_level"):
            safe_level = str(level).replace("/", "_").replace(" ", "")
            filename = f"logs_{safe_level}.txt"
            path = os.path.join(output_dir, filename)
            
            with open(path, "w") as f:
                f.write(f"Processing Results for Level: {level}\n")
                f.write("=" * 80 + "\n\n")
                
                total = len(group)
                for i, (_, row) in enumerate(group.iterrows()):
                    f.write(format_example(row, i, total))
                    f.write("\n\n")
            print(f"Saved readable log to {path}")
    else:
        path = os.path.join(output_dir, "logs_all_20260218.txt")
        with open(path, "w") as f:
            f.write("Processing Results\n")
            f.write("=" * 80 + "\n\n")
            total = len(df)
            for i, (_, row) in enumerate(df.iterrows()):
                f.write(format_example(row, i, total))
                f.write("\n\n")
        print(f"Saved readable log to {path}")


# ═══════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Aggregate smoke test results"
    )
    parser.add_argument("--experiment", default=None,
                        help="Experiment name (reads results/{experiment}/)")
    parser.add_argument("--input", default=None,
                        help="Raw results directory (overrides --experiment)")
    parser.add_argument("--output", default=None,
                        help="Processed output directory (overrides --experiment)")

    parser.add_argument("--no-plots", action="store_true",
                        help="Skip plot generation")
    
    args = parser.parse_args()

    # Define a helper function for aggregation to avoid repetition
    def run_aggregation(raw_dir, processed_dir):
        generate_all_processed_outputs(raw_dir, processed_dir)

    # Determine paths and run aggregation/plotting
    if args.experiment:
        dirs = config.get_experiment_dirs(args.experiment)
        run_aggregation(dirs["raw"], dirs["processed"])
        
        # Generate plots by default
        if not args.no_plots:
            try:
                from src.visualization import generate_all_plots
                generate_all_plots(args.experiment)
            except Exception as e:
                print(f"Warning: Plot generation failed: {e}")
                
    elif args.input and args.output:
        run_aggregation(args.input, args.output)
    else:
        print("Error: Must provide --experiment OR (--input AND --output)")


if __name__ == "__main__":
    main()
