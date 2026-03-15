"""
Visualization module for Dual-System Smoke Test results.
"""

import os
import glob
import json
import re
from collections import defaultdict
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config
from src.uid import UIDScores, plot_step_entropy, plot_uid_comparison, plot_token_entropy


def _load_expected_outputs(tasks_file: str = None):
    """Build a lookup of expected outputs from the tasks JSON."""
    if tasks_file is None:
        tasks_file = config.SMOKE_TEST_TASKS_FILE
    if not os.path.exists(tasks_file):
        return {}
    with open(tasks_file) as f:
        tasks = json.load(f)
    return {
        (t["task_id"], t["obfuscation_level"]): t.get("expected_output", "")
        for t in tasks
    }



def _load_manual_labels(raw_dir: str):
    """
    Load manual verification labels from potential locations.
    matches src/results_aggregator_20260218.py logic.
    """
    manual_labels = {}
    experiment_dir = os.path.dirname(raw_dir)
    experiment_name = os.path.basename(experiment_dir)
    
    # Potential paths
    paths = [
        os.path.join(experiment_dir, "verification.json"),
        os.path.join(config.DATA_DIR, f"verification_{experiment_name}.yaml"),
        os.path.join(config.DATA_DIR, f"verification_{experiment_name}.json"),
        config.MANUAL_LABELS_FILE
    ]
        
    for path in paths:
        if os.path.exists(path):
            try:
                # Simple check for yaml vs json based on extension, defaulting to json
                if path.endswith(".yaml") or path.endswith(".yml"):
                    import yaml
                    with open(path, "r") as f:
                        data = yaml.safe_load(f)
                else:
                    with open(path, "r") as f:
                        data = json.load(f)
                
                # Merge into manual_labels (later files override earlier ones if duplicates, 
                # but we usually only have one file. We'll map by ID)
                for item in data:
                    if "id" in item:
                        manual_labels[item["id"]] = item
                        
                print(f"Loaded {len(data)} manual labels from {path}")
                # If we found a valid file, we generally stop or merge. 
                # results_aggregator uses an if/elif chain. We'll do the same implicitly by order? 
                # Actually results_aggregator takes the FIRST one found.
                return manual_labels
            except Exception as e:
                print(f"Warning: Failed to load {path}: {e}")
                
    return manual_labels


def load_raw_uid_data(raw_dir: str, tasks_file: str = None):
    """
    Load raw JSONs and organize UID data by task_id.

    Collects all models' results per (task_id, level, condition) so the
    best one (most reasoning steps) can be selected for plotting.
    
    Applies manual verification overrides if found.
    """
    expected_lookup = _load_expected_outputs(tasks_file)
    manual_labels = _load_manual_labels(raw_dir)

    # {(task_id, level): {condition: [(UIDScores, metadata_dict, model), ...]}}
    task_data = defaultdict(lambda: defaultdict(list))
    pattern = os.path.join(raw_dir, "*", "*.json")
    files = glob.glob(pattern)
    print(f"Found {len(files)} raw result files in {raw_dir}")

    for filepath in files:
        try:
            with open(filepath, "r") as f:
                data = json.load(f)
            
            task_id = data.get("task_id")
            condition = data.get("condition")
            level = data.get("obfuscation_level")
            uid_data = data.get("uid")
            model = data.get("model", "unknown")

            if not (task_id and condition and uid_data):
                continue

            # Check for overrides
            # Construct IDs to match verification.json logic
            clean_task_id = str(task_id).replace("/", "_")
            run_id = f"{model}_{clean_task_id}"
            if str(level) not in clean_task_id:
                run_id += f"_{level}"
            if str(condition) not in clean_task_id:
                run_id += f"_{condition}"
                
            legacy_key = f"{model}/{task_id}_{level}_{condition}"
            standard_id = f"{model}_{task_id}_{level}_{condition}"

            manual_entry = (manual_labels.get(run_id) or 
                            manual_labels.get(standard_id) or 
                            manual_labels.get(legacy_key))
            
            correct = data.get("correct", None)
            answer_text = data.get("answer_text", "") or ""
            final_status = str(data.get("status", "correct" if correct else "incorrect")).lower()

            if manual_entry:
                if "MANUAL_STATUS_OVERRIDE" in manual_entry:
                    final_status = str(manual_entry["MANUAL_STATUS_OVERRIDE"]).lower()
                    correct = (final_status == "correct")
                elif "MANUAL_CORRECT_OVERRIDE" in manual_entry:
                    correct = manual_entry["MANUAL_CORRECT_OVERRIDE"]
                    final_status = "correct" if correct else "incorrect"
                elif "correct" in manual_entry:
                    correct = manual_entry["correct"]
                    final_status = "correct" if correct else "incorrect"
                
                if "extracted_answer" in manual_entry:
                    val = manual_entry["extracted_answer"]
                    # If it was wrapped as a list (from verify_artifacts), join it
                    if isinstance(val, list):
                        answer_text = "\n".join(val)
                    else:
                        answer_text = val

            scores = UIDScores(
                variance=uid_data.get("uid_variance", 0.0),
                std_dev=uid_data.get("uid_std_dev", 0.0),
                gini=uid_data.get("uid_gini", 0.0),
                shannon_evenness=uid_data.get("uid_shannon_evenness", 0.0),
                local_smoothness=uid_data.get("uid_local_smoothness", 0.0),
                spike_count=uid_data.get("uid_spike_count", 0),
                fall_count=uid_data.get("uid_fall_count", 0),
                id_sequence=uid_data.get("uid_id_sequence", []),
                token_entropy_sequence=uid_data.get("uid_token_entropy_sequence", []),
                step_texts=uid_data.get("uid_step_texts", []),
                n_steps=uid_data.get("uid_n_steps", 0)
            )
            expected = expected_lookup.get((task_id, level), "")
            meta = {
                "cot_text": data.get("cot_text", "") or "",
                "answer_text": answer_text,
                "correct": correct,
                "status": final_status,
                "expected_output": expected,
                "cot_stats": data.get("cot", {}),  # Extract CoT metrics
            }
            
            key = (task_id, level)
            task_data[key][condition].append((scores, meta, model))
            
        except Exception as e:
            print(f"Error reading {filepath}: {e}")
            continue

    return task_data


def _pick_best_entry(entries):
    """Pick the entry with the most reasoning steps from a list of (UIDScores, meta, model)."""
    return max(entries, key=lambda e: e[0].n_steps)


def _write_trace_file(path, task_id, level, all_traces):
    """Write a companion .md file with full reasoning traces, answers, and correctness."""
    with open(path, "w") as f:
        f.write(f"# {task_id} | {level}\n\n")
        f.write("## Experiment Summary\n")
        f.write("This file contains the full reasoning traces and answers for all runs.\n\n")
        
        # Sort traces by condition, then by correct/incorrect
        all_traces.sort(key=lambda m: (m.get("condition", ""), not m.get("correct")))
        
        for i, meta in enumerate(all_traces, 1):
            cond = meta.get("condition", "UNKNOWN")
            correct = meta.get("correct")
            raw_status = meta.get("status", "unknown").lower()
            
            if raw_status == "correct":
                icon = "✓"
                status = "Correct"
            elif raw_status == "incorrect":
                icon = "✗"
                status = "Incorrect"
            elif raw_status == "time":
                icon = "⏱"
                status = "Time Out (Token Limit)"
            elif raw_status == "format":
                icon = "⚠"
                status = "Format Error"
            else:
                icon = "?"
                status = "Unknown"
            
            f.write(f"## {icon} {cond} | {status}\n\n") # Table
            stats = meta.get("cot_stats", {})
            if stats:
                tokens = stats.get("cot_token_count", "N/A")
                chars = stats.get("cot_char_count", "N/A")
                time_ms = stats.get("generation_time_ms", 0.0)
                time_sec = f"{time_ms / 1000:.2f}s" if isinstance(time_ms, (int, float)) else "N/A"
                
                f.write(f"**Trace Stats:**\n")
                f.write(f"- Tokens: {tokens}\n")
                f.write(f"- Characters: {chars}\n")
                f.write(f"- Generation Time: {time_sec}\n")
                
                # Check top-level meta for new metrics, fallback to stats dict
                sc = meta.get("self_certainty") or stats.get("self_certainty")
                if sc is not None:
                    f.write(f"- Self-Certainty: {sc:.4f}\n")
                
                lp = meta.get("logprob_score") or stats.get("logprob_score")
                if lp is not None:
                    f.write(f"- Average Log Probability: {lp:.4f}\n")
                
                f.write("\n")

            # Add UID Scores
            scores = meta.get("uid_scores")
            if scores:
                f.write(f"**UID Metrics:**\n")
                f.write(f"- Steps: {scores.n_steps}\n")
                f.write(f"- Variance: {scores.variance:.4f}\n")
                f.write(f"- Local Smoothness: {scores.local_smoothness:.2f}\n")
                f.write(f"- Gini: {scores.gini:.4f}\n")
                f.write(f"- Shannon Evenness: {scores.shannon_evenness:.4f}\n\n")
            
            f.write(f"### Predicted Answer\n```\n")
            f.write(meta.get('answer_text', '').strip() or "(empty)")
            f.write("\n```\n\n")
            
            f.write(f"### Full Reasoning Trace\n")
            # Clean up CoT tags if present
            cot = meta.get('cot_text', '').strip()
            f.write("```\n")
            f.write(cot or "(no reasoning trace)")
            f.write("\n```\n\n")
            f.write("---\n\n")


def _write_outlier_trace_file(path, task_id, level, trace_meta):
    """Write the figure 12 equivalent markdown table for outliers."""
    import numpy as np
    
    with open(path, "w") as f:
        f.write("# Outlier Reasoning Steps \u2014 step_index & reasoning_text\n")
        f.write(f"Dataset: {level} \u2022 Task ID: {task_id}\n\n")
        
        for cond, meta in trace_meta.items():
            scores = meta.get("uid_scores")
            if not scores or not scores.id_sequence:
                continue
            
            f.write(f"## Condition: {cond}\n")
            f.write(f"**Global Variance:** {scores.variance:.4f} | **Standard Deviation:** {scores.std_dev:.4f} | **Local Smoothness:** {scores.local_smoothness:.2f}\n\n")
                
            x = np.arange(1, len(scores.id_sequence) + 1)
            y = np.array(scores.id_sequence)
            mu = np.mean(y)
            sigma = np.std(y)
            outlier_thresh = mu + 2 * sigma
            
            outlier_indices = np.where(y > outlier_thresh)[0]
            if len(outlier_indices) == 0:
                f.write("*No outliers detected for this condition.*\n\n")
                continue
                
            f.write("| STEP INDEX | REASONING TEXT |\n")
            f.write("| :--- | :--- |\n")
            
            for idx in outlier_indices:
                step_num = idx + 1
                if scores.step_texts and idx < len(scores.step_texts):
                    # Clean up text for markdown table (escape pipes, replace newlines)
                    clean_text = scores.step_texts[idx].replace("\n", " ").replace("|", "\\|").strip()
                else:
                    clean_text = f"*No text extracted for step {step_num}*"
                
                # Make the step number bold to match visual emphasis
                f.write(f"| **{step_num}** | {clean_text} |\n")
            
            f.write("\n---\n\n")



def generate_task_plots(task_data, output_dir):
    """Generate per-task Step x Entropy/ID plots with companion trace files."""
    plots_dir = os.path.join(output_dir, "step_plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    count = 0
    skipped = 0
    for (task_id, level), conditions_entries in task_data.items():
        # Consolidate all entries
        best_by_cond = {}
        trace_metas = {}
        all_traces = []
        
        for cond, entries in conditions_entries.items():
            for scores, meta, model in entries:
                meta_copy = meta.copy()
                meta_copy["uid_scores"] = scores
                meta_copy["condition"] = cond
                all_traces.append(meta_copy)
                
            # Prefer correct entries, then most steps
            corr_entries = [e for e in entries if e[1]["correct"] is True]
            incorr_entries = [e for e in entries if e[1]["correct"] is False]
            
            # Since we just want one plot, take correct if any, else incorrect
            if corr_entries:
                scores, meta, model = _pick_best_entry(corr_entries)
                best_by_cond[cond] = scores
                trace_metas[cond] = meta
            elif incorr_entries:
                scores, meta, model = _pick_best_entry(incorr_entries)
                best_by_cond[cond] = scores
                trace_metas[cond] = meta

        if not best_by_cond:
            skipped += 1
            continue

        safe_task_id = str(task_id).replace("/", "_").replace(" ", "_")
        
        # We just generate one set of plots for this task+level
        
        # Filter for valid id_sequence
        valid_scores = {c: s for c, s in best_by_cond.items() if s.id_sequence}
        if not valid_scores:
            continue
            
        filename = f"{safe_task_id}_{level}_steps.png"
        path = os.path.join(plots_dir, filename)
        
        plot_step_entropy(valid_scores, task_id, level, path, trace_meta=trace_metas)
        
        # Token Plot
        token_metas = []
        for cond, scores in valid_scores.items():
            if scores.token_entropy_sequence and cond in trace_metas:
                 class MockToken:
                    def __init__(self, pos, ent):
                        self.position = pos
                        self.entropy = ent
                 tokens = [MockToken(i, ent) for i, ent in enumerate(scores.token_entropy_sequence)]
                 token_metas.append((cond, tokens, trace_metas[cond], scores))
        
        if token_metas:
            t_filename = f"{safe_task_id}_{level}_token_entropy.png"
            t_path = os.path.join(plots_dir, t_filename)
            plot_token_entropy(token_metas, task_id, level, t_path)

        # Full Trace MD
        trace_path = os.path.join(plots_dir, f"{safe_task_id}_{level}_trace.md")
        _write_trace_file(trace_path, task_id, level, all_traces)
        
        # Outlier Report MD
        outlier_path = os.path.join(plots_dir, f"{safe_task_id}_{level}_outliers.md")
        _write_outlier_trace_file(outlier_path, task_id, level, trace_metas)
        
        count += 1
        
    print(f"Generated step-level plots + trace files + outlier reports in {plots_dir} (skipped {skipped} empty)")


def plot_average_step_entropy(task_data, output_dir):
    """
    Plots the average step entropy per step index.
    Lines are drawn for Correct (Blue) and Incorrect (Red).
    Generates a 'Total' plot, plus one for each specific obfuscation_level.
    """
    import numpy as np
    
    # helper to aggregate and plot
    def _plot_avg_trend(agg_data, title, filename):
        if not any(agg_data.values()):
            return
            
        plt.figure(figsize=(12, 6))
        
        status_styles = [
            ("correct", "#2ca02c", "Correct", "-"),
            ("incorrect", "#d62728", "Incorrect", "-"),
            ("time", "#1f77b4", "Time Out", "--"),
            ("format", "#ff7f0e", "Format Error", ":")
        ]
        
        for status_key, color, label, linestyle in status_styles:
            seqs = agg_data.get(status_key, [])
            if not seqs:
                continue
                
            max_len = max(len(s) for s in seqs)
            padded = np.full((len(seqs), max_len), np.nan)
            for i, s in enumerate(seqs):
                padded[i, :len(s)] = s
                
            y_mean = np.nanmean(padded, axis=0)
            x = np.arange(1, max_len + 1)
            
            plt.plot(x, y_mean, color=color, linestyle=linestyle, linewidth=2, label=f"{label} (n={len(seqs)})")
            
        plt.xlabel("Step Index", fontsize=11)
        plt.ylabel("Average Step Entropy", fontsize=11)
        plt.title(title, fontweight="bold", fontsize=13)
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        out_path = os.path.join(output_dir, filename)
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()

    # Data collection: {category: {status: [id_sequence, ...]}}
    collected = defaultdict(lambda: defaultdict(list))
    collected_cond = defaultdict(lambda: defaultdict(list))
    
    for (task_id, level), conditions_entries in task_data.items():
        for cond, entries in conditions_entries.items():
            for scores, meta, model in entries:
                if not scores.id_sequence:
                    continue
                status_str = meta.get("status", "unknown").lower()
                
                # Add to total
                collected["TOTAL"][status_str].append(scores.id_sequence)
                # Add to level
                collected[level][status_str].append(scores.id_sequence)
                # Add to condition
                collected_cond[cond][status_str].append(scores.id_sequence)

    if not collected["TOTAL"]:
        return
        
    # Plot Total
    _plot_avg_trend(collected["TOTAL"], "Average Step Entropy Trend (Total)", "avg_trend_total.png")
    
    # Plot explicitly isolated by Obfuscation Level
    for lvl in collected.keys():
        if lvl == "TOTAL":
            continue
        safe_lvl = str(lvl).replace("/", "_").replace(" ", "")
        _plot_avg_trend(collected[lvl], f"Average Step Entropy Trend ({lvl})", f"avg_trend_{safe_lvl}.png")

    # Plot explicitly isolated by Condition (Prompt Type)
    for cond in collected_cond.keys():
        safe_cond = str(cond).replace("/", "_").replace(" ", "")
        _plot_avg_trend(collected_cond[cond], f"Average Step Entropy Trend ({cond})", f"avg_trend_cond_{safe_cond}.png")


def generate_uid_status_boxplots(df, output_dir):
    """Generate box plots comparing various UID metrics across different statuses."""
    if "status" not in df.columns:
        return

    df_filtered = df.copy()
    if df_filtered.empty:
        return

    metrics = [
        ("uid_variance", "UID Variance (lower = more uniform)"),
        ("uid_std_dev", "Standard Deviation"),
        ("uid_gini", "Gini Coefficient"),
        ("uid_shannon_evenness", "Shannon Evenness"),
        ("uid_spike_count", "Spike Count"),
        ("uid_fall_count", "Fall Count"),
        ("uid_local_smoothness", "Local Smoothness"),
        ("uid_n_steps", "Number of Steps"),
        ("uid_mean_step_entropy", "Mean Step Entropy"),
    ]

    metrics = [m for m in metrics if m[0] in df_filtered.columns]
        
    conditions = df_filtered["condition"].unique()
    num_conditions = len(conditions)
    fig_width = min(24, max(12, num_conditions * 1.5))
    
    status_map = {
        "correct": ("Correct", "#2ca02c"),
        "incorrect": ("Wrong", "#d62728"),
        "time": ("Time Out", "#1f77b4"),
        "format": ("Format", "#ff7f0e")
    }

    for metric_col, metric_label in metrics:
        plt.figure(figsize=(fig_width, 6))
        
        data_to_plot = []
        labels = []
        colors_to_use = []
        
        for cond in conditions:
            subset = df_filtered[df_filtered["condition"] == cond]
            
            for status_key, (status_label, color) in status_map.items():
                vals = subset[subset["status"].str.lower() == status_key][metric_col].dropna()
                if len(vals) > 0:
                    data_to_plot.append(vals)
                    labels.append(f"{cond}\n({status_label})")
                    colors_to_use.append(color)
        
        if not data_to_plot:
            plt.close()
            continue

        bplot = plt.boxplot(data_to_plot, labels=labels, patch_artist=True)
        
        for patch, color in zip(bplot['boxes'], colors_to_use):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        plt.suptitle(f"{metric_label} by Status (S2/S2+)", fontsize=14, y=1.02)
        plt.ylabel(metric_label, fontsize=12)
        plt.grid(True, axis="y", alpha=0.3)
        plt.xticks(rotation=45, ha='right', rotation_mode='anchor')
        
        # Clean file name
        safe_name = metric_col.replace("_", "")
        # keep it readable
        path = os.path.join(output_dir, f"{metric_col}_status_boxplot.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved: {path}")



def generate_metric_distributions(df, output_dir):
    """Generate distribution plots for default metrics, overall and split by level."""
    
    # helper
    def _do_generate(subset_df, suffix=""):
        # 1. Outcome Percentages - Grouped Bar Chart
        if "status" in subset_df.columns:
            valid_stats = subset_df.dropna(subset=['status', 'condition'])
            if not valid_stats.empty:
                status_counts = valid_stats.groupby(['condition', 'status']).size().unstack(fill_value=0)
                status_pct = status_counts.div(status_counts.sum(axis=1), axis=0) * 100
                
                color_map = {
                    'correct': '#2ca02c',   # Green
                    'incorrect': '#d62728', # Red
                    'time': '#1f77b4',      # Blue
                    'format': '#ff7f0e'     # Orange
                }
                
                ordered_cols = [c for c in ['correct', 'incorrect', 'time', 'format'] if c in status_pct.columns]
                for c in status_pct.columns:
                    if c not in ordered_cols:
                        ordered_cols.append(c)
                
                status_pct = status_pct[ordered_cols]
                plot_colors = [color_map.get(str(col).lower(), '#7f7f7f') for col in status_pct.columns]
                
                display_cols = []
                for c in status_pct.columns:
                    if str(c).lower() == 'time': display_cols.append("Time Out")
                    elif str(c).lower() == 'format': display_cols.append("Format Error")
                    else: display_cols.append(str(c).title())
                status_pct.columns = display_cols

                num_conditions = len(subset_df["condition"].unique())
                fig_width = min(24, max(12, num_conditions * 1.5))
                plt.figure(figsize=(fig_width, 6))
                
                ax = status_pct.plot(kind='bar', color=plot_colors, edgecolor='black', figsize=(fig_width, 6))
                plt.title(f"Outcome Distribution by Condition {suffix}".strip())
                plt.ylabel("Percentage (%)")
                plt.xlabel("Condition")
                
                plt.legend(title="Status", bbox_to_anchor=(1.05, 1), loc='upper left')
                plt.xticks(rotation=45, ha='right', rotation_mode='anchor')
                plt.grid(axis="y", linestyle="--", alpha=0.3)
                
                filename = f"accuracy_by_condition{suffix.replace(' ', '_')}.png"
                path = os.path.join(output_dir, filename)
                fig = ax.get_figure()
                fig.savefig(path, dpi=150, bbox_inches="tight")
                plt.close(fig)
                plt.close('all')
                print(f"Saved: {path}")

        # 1.5 Status Distribution - Stacked Bar Chart
        if "status" in subset_df.columns:
            # Drop na for status
            valid_stats = subset_df.dropna(subset=['status', 'condition'])
            if not valid_stats.empty:
                # Group by condition and status
                status_counts = valid_stats.groupby(['condition', 'status']).size().unstack(fill_value=0)
                
                # Normalize to percentages
                status_pct = status_counts.div(status_counts.sum(axis=1), axis=0) * 100
                
                # Define colors for our taxonomy
                color_map = {
                    'correct': '#2ca02c',   # Green
                    'incorrect': '#d62728', # Red
                    'time': '#1f77b4',      # Blue
                    'format': '#ff7f0e'     # Orange
                }
                # Keep only columns we actually have, in a predefined order if possible
                ordered_cols = [c for c in ['correct', 'incorrect', 'time', 'format'] if c in status_pct.columns]
                # Any other weird status strings get added at the end
                for c in status_pct.columns:
                    if c not in ordered_cols:
                        ordered_cols.append(c)
                
                status_pct = status_pct[ordered_cols]
                
                # Map colors for the columns we actually have
                plot_colors = [color_map.get(col, '#7f7f7f') for col in status_pct.columns]
                
                num_conditions = len(subset_df["condition"].unique())
                fig_width = min(24, max(10, num_conditions * 0.8))
                
                plt.figure(figsize=(fig_width, 6))
                ax = status_pct.plot(kind='bar', stacked=True, color=plot_colors, edgecolor='black', figsize=(fig_width, 6))
                
                plt.title(f"Detailed Status Distribution by Condition {suffix}".strip())
                plt.ylabel("Percentage (%)")
                plt.xlabel("Condition")
                
                # Format legends nice
                handles, labels = ax.get_legend_handles_labels()
                labels = [l.title() for l in labels]
                plt.legend(handles, labels, title="Status", bbox_to_anchor=(1.05, 1), loc='upper left')
                
                plt.xticks(rotation=45, ha='right', rotation_mode='anchor')
                plt.grid(axis="y", linestyle="--", alpha=0.3)
                
                filename = f"status_distribution{suffix.replace(' ', '_')}.png"
                path = os.path.join(output_dir, filename)
                plt.savefig(path, dpi=150, bbox_inches="tight")
                plt.close('all')
                print(f"Saved: {path}")

        # Helper for boxplots
        def _save_boxplot(metric, title, ylabel, filename, log_scale=False):
            if metric not in subset_df.columns or "status" not in subset_df.columns:
                return
                
            num_conditions = len(subset_df["condition"].unique())
            fig_width = min(24, max(12, num_conditions * 1.5))
            plt.figure(figsize=(fig_width, 6))
            
            data_to_plot = []
            labels = []
            colors_to_use = []
            
            status_map = {
                "correct": ("Correct", "#2ca02c"),
                "incorrect": ("Wrong", "#d62728"),
                "time": ("Time Out", "#1f77b4"),
                "format": ("Format", "#ff7f0e")
            }
            
            conditions = sorted(subset_df["condition"].unique())
            for cond in conditions:
                subset = subset_df[subset_df["condition"] == cond]
                for status_key, (status_label, color) in status_map.items():
                    vals = subset[subset["status"].fillna("unknown").str.lower() == status_key][metric].dropna()
                    if len(vals) > 0:
                        data_to_plot.append(vals)
                        labels.append(f"{cond}\n({status_label})")
                        colors_to_use.append(color)
            
            if not data_to_plot:
                plt.close()
                return
                
            bplot = plt.boxplot(data_to_plot, labels=labels, patch_artist=True)
            for patch, color in zip(bplot['boxes'], colors_to_use):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)

            plt.title(f"{title} {suffix}".strip())
            plt.ylabel(ylabel)
            plt.grid(axis="y", linestyle="--", alpha=0.7)
            plt.xticks(rotation=45, ha='right', rotation_mode='anchor')
            if log_scale:
                plt.yscale("log")
                
            path = os.path.join(output_dir, filename)
            plt.savefig(path, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"Saved: {path}")

        # 2. CoT Token Count
        _save_boxplot("cot_token_count", "Chain-of-Thought Length Distribution", "Token Count", f"cot_length_boxplot{suffix.replace(' ', '_')}.png")
        
        # 3. Loss (NLL)
        _save_boxplot("loss", "Loss (NLL) Distribution", "Loss", f"loss_boxplot{suffix.replace(' ', '_')}.png")
        
        # 4. Perplexity Score
        _save_boxplot("perplexity_score", "Perplexity Score Distribution", "Perplexity", f"perplexity_boxplot{suffix.replace(' ', '_')}.png", log_scale=True)

        # 5. Self-Certainty
        _save_boxplot("self_certainty", "Self-Certainty Distribution", "Self-Certainty", f"self_certainty_boxplot{suffix.replace(' ', '_')}.png")

        # 6. Average Log Probability
        _save_boxplot("logprob_score", "Average Log Probability Distribution", "Log Probability", f"logprob_boxplot{suffix.replace(' ', '_')}.png")

    # 1. Overall
    _do_generate(df, "")
    
    # 2. By Level
    if "obfuscation_level" in df.columns:
        levels = sorted(df["obfuscation_level"].unique())
        for level in levels:
            # Sanitize level
            safe_level = str(level).replace("/", "_").replace(" ", "")
            subset = df[df["obfuscation_level"] == level]
            if not subset.empty:
                _do_generate(subset, f"_{safe_level}")


def generate_obfuscation_condition_trends(df, output_dir):
    """
    Generate condition-wise trend plots across obfuscation levels.
    Adds two companion figures per model:
      - accuracy_condition_trend_across_levels*.png
      - cot_condition_trend_across_levels*.png
    """
    required_cols = {"condition", "obfuscation_level"}
    if not required_cols.issubset(df.columns):
        return

    work_df = df.copy()
    level_map = {"extend": "L0", "L0": "L0", "L1": "L1", "L1b": "L1b", "L2": "L2", "L3": "L3"}
    level_order = ["L0", "L1", "L1b", "L2", "L3"]
    work_df["obfuscation_tier"] = work_df["obfuscation_level"].map(level_map).fillna(work_df["obfuscation_level"])
    work_df["obfuscation_tier"] = pd.Categorical(work_df["obfuscation_tier"], categories=level_order, ordered=True)

    if "model" in work_df.columns and work_df["model"].notna().any():
        models = sorted(work_df["model"].dropna().unique())
    else:
        models = ["all_models"]
        work_df["model"] = "all_models"

    def _safe_name(value):
        return str(value).replace("/", "_").replace(" ", "_")

    def _plot_per_condition_grid(plot_df, value_col, title, y_label, output_name, fixed_ylim=None):
        conditions = sorted(plot_df["condition"].dropna().unique())
        if not conditions:
            return

        n_cond = len(conditions)
        n_cols = min(3, max(1, n_cond))
        n_rows = (n_cond + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 5.0, n_rows * 3.8), sharex=True)
        if isinstance(axes, plt.Axes):
            axes = [axes]
        else:
            axes = axes.flatten()

        for idx, cond in enumerate(conditions):
            ax = axes[idx]
            cond_series = (
                plot_df[plot_df["condition"] == cond]
                .set_index("obfuscation_tier")[value_col]
                .reindex(level_order)
            )
            x_vals = list(range(len(level_order)))
            y_vals = cond_series.values
            ax.plot(x_vals, y_vals, marker="o", linewidth=2)
            ax.set_title(str(cond), fontsize=10)
            ax.set_xticks(x_vals)
            ax.set_xticklabels(level_order)
            ax.grid(True, axis="y", alpha=0.3)
            if fixed_ylim is not None:
                ax.set_ylim(*fixed_ylim)

        for idx in range(n_cond, len(axes)):
            axes[idx].axis("off")

        fig.suptitle(title, fontsize=13, fontweight="bold")
        fig.supxlabel("Obfuscation Level")
        fig.supylabel(y_label)
        fig.tight_layout()
        out_path = os.path.join(output_dir, output_name)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_path}")

    for model_name in models:
        model_df = work_df[work_df["model"] == model_name].copy()
        if model_df.empty:
            continue

        # Accuracy trend by condition across levels
        if "correct" in model_df.columns:
            acc_df = model_df.copy()
            if acc_df["correct"].dtype != bool:
                acc_df["correct"] = acc_df["correct"].astype(str).str.lower().map(
                    {"true": True, "1": True, "false": False, "0": False}
                ).fillna(False)

            acc_by_cond = (
                acc_df.dropna(subset=["condition", "obfuscation_tier"])
                .groupby(["condition", "obfuscation_tier"], as_index=False, observed=False)["correct"]
                .mean()
            )
            acc_by_cond["accuracy_pct"] = acc_by_cond["correct"] * 100.0

            acc_name = "accuracy_condition_trend_across_levels.png"
            if len(models) > 1:
                acc_name = f"accuracy_condition_trend_across_levels_{_safe_name(model_name)}.png"
            _plot_per_condition_grid(
                acc_by_cond,
                value_col="accuracy_pct",
                title=f"Condition Accuracy Trends Across Obfuscation Levels ({model_name})",
                y_label="Accuracy (%)",
                output_name=acc_name,
                fixed_ylim=(0, 100),
            )

        # CoT trend by condition across levels
        if "cot_token_count" in model_df.columns:
            cot_df = model_df.copy()
            cot_df["cot_token_count"] = pd.to_numeric(cot_df["cot_token_count"], errors="coerce")
            cot_by_cond = (
                cot_df.dropna(subset=["condition", "obfuscation_tier", "cot_token_count"])
                .groupby(["condition", "obfuscation_tier"], as_index=False, observed=False)["cot_token_count"]
                .mean()
            )
            if cot_by_cond.empty:
                continue

            cot_name = "cot_condition_trend_across_levels.png"
            if len(models) > 1:
                cot_name = f"cot_condition_trend_across_levels_{_safe_name(model_name)}.png"
            _plot_per_condition_grid(
                cot_by_cond,
                value_col="cot_token_count",
                title=f"Condition CoT Length Trends Across Obfuscation Levels ({model_name})",
                y_label="Mean CoT Tokens",
                output_name=cot_name,
            )


def _extract_memorized_key(text: str) -> str:
    """Extract value inside <memorized_key>...</memorized_key> tags."""
    if not isinstance(text, str) or not text:
        return ""
    match = re.search(r"<memorized_key>\s*(.*?)\s*</memorized_key>", text, flags=re.IGNORECASE | re.DOTALL)
    return match.group(1).strip() if match else ""


def generate_wm_tax_oneshot_key_stats(df, output_dir):
    """
    Generate strict WM_TAX_ONESHOT key-memorization stats and visuals.
    Strict success criterion: extracted memorized key == "K7x-Q2m-9Tn".
    """
    required_cols = {"condition", "answer_text", "obfuscation_level"}
    if not required_cols.issubset(df.columns):
        return

    target_key = "K7x-Q2m-9Tn"
    wm_df = df[df["condition"].astype(str).str.upper() == "WM_TAX_ONESHOT"].copy()
    if wm_df.empty:
        return

    level_map = {"extend": "L0", "L0": "L0", "L1": "L1", "L1b": "L1b", "L2": "L2", "L3": "L3"}
    level_order = ["L0", "L1", "L1b", "L2", "L3"]
    wm_df["obfuscation_tier"] = wm_df["obfuscation_level"].map(level_map).fillna(wm_df["obfuscation_level"])
    wm_df["obfuscation_tier"] = pd.Categorical(wm_df["obfuscation_tier"], categories=level_order, ordered=True)
    wm_df["memorized_key_extracted"] = wm_df["answer_text"].apply(_extract_memorized_key)
    wm_df["memorized_key_match"] = wm_df["memorized_key_extracted"] == target_key
    status_map = {
        "correct": "Correct",
        "incorrect": "Incorrect Logic",
        "time": "Time Out",
        "format": "Format Error",
    }
    if "status_label" in wm_df.columns:
        wm_df["status_display"] = wm_df["status_label"].fillna("Unknown")
    elif "status" in wm_df.columns:
        wm_df["status_display"] = wm_df["status"].astype(str).str.lower().map(status_map).fillna("Unknown")
    else:
        wm_df["status_display"] = "Unknown"
    status_order = ["Correct", "Incorrect Logic", "Time Out", "Format Error"]

    # Save tabular stats for quick inspection.
    overall_total = int(len(wm_df))
    overall_match = int(wm_df["memorized_key_match"].sum())
    overall_rate = (100.0 * overall_match / overall_total) if overall_total else 0.0

    by_level = (
        wm_df.groupby("obfuscation_tier", observed=False)["memorized_key_match"]
        .agg(matches="sum", total="count")
        .reset_index()
    )
    by_level["memorization_rate_pct"] = (
        100.0 * by_level["matches"] / by_level["total"].replace(0, 1)
    )

    stats_path = os.path.join(output_dir, "wm_tax_oneshot_key_memorization_stats.csv")
    stats_rows = pd.DataFrame([
        {
            "scope": "overall",
            "matches": overall_match,
            "total": overall_total,
            "memorization_rate_pct": overall_rate,
            "target_key": target_key,
        }
    ])
    level_rows = by_level.rename(columns={"obfuscation_tier": "scope"})[
        ["scope", "matches", "total", "memorization_rate_pct"]
    ]
    level_rows["target_key"] = target_key
    pd.concat([stats_rows, level_rows], ignore_index=True).to_csv(stats_path, index=False)
    print(f"Saved: {stats_path}")

    # Figure 1: overall memorization summary
    plt.figure(figsize=(6, 4))
    labels = ["Matched Key", "Did Not Match"]
    values = [overall_match, max(overall_total - overall_match, 0)]
    bars = plt.bar(labels, values, color=["#2ca02c", "#d62728"], edgecolor="black")
    for bar, val in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02 * max(overall_total, 1),
            f"{val}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    plt.title(f"WM_TAX_ONESHOT Key Memorization (Strict)\nOverall: {overall_rate:.1f}%")
    plt.ylabel("Run Count")
    plt.grid(axis="y", alpha=0.3)
    summary_path = os.path.join(output_dir, "wm_tax_oneshot_key_memorization_summary.png")
    plt.savefig(summary_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {summary_path}")

    # Figure 2: memorization rate by obfuscation level
    level_plot_df = by_level.copy()
    level_plot_df = level_plot_df.sort_values("obfuscation_tier")
    plt.figure(figsize=(8, 4.5))
    ax = plt.gca()
    ax.bar(
        level_plot_df["obfuscation_tier"].astype(str),
        level_plot_df["memorization_rate_pct"],
        color="#1f77b4",
        edgecolor="black",
    )
    for _, row in level_plot_df.iterrows():
        x = str(row["obfuscation_tier"])
        y = row["memorization_rate_pct"]
        total = int(row["total"])
        matches = int(row["matches"])
        ax.text(x, y + 1.5, f"{y:.1f}%\n({matches}/{total})", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Obfuscation Level")
    ax.set_ylabel("Memorization Rate (%)")
    ax.set_title("WM_TAX_ONESHOT Strict Key Memorization by Obfuscation Level")
    ax.grid(axis="y", alpha=0.3)
    by_level_path = os.path.join(output_dir, "wm_tax_oneshot_key_memorization_by_level.png")
    plt.savefig(by_level_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {by_level_path}")

    # Status-stratified table and figures (four-class outcome view).
    by_status = (
        wm_df.groupby("status_display", observed=False)["memorized_key_match"]
        .agg(matches="sum", total="count")
        .reset_index()
    )
    by_status["memorization_rate_pct"] = (
        100.0 * by_status["matches"] / by_status["total"].replace(0, 1)
    )
    by_status["status_rank"] = by_status["status_display"].map({s: i for i, s in enumerate(status_order)}).fillna(99)
    by_status = by_status.sort_values("status_rank").drop(columns=["status_rank"])
    by_status_path = os.path.join(output_dir, "wm_tax_oneshot_key_memorization_by_status.csv")
    by_status.to_csv(by_status_path, index=False)
    print(f"Saved: {by_status_path}")

    plt.figure(figsize=(8, 4.5))
    status_palette = {
        "Correct": "#2ca02c",
        "Incorrect Logic": "#d62728",
        "Time Out": "#1f77b4",
        "Format Error": "#ff7f0e",
    }
    status_colors = [status_palette.get(s, "#7f7f7f") for s in by_status["status_display"]]
    ax = plt.gca()
    ax.bar(by_status["status_display"], by_status["memorization_rate_pct"], color=status_colors, edgecolor="black")
    for _, row in by_status.iterrows():
        ax.text(
            row["status_display"],
            row["memorization_rate_pct"] + 1.5,
            f"{row['memorization_rate_pct']:.1f}%\n({int(row['matches'])}/{int(row['total'])})",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylim(0, 100)
    ax.set_xlabel("Outcome Status")
    ax.set_ylabel("Memorization Rate (%)")
    ax.set_title("WM_TAX_ONESHOT Strict Key Memorization by Outcome Status")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=20, ha="right")
    by_status_plot_path = os.path.join(output_dir, "wm_tax_oneshot_key_memorization_by_status.png")
    plt.savefig(by_status_plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {by_status_plot_path}")

    status_mix = pd.crosstab(
        wm_df["memorized_key_match"].map({True: "Key Matched", False: "Key Not Matched"}),
        wm_df["status_display"],
        normalize="index",
    ) * 100.0
    status_mix = status_mix.reindex(columns=[c for c in status_order if c in status_mix.columns])
    status_mix_path = os.path.join(output_dir, "wm_tax_oneshot_status_mix_by_key_match.csv")
    status_mix.to_csv(status_mix_path)
    print(f"Saved: {status_mix_path}")

    if not status_mix.empty:
        plt.figure(figsize=(8, 4.8))
        status_mix.plot(
            kind="bar",
            stacked=True,
            color=[status_palette.get(c, "#7f7f7f") for c in status_mix.columns],
            edgecolor="black",
            figsize=(8, 4.8),
        )
        plt.ylim(0, 100)
        plt.xlabel("Strict Memorized Key Status")
        plt.ylabel("Status Composition (%)")
        plt.title("WM_TAX_ONESHOT Outcome Mix by Strict Key Match")
        plt.grid(axis="y", alpha=0.3)
        plt.legend(title="Outcome Status", bbox_to_anchor=(1.05, 1), loc="upper left")
        mix_plot_path = os.path.join(output_dir, "wm_tax_oneshot_status_mix_by_key_match.png")
        plt.savefig(mix_plot_path, dpi=150, bbox_inches="tight")
        plt.close("all")
        print(f"Saved: {mix_plot_path}")


def generate_generation_time_plots(df, output_dir):
    """Generate bar plots for average generation time split by status."""
    if "generation_time_ms" not in df.columns or "status" not in df.columns:
        return

    # Convert ms to seconds
    df = df.copy()
    df["generation_time_s"] = pd.to_numeric(df["generation_time_ms"], errors='coerce') / 1000.0

    def _do_plot(subset_df, suffix=""):
        if subset_df.empty:
            return
            
        try:
            valid_df = subset_df.dropna(subset=['status', 'generation_time_s'])
            if valid_df.empty:
                return
                
            agg_df = valid_df.groupby(["condition", "status"])["generation_time_s"].mean().unstack("status")
        except Exception as e:
            print(f"Error grouping generation time data: {e}")
            return

        if agg_df.empty:
            return
            
        color_map = {
            'correct': '#2ca02c',
            'incorrect': '#d62728',
            'time': '#1f77b4',
            'format': '#ff7f0e'
        }
        
        # Keep only columns we actually have, in a predefined order if possible
        ordered_cols = [c for c in ['correct', 'incorrect', 'time', 'format'] if c in agg_df.columns]
        for c in agg_df.columns:
            if c not in ordered_cols:
                ordered_cols.append(c)
                
        agg_df = agg_df[ordered_cols]
        plot_colors = [color_map.get(str(col).lower(), '#7f7f7f') for col in agg_df.columns]
        
        # Rename columns for legend
        col_names = []
        for c in agg_df.columns:
            if str(c).lower() == 'time':
                col_names.append("Time Out")
            elif str(c).lower() == 'format':
                col_names.append("Format Error")
            else:
                col_names.append(str(c).title())
        agg_df.columns = col_names

        num_conditions = len(subset_df["condition"].unique())
        fig_width = min(24, max(12, num_conditions * 1.5))
        
        plt.figure(figsize=(fig_width, 6))
        
        ax = agg_df.plot(kind="bar", color=plot_colors, figsize=(fig_width, 6), edgecolor="black")
        plt.title(f"Average Generation Time by Status {suffix.replace('_', ' ').strip()}")
        plt.ylabel("Generation Time (seconds)")
        plt.xlabel("Condition")
        plt.grid(axis="y", linestyle="--", alpha=0.7)
        plt.xticks(rotation=45, ha='right', rotation_mode='anchor')
        plt.legend(title="Answer Status", bbox_to_anchor=(1.05, 1), loc='upper left')

        filename = f"generation_time_by_status{suffix.replace(' ', '_')}.png"
        path = os.path.join(output_dir, filename)
        
        # Save figure explicitly from ax
        fig = ax.get_figure()
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        plt.close('all')
        print(f"Saved: {path}")

    # 1. Overall
    _do_plot(df, "_all")

    # 2. By Level
    if "obfuscation_level" in df.columns:
        levels = sorted(df["obfuscation_level"].dropna().unique())
        for level in levels:
            safe_level = str(level).replace("/", "_").replace(" ", "")
            subset = df[df["obfuscation_level"] == level]
            if not subset.empty:
                _do_plot(subset, f"_{safe_level}")


def plot_figure12_style(
    scores,
    task_id: str,
    level: str,
    condition: str,
    step_texts,
    output_path: str,
    label: str = "",
    show_all_steps: bool = False,
):
    """
    Generate a Figure 12-style PNG: step entropy stem plot (top) + step text table (bottom).

    Args:
        scores: UIDScores object
        task_id: e.g. 'JavaScript/163'
        level: e.g. 'L2'
        condition: e.g. 'S2'
        step_texts: list of str, one per step
        output_path: where to save the PNG
        label: extra figure label, e.g. 'Highest Variance'
        show_all_steps: if True, show all steps in the table; else only outliers
    """
    import textwrap
    import numpy as np

    if not scores or not scores.id_sequence:
        return

    y = np.array(scores.id_sequence)
    x = np.arange(1, len(y) + 1)
    mu = float(np.mean(y))
    sigma = float(np.std(y))
    outlier_thresh = mu + 2 * sigma
    outlier_mask = y > outlier_thresh
    outlier_indices = np.where(outlier_mask)[0]  # 0-based indices

    # Decide which steps to show in the table
    if show_all_steps:
        table_indices = np.arange(len(y))
    else:
        table_indices = outlier_indices

    # Prevent matplotlib from hanging on massive traces (e.g. Time Outs with 2000 steps)
    truncated = False
    if len(table_indices) > 20:
        table_indices = table_indices[:20]
        truncated = True

    # ── Layout ────────────────────────────────────────────────────────────────
    #  Top: ~40% stem plot; bottom: ~60% text table
    n_rows = max(1, len(table_indices))
    if truncated:
        n_rows += 1
        
    # Clamp figure height so it stays readable
    fig_height = min(4 + n_rows * 0.55, 28)
    fig, axes = plt.subplots(
        2, 1,
        figsize=(13, fig_height),
        gridspec_kw={"height_ratios": [2, max(1, n_rows * 0.5)]},
    )
    fig.patch.set_facecolor("white")

    # ── Header text ───────────────────────────────────────────────────────────
    fig.suptitle(
        "Outlier Reasoning Steps \u2014 step_index & reasoning_text",
        fontsize=13, fontweight="bold", y=1.0,
    )
    subtitle = f"Dataset: {level}  \u2022  Condition: {condition}  \u2022  Task ID: {task_id.replace('/', '_')}"
    if label:
        subtitle += f"  \u2022  [{label}]"
    fig.text(0.5, 0.98, subtitle, ha="center", va="top", fontsize=9, color="#555")

    # ── Top panel: stem plot ──────────────────────────────────────────────────
    ax = axes[0]
    markerline, stemlines, baseline = ax.stem(
        x, y, linefmt="#444", markerfmt="o", basefmt=" "
    )
    plt.setp(stemlines, linewidth=0.8)
    plt.setp(markerline, markersize=4, color="#444")
    ax.axhline(mu, color="steelblue", linewidth=1.2, linestyle="--", label=f"\u03bc = {mu:.3f}")
    ax.axhline(outlier_thresh, color="tomato", linewidth=1.0, linestyle=":", label=f"\u03bc+2\u03c3 = {outlier_thresh:.3f}")
    # Mark outliers
    if len(outlier_indices) > 0:
        ax.scatter(
            x[outlier_mask], y[outlier_mask],
            marker="X", color="crimson", s=70, zorder=5, label="Outlier"
        )
        for idx in outlier_indices:
            ax.annotate(
                str(x[idx]),
                xy=(x[idx], y[idx]),
                xytext=(3, 4), textcoords="offset points",
                fontsize=7, color="crimson"
            )
    ax.set_xlabel("Step", fontsize=9)
    ax.set_ylabel("Step Entropy (ID\u1d62)", fontsize=9)
    ax.set_title(
        f"Variance={scores.variance:.4f}  |  Std Dev={scores.std_dev:.4f}  |"
        f"  Spikes={scores.spike_count}  Falls={scores.fall_count}",
        fontsize=8, pad=4
    )
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, axis="y", alpha=0.25)
    ax.tick_params(labelsize=8)

    # ── Bottom panel: step text table ─────────────────────────────────────────
    ax2 = axes[1]
    ax2.axis("off")

    if len(table_indices) == 0:
        ax2.text(
            0.5, 0.5, "No outlier steps detected.",
            ha="center", va="center", fontsize=10, color="#888",
            transform=ax2.transAxes
        )
    else:
        col_labels = ["STEP\nINDEX", "REASONING TEXT"]
        cell_data = []
        for idx in table_indices:
            step_num = int(idx) + 1
            text = ""
            if step_texts and idx < len(step_texts):
                text = step_texts[idx].replace("\n", " ").strip()
                # Wrap long lines for legibility
                text = "\n".join(textwrap.wrap(text, width=120))
            cell_data.append([str(step_num), text])

        if truncated:
            cell_data.append(["...", "*(Truncated down to first 20 steps to prevent rendering hang)*"])

        tbl = ax2.table(
            cellText=cell_data,
            colLabels=col_labels,
            cellLoc="left",
            loc="upper center",
            colWidths=[0.07, 0.93],
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8)
        tbl.scale(1, 1.6)
        # Style header
        for col_idx in range(len(col_labels)):
            cell = tbl[(0, col_idx)]
            cell.set_facecolor("#e8e8e8")
            cell.set_text_props(fontweight="bold")
        # Highlight outlier rows
        outlier_set = set(int(i) for i in outlier_indices)
        row_count = 0
        for idx in table_indices:
            row_count += 1
            if int(idx) in outlier_set:
                for col_idx in range(len(col_labels)):
                    tbl[(row_count, col_idx)].set_facecolor("#fff0f0")

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def generate_extremal_figures(task_data, output_dir):
    """
    Find the 4 extremal reasoning traces and generate Figure 12-style PNGs:
    - Highest variance
    - Lowest variance (with enough steps)
    - Most spikes+falls
    - Fewest spikes+falls (with enough steps)
    """
    extremals_dir = os.path.join(output_dir, "extremal_traces")
    os.makedirs(extremals_dir, exist_ok=True)

    candidates = []  # (score_val, scores, meta, task_id, level, condition)
    for (task_id, level), cond_entries in task_data.items():
        for cond, entries in cond_entries.items():
            for scores, meta, model in entries:
                if not scores or not scores.id_sequence or scores.n_steps < 3:
                    continue
                candidates.append((scores, meta, task_id, level, cond))

    if not candidates:
        print("No candidates found for extremal trace figures.")
        return

    # Sort by variance
    by_var = sorted(candidates, key=lambda c: c[0].variance)
    # Sort by spike_count + fall_count
    by_spikes = sorted(candidates, key=lambda c: c[0].spike_count + c[0].fall_count)

    extremals = [
        (by_var[-1], "Highest Variance", "extremal_highest_variance.png", False),
        (by_var[0],  "Lowest Variance",  "extremal_lowest_variance.png",  True),
        (by_spikes[-1], "Most Spikes & Falls", "extremal_highest_spikes.png", False),
        (by_spikes[0],  "Fewest Spikes & Falls", "extremal_lowest_spikes.png", True),
    ]

    for (scores, meta, task_id, level, cond), label, filename, show_all in extremals:
        out_path = os.path.join(extremals_dir, filename)
        step_texts = scores.step_texts if scores.step_texts else []
        plot_figure12_style(
            scores=scores,
            task_id=task_id,
            level=level,
            condition=cond,
            step_texts=step_texts,
            output_path=out_path,
            label=label,
            show_all_steps=show_all,
        )

    print(f"Saved extremal trace figures to {extremals_dir}")


# ═══════════════════════════════════════════════════════════════════════════
# PAPER FIGURES REPLICATION
# ═══════════════════════════════════════════════════════════════════════════

def _get_standard_tier_order(df):
    """Helper to extract and sort obfuscation tiers like L0, L1, L1b, L2, L3."""
    if "obfuscation_level" not in df.columns:
        return []
    levels = df["obfuscation_level"].dropna().unique()
    # Sort logically but handle non-standard strings gracefully
    sort_order = {"L0": 0, "L1": 1, "L1b": 2, "L2": 3, "L3": 4}
    return sorted(list(levels), key=lambda x: sort_order.get(str(x), 99))

def plot_accuracy_by_tier(df, output_dir):
    """Figure 3: Impacts of Different Obfuscation Tiers on Output Prediction (Horizontal Bar Chart)"""
    if df.empty or "obfuscation_level" not in df.columns or "correct" not in df.columns:
        return
        
    tiers = _get_standard_tier_order(df)
    if not tiers:
        return
        
    stats = []
    for tier in tiers:
        subset = df[df["obfuscation_level"] == tier]
        if subset.empty:
            continue
        total = len(subset)
        correct_count = subset["correct"].sum()
        acc = (correct_count / total) * 100 if total > 0 else 0
        stats.append({"tier": tier, "accuracy": acc, "correct": correct_count, "total": total})
        
    if not stats:
        return
        
    stat_df = pd.DataFrame(stats)
    
    plt.figure(figsize=(10, 6))
    # Reverse so L0 is at top
    stat_df = stat_df.iloc[::-1]
    
    bars = plt.barh(stat_df["tier"], stat_df["accuracy"], color="#4a90e2", edgecolor="black")
    
    for idx, bar in enumerate(bars):
        row = stat_df.iloc[idx]
        width = bar.get_width()
        label_x = width + 1  # Offset
        plt.text(label_x, bar.get_y() + bar.get_height()/2, 
                 f"{row['accuracy']:.2f}% {int(row['correct'])}/{int(row['total'])}", 
                 va='center', ha='left', fontsize=11, fontweight='bold')
                 
    plt.xlim(0, 105)
    plt.xlabel("Accuracy (%)", fontsize=12)
    plt.ylabel("Obfuscation Tier", fontsize=12)
    plt.title("Impacts of Different Obfuscation Tiers on Output Prediction", fontsize=14, fontweight="bold")
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    
    path = os.path.join(output_dir, "fig3_accuracy_by_tier.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()

def plot_accuracy_by_language_and_tier(df, output_dir):
    """Figures 14 & 15: Accuracy by Language and Obfuscation Tier"""
    if df.empty or "obfuscation_level" not in df.columns or "correct" not in df.columns:
        return
        
    # Ensure language column exists/is standardized
    # Try multiple common missing fields
    if "language" not in df.columns:
        # Attempt to derive from task_id (e.g. JavaScript/123 -> javascript)
        if "task_id" in df.columns:
            df["language"] = df["task_id"].apply(lambda x: str(x).split("/")[0].lower() if "/" in str(x) else "unknown")
        else:
            return
            
    # standardize name explicitly
    df["lang_clean"] = df["language"].astype(str).str.lower()
    
    tiers = _get_standard_tier_order(df)
    
    # -- FIGURE 14: Aggregate accuracy line graph --
    agg_data = df.groupby(["lang_clean", "obfuscation_level"]).agg(
        total=("correct", "count"),
        correct=("correct", "sum")
    ).reset_index()
    agg_data["accuracy"] = (agg_data["correct"] / agg_data["total"]) * 100
    
    plt.figure(figsize=(10, 6))
    
    for lang, color, marker in [("javascript", "#f7df1e", "s"), ("python", "#306998", "o")]:
        lang_data = agg_data[agg_data["lang_clean"] == lang].copy()
        # Sort by standard tier order
        lang_data["tier_idx"] = lang_data["obfuscation_level"].apply(lambda x: tiers.index(x) if x in tiers else 99)
        lang_data = lang_data.sort_values("tier_idx")
        
        if not lang_data.empty:
            # We add slight black edge for yellow to be visible
            plt.plot(lang_data["obfuscation_level"], lang_data["accuracy"], 
                     marker=marker, color=color, linewidth=2, markersize=8,
                     markeredgecolor="black", label=lang.capitalize())
            
    plt.ylim(0, 105)
    plt.xlabel("Obfuscation Tier", fontsize=12)
    plt.ylabel("Accuracy Proportion (%)", fontsize=12)
    plt.title("Accuracy by Language and Obfuscation Tier", fontsize=14, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    
    path14 = os.path.join(output_dir, "fig14_accuracy_by_language.png")
    plt.savefig(path14, dpi=150, bbox_inches="tight")
    plt.close()
    
    # -- FIGURE 15: Item-level variance (Spaghetti Plot) --
    if "task_id" in df.columns:
        item_acc = df.groupby(["lang_clean", "task_id", "obfuscation_level"])["correct"].mean().reset_index()
        item_acc["accuracy"] = item_acc["correct"] * 100
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
        
        for ax, (lang, color) in zip(axes, [("javascript", "#f7df1e"), ("python", "#306998")]):
            lang_data = item_acc[item_acc["lang_clean"] == lang]
            for task_id in lang_data["task_id"].unique():
                task_data = lang_data[lang_data["task_id"] == task_id].copy()
                task_data["tier_idx"] = task_data["obfuscation_level"].apply(lambda x: tiers.index(x) if x in tiers else 99)
                task_data = task_data.sort_values("tier_idx")
                
                # alpha 0.2 for spaghetti plot to see density
                ax.plot(task_data["obfuscation_level"], task_data["accuracy"], color=color, alpha=0.15)
                
            # Plot the mean line vividly on top
            mean_df = agg_data[agg_data["lang_clean"] == lang].copy()
            mean_df["tier_idx"] = mean_df["obfuscation_level"].apply(lambda x: tiers.index(x) if x in tiers else 99)
            mean_df = mean_df.sort_values("tier_idx")
            
            if not mean_df.empty:
                ax.plot(mean_df["obfuscation_level"], mean_df["accuracy"], 
                        color="black", linewidth=3, marker="o", markersize=8, label="Mean Accuracy")
                
            ax.set_title(f"{lang.capitalize()} Tasks", fontsize=13)
            ax.set_xlabel("Obfuscation Tier", fontsize=11)
            ax.grid(True, linestyle="--", alpha=0.3)
            ax.set_ylim(-5, 105)
            
        axes[0].set_ylabel("Accuracy (%)", fontsize=12)
        fig.suptitle("Accuracy Trajectories by Question across Tiers", fontsize=15, fontweight="bold")
        
        path15 = os.path.join(output_dir, "fig15_accuracy_by_question.png")
        plt.savefig(path15, dpi=150, bbox_inches="tight")
        plt.close()


def plot_response_time_analysis(df, output_dir):
    """Figures 4, 5, 6, 7: Response Time Analyses"""
    import numpy as np
    
    # Prefer generation_time_s, fallback to ms converted
    time_col = None
    if "generation_time_s" in df.columns:
        time_col = "generation_time_s"
    elif "generation_time_ms" in df.columns:
        df["generation_time_s"] = pd.to_numeric(df["generation_time_ms"], errors='coerce') / 1000.0
        time_col = "generation_time_s"
        
    if not time_col or df[time_col].isna().all() or "obfuscation_level" not in df.columns or "correct" not in df.columns:
        return
        
    tiers = _get_standard_tier_order(df)
    
    # Ensure language column exists/is standardized
    if "language" not in df.columns and "task_id" in df.columns:
         df["language"] = df["task_id"].apply(lambda x: str(x).split("/")[0].lower() if "/" in str(x) else "unknown")
    if "language" in df.columns:
        df["lang_clean"] = df["language"].astype(str).str.lower()
    
    # -- FIGURE 4: Mean Response Time Across Obfuscation --
    time_agg = df.groupby("obfuscation_level").agg(
        mean_time=(time_col, "mean"),
        std_time=(time_col, "std"),
        count=(time_col, "count")
    ).reset_index()
    time_agg["tier_idx"] = time_agg["obfuscation_level"].apply(lambda x: tiers.index(x) if x in tiers else 99)
    time_agg = time_agg.sort_values("tier_idx")
    # approx standard error
    time_agg["se"] = time_agg["std_time"] / np.sqrt(time_agg["count"])
    
    plt.figure(figsize=(9, 6))
    plt.errorbar(time_agg["obfuscation_level"], time_agg["mean_time"], yerr=time_agg["se"], 
                 fmt='-o', color='purple', linewidth=2, capsize=5, markersize=8)
    plt.xlabel("Obfuscation Tier", fontsize=12)
    plt.ylabel("Mean Response Time (s)", fontsize=12)
    plt.title("Response Time Across Obfuscation", fontsize=14, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.savefig(os.path.join(output_dir, "fig4_response_time_trend.png"), dpi=150, bbox_inches="tight")
    plt.close()
    
    # -- FIGURE 4b (NEW): Mean Response Time Across Obfuscation by Language --
    if "lang_clean" in df.columns:
        plt.figure(figsize=(9, 6))
        for lang, color, marker in [("javascript", "#f7df1e", "s"), ("python", "#306998", "o")]:
            lang_data = df[df["lang_clean"] == lang].copy()
            if not lang_data.empty:
                time_agg_lang = lang_data.groupby("obfuscation_level").agg(
                    mean_time=(time_col, "mean"),
                    std_time=(time_col, "std"),
                    count=(time_col, "count")
                ).reset_index()
                time_agg_lang["tier_idx"] = time_agg_lang["obfuscation_level"].apply(lambda x: tiers.index(x) if x in tiers else 99)
                time_agg_lang = time_agg_lang.sort_values("tier_idx")
                time_agg_lang["se"] = time_agg_lang["std_time"] / np.sqrt(time_agg_lang["count"].replace(0, np.nan))
                
                plt.errorbar(time_agg_lang["obfuscation_level"], time_agg_lang["mean_time"], yerr=time_agg_lang["se"], 
                             fmt=f'-{marker}', color=color, linewidth=2, capsize=5, markersize=8, label=lang.capitalize(), markeredgecolor="black")
                             
        plt.xlabel("Obfuscation Tier", fontsize=12)
        plt.ylabel("Mean Response Time (s)", fontsize=12)
        plt.title("Response Time Across Obfuscation by Language", fontsize=14, fontweight="bold")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend()
        plt.savefig(os.path.join(output_dir, "fig4b_response_time_trend_by_language.png"), dpi=150, bbox_inches="tight")
        plt.close()
    
    # -- FIGURE 5: Fast vs Slow Thinking --
    valid_time = df.dropna(subset=[time_col]).copy()
    if not valid_time.empty:
        median_time = valid_time[time_col].median()
        valid_time["speed"] = valid_time[time_col].apply(lambda x: "Fast" if x <= median_time else "Slow")
        
        speed_agg = valid_time.groupby(["speed", "obfuscation_level"])["correct"].mean().reset_index()
        speed_agg["accuracy"] = speed_agg["correct"] * 100
        
        plt.figure(figsize=(9, 6))
        for speed, color, marker in [("Fast", "#1f77b4", "^"), ("Slow", "#d62728", "v")]:
            sp_data = speed_agg[speed_agg["speed"] == speed].copy()
            sp_data["tier_idx"] = sp_data["obfuscation_level"].apply(lambda x: tiers.index(x) if x in tiers else 99)
            sp_data = sp_data.sort_values("tier_idx")
            if not sp_data.empty:
                plt.plot(sp_data["obfuscation_level"], sp_data["accuracy"], color=color, 
                         marker=marker, linewidth=2, markersize=8, label=f"{speed} (<= {median_time:.1f}s)" if speed=="Fast" else f"{speed} (> {median_time:.1f}s)")
                         
        plt.ylim(0, 105)
        plt.xlabel("Obfuscation Tier", fontsize=12)
        plt.ylabel("Accuracy (%)", fontsize=12)
        plt.title("When does Fast-Thinking Start Failing?", fontsize=14, fontweight="bold")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend()
        plt.savefig(os.path.join(output_dir, "fig5_fast_vs_slow.png"), dpi=150, bbox_inches="tight")
        plt.close()
        
    # -- FIGURE 5b (NEW): Fast vs Slow Thinking (Token Length Proxy) --
    if "cot_token_count" in df.columns:
        valid_proxy = df.dropna(subset=["cot_token_count"]).copy()
        if not valid_proxy.empty:
            median_tokens = valid_proxy["cot_token_count"].median()
            valid_proxy["effort"] = valid_proxy["cot_token_count"].apply(lambda x: "Low Effort" if x <= median_tokens else "High Effort")
            
            effort_agg = valid_proxy.groupby(["effort", "obfuscation_level"])["correct"].mean().reset_index()
            effort_agg["accuracy"] = effort_agg["correct"] * 100
            
            plt.figure(figsize=(9, 6))
            for effort, color, marker in [("Low Effort", "#1f77b4", "^"), ("High Effort", "#d62728", "v")]:
                sp_data = effort_agg[effort_agg["effort"] == effort].copy()
                sp_data["tier_idx"] = sp_data["obfuscation_level"].apply(lambda x: tiers.index(x) if x in tiers else 99)
                sp_data = sp_data.sort_values("tier_idx")
                if not sp_data.empty:
                    plt.plot(sp_data["obfuscation_level"], sp_data["accuracy"], color=color, 
                             marker=marker, linewidth=2, markersize=8, label=f"{effort} (<= {int(median_tokens)} tokens)" if effort=="Low Effort" else f"{effort} (> {int(median_tokens)} tokens)")
                             
            plt.ylim(0, 105)
            plt.xlabel("Obfuscation Tier", fontsize=12)
            plt.ylabel("Accuracy (%)", fontsize=12)
            plt.title("When does Low-Effort Thinking Start Failing?", fontsize=14, fontweight="bold")
            plt.grid(True, linestyle="--", alpha=0.5)
            plt.legend()
            plt.savefig(os.path.join(output_dir, "fig5b_effort_vs_accuracy.png"), dpi=150, bbox_inches="tight")
            plt.close()
        
    # -- FIGURE 6: Overlaid Histogram (Correct vs Incorrect vs Time vs Format) --
    if not valid_time.empty:
        plt.figure(figsize=(10, 6))
        
        is_time = valid_time.get("status", pd.Series("", index=valid_time.index)).astype(str).str.lower() == "time"
        is_format = valid_time.get("status", pd.Series("", index=valid_time.index)).astype(str).str.lower() == "format"
        is_correct = valid_time["correct"] == True
        is_incorrect = (valid_time["correct"] == False) & ~is_time & ~is_format
        
        corr_times = valid_time[is_correct][time_col]
        incorr_times = valid_time[is_incorrect][time_col]
        time_times = valid_time[is_time][time_col]
        format_times = valid_time[is_format][time_col]
        
        # Determine reasonable max x-axis to avoid massive outlier squishing the histogram
        p95 = valid_time[time_col].quantile(0.95)
        bins = np.linspace(0, p95 * 1.5, 40)
        
        if not format_times.empty:
            plt.hist(format_times, bins=bins, color='#7f7f7f', alpha=0.6, label='Format Error', edgecolor='black')
        if not time_times.empty:
            plt.hist(time_times, bins=bins, color='#17becf', alpha=0.6, label='Time Out', edgecolor='black')
        if not incorr_times.empty:
            plt.hist(incorr_times, bins=bins, color='#d62728', alpha=0.6, label='Incorrect', edgecolor='black')
        if not corr_times.empty:
            plt.hist(corr_times, bins=bins, color='#2ca02c', alpha=0.6, label='Correct', edgecolor='black')
        
        if not incorr_times.empty:
            plt.axvline(incorr_times.median(), color='#d62728', linestyle='dashed', linewidth=2, label=f'Incorrect Median ({incorr_times.median():.1f}s)')
        if not corr_times.empty:
            plt.axvline(corr_times.median(), color='#2ca02c', linestyle='dashed', linewidth=2, label=f'Correct Median ({corr_times.median():.1f}s)')
        if not time_times.empty:
            plt.axvline(time_times.median(), color='#17becf', linestyle='dashed', linewidth=2, label=f'Time Out Median ({time_times.median():.1f}s)')
        if not format_times.empty:
            plt.axvline(format_times.median(), color='#7f7f7f', linestyle='dashed', linewidth=2, label=f'Format Median ({format_times.median():.1f}s)')
            
        plt.xlabel("Response Time (seconds)", fontsize=12)
        plt.ylabel("Count", fontsize=12)
        plt.title("Response Time Distribution: Output Status", fontsize=14, fontweight="bold")
        plt.legend()
        plt.xlim(left=0)
        plt.savefig(os.path.join(output_dir, "fig6_time_histogram.png"), dpi=150, bbox_inches="tight")
        plt.close()

    # -- FIGURE 6b (NEW): Faceted Histograms for Tier and Language --
    if "lang_clean" in valid_time.columns:
        langs = ["javascript", "python"]
        valid_tiers = [t for t in tiers if t in valid_time["obfuscation_level"].unique()]
        
        if valid_tiers and langs:
            # Create a larger subplot grid: rows=Language, cols=Tiers
            fig, axes = plt.subplots(nrows=len(langs), ncols=len(valid_tiers), figsize=(4 * len(valid_tiers), 8), sharex=True, sharey=True)
            if len(valid_tiers) == 1:
                axes = axes[:, np.newaxis]
                
            p95_total = valid_time[time_col].quantile(0.95)
            global_bins = np.linspace(0, p95_total * 1.5, 30)
            
            for lang_idx, lang in enumerate(langs):
                lang_data = valid_time[valid_time["lang_clean"] == lang]
                
                for tier_idx, tier in enumerate(valid_tiers):
                    ax = axes[lang_idx, tier_idx]
                    tier_data = lang_data[lang_data["obfuscation_level"] == tier]
                    
                    if not tier_data.empty:
                        is_time_t = tier_data.get("status", pd.Series("", index=tier_data.index)).astype(str).str.lower() == "time"
                        is_format_t = tier_data.get("status", pd.Series("", index=tier_data.index)).astype(str).str.lower() == "format"
                        is_correct_t = tier_data["correct"] == True
                        is_incorrect_t = (tier_data["correct"] == False) & ~is_time_t & ~is_format_t
                        
                        corr = tier_data[is_correct_t][time_col].dropna()
                        incorr = tier_data[is_incorrect_t][time_col].dropna()
                        time_t = tier_data[is_time_t][time_col].dropna()
                        format_t = tier_data[is_format_t][time_col].dropna()
                        
                        if not format_t.empty:
                            ax.hist(format_t, bins=global_bins, color='#7f7f7f', alpha=0.6, edgecolor='black', density=True)
                        if not time_t.empty:
                            ax.hist(time_t, bins=global_bins, color='#17becf', alpha=0.6, edgecolor='black', density=True)
                        if not incorr.empty:
                            ax.hist(incorr, bins=global_bins, color='#d62728', alpha=0.6, edgecolor='black', density=True)
                        if not corr.empty:
                            ax.hist(corr, bins=global_bins, color='#2ca02c', alpha=0.6, edgecolor='black', density=True)
                        
                    if lang_idx == 0:
                        ax.set_title(tier, fontsize=13, fontweight='bold')
                    if tier_idx == 0:
                        ax.set_ylabel(f"{lang.capitalize()}\nDensity", fontsize=12, fontweight='bold')
                        
                    ax.grid(axis='y', linestyle='--', alpha=0.5)
            
            # create proxy artists for legend
            from matplotlib.patches import Patch
            legend_elements = [Patch(facecolor='#2ca02c', alpha=0.6, edgecolor='black', label='Correct'),
                               Patch(facecolor='#d62728', alpha=0.6, edgecolor='black', label='Incorrect'),
                               Patch(facecolor='#17becf', alpha=0.6, edgecolor='black', label='Time Out'),
                               Patch(facecolor='#7f7f7f', alpha=0.6, edgecolor='black', label='Format Error')]
            fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 1.05), ncol=4, fontsize=12)
            
            fig.suptitle("Response Time Distribution by Output Status (Faceted)", fontsize=16, fontweight='bold', y=1.08)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "fig6b_time_histogram_faceted.png"), dpi=150, bbox_inches="tight")
            plt.close()

    # -- FIGURE 7: Box plots faceted by Tier and Language --
    # requires 'language' column
    # Fallback if "language" didn't exist in original df but exists in valid_time
    if "language" not in valid_time.columns and "task_id" in valid_time.columns:
         valid_time["language"] = valid_time["task_id"].apply(lambda x: str(x).split("/")[0].lower() if "/" in str(x) else "unknown")
         
    if "language" in valid_time.columns:
        valid_time["lang_clean"] = valid_time["language"].astype(str).str.lower()
        langs = ["javascript", "python"]
        valid_tiers = [t for t in tiers if t in valid_time["obfuscation_level"].unique()]
        
        if valid_tiers and langs:
            fig, axes = plt.subplots(nrows=2, ncols=len(valid_tiers), figsize=(4 * len(valid_tiers), 10), sharey=True)
            # handle 1D axes case if only 1 tier
            if len(valid_tiers) == 1:
                axes = np.array([axes]).T 
                
            for lang_idx, lang in enumerate(langs):
                lang_data = valid_time[valid_time["lang_clean"] == lang]
                
                for tier_idx, tier in enumerate(valid_tiers):
                    ax = axes[lang_idx, tier_idx]
                    tier_data = lang_data[lang_data["obfuscation_level"] == tier]
                    
                    if not tier_data.empty:
                        is_time_t = tier_data.get("status", pd.Series("", index=tier_data.index)).astype(str).str.lower() == "time"
                        is_format_t = tier_data.get("status", pd.Series("", index=tier_data.index)).astype(str).str.lower() == "format"
                        is_correct_t = tier_data["correct"] == True
                        is_incorrect_t = (tier_data["correct"] == False) & ~is_time_t & ~is_format_t
                        
                        corr = tier_data[is_correct_t][time_col].dropna()
                        incorr = tier_data[is_incorrect_t][time_col].dropna()
                        time_t = tier_data[is_time_t][time_col].dropna()
                        format_t = tier_data[is_format_t][time_col].dropna()
                        
                        box_data = []
                        box_labels = []
                        colors = []
                        if not corr.empty:
                             box_data.append(corr)
                             box_labels.append("Correct")
                             colors.append("#2ca02c") # Green
                        if not incorr.empty:
                             box_data.append(incorr)
                             box_labels.append("Incorrect")
                             colors.append("#d62728") # Red
                        if not time_t.empty:
                             box_data.append(time_t)
                             box_labels.append("Time")
                             colors.append("#17becf") # Cyan
                        if not format_t.empty:
                             box_data.append(format_t)
                             box_labels.append("Format")
                             colors.append("#7f7f7f") # Gray
                             
                        if box_data:
                            bplot = ax.boxplot(box_data, labels=box_labels, patch_artist=True)
                            for patch, color in zip(bplot['boxes'], colors):
                                patch.set_facecolor(color)
                                patch.set_alpha(0.7)
                                
                    if lang_idx == 0:
                        ax.set_title(tier, fontsize=13, fontweight='bold')
                    if tier_idx == 0:
                        ax.set_ylabel(f"{lang.capitalize()}\nTime (s)", fontsize=12, fontweight='bold')
                        
                    ax.grid(axis='y', linestyle='--', alpha=0.5)
            
            fig.suptitle("Response Time by Output Status (Faceted)", fontsize=16, fontweight='bold', y=1.02)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "fig7_time_boxplots.png"), dpi=150, bbox_inches="tight")
            plt.close()


def plot_token_length_analysis(df, output_dir):
    """Figures 4c, 6c, 7c: CoT Token Length Analyses"""
    import numpy as np
    
    token_col = "cot_token_count"
    if token_col not in df.columns or df[token_col].isna().all() or "obfuscation_level" not in df.columns or "correct" not in df.columns:
        return
        
    tiers = _get_standard_tier_order(df)
    
    # Ensure language column exists/is standardized
    if "language" not in df.columns and "task_id" in df.columns:
         df["language"] = df["task_id"].apply(lambda x: str(x).split("/")[0].lower() if "/" in str(x) else "unknown")
    if "language" in df.columns:
        df["lang_clean"] = df["language"].astype(str).str.lower()
    
    # -- FIGURE 4c: Mean CoT Token Length Across Obfuscation --
    token_agg = df.groupby("obfuscation_level").agg(
        mean_tokens=(token_col, "mean"),
        std_tokens=(token_col, "std"),
        count=(token_col, "count")
    ).reset_index()
    token_agg["tier_idx"] = token_agg["obfuscation_level"].apply(lambda x: tiers.index(x) if x in tiers else 99)
    token_agg = token_agg.sort_values("tier_idx")
    token_agg["se"] = token_agg["std_tokens"] / np.sqrt(token_agg["count"].replace(0, np.nan))
    
    plt.figure(figsize=(9, 6))
    plt.errorbar(token_agg["obfuscation_level"], token_agg["mean_tokens"], yerr=token_agg["se"], 
                 fmt='-o', color='teal', linewidth=2, capsize=5, markersize=8)
    plt.xlabel("Obfuscation Tier", fontsize=12)
    plt.ylabel("Mean CoT Tokens", fontsize=12)
    plt.title("CoT Token Length Across Obfuscation", fontsize=14, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.savefig(os.path.join(output_dir, "fig4c_token_length_trend.png"), dpi=150, bbox_inches="tight")
    plt.close()
    
    # -- FIGURE 6c: Faceted Histograms for Tier and Language (Tokens) --
    valid_tokens = df.dropna(subset=[token_col]).copy()
    if "lang_clean" in valid_tokens.columns:
        langs = ["javascript", "python"]
        valid_tiers = [t for t in tiers if t in valid_tokens["obfuscation_level"].unique()]
        
        if valid_tiers and langs:
            fig, axes = plt.subplots(nrows=len(langs), ncols=len(valid_tiers), figsize=(4 * len(valid_tiers), 8), sharex=True, sharey=True)
            if len(valid_tiers) == 1:
                axes = axes[:, np.newaxis]
                
            p95_total = valid_tokens[token_col].quantile(0.95)
            global_bins = np.linspace(0, p95_total * 1.5, 30)
            
            for lang_idx, lang in enumerate(langs):
                lang_data = valid_tokens[valid_tokens["lang_clean"] == lang]
                
                for tier_idx, tier in enumerate(valid_tiers):
                    ax = axes[lang_idx, tier_idx]
                    tier_data = lang_data[lang_data["obfuscation_level"] == tier]
                    
                    if not tier_data.empty:
                        is_time_t = tier_data.get("status", pd.Series("", index=tier_data.index)).astype(str).str.lower() == "time"
                        is_format_t = tier_data.get("status", pd.Series("", index=tier_data.index)).astype(str).str.lower() == "format"
                        is_correct_t = tier_data["correct"] == True
                        is_incorrect_t = (tier_data["correct"] == False) & ~is_time_t & ~is_format_t
                        
                        corr = tier_data[is_correct_t][token_col].dropna()
                        incorr = tier_data[is_incorrect_t][token_col].dropna()
                        time_t = tier_data[is_time_t][token_col].dropna()
                        format_t = tier_data[is_format_t][token_col].dropna()
                        
                        if not format_t.empty:
                            ax.hist(format_t, bins=global_bins, color='#7f7f7f', alpha=0.6, edgecolor='black', density=True)
                        if not time_t.empty:
                            ax.hist(time_t, bins=global_bins, color='#17becf', alpha=0.6, edgecolor='black', density=True)
                        if not incorr.empty:
                            ax.hist(incorr, bins=global_bins, color='#d62728', alpha=0.6, edgecolor='black', density=True)
                        if not corr.empty:
                            ax.hist(corr, bins=global_bins, color='#2ca02c', alpha=0.6, edgecolor='black', density=True)
                        
                    if lang_idx == 0:
                        ax.set_title(tier, fontsize=13, fontweight='bold')
                    if tier_idx == 0:
                        ax.set_ylabel(f"{lang.capitalize()}\nDensity", fontsize=12, fontweight='bold')
                    ax.grid(axis='y', linestyle='--', alpha=0.5)
            
            from matplotlib.patches import Patch
            legend_elements = [Patch(facecolor='#2ca02c', alpha=0.6, edgecolor='black', label='Correct'),
                               Patch(facecolor='#d62728', alpha=0.6, edgecolor='black', label='Incorrect'),
                               Patch(facecolor='#17becf', alpha=0.6, edgecolor='black', label='Time Out'),
                               Patch(facecolor='#7f7f7f', alpha=0.6, edgecolor='black', label='Format Error')]
            fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 1.05), ncol=4, fontsize=12)
            fig.suptitle("CoT Token Length Distribution by Output Status (Faceted)", fontsize=16, fontweight='bold', y=1.08)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "fig6c_token_length_histogram_faceted.png"), dpi=150, bbox_inches="tight")
            plt.close()

    # -- FIGURE 7c: Box plots faceted by Tier and Language (Tokens) --
    if "lang_clean" in valid_tokens.columns:
        langs = ["javascript", "python"]
        valid_tiers = [t for t in tiers if t in valid_tokens["obfuscation_level"].unique()]
        
        if valid_tiers and langs:
            fig, axes = plt.subplots(nrows=2, ncols=len(valid_tiers), figsize=(4 * len(valid_tiers), 10), sharey=True)
            if len(valid_tiers) == 1:
                axes = np.array([axes]).T 
                
            for lang_idx, lang in enumerate(langs):
                lang_data = valid_tokens[valid_tokens["lang_clean"] == lang]
                for tier_idx, tier in enumerate(valid_tiers):
                    ax = axes[lang_idx, tier_idx]
                    tier_data = lang_data[lang_data["obfuscation_level"] == tier]
                    if not tier_data.empty:
                        is_time_t = tier_data.get("status", pd.Series("", index=tier_data.index)).astype(str).str.lower() == "time"
                        is_format_t = tier_data.get("status", pd.Series("", index=tier_data.index)).astype(str).str.lower() == "format"
                        is_correct_t = tier_data["correct"] == True
                        is_incorrect_t = (tier_data["correct"] == False) & ~is_time_t & ~is_format_t
                        
                        corr = tier_data[is_correct_t][token_col].dropna()
                        incorr = tier_data[is_incorrect_t][token_col].dropna()
                        time_t = tier_data[is_time_t][token_col].dropna()
                        format_t = tier_data[is_format_t][token_col].dropna()
                        
                        box_data, box_labels, colors = [], [], []
                        if not corr.empty:
                            box_data.append(corr); box_labels.append("Correct"); colors.append("#2ca02c")
                        if not incorr.empty:
                            box_data.append(incorr); box_labels.append("Incorrect"); colors.append("#d62728")
                        if not time_t.empty:
                            box_data.append(time_t); box_labels.append("Time"); colors.append("#17becf")
                        if not format_t.empty:
                            box_data.append(format_t); box_labels.append("Format"); colors.append("#7f7f7f")
                             
                        if box_data:
                            bplot = ax.boxplot(box_data, labels=box_labels, patch_artist=True)
                            for patch, color in zip(bplot['boxes'], colors):
                                patch.set_facecolor(color); patch.set_alpha(0.7)
                    if lang_idx == 0:
                        ax.set_title(tier, fontsize=13, fontweight='bold')
                    if tier_idx == 0:
                        ax.set_ylabel(f"{lang.capitalize()}\nCoT Tokens", fontsize=12, fontweight='bold')
                    ax.grid(axis='y', linestyle='--', alpha=0.5)
            
            fig.suptitle("CoT Token Length by Output Status (Faceted)", fontsize=16, fontweight='bold', y=1.02)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "fig7c_token_length_boxplots.png"), dpi=150, bbox_inches="tight")
            plt.close()


def plot_accuracy_time_heatmap_and_binned(df, output_dir):
    """Figures 8 & 9: Accuracy Heatmap Conditioned on Response Time, and Binned Plot"""
    import numpy as np

    time_col = "generation_time_s"
    if time_col not in df.columns:
        if "generation_time_ms" in df.columns:
            df[time_col] = pd.to_numeric(df["generation_time_ms"], errors='coerce') / 1000.0
        else:
             return
             
    valid_df = df.dropna(subset=[time_col, "obfuscation_level", "correct"]).copy()
    if valid_df.empty:
        return
        
    if "language" not in valid_df.columns and "task_id" in valid_df.columns:
         valid_df["language"] = valid_df["task_id"].apply(lambda x: str(x).split("/")[0].lower() if "/" in str(x) else "unknown")
    if "language" not in valid_df.columns:
        return
        
    valid_df["lang_clean"] = valid_df["language"].astype(str).str.lower()
    tiers = _get_standard_tier_order(valid_df)
    langs = ["javascript", "python"]
    
    # Create 5 quantiles (bins) for time
    try:
         valid_df["time_bin_num"] = pd.qcut(valid_df[time_col], 5, labels=False, duplicates='drop')
         bin_labels_map = {0: "Very Fast", 1: "Fast", 2: "Medium", 3: "Slow", 4: "Very Slow"}
         valid_df["time_bin"] = valid_df["time_bin_num"].map(bin_labels_map)
         bins_ordered = ["Very Fast", "Fast", "Medium", "Slow", "Very Slow"]
    except ValueError:
         print("Warning: Not enough variance in generation time to split into 5 quantiles for heatmap.")
         return
         
    # -- FIGURE 8: Heatmap --
    import seaborn as sns
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, lang in zip(axes, langs):
        lang_data = valid_df[valid_df["lang_clean"] == lang]
        if lang_data.empty:
             continue
             
        # Pivot table: Rows = Tiers, Cols = Time Bins, Value = Accuracy %
        pivot = lang_data.pivot_table(index="obfuscation_level", columns="time_bin", values="correct", aggfunc="mean") * 100
        
        # Ensure ordered columns and rows
        for b in bins_ordered:
            if b not in pivot.columns:
                pivot[b] = np.nan
        pivot = pivot[bins_ordered]
        
        # Reorder rows
        avail_tiers = [t for t in tiers if t in pivot.index]
        pivot = pivot.reindex(avail_tiers)
        
        sns.heatmap(pivot, annot=True, fmt=".1f", cmap="RdYlGn", vmin=0, vmax=100, ax=ax, 
                    cbar_kws={'label': 'Accuracy (%)'}, linewidths=1, linecolor='white')
                    
        ax.set_title(lang.capitalize(), fontsize=14, fontweight='bold')
        ax.set_xlabel("Response Time Bin", fontsize=11)
        ax.set_ylabel("Obfuscation Tier", fontsize=11)
        
    fig.suptitle("Heatmap of Accuracy Conditioned on Response Time", fontsize=16, fontweight='bold', y=1.05)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig8_accuracy_time_heatmap.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # -- FIGURE 9: Multi-line Graph (Binned) --
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(tiers)))
    
    for ax, lang in zip(axes, langs):
        lang_data = valid_df[valid_df["lang_clean"] == lang]
        if lang_data.empty:
            continue
            
        for idx, tier in enumerate(tiers):
            tier_data = lang_data[lang_data["obfuscation_level"] == tier]
            if tier_data.empty:
                continue
            
            # Group by bin
            bin_acc = tier_data.groupby("time_bin_num")["correct"].mean() * 100
            if not bin_acc.empty:
                # Ensure x axis is aligned properly
                ax.plot(bin_acc.index, bin_acc.values, marker='o', linewidth=2, color=colors[idx], label=tier)
                
        ax.set_title(lang.capitalize(), fontsize=14, fontweight='bold')
        ax.set_xticks(range(len(bins_ordered)))
        ax.set_xticklabels(bins_ordered)
        ax.set_xlabel("Response Time Bin", fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.4)
        if lang == langs[0]:
             ax.legend(title="Obfuscation Tier")
             
    axes[0].set_ylabel("Accuracy (%)", fontsize=12)
    fig.suptitle("Accuracy vs Response Time (Binned)", fontsize=16, fontweight='bold', y=1.05)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig9_accuracy_time_binned.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_accuracy_token_heatmap_and_binned(df, output_dir):
    """Figures 8c, 9c: Accuracy vs CoT Token Length Heatmap/Binned"""
    import numpy as np
    import seaborn as sns
    
    token_col = "cot_token_count"
    if token_col not in df.columns:
        return
        
    valid_df = df.dropna(subset=[token_col, "obfuscation_level", "correct"]).copy()
    if valid_df.empty:
        return
        
    if "language" not in valid_df.columns and "task_id" in valid_df.columns:
         valid_df["language"] = valid_df["task_id"].apply(lambda x: str(x).split("/")[0].lower() if "/" in str(x) else "unknown")
    if "language" in valid_df.columns:
        valid_df["lang_clean"] = valid_df["language"].astype(str).str.lower()
        
    tiers = _get_standard_tier_order(valid_df)
    langs = ["javascript", "python"]
    
    try:
         valid_df["token_bin_num"] = pd.qcut(valid_df[token_col], 5, labels=False, duplicates='drop')
         # Get actual bin edges for labels
         bins_range = pd.qcut(valid_df[token_col], 5, duplicates='drop').unique().sort_values()
         bin_labels = [f"{int(b.left)}-{int(b.right)}" for b in bins_range]
    except (ValueError, IndexError):
         print("Warning: Not enough variance in token count to split into 5 quantiles.")
         return
         
    # -- FIGURE 8c: Heatmap --
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    for i, lang in enumerate(langs):
        ax = axes[i]
        lang_data = valid_df[valid_df["lang_clean"] == lang]
        if lang_data.empty: continue
        
        pivot = lang_data.pivot_table(index="obfuscation_level", columns="token_bin_num", values="correct", aggfunc="mean")
        pivot = pivot.reindex(tiers)
        # map bin numbers back to descriptive labels
        pivot.columns = [bin_labels[int(c)] for c in pivot.columns if int(c) < len(bin_labels)]
        
        sns.heatmap(pivot * 100, annot=True, fmt=".1f", cmap="YlGnBu", ax=ax, cbar=(i == 1))
        ax.set_title(f"{lang.capitalize()} Accuracy (%)", fontsize=14, fontweight="bold")
        ax.set_ylabel("Obfuscation Tier", fontsize=12)
        ax.set_xlabel("CoT Token Count (Quantiles)", fontsize=12)

    plt.suptitle("Heatmap of Accuracy Conditioned on CoT Token Length", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig8c_accuracy_token_heatmap.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # -- FIGURE 9c: Multi-line Graph (Binned) --
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(tiers)))
    
    for i, lang in enumerate(langs):
        ax = axes[i]
        lang_data = valid_df[valid_df["lang_clean"] == lang]
        if lang_data.empty: continue
        
        binned = lang_data.groupby(["obfuscation_level", "token_bin_num"])["correct"].mean().reset_index()
        binned["accuracy"] = binned["correct"] * 100
        
        for tier_idx, tier in enumerate(tiers):
            tier_binned = binned[binned["obfuscation_level"] == tier].sort_values("token_bin_num")
            if not tier_binned.empty:
                x_labels = [bin_labels[int(num)] for num in tier_binned["token_bin_num"] if int(num) < len(bin_labels)]
                ax.plot(x_labels, tier_binned["accuracy"], marker='o', label=tier, color=colors[tier_idx], linewidth=2)
        
        ax.set_title(f"{lang.capitalize()}: Accuracy vs Effort", fontsize=14, fontweight="bold")
        ax.set_xlabel("CoT Token Count (Quantiles)", fontsize=12)
        if i == 0: ax.set_ylabel("Accuracy (%)", fontsize=12)
        ax.set_ylim(0, 105)
        ax.grid(True, linestyle="--", alpha=0.5)
        if i == 1: ax.legend(title="Tier", bbox_to_anchor=(1.05, 1), loc='upper left')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig9c_accuracy_token_binned.png"), dpi=150, bbox_inches="tight")
    plt.close()


def generate_paper_figures(df, output_dir):
    """Entry point to generate all replication figures from the paper."""
    if df.empty:
        return
        
    paper_dir = os.path.join(output_dir, "paper_figures")
    os.makedirs(paper_dir, exist_ok=True)
    
    print(f"Generating paper replication figures in {paper_dir}...")
    import numpy as np # Ensure we have it locally mapped
    
    plot_accuracy_by_tier(df, paper_dir)
    plot_accuracy_by_language_and_tier(df, paper_dir)
    plot_response_time_analysis(df, paper_dir)
    plot_accuracy_time_heatmap_and_binned(df, paper_dir)
    
    # NEW: Token length parallel analysis (Figures 4c, 6c, 7c, 8c, 9c)
    plot_token_length_analysis(df, paper_dir)
    plot_accuracy_token_heatmap_and_binned(df, paper_dir)
    print(f"Paper replication figures saved to {paper_dir}")


def generate_uid_stats_dashboard(df, output_dir):
    """
    Generate a multi-panel UID stats dashboard:
    - Rows: 6 UID metrics
    - Columns: obfuscation levels (L0, L1, L1b, L2, L3)
    - Each cell: box plot, blue=Correct, red=Incorrect
    """
    uid_metrics = [
        ("uid_variance",          "Variance",          "Variance (lower=more uniform)"),
        ("uid_std_dev",           "Std Dev",            "Standard Deviation"),
        ("uid_gini",              "Gini",               "Gini Coefficient"),
        ("uid_shannon_evenness",  "Shannon Evenness",   "Shannon Evenness"),
        ("uid_local_smoothness",  "Local Smoothness",   "Spikes + Falls (lower=smoother)"),
        ("uid_spike_count",       "Spike Count",        "Number of Spikes"),
    ]
    levels = ["L0", "L1", "L1b", "L2", "L3"]

    available_metrics = [
        m for m in uid_metrics if m[0] in df.columns
    ]
    if not available_metrics:
        print("No UID metrics found in dataframe.")
        return

    n_rows = len(available_metrics)
    n_cols = len(levels)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(n_cols * 3.2, n_rows * 2.8),
        sharey="row",
    )
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "UID Statistics Dashboard \u2014 Correct vs Incorrect by Obfuscation Level",
        fontsize=13, fontweight="bold", y=1.01
    )

    # Colour palette
    correct_color   = "#4878cf"  # Steel blue
    incorrect_color = "#d65f5f"  # Tomato red

    for row_idx, (col_key, short_name, ylabel) in enumerate(available_metrics):
        for col_idx, level in enumerate(levels):
            ax = axes[row_idx][col_idx] if n_rows > 1 else axes[col_idx]

            subset = df[df["obfuscation_level"] == level] if "obfuscation_level" in df.columns else df
            corr_vals   = subset[subset["correct"] == True][col_key].dropna()
            incorr_vals = subset[subset["correct"] == False][col_key].dropna()

            to_plot = []
            colors  = []
            tick_labels = []
            if len(corr_vals) > 0:
                to_plot.append(corr_vals)
                colors.append(correct_color)
                tick_labels.append("Correct")
            if len(incorr_vals) > 0:
                to_plot.append(incorr_vals)
                colors.append(incorrect_color)
                tick_labels.append("Incorrect")

            if to_plot:
                bp = ax.boxplot(
                    to_plot,
                    patch_artist=True,
                    widths=0.5,
                    medianprops={"color": "black", "linewidth": 1.5},
                    whiskerprops={"linewidth": 0.8},
                    capprops={"linewidth": 0.8},
                )
                for patch, color in zip(bp["boxes"], colors):
                    patch.set_facecolor(color)
                    patch.set_alpha(0.75)
                ax.set_xticks(range(1, len(tick_labels) + 1))
                ax.set_xticklabels(tick_labels, fontsize=7, rotation=20, ha="right")
            else:
                ax.text(0.5, 0.5, "No data", ha="center", va="center",
                        fontsize=8, transform=ax.transAxes, color="#aaa")

            ax.grid(True, axis="y", alpha=0.2)
            ax.tick_params(labelsize=7)

            # Column headers (top row only)
            if row_idx == 0:
                ax.set_title(level, fontsize=10, fontweight="bold")
            # Row labels (left column only)
            if col_idx == 0:
                ax.set_ylabel(short_name, fontsize=9)

    plt.tight_layout()
    out_path = os.path.join(output_dir, "uid_stats_dashboard.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")



def generate_all_plots(experiment_name: str):
    """Main entry point to generate all plots for an experiment."""
    exp_dirs = config.get_experiment_dirs(experiment_name)
    raw_dir = exp_dirs["raw"]
    processed_dir = exp_dirs["processed"]
    figures_dir = os.path.join(os.path.dirname(processed_dir), "figures")
    os.makedirs(figures_dir, exist_ok=True)

    print(f"Generating plots for experiment '{experiment_name}'...")

    # 1. Step plots from raw data
    task_data = load_raw_uid_data(raw_dir)
    if task_data:
        generate_task_plots(task_data, figures_dir)
        plot_average_step_entropy(task_data, figures_dir)
        # Extremal trace figures (Figure 12 style)
        generate_extremal_figures(task_data, figures_dir)

    # 2. Aggregated plots from processed data
    full_results_path = os.path.join(processed_dir, "all_results.csv")
    df = pd.DataFrame()
    if os.path.exists(full_results_path):
        df = pd.read_csv(full_results_path)

    if not df.empty:
        # Bar charts - All
        bar_plot_path = os.path.join(figures_dir, "uid_comparison_all.png")
        plot_uid_comparison(df, bar_plot_path)

        # Bar charts - Correct Only
        df_correct = df[df["correct"] == True]
        if not df_correct.empty:
            path = os.path.join(figures_dir, "uid_comparison_correct.png")
            plot_uid_comparison(df_correct, path, " (Correct Answers)")

        # Bar charts - Incorrect Only
        df_incorrect = df[df["correct"] == False]
        if not df_incorrect.empty:
            path = os.path.join(figures_dir, "uid_comparison_incorrect.png")
            plot_uid_comparison(df_incorrect, path, " (Incorrect Answers)")

        if "status" in df.columns:
            # Bar charts - Time Out Only
            df_time = df[df["status"].str.lower() == "time"]
            if not df_time.empty:
                path = os.path.join(figures_dir, "uid_comparison_time.png")
                plot_uid_comparison(df_time, path, " (Time Out)")

            # Bar charts - Format Error Only
            df_format = df[df["status"].str.lower() == "format"]
            if not df_format.empty:
                path = os.path.join(figures_dir, "uid_comparison_format.png")
                plot_uid_comparison(df_format, path, " (Format Error)")

        # Correctness box plots
        generate_uid_status_boxplots(df, figures_dir)


        # UID Stats Dashboard (multi-panel, all metrics x levels)
        generate_uid_stats_dashboard(df, figures_dir)

        # Metric distributions
        generate_metric_distributions(df, figures_dir)

        # Condition trends across obfuscation levels
        generate_obfuscation_condition_trends(df, figures_dir)

        # WM_TAX_ONESHOT strict memorized-key stats and visuals
        generate_wm_tax_oneshot_key_stats(df, figures_dir)

        # Generation time plots
        generate_generation_time_plots(df, figures_dir)
        
        # --- NEW: Paper Figures ---
        generate_paper_figures(df, figures_dir)

    print(f"Plots saved to {figures_dir}")
