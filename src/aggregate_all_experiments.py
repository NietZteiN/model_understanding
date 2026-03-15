import argparse
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Mapping for obfuscation levels to tiers
TIER_MAP = {
    "L0": "L0",
    "extend": "L0", # Some experiments use 'extend' for L0
    "L1": "L1",
    "L1b": "L1b",
    "L2": "L2",
    "L3": "L3"
}

# Architecture Grouping
ARCH_MAP = {
    "deepseek-r1-distill-qwen-1.5b": "Distill/Reasoning",
    "deepseek-r1-distill-qwen-7b": "Distill/Reasoning",
    "phi-4-mini-flash-reasoning": "Distill/Reasoning",
    "qwen-7b-coder": "Coder",
    "deepseek-coder-6.7b": "Coder",
    "codellama-7b": "General/Legacy",
    "smollm3-3b": "General/Legacy"
}

# List of humanexp experiment folders (tracker-aligned per experiment_tracker.json)
FOLDERS_HUMANEXP = [
    "humanexp_phi4",
    "humanexp_qwen3_0.6b",
    "humanexp_qwen2.5-7b-instruct",
    "humanexp_smollm3",
    "humanexp_v2_20260227",
    "variety_sweep_v1",
    "humanexp_deepseek6.7b",
    "humanexp_codellama7b",
    "humanexp_llama-3.1-8b-instruct",
]

# Folder -> (model, type, size) for Data Sources table
DATA_SOURCE_ROWS = {
    "humanexp_phi4": ("phi-4-mini-flash-reasoning", "Distill/Reasoning", "small"),
    "humanexp_qwen3_0.6b": ("qwen3-0.6b", "Distill/Reasoning", "small"),
    "humanexp_qwen2.5-7b-instruct": ("qwen-7b (Qwen2.5-7B-Instruct)", "Instruct", "medium"),
    "humanexp_smollm3": ("smollm3-3b", "Distill/Reasoning", "small"),
    "humanexp_v2_20260227": ("deepseek-r1-distill-qwen-7b", "Distill/Reasoning", "medium"),
    "variety_sweep_v1": ("deepseek-r1-distill-qwen-7b", "Distill/Reasoning", "medium"),
    "humanexp_deepseek6.7b": ("deepseek-coder-6.7b", "Coder", "medium"),
    "humanexp_codellama7b": ("codellama-7b", "Coder", "medium"),
    "humanexp_llama-3.1-8b-instruct": ("llama-3.1-8b-instruct", "Instruct", "medium"),
}

# full_human_experiment_v2.json experiment folders (100 tasks: 50 JS + 50 Python)
FOLDERS_HUMANEXPV2 = [
    "full_human_experiment_v2_phi4",
    "full_human_experiment_v2_qwen3_0.6b",
    "full_human_experiment_v2_qwen2.5-7b-instruct",
    "full_human_experiment_v2_smollm3",
    "full_human_experiment_v2_deepseek7b",
    "full_human_experiment_v2_deepseek6.7b",
    "full_human_experiment_v2_codellama7b",
    "full_human_experiment_v2_llama-3.1-8b-instruct",
]

DATA_SOURCE_ROWS_V2 = {
    "full_human_experiment_v2_phi4": ("phi-4-mini-flash-reasoning", "Distill/Reasoning", "small"),
    "full_human_experiment_v2_qwen3_0.6b": ("qwen3-0.6b", "Distill/Reasoning", "small"),
    "full_human_experiment_v2_qwen2.5-7b-instruct": ("qwen-7b (Qwen2.5-7B-Instruct)", "Instruct", "medium"),
    "full_human_experiment_v2_smollm3": ("smollm3-3b", "Distill/Reasoning", "small"),
    "full_human_experiment_v2_deepseek7b": ("deepseek-r1-distill-qwen-7b", "Distill/Reasoning", "medium"),
    "full_human_experiment_v2_deepseek6.7b": ("deepseek-coder-6.7b", "Coder", "medium"),
    "full_human_experiment_v2_codellama7b": ("codellama-7b", "Coder", "medium"),
    "full_human_experiment_v2_llama-3.1-8b-instruct": ("llama-3.1-8b-instruct", "Instruct", "medium"),
}

RESULTS_BASE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
OUTPUT_DIR = RESULTS_BASE_DIR

def format_percentage(val):
    if pd.isna(val):
        return "-"
    return f"{val * 100:.1f}"

def df_to_markdown(df, index=True):
    """Simple dataframe to markdown converter without tabulate dependency."""
    if index:
        df = df.reset_index()
    
    headers = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    
    for _, row in df.iterrows():
        cells = [str(val) for val in row]
        lines.append("| " + " | ".join(cells) + " |")
    
    return "\n".join(lines)

def generate_plots(df, output_dir, tier_order):
    fig_dir = os.path.join(output_dir, "figures", "aggregate")
    os.makedirs(fig_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    
    # 1. Accuracy Line Plot by Model
    print("  Generating Accuracy Line Plot by Model...")
    plt.figure(figsize=(10, 6))
    acc_by_model = df.groupby(["model", "obfuscation_tier"])["correct"].mean().reset_index()
    acc_by_model["Accuracy (%)"] = acc_by_model["correct"] * 100
    sns.lineplot(data=acc_by_model, x="obfuscation_tier", y="Accuracy (%)", hue="model", marker="o")
    plt.title("Accuracy vs. Obfuscation Level by Model")
    plt.xlabel("Obfuscation Level")
    plt.ylabel("Accuracy (%)")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "accuracy_by_model.png"))
    plt.close()

    # 2. Accuracy Line Plot by Language
    print("  Generating Accuracy Line Plot by Language...")
    plt.figure(figsize=(10, 6))
    acc_by_lang = df.groupby(["language", "obfuscation_tier"])["correct"].mean().reset_index()
    acc_by_lang["Accuracy (%)"] = acc_by_lang["correct"] * 100
    sns.lineplot(data=acc_by_lang, x="obfuscation_tier", y="Accuracy (%)", hue="language", marker="o")
    plt.title("Accuracy vs. Obfuscation Level by Language")
    plt.xlabel("Obfuscation Level")
    plt.ylabel("Accuracy (%)")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "accuracy_by_language.png"))
    plt.close()

    # 3. CoT Length Boxplot by Model (Correct vs Incorrect Logic)
    print("  Generating CoT Boxplots...")
    cot_df = df[df["status_label"].isin(["Correct", "Incorrect Logic"])].copy()
    if not cot_df.empty:
        plt.figure(figsize=(12, 7))
        sns.boxplot(data=cot_df, x="model", y="cot_token_count", hue="status_label")
        plt.title("CoT Token Distribution: Correct vs. Incorrect Logic")
        plt.xlabel("Model")
        plt.ylabel("CoT Tokens")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "cot_dist_by_model.png"))
        plt.close()

        # 4. CoT Length Boxplot by Level
        plt.figure(figsize=(12, 7))
        sns.boxplot(data=cot_df, x="obfuscation_tier", y="cot_token_count", hue="status_label", order=tier_order)
        plt.title("CoT Token Distribution vs. Obfuscation Level")
        plt.xlabel("Obfuscation Level")
        plt.ylabel("CoT Tokens")
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "cot_dist_by_level.png"))
        plt.close()

    return fig_dir

def main():
    parser = argparse.ArgumentParser(description="Aggregate experiment results.")
    parser.add_argument(
        "--dataset",
        default="humanexp",
        choices=["humanexp", "humanexp_v2", "unified_50"],
        help="Which dataset/folder set to aggregate. humanexp_v2 uses full_human_experiment_v2.json folders.",
    )
    args = parser.parse_args()
    dataset_choice = args.dataset

    folders_humanexp = FOLDERS_HUMANEXP
    folders_unified50 = [
        "tasks_unified_50_deepseek-r1-distill-qwen-7b",
        "tasks_unified_50_ds1.5b",
        "tasks_unified_50_qwen2.5-0.5b-instruct",
        "tasks_unified_50_qwen2.5-7b-instruct",
        "tasks_unified_50_qwen7b_coder"
    ]

    if dataset_choice == "humanexp_v2":
        out_dir = os.path.join(RESULTS_BASE_DIR, "aggregate_all_v2")
        folders_to_load = FOLDERS_HUMANEXPV2
        data_source_rows = DATA_SOURCE_ROWS_V2
        dataset_label = "full_human_experiment_v2.json"
    else:
        out_dir = os.path.join(RESULTS_BASE_DIR, "aggregate_all")
        folders_to_load = None  # will load humanexp + unified_50
        data_source_rows = DATA_SOURCE_ROWS
        dataset_label = "full_human_experiment.json"

    os.makedirs(out_dir, exist_ok=True)
    all_dfs = []

    if dataset_choice == "humanexp_v2":
        print(f"Loading experiment results for 'humanexp_v2' (full_human_experiment_v2.json)...")
        for folder in folders_to_load:
            csv_path = os.path.join(RESULTS_BASE_DIR, folder, "processed", "all_results.csv")
            if os.path.exists(csv_path):
                try:
                    df = pd.read_csv(csv_path)
                    cols_to_keep = ["model", "condition", "obfuscation_level", "language", "correct", "status", "cot_token_count"]
                    df = df[[c for c in cols_to_keep if c in df.columns]]
                    df["source_experiment"] = folder
                    df["dataset_group"] = "humanexp_v2"
                    all_dfs.append(df)
                    print(f"  Loaded {folder}")
                except Exception as e:
                    print(f"  Error loading {csv_path}: {e}")
            else:
                print(f"  Skipping {folder} (CSV not found)")
    else:
        print("Loading experiment results for 'humanexp' group...")
        for folder in folders_humanexp:
            csv_path = os.path.join(RESULTS_BASE_DIR, folder, "processed", "all_results.csv")
            if os.path.exists(csv_path):
                try:
                    df = pd.read_csv(csv_path)
                    cols_to_keep = ["model", "condition", "obfuscation_level", "language", "correct", "status", "cot_token_count"]
                    df = df[[c for c in cols_to_keep if c in df.columns]]
                    df["source_experiment"] = folder
                    df["dataset_group"] = "humanexp"
                    all_dfs.append(df)
                    print(f"  Loaded {folder}")
                except Exception as e:
                    print(f"  Error loading {csv_path}: {e}")
            else:
                print(f"  Skipping {folder} (CSV not found)")

        print("Loading experiment results for 'unified_50' group...")
        for folder in folders_unified50:
            csv_path = os.path.join(RESULTS_BASE_DIR, folder, "processed", "all_results.csv")
            if os.path.exists(csv_path):
                try:
                    df = pd.read_csv(csv_path)
                    cols_to_keep = ["model", "condition", "obfuscation_level", "language", "correct", "status", "cot_token_count"]
                    df = df[[c for c in cols_to_keep if c in df.columns]]
                    df["source_experiment"] = folder
                    df["dataset_group"] = "unified_50"
                    all_dfs.append(df)
                    print(f"  Loaded {folder}")
                except Exception as e:
                    print(f"  Error loading {csv_path}: {e}")
            else:
                print(f"  Skipping {folder} (CSV not found)")

    if not all_dfs:
        print("No results found to aggregate!")
        return
        
    full_df = pd.concat(all_dfs, ignore_index=True)
    
    # Add Obfuscation Tier mapping
    full_df["obfuscation_tier"] = full_df["obfuscation_level"].map(TIER_MAP)
    
    # Ensure correct is boolean
    full_df["correct"] = full_df["correct"].astype(bool)
    
    # Ensure cot_token_count is numeric
    if "cot_token_count" in full_df.columns:
        full_df["cot_token_count"] = pd.to_numeric(full_df["cot_token_count"], errors="coerce").fillna(0)
    else:
        full_df["cot_token_count"] = 0

    # Normalize status names for the report
    status_map = {
        "correct": "Correct",
        "incorrect": "Incorrect Logic",
        "time": "Time Out",
        "format": "Format Error"
    }
    full_df["status_label"] = full_df["status"].map(status_map).fillna(full_df["status"])

    full_df["architecture"] = full_df["model"].map(ARCH_MAP).fillna("Other")
    
    # Filter full_df for display tables based on dataset choice
    if dataset_choice == "humanexp_v2":
        report_df = full_df.copy()
        folders_for_md = FOLDERS_HUMANEXPV2
        data_source_rows = DATA_SOURCE_ROWS_V2
    elif dataset_choice == "unified_50":
        report_df = full_df[full_df["dataset_group"] == "unified_50"].copy()
        folders_for_md = folders_unified50
        data_source_rows = {f: (f.replace("tasks_unified_50_", ""), "Unified50", "?") for f in folders_unified50}
    else:
        report_df = full_df[full_df["dataset_group"] == "humanexp"].copy()
        folders_for_md = FOLDERS_HUMANEXP
        data_source_rows = DATA_SOURCE_ROWS
    
    # Tier Order
    tier_order = ["L0", "L1", "L1b", "L2", "L3"]

    # --- TABLE 1: Model vs. Condition & Level ---
    print("Generating Table 1: Model vs Condition & Level...")
    table1_raw = report_df.groupby(["model", "condition", "obfuscation_level"])["correct"].mean().reset_index()
    table1_raw["header"] = table1_raw["condition"] + " (" + table1_raw["obfuscation_level"] + ")"
    table1 = table1_raw.pivot(index="model", columns="header", values="correct")
    
    # --- TABLE 2: Obfuscation Level vs. Accuracy ---
    print("Generating Table 2: Obfuscation Level vs. Accuracy...")
    table2 = report_df.groupby(["model", "obfuscation_tier"])["correct"].mean().unstack("obfuscation_tier")
    table2 = table2[[c for c in tier_order if c in table2.columns]]
    
    # --- TABLE 3: Language & Level Breakdown ---
    print("Generating Table 3: Language & Level Breakdown...")
    table3 = report_df.groupby(["language", "obfuscation_tier", "model"])["correct"].mean().unstack("model")
    table3 = table3.reset_index()
    table3["tier_rank"] = table3["obfuscation_tier"].map({t: i for i, t in enumerate(tier_order)})
    table3 = table3.sort_values(["language", "tier_rank"]).drop(columns=["tier_rank"])
    
    # --- TABLE 4: Architecture Grouping ---
    print("Generating Table 4: Architecture Grouping Breakdown...")
    table4 = report_df.groupby(["architecture", "obfuscation_tier"])["correct"].mean().unstack("obfuscation_tier")
    table4 = table4.reindex(tier_order, axis=1)

    # --- TABLE 5: Language Vulnerability (L0 vs L3 Accuracy Drop) ---
    print("Generating Table 5: Language Vulnerability Delta...")
    v_raw = report_df[report_df["obfuscation_tier"].isin(["L0", "L3"])].groupby(["language", "obfuscation_tier"])["correct"].mean().unstack("obfuscation_tier")
    if "L0" in v_raw.columns and "L3" in v_raw.columns:
        v_raw["Vulnerability Delta"] = v_raw["L0"] - v_raw["L3"]
        table5 = v_raw.sort_values("Vulnerability Delta", ascending=False)
    else:
        table5 = v_raw

    # --- TABLE 6: Condition Lift (S2+ vs Baseline) ---
    print("Generating Table 6: Condition Lift (Prompt Benefit)...")
    # Identify Baseline condition (usually 'BASELINE' or 'token_unlimited')
    # Let's use a heuristic: compare 'BASELINE' vs 'S2+'
    lift_raw = report_df[report_df["condition"].isin(["BASELINE", "S2+"])].groupby(["model", "condition"])["correct"].mean().unstack("condition")
    if "BASELINE" in lift_raw.columns and "S2+" in lift_raw.columns:
        lift_raw["S2+ Lift"] = lift_raw["S2+"] - lift_raw["BASELINE"]
        table6 = lift_raw.sort_values("S2+ Lift", ascending=False)
    else:
        table6 = lift_raw

    # --- TABLE 7: CoT Efficiency (Tokens per Correct Answer) ---
    print("Generating Table 7: CoT Efficiency...")
    eff = report_df.groupby("model").agg({"correct": "sum", "cot_token_count": "sum"})
    eff["Tokens per Correct"] = eff["cot_token_count"] / eff["correct"].replace(0, 1)
    table7 = eff.sort_values("Tokens per Correct")

    # --- TABLE 8: Error Mode Breakdown by Model ---
    print("Generating Table 8: Error Mode Breakdown by Model...")
    table8 = report_df.groupby(["model", "status_label"]).size().unstack("status_label").fillna(0)
    table8 = table8.div(table8.sum(axis=1), axis=0) # Normalize to %
    
    # --- TABLE 9: Error Mode Breakdown by Tier ---
    print("Generating Table 9: Error Mode Breakdown by Tier...")
    table9 = report_df.groupby(["obfuscation_tier", "status_label"]).size().unstack("status_label").fillna(0)
    table9 = table9.div(table9.sum(axis=1), axis=0) # Normalize to %
    table9 = table9.reindex(tier_order)

    # --- TABLE 10: Language & Model Status Interplay ---
    print("Generating Table 10: Language & Model Status Interplay...")
    table10 = report_df.groupby(["language", "model", "status_label"]).size().unstack("status_label").fillna(0)
    table10 = table10.div(table10.sum(axis=1), axis=0) # Normalize to %
    table10 = table10.reset_index()

    # --- TABLE 11: Condition & Level Status Interplay ---
    print("Generating Table 11: Condition & Level Status Interplay...")
    table11 = report_df.groupby(["condition", "obfuscation_tier", "status_label"]).size().unstack("status_label").fillna(0)
    table11 = table11.div(table11.sum(axis=1), axis=0) # Normalize to %
    table11 = table11.reset_index()
    table11["tier_rank"] = table11["obfuscation_tier"].map({t: i for i, t in enumerate(tier_order)})
    table11 = table11.sort_values(["condition", "tier_rank"]).drop(columns=["tier_rank"])

    # --- TABLE 12: Mean CoT Length by Model vs Level ---
    print("Generating Table 12: Mean CoT Length by Model vs Level...")
    table12 = report_df.groupby(["model", "obfuscation_tier"])["cot_token_count"].mean().unstack("obfuscation_tier")
    table12 = table12[[c for c in tier_order if c in table12.columns]]

    # --- TABLE 13: Mean CoT Length by Status Label ---
    print("Generating Table 13: Mean CoT Length by Status Label (Tokens)...")
    status_order = ["Correct", "Incorrect Logic", "Time Out", "Format Error"]
    table13 = report_df.groupby(["model", "status_label"])["cot_token_count"].mean().unstack("status_label").fillna(0)
    table13 = table13[[c for c in status_order if c in table13.columns]]

    # --- TABLE 14: Granular CoT: Level & Status Interplay ---
    print("Generating Table 14: Granular CoT: Level & Status Interplay (Tokens)...")
    table14_raw = report_df.groupby(["model", "obfuscation_tier", "status_label"])["cot_token_count"].mean().unstack(["obfuscation_tier", "status_label"]).fillna(0)
    selected_cols = []
    for t in tier_order:
        for s in ["Correct", "Incorrect Logic"]:
            if (t, s) in table14_raw.columns:
                selected_cols.append((t, s))
    table14 = table14_raw[selected_cols]
    table14.columns = [f"{t} ({s})" for t, s in table14.columns]
    
    # --- GENERATE PLOTS ---
    print("Generating Aggregated Visualizations...")
    fig_dir = generate_plots(report_df, out_dir, tier_order)
    
    # --- SAVE OUTPUTS ---
    csv_output = os.path.join(out_dir, "aggregate_performance.csv")
    full_df.to_csv(csv_output, index=False)
    print(f"Saved raw aggregate data to {csv_output}")
    
    md_output = os.path.join(out_dir, "aggregate_performance.md")
    with open(md_output, "w") as f:
        f.write("# Aggregate Performance Analysis\n\n")
        f.write("## Data Sources (tracker-aligned per experiment_tracker.json)\n\n")
        if dataset_choice == "humanexp_v2":
            f.write("full_human_experiment_v2.json experiments (100 tasks: 50 JS + 50 Python):\n\n")
        elif dataset_choice == "unified_50":
            f.write("tasks_unified_50.json experiments:\n\n")
        else:
            f.write("Humanexp experiments used for the humanexp report:\n\n")
        f.write("| Experiment folder | Model | Type | Size |\n")
        f.write("|------------------|-------|------|------|\n")
        for folder in folders_for_md:
            model, mtype, size = data_source_rows.get(folder, (folder, "?", "?"))
            f.write(f"| {folder} | {model} | {mtype} | {size} |\n")
        if dataset_choice == "humanexp":
            f.write("\nNote: `humanexp_qwen2.5-7b-instruct` uses Qwen2.5-7B-Instruct (Instruct), not Qwen2.5-Coder-7B.\n\n")
        elif dataset_choice == "humanexp_v2":
            f.write("\nDataset: `data/full_human_experiment_v2.json` (subset of v1: javascript_human_rich + python_survey).\n\n")
        f.write("## 1. Accuracy Trends\n")
        f.write("### 1.1 Accuracy by Model and Level\n")
        f.write("![Accuracy by Model](figures/aggregate/accuracy_by_model.png)\n\n")
        f.write("### 1.2 Accuracy by Language and Level\n")
        f.write("![Accuracy by Language](figures/aggregate/accuracy_by_language.png)\n\n")

        f.write("## 2. Model vs. Condition & Level (Accuracy %)\n")
        f.write(df_to_markdown(table1.map(format_percentage)) + "\n\n")
        
        f.write("## 3. Obfuscation Level vs. Accuracy (%)\n")
        f.write(df_to_markdown(table2.map(format_percentage)) + "\n\n")
        
        f.write("## 4. Language & Level Breakdown (%)\n")
        numeric_cols_t4 = table3.select_dtypes(include=[np.number]).columns
        table3_fmt = table3.copy()
        for col in numeric_cols_t4:
            table3_fmt[col] = table3_fmt[col].apply(format_percentage)
        f.write(df_to_markdown(table3_fmt, index=False) + "\n\n")

        f.write("## 5. Architecture Grouping Performance (%)\n")
        f.write(df_to_markdown(table4.map(format_percentage)) + "\n\n")

        f.write("## 6. Language Vulnerability (L0 -> L3 Drop)\n")
        f.write("> Measures the accuracy delta between Baseline (L0) and Combined (L3).\n\n")
        f.write(df_to_markdown(table5.map(format_percentage)) + "\n\n")

        f.write("## 7. Prompt Condition Lift (S2+ vs Baseline)\n")
        f.write("> Improvement in accuracy when moving from vanilla BASELINE to S2+ Tracing.\n\n")
        f.write(df_to_markdown(table6.map(format_percentage)) + "\n\n")

        f.write("## 8. Reasoning Effort & Efficiency\n")
        f.write("### 8.1 CoT Efficiency: Reasoning Cost per Correct Answer\n")
        f.write("> Fewer tokens per correct answer indicates higher reasoning efficiency.\n\n")
        f.write(df_to_markdown(table7.round(1)) + "\n\n")

        f.write("### 8.2 CoT Distribution: Correct vs. Incorrect Logic (by Model)\n")
        f.write("![CoT Dist by Model](figures/aggregate/cot_dist_by_model.png)\n\n")
        f.write("### 8.3 CoT Distribution: Correct vs. Incorrect Logic (by Level)\n")
        f.write("![CoT Dist by Level](figures/aggregate/cot_dist_by_level.png)\n\n")

        f.write("## 9. Error Mode In-Depth Breakdown\n")
        f.write("### 9.1 Breakdown by Model (%)\n")
        f.write(df_to_markdown(table8.map(format_percentage)) + "\n\n")
        f.write("### 9.2 Breakdown by Obfuscation Level (%)\n")
        f.write(df_to_markdown(table9.map(format_percentage)) + "\n\n")

        f.write("## 10. Interplay Analysis\n")
        f.write("### 10.1 Language & Model Interplay (Status %)\n")
        numeric_cols_t10 = table10.select_dtypes(include=[np.number]).columns
        table10_fmt = table10.copy()
        for col in numeric_cols_t10:
            table10_fmt[col] = table10_fmt[col].apply(format_percentage)
        f.write(df_to_markdown(table10_fmt, index=False) + "\n\n")

        f.write("### 10.2 Condition & Level Interplay (Status %)\n")
        numeric_cols_t11 = table11.select_dtypes(include=[np.number]).columns
        table11_fmt = table11.copy()
        for col in numeric_cols_t11:
            table11_fmt[col] = table11_fmt[col].apply(format_percentage)
        f.write(df_to_markdown(table11_fmt, index=False) + "\n\n")

        f.write("## 11. Mean CoT Length Tables\n")
        f.write("### 11.1 By Model vs Level (Tokens)\n")
        f.write(df_to_markdown(table12.round(1)) + "\n\n")
        f.write("### 11.2 By Status Type (Tokens)\n")
        f.write(df_to_markdown(table13.round(1)) + "\n\n")
        f.write("### 11.3 Granular CoT: Level vs Correctness (Tokens)\n")
        f.write("> Focus on Correct vs Incorrect Logic (excluding Time Outs / Format Errors to avoid inflation)\n\n")
        f.write(df_to_markdown(table14.round(1)) + "\n\n")
        
        f.write("## 12. Observations\n")
        n_folders = len(folders_for_md)
        f.write(f"- Data aggregated from {n_folders} experiment folders (tracker-aligned; see Data Sources above).\n")
        f.write("- Architecture groups: **Distill/Reasoning** (phi4, qwen3, smollm3, deepseek-r1-distill-qwen-7b), **Coder** (deepseek-coder-6.7b, codellama-7b), **Instruct** (qwen-7b, llama-3.1-8b-instruct).\n")
        f.write("- Statuses normalized: 'incorrect' -> Incorrect Logic, 'time' -> Time Out, 'format' -> Format Error.\n")
        f.write("- Visualizations created using Matplotlib/Seaborn and stored in `figures/aggregate/`.\n")

    print(f"Saved Markdown report to {md_output}")

if __name__ == "__main__":
    main()
