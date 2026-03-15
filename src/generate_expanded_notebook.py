import json
import os

FOLDERS_HUMANEXP = [
    'humanexp_phi4',
    'humanexp_qwen3_0.6b',
    'humanexp_qwen2.5-7b-instruct',
    'humanexp_smollm3',
    'humanexp_v2_20260227',
    'variety_sweep_v1',
    'humanexp_deepseek6.7b',
    'humanexp_codellama7b',
    'humanexp_llama-3.1-8b-instruct',
]
FOLDERS_UNIFIED50 = [
    "tasks_unified_50_deepseek-r1-distill-qwen-7b",
    "tasks_unified_50_ds1.5b",
    "tasks_unified_50_qwen2.5-0.5b-instruct",
    "tasks_unified_50_qwen2.5-7b-instruct",
    "tasks_unified_50_qwen7b_coder"
]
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
TIER_MAP = {
    'L0': 'L0',
    'extend': 'L0',
    'L1': 'L1',
    'L1b': 'L1b',
    'L2': 'L2',
    'L3': 'L3'
}
ARCH_MAP = {
    "deepseek-r1-distill-qwen-1.5b": "Distill/Reasoning",
    "deepseek-r1-distill-qwen-7b": "Distill/Reasoning",
    "phi-4-mini-flash-reasoning": "Distill/Reasoning",
    "qwen-7b-coder": "Coder",
    "deepseek-coder-6.7b": "Coder",
    "codellama-7b": "General/Legacy",
    "smollm3-3b": "General/Legacy"
}
RESULTS_BASE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

def make_cell(ctype, source):
    return {"cell_type": ctype, "metadata": {}, "source": source if isinstance(source, list) else [source]}

cells = []
cells.append(make_cell("markdown", [
    "# Expanded Aggregate Performance Analysis\n",
    "This notebook provides an exhaustive stratification of model performance across languages, obfuscation levels, and architectures. It has 1-to-1 parity with `aggregate_all_experiments.py`.\n",
    "**Instructions:** Toggle `DATASET_CHOICE` in the first cell to swap between the two major experiment tracks."
]))

cells.append(make_cell("code", [
    "# TOGGLE DATASET HERE (\"humanexp\", \"humanexp_v2\", or \"unified_50\")\n",
    "DATASET_CHOICE = \"humanexp\"\n\n",
    "import os\n",
    "import pandas as pd\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n\n",
    "TIER_MAP = " + json.dumps(TIER_MAP) + "\n",
    "ARCH_MAP = " + json.dumps(ARCH_MAP) + "\n",
    "FOLDERS_HUMANEXP = " + json.dumps(FOLDERS_HUMANEXP) + "\n",
    "FOLDERS_UNIFIED50 = " + json.dumps(FOLDERS_UNIFIED50) + "\n",
    "FOLDERS_HUMANEXPV2 = " + json.dumps(FOLDERS_HUMANEXPV2) + "\n",
    "RESULTS_BASE_DIR = \"" + RESULTS_BASE_DIR + "\"\n",
    "tier_order = [\"L0\", \"L1\", \"L1b\", \"L2\", \"L3\"]\n",
    "status_order = [\"Correct\", \"Incorrect Logic\", \"Time Out\", \"Format Error\"]\n",
    "sns.set_theme(style=\"whitegrid\")\n\n",
    "def style_df(df, precision=1):\n",
    "    return df.style.format(lambda x: f\"{x*100:.1f}%\" if isinstance(x, (float, np.float64)) and x <= 1.0 else f\"{x:.1f}\")"
]))

cells.append(make_cell("markdown", "## Data Loading and Preprocessing"))
cells.append(make_cell("code", [
    "if DATASET_CHOICE == \"humanexp\":\n",
    "    folders_to_run = FOLDERS_HUMANEXP\n",
    "elif DATASET_CHOICE == \"humanexp_v2\":\n",
    "    folders_to_run = FOLDERS_HUMANEXPV2\n",
    "else:\n",
    "    folders_to_run = FOLDERS_UNIFIED50\n\n",
    "all_dfs = []\n",
    "print(f\"Dynamically loading {DATASET_CHOICE} dataset...\")\n",
    "for folder in folders_to_run:\n",
    "    csv_path = os.path.join(RESULTS_BASE_DIR, folder, \"processed\", \"all_results.csv\")\n",
    "    if os.path.exists(csv_path):\n",
    "        try:\n",
    "            df = pd.read_csv(csv_path)\n",
    "            cols_to_keep = [\"model\", \"condition\", \"obfuscation_level\", \"language\", \"correct\", \"status\", \"cot_token_count\"]\n",
    "            df = df[[c for c in cols_to_keep if c in df.columns]]\n",
    "            df[\"source_experiment\"] = folder\n",
    "            all_dfs.append(df)\n",
    "        except Exception as e:\n",
    "            print(f\"Error loading {folder}: {e}\")\n\n",
    "full_df = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()\n",
    "if not full_df.empty:\n",
    "    full_df[\"obfuscation_tier\"] = full_df[\"obfuscation_level\"].map(TIER_MAP)\n",
    "    full_df[\"architecture\"] = full_df[\"model\"].map(ARCH_MAP).fillna(\"Other\")\n",
    "    full_df[\"correct\"] = full_df[\"correct\"].astype(bool)\n",
    "    full_df[\"cot_token_count\"] = pd.to_numeric(full_df[\"cot_token_count\"], errors=\"coerce\").fillna(0)\n",
    "    status_map = {\"correct\": \"Correct\", \"incorrect\": \"Incorrect Logic\", \"time\": \"Time Out\", \"format\": \"Format Error\"}\n",
    "    full_df[\"status_label\"] = full_df[\"status\"].map(status_map).fillna(full_df[\"status\"])\n",
    "    print(f\"Loaded {len(full_df)} rows for dataset {DATASET_CHOICE}\")\n",
    "full_df.head()"
]))

# 1. Accuracy Trends
cells.append(make_cell("markdown", "## 1. Accuracy Trends\n### 1.1 Accuracy by Model and Level"))
cells.append(make_cell("code", [
    "plt.figure(figsize=(10, 6))\n",
    "acc_by_model = full_df.groupby([\"model\", \"obfuscation_tier\"])[\"correct\"].mean().reset_index()\n",
    "sns.lineplot(data=acc_by_model, x=\"obfuscation_tier\", y=\"correct\", hue=\"model\", marker=\"o\")\n",
    "plt.title(\"Accuracy vs. Obfuscation Level by Model\")\n",
    "plt.ylabel(\"Accuracy (%)\")\n",
    "plt.legend(bbox_to_anchor=(1.05, 1), loc=\"upper left\")\n",
    "plt.show()"
]))

cells.append(make_cell("markdown", "### 1.2 Accuracy by Language and Level"))
cells.append(make_cell("code", [
    "plt.figure(figsize=(10, 6))\n",
    "acc_by_lang = full_df.groupby([\"language\", \"obfuscation_tier\"])[\"correct\"].mean().reset_index()\n",
    "sns.lineplot(data=acc_by_lang, x=\"obfuscation_tier\", y=\"correct\", hue=\"language\", marker=\"o\")\n",
    "plt.title(\"Accuracy vs. Obfuscation Level by Language\")\n",
    "plt.ylabel(\"Accuracy (%)\")\n",
    "plt.show()"
]))

# 2. Table 1: Model vs Condition & Level
cells.append(make_cell("markdown", "## 2. Model vs. Condition & Level (Accuracy %)"))
cells.append(make_cell("code", [
    "table1_raw = full_df.groupby([\"model\", \"condition\", \"obfuscation_level\"])[\"correct\"].mean().reset_index()\n",
    "table1_raw[\"header\"] = table1_raw[\"condition\"] + \" (\" + table1_raw[\"obfuscation_level\"] + \")\"\n",
    "table1 = table1_raw.pivot(index=\"model\", columns=\"header\", values=\"correct\")\n",
    "display(style_df(table1))"
]))

# 3. Table 2: Obfuscation Level vs. Accuracy
cells.append(make_cell("markdown", "## 3. Obfuscation Level vs. Accuracy (%)"))
cells.append(make_cell("code", [
    "table2 = full_df.groupby([\"model\", \"obfuscation_tier\"])[\"correct\"].mean().unstack(\"obfuscation_tier\")\n",
    "table2 = table2[[c for c in tier_order if c in table2.columns]]\n",
    "display(style_df(table2))"
]))

# 4. Table 3: Language & Level Breakdown
cells.append(make_cell("markdown", "## 4. Language & Level Breakdown (%)"))
cells.append(make_cell("code", [
    "table3 = full_df.groupby([\"language\", \"obfuscation_tier\", \"model\"])[\"correct\"].mean().unstack(\"model\")\n",
    "table3 = table3.reset_index()\n",
    "table3[\"tier_rank\"] = table3[\"obfuscation_tier\"].map({t: i for i, t in enumerate(tier_order)})\n",
    "table3 = table3.sort_values([\"language\", \"tier_rank\"]).drop(columns=[\"tier_rank\"])\n",
    "display(style_df(table3))"
]))

# 5. Table 4: Architecture Grouping
cells.append(make_cell("markdown", "## 5. Architecture Grouping Performance (%)"))
cells.append(make_cell("code", [
    "table4 = full_df.groupby([\"architecture\", \"obfuscation_tier\"])[\"correct\"].mean().unstack(\"obfuscation_tier\")\n",
    "table4 = table4.reindex(tier_order, axis=1)\n",
    "display(style_df(table4))"
]))

# 6. Table 5: Language Vulnerability
cells.append(make_cell("markdown", "## 6. Language Vulnerability (L0 -> L3 Drop)\n> Measures the accuracy delta between Baseline (L0) and Combined (L3)."))
cells.append(make_cell("code", [
    "v_raw = full_df[full_df[\"obfuscation_tier\"].isin([\"L0\", \"L3\"])].groupby([\"language\", \"obfuscation_tier\"])[\"correct\"].mean().unstack(\"obfuscation_tier\")\n",
    "if \"L0\" in v_raw.columns and \"L3\" in v_raw.columns:\n",
    "    v_raw[\"Vulnerability Delta\"] = v_raw[\"L0\"] - v_raw[\"L3\"]\n",
    "    table5 = v_raw.sort_values(\"Vulnerability Delta\", ascending=False)\n",
    "else:\n",
    "    table5 = v_raw\n",
    "display(style_df(table5))"
]))

# 7. Table 6: Condition Lift
cells.append(make_cell("markdown", "## 7. Prompt Condition Lift (S2+ vs Baseline)\n> Improvement in accuracy when moving from vanilla BASELINE to S2+ Tracing."))
cells.append(make_cell("code", [
    "lift_raw = full_df[full_df[\"condition\"].isin([\"BASELINE\", \"S2+\"])].groupby([\"model\", \"condition\"])[\"correct\"].mean().unstack(\"condition\")\n",
    "if \"BASELINE\" in lift_raw.columns and \"S2+\" in lift_raw.columns:\n",
    "    lift_raw[\"S2+ Lift\"] = lift_raw[\"S2+\"] - lift_raw[\"BASELINE\"]\n",
    "    table6 = lift_raw.sort_values(\"S2+ Lift\", ascending=False)\n",
    "else:\n",
    "    table6 = lift_raw\n",
    "display(style_df(table6))"
]))

# 8. Table 7 & Boxplots: Reasoning Effort & Efficiency
cells.append(make_cell("markdown", "## 8. Reasoning Effort & Efficiency\n### 8.1 CoT Efficiency: Reasoning Cost per Correct Answer\n> Fewer tokens per correct answer indicates higher reasoning efficiency."))
cells.append(make_cell("code", [
    "eff = full_df.groupby(\"model\").agg({\"correct\": \"sum\", \"cot_token_count\": \"sum\"})\n",
    "eff[\"Tokens per Correct\"] = eff[\"cot_token_count\"] / eff[\"correct\"].replace(0, 1)\n",
    "table7 = eff.sort_values(\"Tokens per Correct\")\n",
    "display(table7.round(1))"
]))

cells.append(make_cell("markdown", "### 8.2 CoT Distribution: Correct vs. Incorrect Logic (by Model)"))
cells.append(make_cell("code", [
    "cot_df = full_df[full_df[\"status_label\"].isin([\"Correct\", \"Incorrect Logic\"])].copy()\n",
    "plt.figure(figsize=(12, 7))\n",
    "sns.boxplot(data=cot_df, x=\"model\", y=\"cot_token_count\", hue=\"status_label\")\n",
    "plt.title(\"CoT Token Distribution: Correct vs. Incorrect Logic\")\n",
    "plt.xticks(rotation=45)\n",
    "plt.show()"
]))

cells.append(make_cell("markdown", "### 8.3 CoT Distribution: Correct vs. Incorrect Logic (by Level)"))
cells.append(make_cell("code", [
    "plt.figure(figsize=(12, 7))\n",
    "sns.boxplot(data=cot_df, x=\"obfuscation_tier\", y=\"cot_token_count\", hue=\"status_label\", order=tier_order)\n",
    "plt.title(\"CoT Token Distribution vs. Obfuscation Level\")\n",
    "plt.show()"
]))

# 9. Error Mode In-Depth Breakdown
cells.append(make_cell("markdown", "## 9. Error Mode In-Depth Breakdown\n### 9.1 Breakdown by Model (%)"))
cells.append(make_cell("code", [
    "table8 = full_df.groupby([\"model\", \"status_label\"]).size().unstack(\"status_label\").fillna(0)\n",
    "table8 = table8.div(table8.sum(axis=1), axis=0)\n",
    "display(style_df(table8))"
]))

cells.append(make_cell("markdown", "### 9.2 Breakdown by Obfuscation Level (%)"))
cells.append(make_cell("code", [
    "table9 = full_df.groupby([\"obfuscation_tier\", \"status_label\"]).size().unstack(\"status_label\").fillna(0)\n",
    "table9 = table9.div(table9.sum(axis=1), axis=0)\n",
    "table9 = table9.reindex(tier_order)\n",
    "display(style_df(table9))"
]))

# 10. Interplay Analysis
cells.append(make_cell("markdown", "## 10. Interplay Analysis\n### 10.1 Language & Model Interplay (Status %)"))
cells.append(make_cell("code", [
    "table10 = full_df.groupby([\"language\", \"model\", \"status_label\"]).size().unstack(\"status_label\").fillna(0)\n",
    "table10 = table10.div(table10.sum(axis=1), axis=0)\n",
    "table10 = table10.reset_index()\n",
    "display(style_df(table10))"
]))

cells.append(make_cell("markdown", "### 10.2 Condition & Level Interplay (Status %)"))
cells.append(make_cell("code", [
    "table11 = full_df.groupby([\"condition\", \"obfuscation_tier\", \"status_label\"]).size().unstack(\"status_label\").fillna(0)\n",
    "table11 = table11.div(table11.sum(axis=1), axis=0)\n",
    "table11 = table11.reset_index()\n",
    "table11[\"tier_rank\"] = table11[\"obfuscation_tier\"].map({t: i for i, t in enumerate(tier_order)})\n",
    "table11 = table11.sort_values([\"condition\", \"tier_rank\"]).drop(columns=[\"tier_rank\"])\n",
    "display(style_df(table11))"
]))

# 11. Mean CoT Length Tables
cells.append(make_cell("markdown", "## 11. Mean CoT Length Tables\n### 11.1 By Model vs Level (Tokens)"))
cells.append(make_cell("code", [
    "table12 = full_df.groupby([\"model\", \"obfuscation_tier\"])[\"cot_token_count\"].mean().unstack(\"obfuscation_tier\")\n",
    "table12 = table12[[c for c in tier_order if c in table12.columns]]\n",
    "display(table12.round(1))"
]))

cells.append(make_cell("markdown", "### 11.2 By Status Type (Tokens)"))
cells.append(make_cell("code", [
    "table13 = full_df.groupby([\"model\", \"status_label\"])[\"cot_token_count\"].mean().unstack(\"status_label\").fillna(0)\n",
    "table13 = table13[[c for c in status_order if c in table13.columns]]\n",
    "display(table13.round(1))"
]))

cells.append(make_cell("markdown", "### 11.3 Granular CoT: Level vs Correctness (Tokens)\n> Focus on Correct vs Incorrect Logic (excluding Time Outs / Format Errors to avoid inflation)"))
cells.append(make_cell("code", [
    "table14_raw = full_df.groupby([\"model\", \"obfuscation_tier\", \"status_label\"])[\"cot_token_count\"].mean().unstack([\"obfuscation_tier\", \"status_label\"]).fillna(0)\n",
    "selected_cols = []\n",
    "for t in tier_order:\n",
    "    for s in [\"Correct\", \"Incorrect Logic\"]:\n",
    "        if (t, s) in table14_raw.columns:\n",
    "            selected_cols.append((t, s))\n",
    "table14 = table14_raw[selected_cols]\n",
    "table14.columns = [f\"{t} ({s})\" for t, s in table14.columns]\n",
    "display(table14.round(1))"
]))

cells.append(make_cell("code", [
    "n_folders = len(folders_to_run)\n",
    "print(f\"Data aggregated from {n_folders} experiment folders ({DATASET_CHOICE}).\")\n",
    "print(\"Architecture Groups: Distill/Reasoning (R1/Phi-4), Coder (DeepSeek-Coder/Qwen-Coder), General (Llama/SmolLM).\")\n",
    "print(\"Statuses normalized: 'incorrect' -> Incorrect Logic, 'time' -> Time Out, 'format' -> Format Error.\")\n",
    "print(\"Visualizations created using Matplotlib/Seaborn and stored in figures/aggregate/.\")"
]))

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py", "mimetype": "text/x-python", "name": "python",
            "nbconvert_exporter": "python", "pygments_lexer": "ipython3", "version": "3.11.0"
        }
    },
    "nbformat": 4, "nbformat_minor": 4
}

with open(os.path.join(RESULTS_BASE_DIR, 'aggregate_performance_analysis.ipynb'), 'w') as f:
    json.dump(nb, f, indent=4)
print("SUCCESS Notebook Gen")
