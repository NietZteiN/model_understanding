import os
import json
import torch
import glob
import pandas as pd
from typing import List, Dict, Any

from src import config
from src.inference import load_model, score_sequence
from src.aoc import get_character_bounds
from src.aoc_visualization import (
    generate_perplexity_heatmap, 
    plot_perplexity_comparison,
    plot_perplexity_violin
)

def line_col_to_char_idx(code: str, line: int, col: int) -> int:
    """Convert 1-indexed line and 0-indexed column to flat char index."""
    lines = code.split('\n')
    char_count = 0
    for i in range(line - 1):
        char_count += len(lines[i]) + 1 # +1 for newline
    return char_count + col

def analyze_annotation_file(model, tokenizer, filepath: str):
    """Analyze a single annotation JSON file."""
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    task_id = data["snippet_id"]
    code = data["code"]
    language = data["language"]
    level = data["obfuscation_level"]
    
    print(f"Analyzing {task_id} ({level})...")
    
    # 1. Score the sequence
    tokens = score_sequence(model, tokenizer, code)
    
    # 2. Score the L0 sequence (if available) for comparison
    # e.g. "JavaScript_136_L1.json" -> "JavaScript_136_L0.json"
    basename = os.path.basename(filepath)
    parts = basename.split('_')
    l0_basename = "_".join(parts[:-1]) + "_L0.json"
    l0_path = os.path.join(os.path.dirname(filepath), l0_basename)
    
    l0_tokens = []
    if os.path.exists(l0_path):
        with open(l0_path, 'r') as f0:
            l0_data = json.load(f0)
            l0_code = l0_data["code"]
            l0_tokens = score_sequence(model, tokenizer, l0_code)

    # 3. Extract metrics for each annotation
    annotated_results = []
    
    # We need a way to map char spans to tokens for specific PPL calculation
    # Let's map each token to its char span once
    token_spans = []
    char_pos = 0
    for t in tokens:
        t_text = t.text.replace(' ', ' ').replace('Ġ', ' ')
        idx = code.find(t_text.strip(), char_pos)
        if idx == -1: idx = char_pos
        start = idx
        end = idx + len(t_text.strip())
        token_spans.append((start, end))
        char_pos = end

    for ann in data.get("annotations", []):
        span = ann["span"]
        start_char = line_col_to_char_idx(code, span["start_line"], span["start_col"])
        end_char = line_col_to_char_idx(code, span["end_line"], span["end_col"])
        
        # Find tokens that overlap this char span
        overlapping_tokens = []
        for i, (ts_start, ts_end) in enumerate(token_spans):
            # Intersection test: max(start) < min(end)
            if max(start_char, ts_start) < min(end_char, ts_end):
                overlapping_tokens.append(tokens[i])
        
        if overlapping_tokens:
            ppls = [t.ppl for t in overlapping_tokens]
            avg_ppl = sum(ppls) / len(ppls)
            max_ppl = max(ppls)
            
            annotated_results.append({
                "label": ann["label"],
                "category": ann["category"],
                "avg_ppl": avg_ppl,
                "max_ppl": max_ppl,
                "token_count": len(overlapping_tokens)
            })

    # 4. Generate visualizations for this specific task
    vis_dir = os.path.join(config.RESULTS_DIR, "aoc_manual", task_id.replace("/", "_"))
    os.makedirs(vis_dir, exist_ok=True)
    
    # Heatmap
    generate_perplexity_heatmap(code, tokens, os.path.join(vis_dir, f"heatmap_{level}.html"))
    
    # Line Comparison vs L0
    if l0_tokens:
        plot_perplexity_comparison(
            l0_tokens, tokens, 
            "L0", level, 
            os.path.join(vis_dir, f"comparison_{level}_vs_L0.png")
        )
    
    return {
        "task_id": task_id,
        "level": level,
        "language": language,
        "overall_avg_ppl": sum(t.ppl for t in tokens) / len(tokens) if tokens else 0,
        "annotations": annotated_results,
        "tokens": tokens 
    }

def main():
    model_name = "qwen-7b" # Consistent with bulk discovery
    model, tokenizer = load_model(model_name)
    
    all_task_stats = []
    
    # Process both JS and Python annotations
    base_ann_dir = os.path.dirname(os.path.abspath(__file__))
    ann_files = glob.glob(os.path.join(base_ann_dir, "*", "*.json"))
    
    # Exclude L0 and linkage files
    target_files = [f for f in ann_files if "_L0" not in f and "linkage" not in f]
    
    for f in target_files:
        try:
            res = analyze_annotation_file(model, tokenizer, f)
            all_task_stats.append(res)
        except Exception as e:
            print(f"Error processing {f}: {e}")

    # 4. Save aggregate statistics
    agg_results = []
    all_regions_ppl = []
    all_ambient_ppl = []
    
    for task in all_task_stats:
        for ann in task["annotations"]:
            agg_results.append({
                "task_id": task["task_id"],
                "level": task["level"],
                "label": ann["label"],
                "category": ann["category"],
                "avg_ppl": ann["avg_ppl"],
                "max_ppl": ann["max_ppl"]
            })
            all_regions_ppl.append(ann["avg_ppl"])
        
        # Sample ambient ppl (non-annotated)
        # This is complex to do perfectly, so let's just use a simple list of all tokens for violin comparison
        all_ambient_ppl.extend([t.ppl for t in task["tokens"]])

    df = pd.DataFrame(agg_results)
    output_csv = os.path.join(config.RESULTS_DIR, "aoc_manual", "manual_annotation_stats.csv")
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"\nFinal aggregate stats saved to {output_csv}")
    
    # 5. Global Visualizations
    # (Simplified violin plot for regions vs ambient)
    import matplotlib.pyplot as plt
    import seaborn as sns
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=[all_ambient_ppl, all_regions_ppl], palette="Set2")
    plt.xticks([0, 1], ["Ambient (All Tokens)", "In Manual AOC (Atoms)"])
    plt.yscale('log')
    plt.ylabel("Perplexity")
    plt.title("Perplexity Distribution: Handcrafted Atoms vs Ambient Code")
    plt.savefig(os.path.join(config.RESULTS_DIR, "aoc_manual", "global_perplexity_box.png"))
    
    # Confusion by Label
    plt.figure(figsize=(12, 8))
    sns.barplot(data=df, x="avg_ppl", y="label", hue="label", palette="viridis")
    plt.xscale('log')
    plt.title("Confusion Amplitude by Human Label")
    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, "aoc_manual", "confusion_by_label.png"))

if __name__ == "__main__":
    main()
