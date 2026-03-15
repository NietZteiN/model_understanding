import os
import json
import argparse
import torch
import numpy as np
from typing import List, Dict, Any

from src import config
from src.data_loader import load_dataset
from src.inference import load_model, score_sequence, get_token_char_bounds
from src.aoc import compute_aoc_metrics
from src.metrics import metrics_to_dict

def parse_args():
    parser = argparse.ArgumentParser(description="Run AOC bulk discovery and analysis.")
    parser.add_argument("--dataset", type=str, default="humaneval_js", 
                        choices=["humaneval_js", "humaneval_python", "cruxeval_python"],
                        help="Dataset source to analyze (if not using --file).")
    parser.add_argument("--level", type=str, default="L1", 
                        choices=["L0", "L1", "L1b", "L2", "L3"],
                        help="Obfuscation level (if not using --file).")
    parser.add_argument("--file", type=str, default=None,
                        help="Direct path to a JSON dataset file (e.g. data/full_human_experiment_v2.json)")
    parser.add_argument("--model", type=str, default="qwen-7b",
                        help="Model name from config.MODELS.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of tasks to process.")
    parser.add_argument("--output_name", type=str, default=None,
                        help="Custom name for the output JSON file.")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 1. Load context
    print(f"Loading model: {args.model}")
    model, tokenizer = load_model(args.model)
    
    # 2. Load dataset
    if args.file:
        print(f"Loading dataset from file: {args.file}")
        with open(args.file, "r") as f:
            tasks = json.load(f)
    else:
        print(f"Loading dataset: {args.dataset} (Level: {args.level})")
        tasks = load_dataset(args.dataset, args.level)
        
    if args.limit:
        tasks = tasks[:args.limit]
    
    results = []
    
    # 3. Process tasks
    for i, task in enumerate(tasks):
        task_id = task["task_id"]
        code = task["code"]
        language = task["language"]
        
        print(f"[{i+1}/{len(tasks)}] Analyzing {task_id}...")
        
        try:
            # Score sequence (forward pass)
            tokens = score_sequence(model, tokenizer, code)
            token_char_bounds = get_token_char_bounds(tokenizer, code)

            # Compute AOC metrics (4-step algorithm)
            aoc_metrics = compute_aoc_metrics(code, language, tokens)
            
            # Record result
            res = {
                "task_id": task_id,
                "dataset": args.dataset,
                "level": task.get("obfuscation_level", args.level),
                "language": language,
                "sequence_avg_ppl": aoc_metrics.sequence_avg_ppl,
                "sequence_pr_norm": aoc_metrics.sequence_pr_norm,
                "regions_found": len(aoc_metrics.regions),
                "tokens": [{"text": t.text, "ppl": t.ppl} for t in tokens],
                "regions": [
                    {
                        "text": r.text,
                        "ast_type": r.ast_type,
                        "avg_ppl": r.avg_ppl,
                        "max_ppl": r.max_ppl,
                        "char_span": [r.start_char_idx, r.end_char_idx]
                    } for r in aoc_metrics.regions
                ]
            }
            if token_char_bounds is not None and len(token_char_bounds) == len(tokens):
                res["token_char_bounds"] = token_char_bounds
            results.append(res)
            
        except Exception as e:
            print(f"Error analyzing {task_id}: {e}")
            continue

    # 4. Save results
    output_dir = os.path.join(config.RESULTS_DIR, "aoc_bulk")
    os.makedirs(output_dir, exist_ok=True)
    
    output_name = args.output_name or f"aoc_bulk_{args.dataset}_{args.level}_{args.model}.json"
    output_path = os.path.join(output_dir, output_name)
    
    output_data = {
        "metadata": vars(args),
        "results": results
    }
    
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)
    
    print(f"Analysis complete. Results saved to {output_path}")
    print(f"Summary: Found {sum(r['regions_found'] for r in results)} total AOC regions across {len(results)} tasks.")

if __name__ == "__main__":
    main()
