import json
import os
import glob
import argparse
import textwrap
from typing import List, Dict

# Import XML extraction utilities
try:
    from src.utils import extract_final_answer, extract_memorized_key
except ImportError:
    # Fallback: inline minimal extraction if running standalone
    import re as _re
    def extract_final_answer(text):
        m = _re.search(r'<final_answer>(.*?)</final_answer>', text, _re.DOTALL)
        return m.group(1).strip() if m else text.strip()
    def extract_memorized_key(text):
        m = _re.search(r'<memorized_key>(.*?)</memorized_key>', text, _re.DOTALL)
        return m.group(1).strip() if m else ""

# Try to import config, but provide fallbacks if running as a standalone script
try:
    from src import config as config
except ImportError:
    # Fallback paths relative to project root
    class config:
        DATA_DIR = "data"
        @staticmethod
        def get_experiment_dirs(name):
            return {
                "raw": os.path.join("results", name, "raw"),
                "processed": os.path.join("results", name, "processed")
            }

import re

def improved_wrap(text, width=100, placeholder="(No content)"):
    """
    Wrap text while preserving paragraphs but removing excessive whitespace.
    """
    if not text or not text.strip():
        return [placeholder]
    
    # Normalize excessive newlines (e.g. \n\n\n -> \n\n)
    text = re.sub(r'\n{3,}', '\n\n', text.strip())
    
    lines = []
    # Split by paragraph (double newline) to preserve logical breaks
    paragraphs = text.split('\n\n')
    
    for i, para in enumerate(paragraphs):
        for line in para.splitlines():
            if not line.strip(): 
                continue
            wrapped = textwrap.wrap(line, width=width, break_long_words=False, replace_whitespace=False)
            lines.extend(wrapped)
        
        if i < len(paragraphs) - 1:
            lines.append("")
            
    return lines

def generate_verification_json(experiment_name: str, output_file: str = None):
    # ... (existing setup code is fine, skipping to loop) ...
    # We need to include the function definition change, so we'll just replace the relevant parts.
    # Actually, replace_file_content is better with smaller chunks. 
    # Let me cancel this and do two chunks: one for the function, one for the usage.
    pass

def generate_verification_json(experiment_name: str, dataset_file: str = None, output_file: str = None):
    """
    Generate a JSON file for manual verification of experiment results.
    """
    dirs = config.get_experiment_dirs(experiment_name)
    raw_dir = dirs["raw"]
    
    if not os.path.exists(raw_dir):
        print(f"Error: Raw results directory not found: {raw_dir}")
        return

    # Load tasks dataset to get gold answers
    tasks_dataset = {} # Key: (task_id, level)
    tasks_file = dataset_file if dataset_file else os.path.join(config.DATA_DIR, "smoke_test_tasks.json")
    if os.path.exists(tasks_file):
        try:
            with open(tasks_file, "r") as f:
                tasks_data = json.load(f)
                for task in tasks_data:
                    key = (task["task_id"], task["obfuscation_level"])
                    tasks_dataset[key] = str(task.get("expected_output", "N/A"))
            print(f"Loaded {len(tasks_dataset)} gold answers from {tasks_file}")
        except Exception as e:
            print(f"Warning: Could not load tasks dataset: {e}")

    if output_file is None:
        # Default: results/<experiment>/verification.json
        # Check if the directory exists first to be safe
        exp_dir = os.path.dirname(raw_dir) # results/<experiment>
        output_file = os.path.join(exp_dir, "verification.json")

    existing_labels = {}
    if os.path.exists(output_file):
        try:
            with open(output_file, "r") as f:
                data = json.load(f)
                existing_labels = {item["id"]: item for item in data if "id" in item}
            print(f"Preserving {len(existing_labels)} existing overrides.")
        except Exception as e:
            print(f"Warning: Could not load existing verification file: {e}")

    verification_data = []
    json_files = glob.glob(os.path.join(raw_dir, "**", "*.json"), recursive=True)
    total_files = len(json_files)
    print(f"Found {total_files} result files to process.")

    for i, filepath in enumerate(sorted(json_files)):
        if i % 100 == 0:
            print(f"Processing {i}/{total_files}...", end='\r', flush=True)
        try:
            with open(filepath, "r") as f:
                data = json.load(f)
            
            result_task_id = data.get("task_id", "unknown")
            level = data.get("obfuscation_level", "unknown")
            condition = data.get("condition", "unknown")
            model = data.get("model", "unknown")
            
            # Sanitize result_task_id for the run_id (replace / with _)
            clean_task_id = result_task_id.replace("/", "_")
            run_id = f"{model}_{clean_task_id}"
            if level not in clean_task_id:
                run_id += f"_{level}"
            if condition not in clean_task_id:
                run_id += f"_{condition}"

            gold_answer = "N/A"
            # Strategy 1: exact match
            if (result_task_id, level) in tasks_dataset:
                gold_answer = tasks_dataset[(result_task_id, level)]
            else:
                # Strategy 2: prefix match
                for (tid, tlevel), val in tasks_dataset.items():
                    if tlevel == level and result_task_id.startswith(tid):
                        gold_answer = val
                        break
            
            if gold_answer == "N/A":
                 # Strategy 3: alt separators
                 alt_tid = result_task_id.replace("_", "/")
                 for (tid, tlevel), val in tasks_dataset.items():
                    if tlevel == level and (alt_tid.startswith(tid) or tid.startswith(alt_tid)):
                        gold_answer = val
                        break

            # 1. Detect System Status
            system_correct_bool = data.get("correct", False)
            raw_answer = data.get("answer_text", "") or ""
            has_final_answer = "<final_answer>" in raw_answer
            
            # Auto-detect token-limit timeout
            cot_tokens = data.get("cot", {}).get("cot_token_count", 0)
            token_limit = data.get("cot", {}).get("max_new_tokens", getattr(config, "MAX_TOKENS", 2048))
            token_limit_reached = cot_tokens >= token_limit

            if system_correct_bool:
                current_status = "correct"
            elif token_limit_reached and not has_final_answer:
                current_status = "time"
            elif not has_final_answer:
                current_status = "format"
            else:
                current_status = "incorrect"
            
            # 2. Extract Answers
            extracted_answer = data.get("extracted_final_answer", "")
            if not extracted_answer:
                extracted_answer = extract_final_answer(raw_answer) if raw_answer else ""

            # 3. Handle Manual Overrides (preserving existing work if available)
            existing_entry = existing_labels.get(run_id, {})
            manual_final_answer = existing_entry.get("manual_final_answer", extracted_answer)
            
            # Priority for MANUAL_STATUS_OVERRIDE:
            # 1. Existing MANUAL_STATUS_OVERRIDE
            # 2. Existing MANUAL_CORRECT_OVERRIDE (converted to status)
            # 3. Newly detected current_status
            manual_override = existing_entry.get("MANUAL_STATUS_OVERRIDE")
            if manual_override is None:
                legacy_correct = existing_entry.get("MANUAL_CORRECT_OVERRIDE")
                if legacy_correct is not None:
                    manual_override = "correct" if legacy_correct else "incorrect"
                else:
                    manual_override = current_status

            # Extract memorized key for WM_TAX condition
            extracted_mem_key = data.get("extracted_memorized_key", "")
            if not extracted_mem_key and condition == "WM_TAX":
                extracted_mem_key = extract_memorized_key(raw_answer) if raw_answer else ""
            
            entry = {
                "id": run_id,
                "model": model,
                "level": level,
                "condition": condition,
                "task_id": result_task_id,
                "gold_answer": gold_answer,
                "extracted_answer": extracted_answer or "(No extracted answer)",
                "manual_final_answer": manual_final_answer,
                "current_system_marked_status": current_status,
                "MANUAL_STATUS_OVERRIDE": manual_override,
                "model_raw_output": improved_wrap(data.get("cot_text", ""), width=100, placeholder="(No reasoning trace produced by model)"),
                "prompt_text": data.get("prompt_text", ""),
                "pass1_prompt_text": data.get("pass1_prompt_text", ""),
                "pass1_answer": data.get("pass1_answer", ""),
                # Add stats for report
                "cot_token_count": cot_tokens,
                "answer_token_count": data.get("cot", {}).get("answer_token_count", len(extracted_answer.split()) if extracted_answer else 0),
                "generation_time_ms": data.get("cot", {}).get("generation_time_ms", "N/A"),
                "token_limit_reached": token_limit_reached,
                "token_limit": token_limit
            }
            # Add memorized key field for WM_TAX condition
            if condition == "WM_TAX" and extracted_mem_key:
                entry["extracted_memorized_key"] = extracted_mem_key
            verification_data.append(entry)
        except Exception as e:
            print(f"Warning: Could not process {filepath}: {e}")

    if not verification_data:
        print("No results found to generate verification JSON.")
        return

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(verification_data, f, indent=2)

    print(f"Generated verification JSON with {len(verification_data)} entries at: {output_file}")
    print("Workflow: Open this file, update 'MANUAL_STATUS_OVERRIDE' as needed, then run aggregation.")
    print("Valid status overrides: 'correct', 'incorrect', 'time' (out of tokens), 'format' (formatting error).")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate verification JSON from results")
    parser.add_argument("--experiment", required=True, help="Experiment name")
    parser.add_argument("--dataset", help="Optional path to dataset file to load gold answers")
    parser.add_argument("--output", help="Output JSON path (default: data/verification_<experiment>.json)")
    
    args = parser.parse_args()
    generate_verification_json(args.experiment, args.dataset, args.output)
