#!/usr/bin/env python3
"""
Interactive script to manually verify experiment results in verification.json.

Usage:
    python3 scripts/interactive_verification_20260218.py --experiment <experiment_name>
"""

import argparse
import json
import os
import sys

def load_verification_data(json_path):
    if not os.path.exists(json_path):
        print(f"Error: File not found: {json_path}")
        return None
    try:
        with open(json_path, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading JSON: {e}")
        return None

def save_verification_data(json_path, data):
    try:
        with open(json_path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"Saved progress to {json_path}")
    except Exception as e:
        print(f"Error saving JSON: {e}")

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def main():
    parser = argparse.ArgumentParser(description="Interactive verification of experiment results")
    parser.add_argument("--experiment", required=True, help="Experiment name")
    parser.add_argument("--filter-wrong", action="store_true", help="Only show items currently marked/system-marked as wrong")
    
    args = parser.parse_args()
    
    # Construct path
    # Check if experiment is a full path or just a name
    if os.path.sep in args.experiment:
        experiment_path = args.experiment
    else:
        experiment_path = os.path.join("results", args.experiment)
        
    json_path = os.path.join(experiment_path, "verification.json")
    
    data = load_verification_data(json_path)
    if data is None:
        return

    print(f"Loaded {len(data)} items from {json_path}")
    
    count = 0
    modified = False
    
    # Iterate
    for i, entry in enumerate(data):
        # Filtering logic
        is_marked_correct = entry.get("MANUAL_CORRECT_OVERRIDE")
        if is_marked_correct is None:
            is_marked_correct = entry.get("current_system_marked_correct", False)
            
        if args.filter_wrong and is_marked_correct:
            continue

        clear_screen()
        print(f"Item {i+1}/{len(data)}")
        print("="*80)
        print(f"ID: {entry.get('id')}")
        print(f"Task: {entry.get('task_id')} | Level: {entry.get('level')} | Condition: {entry.get('condition')}")
        print(f"Model: {entry.get('model')}")
        print("-" * 80)
        
        print(f"Gold Answer: {entry.get('gold_answer')}")
        extracted = entry.get('extracted_answer')
        if isinstance(extracted, list):
            extracted = "\n".join(extracted)
        print(f"Extracted Answer: {extracted}")
        
        status = "CORRECT" if is_marked_correct else "WRONG"
        print(f"Current Status: {status}")
        print("-" * 80)
        
        print("Trace (Truncated):")
        trace = entry.get('model_raw_output', [])
        if isinstance(trace, list):
            trace_text = "\n".join(trace)
        else:
            trace_text = str(trace)
            
        # Show last 20 lines or so if long, or first few? 
        # Usually end is more relevant for answer extraction, but context is at start.
        # Let's show head and tail.
        lines = trace_text.split('\n')
        if len(lines) > 30:
            print("\n".join(lines[:15]))
            print("\n... [snip] ...\n")
            print("\n".join(lines[-15:]))
        else:
            print(trace_text)
            
        print("="*80)
        
        while True:
            choice = input("Action [c=correct, w=wrong, s=skip, q=quit, v=view full trace]: ").lower().strip()
            
            if choice == 'c':
                entry['MANUAL_CORRECT_OVERRIDE'] = True
                modified = True
                break
            elif choice == 'w':
                entry['MANUAL_CORRECT_OVERRIDE'] = False
                modified = True
                break
            elif choice == 's':
                break
            elif choice == 'v':
                print("\nFull Trace:")
                print(trace_text)
                print("-" * 80)
            elif choice == 'q':
                if modified:
                    save = input("Save changes before quitting? [y/n]: ").lower().strip()
                    if save == 'y':
                        save_verification_data(json_path, data)
                op = "Saved" if (modified and save=='y') else "Exited without saving"
                print(op)
                return
    
    if modified:
        save_verification_data(json_path, data)
        print("All items reviewed. Saved changes.")
    else:
        print("No changes made.")

if __name__ == "__main__":
    main()
