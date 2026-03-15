import json
import os

INPUT_FILE = "data/full_human_experiment.json"
OUTPUT_FILE = "data/human_smoke_test.json"

def main():
    if not os.path.exists(INPUT_FILE):
        print(f"Error: Could not find {INPUT_FILE}")
        return

    with open(INPUT_FILE, "r") as f:
        data = json.load(f)

    # Get unique tasks
    task_keys = list(set([item["task_id"] for item in data]))
    
    # Take first 1 task (5 items for 5 levels)
    target_tasks = task_keys[:1]
    
    sample = [item for item in data if item["task_id"] in target_tasks]
    
    with open(OUTPUT_FILE, "w") as out:
        json.dump(sample, out, indent=2)
        
    print(f"Successfully extracted {len(sample)} items for tasks {target_tasks} to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
