import json
import os
import argparse

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "full_human_experiment_v2.json")

def generate_skeletons(snippet_id):
    """Generates L0, L1, L1b, L2, L3 skeleton files for a snippet."""
    print(f"Generating skeletons for {snippet_id}...")
    
    with open(DATA_PATH, 'r') as f:
        data = json.load(f)
        
    found_levels = [item for item in data if item['task_id'] == snippet_id]
    
    if not found_levels:
        print(f"Error: Snippet ID '{snippet_id}' not found in dataset.")
        return

    lang = found_levels[0]['language'].lower()
    os.makedirs(lang, exist_ok=True)
    
    for item in found_levels:
        level = item['obfuscation_level']
        filename = f"{lang}/{snippet_id.replace('/', '_')}_{level}.json"
        
        # Check if file already exists to avoid overwriting work
        if os.path.exists(filename):
            print(f"Skipping {filename} (already exists)")
            continue
            
        skeleton = {
            "snippet_id": snippet_id,
            "language": lang,
            "obfuscation_level": level,
            "base_level": "L0",
            "code": item['code'],
            "stable_units": [],
            "annotations": []
        }
        
        with open(filename, 'w') as f_out:
            json.dump(skeleton, f_out, indent=2)
        print(f"Created {filename}")

def main():
    parser = argparse.ArgumentParser(description="Generate skeleton annotation files for a snippet.")
    parser.add_argument("snippet_id", nargs="?", help="The ID of the snippet (e.g., 'JavaScript/63' or 'Python/101')")
    parser.add_argument("--all", action="store_true", help="Generate skeletons for all snippets in the dataset")
    
    args = parser.parse_args()
    
    if args.all:
        with open(DATA_PATH, 'r') as f:
            data = json.load(f)
        snippet_ids = sorted(list(set(item['task_id'] for item in data)))
        for sid in snippet_ids:
            generate_skeletons(sid)
    elif args.snippet_id:
        generate_skeletons(args.snippet_id)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
