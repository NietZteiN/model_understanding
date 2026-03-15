import json
import os
import re
import argparse

# Constants
TAXONOMY_PATH = "taxonomy.json"
DATA_PATH = "../data/full_human_experiment_v2.json"
OUTPUT_DIR = "."

def load_data():
    with open(DATA_PATH, 'r') as f:
        return json.load(f)

def load_taxonomy():
    with open(TAXONOMY_PATH, 'r') as f:
        return json.load(f)['taxonomy']

def get_code_for_task(data, task_id, level):
    for item in data:
        if item['task_id'] == task_id and item['obfuscation_level'] == level:
            return item['code']
    return None

def find_spans(text, pattern):
    """Finds all occurrences of a regex pattern and returns start_line, start_col, end_line, end_col."""
    spans = []
    lines = text.split('\n')
    for i, line in enumerate(lines, 1):
        for match in re.finditer(pattern, line):
            spans.append({
                "start_line": i,
                "start_col": match.start(),
                "end_line": i,
                "end_col": match.end()
            })
    return spans

def auto_detect_literals(code):
    annotations = []
    
    # Hex Literals: 0x[0-9a-fA-F]+
    hex_spans = find_spans(code, r'0x[0-9a-fA-F]+')
    for span in hex_spans:
        annotations.append({
            "label": "HEX_LITERAL",
            "category": "literal",
            "span": span,
            "notes": "Auto-detected hex literal"
        })
        
    # Boolean Tricks: !![] or ![]
    bool_spans = find_spans(code, r'!!\[\]|!\[\]')
    for span in bool_spans:
        annotations.append({
            "label": "BOOL_TRICK",
            "category": "literal",
            "span": span,
            "notes": "Auto-detected boolean trick"
        })
        
    return annotations

def auto_detect_bracket_access(code):
    annotations = []
    # Bracket access: ['anything']
    bracket_spans = find_spans(code, r"\[\s*['\"][^'\"]+['\"]\s*\]")
    for span in bracket_spans:
        annotations.append({
            "label": "PROP_ACCESS_BRACKET",
            "category": "structural_js",
            "span": span,
            "notes": "Auto-detected bracket property access"
        })
    return annotations

def detect_renames(code_l0, code_target, lang):
    """Very basic rename detector based on word differences."""
    # This is non-trivial without a proper parser. 
    # For now, we'll just flag words that appear in target but not in L0.
    # We ignore keywords and common built-ins.
    
    keywords = {
        'javascript': {'const', 'let', 'var', 'if', 'else', 'for', 'return', 'null', 'Infinity', 'typeof', 'Number', 'Set', 'Array', 'Math', 'fill', 'max', 'length', 'push', 'add', 'sort'},
        'python': {'def', 'if', 'else', 'elif', 'for', 'in', 'return', 'True', 'False', 'None', 'sorted', 'len', 'range', 'enumerate', 'sum', 'str', 'int', 'islower', 'ord', 'all'}
    }
    
    def get_words(text):
        return set(re.findall(r'\b[a-zA-Z_][a-zA-Z0-9_]*\b', text))

    words_l0 = get_words(code_l0)
    words_target = get_words(code_target)
    
    new_words = words_target - words_l0 - keywords.get(lang.lower(), set())
    
    annotations = []
    label = "VAR_RENAME_OPAQUE"
    if "L1b" in code_target: # Hacky way if we don't have level context here
        label = "VAR_RENAME_DECOY" 

    for word in new_words:
        # Ignore hex literals which aren't words in our regex but just in case
        if re.match(r'^0x[0-9a-fA-F]+$', word): continue
        
        spans = find_spans(code_target, r'\b' + re.escape(word) + r'\b')
        for span in spans:
            annotations.append({
                "label": label,
                "category": "rename",
                "span": span,
                "notes": f"Auto-detected rename: {word}"
            })
            
    return annotations

def generate_draft(task_id, lang, level, data):
    code_l0 = get_code_for_task(data, task_id, "L0")
    code_target = get_code_for_task(data, task_id, level)
    
    if not code_target:
        return None
        
    draft = {
        "snippet_id": task_id,
        "language": lang,
        "obfuscation_level": level,
        "base_level": "L0",
        "code": code_target,
        "stable_units": [], # Needs manual or smarter detection
        "annotations": []
    }
    
    # Run auto-detectors
    anns = []
    anns.extend(auto_detect_literals(code_target))
    if lang == "javascript":
        anns.extend(auto_detect_bracket_access(code_target))
        
    # Renames (only for non L0)
    if level != "L0":
        # Determine labels based on level
        rename_anns = detect_renames(code_l0, code_target, lang)
        # Adjust labels based on level
        for ann in rename_anns:
            if level == "L1b":
                ann["label"] = "VAR_RENAME_DECOY" if "var_" not in ann["notes"] else "VAR_RENAME_OPAQUE"
            else:
                ann["label"] = "VAR_RENAME_OPAQUE"
        anns.extend(rename_anns)
        
    # Assign IDs
    for i, ann in enumerate(anns, 1):
        ann["ann_id"] = f"A{i}"
        ann["unit_id"] = "U_ROOT" # Default to function-level if unknown
        
    draft["annotations"] = anns
    
    # Draft stable units (Root function)
    lines = code_target.split('\n')
    draft["stable_units"].append({
        "unit_id": "U_ROOT",
        "kind": "function_decl",
        "description": "Main function/snippet container",
        "span": {"start_line": 1, "start_col": 0, "end_line": len(lines), "end_col": len(lines[-1]) if lines else 0}
    })
    
    return draft

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", help="Target task ID (e.g. JavaScript/63)")
    parser.add_argument("--all", action="store_true", help="Generate drafts for all 20x5 snippets")
    args = parser.parse_args()
    
    data = load_data()
    
    # Get the 20 tasks with all 5 levels
    tasks = {}
    for item in data:
        tid = item['task_id']
        lvl = item['obfuscation_level']
        if tid not in tasks:
            tasks[tid] = {}
        tasks[tid][lvl] = item
        
    target_tasks = [tid for tid, lvls in tasks.items() if len(lvls) == 5]
    
    if args.task:
        target_tasks = [args.task] if args.task in target_tasks else []
        
    if not target_tasks:
        print("No valid tasks found.")
        return

    for tid in target_tasks:
        lang = tasks[tid]["L0"]["language"]
        folder = lang.lower()
        
        for lvl in ["L0", "L1", "L1b", "L2", "L3"]:
            draft = generate_draft(tid, lang, lvl, data)
            if draft:
                filename = f"{tid.replace('/', '_')}_{lvl}.json"
                filepath = os.path.join(folder, filename)
                with open(filepath, 'w') as f:
                    json.dump(draft, f, indent=2)
                print(f"Generated draft: {filepath}")

if __name__ == "__main__":
    main()
