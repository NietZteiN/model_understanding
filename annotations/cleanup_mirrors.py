#!/usr/bin/env python3
"""Remove all mirror annotations (those with 'mirror_of' field) from JSON files."""
import json, os, sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
removed = 0
files_modified = 0

for lang in ["javascript", "python"]:
    lang_dir = os.path.join(BASE_DIR, lang)
    if not os.path.isdir(lang_dir):
        continue
    for f in sorted(os.listdir(lang_dir)):
        if not f.endswith(".json") or "linkage" in f:
            continue
        path = os.path.join(lang_dir, f)
        with open(path, "r") as fh:
            data = json.load(fh)
        anns = data.get("annotations", [])
        clean = [a for a in anns if "mirror_of" not in a]
        if len(clean) < len(anns):
            n = len(anns) - len(clean)
            data["annotations"] = clean
            with open(path, "w") as fh:
                json.dump(data, fh, indent=2)
            print(f"  {f}: removed {n} mirror(s), {len(clean)} remain")
            removed += n
            files_modified += 1

print(f"\nDone: {removed} mirrors removed from {files_modified} files")
