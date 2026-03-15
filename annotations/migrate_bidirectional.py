#!/usr/bin/env python3
"""
Migrate existing annotations to bidirectional mirrors.

For each annotation with a base_ref, creates a mirror annotation in the
sibling file with swapped spans and a mirror_of field.

Idempotent: skips if mirror already exists.
"""
import json
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LEVELS = ["L0", "L1", "L1b", "L2", "L3"]

def get_level(filename):
    """Extract level from filename like 'JavaScript_63_L1.json' -> 'L1'"""
    return filename.split("_")[-1].replace(".json", "")

def get_base_name(filename):
    """Extract base from filename like 'JavaScript_63_L1.json' -> 'JavaScript_63'"""
    return "_".join(filename.split("_")[:-1])

def main():
    created = 0
    skipped = 0
    errors = 0

    for lang in ["javascript", "python"]:
        lang_dir = os.path.join(BASE_DIR, lang)
        if not os.path.isdir(lang_dir):
            continue

        # Collect all files by base name
        files_by_base = {}
        for f in sorted(os.listdir(lang_dir)):
            if not f.endswith(".json") or "linkage" in f:
                continue
            base = get_base_name(f)
            level = get_level(f)
            if base not in files_by_base:
                files_by_base[base] = {}
            files_by_base[base][level] = f

        # Process each file
        for base, level_files in files_by_base.items():
            for src_level, src_file in level_files.items():
                src_path = os.path.join(lang_dir, src_file)
                with open(src_path, "r") as fh:
                    src_data = json.load(fh)

                anns = src_data.get("annotations", [])
                if not anns:
                    continue

                for ann in anns:
                    br = ann.get("base_ref")
                    if not br or not br.get("span"):
                        continue

                    tgt_level = br.get("level", "L0")
                    if tgt_level not in level_files:
                        print(f"  WARN: {src_file} {ann['ann_id']} refs {tgt_level} but file not found")
                        errors += 1
                        continue

                    # Load the target file
                    tgt_file = level_files[tgt_level]
                    tgt_path = os.path.join(lang_dir, tgt_file)
                    with open(tgt_path, "r") as fh:
                        tgt_data = json.load(fh)

                    tgt_anns = tgt_data.get("annotations", [])
                    mirror_id = f"A_M{ann['ann_id'].replace('A', '')}"
                    mirror_of_key = f"{src_level}:{ann['ann_id']}"

                    # Check if mirror already exists
                    existing = [a for a in tgt_anns if a.get("mirror_of") == mirror_of_key]
                    if existing:
                        skipped += 1
                        continue

                    # Create mirror (swap spans)
                    mirror = {
                        "ann_id": mirror_id,
                        "label": ann.get("label", ""),
                        "category": ann.get("category", ""),
                        "span": dict(br["span"]),  # The base_ref span becomes the primary span in the mirror
                        "base_ref": {
                            "level": src_level,
                            "span": dict(ann["span"])  # The source span becomes the base_ref in the mirror
                        },
                        "notes": ann.get("notes", ""),
                        "mirror_of": mirror_of_key
                    }

                    # Avoid ID collision
                    existing_ids = {a["ann_id"] for a in tgt_anns}
                    while mirror["ann_id"] in existing_ids:
                        mirror["ann_id"] += "m"

                    tgt_anns.append(mirror)
                    tgt_data["annotations"] = tgt_anns

                    with open(tgt_path, "w") as fh:
                        json.dump(tgt_data, fh, indent=2)

                    print(f"  ✓ {src_file} {ann['ann_id']} → {tgt_file} {mirror['ann_id']} ({mirror_of_key})")
                    created += 1

    print(f"\nDone: {created} mirrors created, {skipped} already existed, {errors} errors")

if __name__ == "__main__":
    main()
