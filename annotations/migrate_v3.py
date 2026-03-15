#!/usr/bin/env python3
"""Migrate annotation JSON files to the v3 simplified taxonomy.

Old -> New label mapping:
  VAR_RENAME_OPAQUE, PARAM_RENAME_OPAQUE, FN_NAME_KEPT -> RENAME
  VAR_RENAME_DECOY, PARAM_RENAME_DECOY, FN_RENAME_DECOY -> ADVERSARIAL_RENAME
  WHITESPACE_STRIP, SEMICOLON_INSERT -> DROPPED
  structural_js, structural_py -> structural

Old -> New unit kind mapping:
  function_decl -> function
  param_list -> parameter
  accumulator_update -> assignment
  if_guard, if_branch -> conditional
  for_loop, nested_loop, list_comprehension -> loop
  return_stmt -> return
  method_call, comparison_expr -> call
  dispatch_table_decl -> dispatch_table
  state_dispatch_block -> state_block
"""

import json, glob, os, sys

LABEL_MAP = {
    'HEX_LITERAL': 'HEX_LITERAL',
    'BOOL_TRICK': 'BOOL_TRICK',
    'VAR_RENAME_OPAQUE': 'RENAME',
    'PARAM_RENAME_OPAQUE': 'RENAME',
    'FN_NAME_KEPT': 'RENAME',
    'VAR_RENAME_DECOY': 'ADVERSARIAL_RENAME',
    'PARAM_RENAME_DECOY': 'ADVERSARIAL_RENAME',
    'FN_RENAME_DECOY': 'ADVERSARIAL_RENAME',
    'DISPATCH_TABLE': 'DISPATCH_TABLE',
    'DISPATCH_CALL': 'DISPATCH_CALL',
    'PROP_ACCESS_BRACKET': 'PROP_ACCESS_BRACKET',
    'COMMA_EXPR': 'COMMA_EXPR',
    'IF_TO_LOGICAL_AND': 'IF_TO_LOGICAL_AND',
    'STATE_MACHINE_FLATTEN': 'STATE_MACHINE_FLATTEN',
    'INTRO_STATE_VAR': 'INTRO_STATE_VAR',
}

# Labels to drop entirely
DROP_LABELS = {'WHITESPACE_STRIP', 'SEMICOLON_INSERT'}

CATEGORY_MAP = {
    'HEX_LITERAL': 'literal',
    'BOOL_TRICK': 'literal',
    'RENAME': 'rename',
    'ADVERSARIAL_RENAME': 'rename',
    'DISPATCH_TABLE': 'structural',
    'DISPATCH_CALL': 'structural',
    'PROP_ACCESS_BRACKET': 'structural',
    'COMMA_EXPR': 'structural',
    'IF_TO_LOGICAL_AND': 'structural',
    'STATE_MACHINE_FLATTEN': 'structural',
    'INTRO_STATE_VAR': 'structural',
}

KIND_MAP = {
    'function_decl': 'function',
    'param_list': 'parameter',
    'assignment': 'assignment',
    'accumulator_update': 'assignment',
    'if_guard': 'conditional',
    'if_branch': 'conditional',
    'for_loop': 'loop',
    'nested_loop': 'loop',
    'list_comprehension': 'loop',
    'return_stmt': 'return',
    'method_call': 'call',
    'comparison_expr': 'call',
    'dispatch_table_decl': 'dispatch_table',
    'state_dispatch_block': 'state_block',
}


def migrate_file(filepath, dry_run=False):
    with open(filepath, 'r') as f:
        data = json.load(f)

    changes = []

    # Migrate annotations
    if 'annotations' in data:
        new_anns = []
        for ann in data['annotations']:
            old_label = ann.get('label', '')
            if old_label in DROP_LABELS:
                changes.append(f"  DROP annotation {ann.get('ann_id','?')}: {old_label}")
                continue
            if old_label in LABEL_MAP:
                new_label = LABEL_MAP[old_label]
                if new_label != old_label:
                    changes.append(f"  LABEL {ann.get('ann_id','?')}: {old_label} -> {new_label}")
                ann['label'] = new_label
                ann['category'] = CATEGORY_MAP[new_label]
            new_anns.append(ann)
        data['annotations'] = new_anns

    # Migrate stable units
    if 'stable_units' in data:
        for unit in data['stable_units']:
            old_kind = unit.get('kind', '')
            if old_kind in KIND_MAP:
                new_kind = KIND_MAP[old_kind]
                if new_kind != old_kind:
                    changes.append(f"  KIND {unit.get('unit_id','?')}: {old_kind} -> {new_kind}")
                unit['kind'] = new_kind

    # Migrate linkage files (unit_map)
    if 'unit_map' in data:
        for unit in data['unit_map']:
            old_kind = unit.get('kind', '')
            if old_kind in KIND_MAP:
                new_kind = KIND_MAP[old_kind]
                if new_kind != old_kind:
                    changes.append(f"  KIND {unit.get('unit_id','?')}: {old_kind} -> {new_kind}")
                unit['kind'] = new_kind
            # Migrate transform labels in linkage
            if 'transforms' in unit:
                for key, labels in unit['transforms'].items():
                    new_labels = []
                    for lbl in labels:
                        if lbl in DROP_LABELS:
                            changes.append(f"  DROP transform {key}: {lbl}")
                            continue
                        if lbl in LABEL_MAP:
                            new_lbl = LABEL_MAP[lbl]
                            if new_lbl != lbl:
                                changes.append(f"  TRANSFORM {key}: {lbl} -> {new_lbl}")
                            new_labels.append(new_lbl)
                        else:
                            new_labels.append(lbl)
                    unit['transforms'][key] = new_labels

    if changes:
        print(f"\n{filepath}:")
        for c in changes:
            print(c)
        if not dry_run:
            with open(filepath, 'w') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            print(f"  -> WRITTEN")
    return len(changes)


def main():
    dry_run = '--dry-run' in sys.argv

    if dry_run:
        print("=== DRY RUN (no files will be modified) ===\n")

    total_changes = 0
    total_files = 0

    for pattern in ['javascript/*.json', 'python/*.json', 'examples/*.json']:
        for filepath in sorted(glob.glob(pattern)):
            n = migrate_file(filepath, dry_run)
            if n > 0:
                total_files += 1
                total_changes += n

    print(f"\n{'[DRY RUN] ' if dry_run else ''}Total: {total_changes} changes across {total_files} files")


if __name__ == '__main__':
    main()
