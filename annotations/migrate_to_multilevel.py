#!/usr/bin/env python3
"""
migrate_to_multilevel.py - Migrate annotations to multi-level L0-anchored format.

For each snippet:
1. Load L0 + all sibling files (L1, L1b, L2, L3)
2. Deduplicate: remove mirror_of annotations from L0 (they were copies from siblings)
3. Merge sibling annotations into L0 by matching base_ref spans
4. Build level_spans map on each L0 annotation
5. Handle level-only annotations (exist only in obfuscated levels)
6. Remove base_ref, mirror_of fields
7. Re-number ann_ids
8. Save migrated L0 file (backup original)
"""

import json
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path

LEVELS = ['L1', 'L1b', 'L2', 'L3']
LANG_DIRS = ['javascript', 'python']


def span_key(span):
    """Create a hashable key from a span dict."""
    if not span:
        return None
    return (span['start_line'], span['start_col'], span['end_line'], span['end_col'])


def find_snippets(base_dir):
    """Find all unique snippet IDs across language directories."""
    snippets = []
    for lang_dir in LANG_DIRS:
        d = os.path.join(base_dir, lang_dir)
        if not os.path.isdir(d):
            continue
        seen = set()
        for f in sorted(os.listdir(d)):
            if not f.endswith('.json') or 'linkage' in f:
                continue
            # Extract snippet base: e.g., JavaScript_136 from JavaScript_136_L1.json
            parts = f.rsplit('_', 1)
            if len(parts) == 2 and parts[1].replace('.json', '') in ['L0', 'L1', 'L1b', 'L2', 'L3']:
                snippet_base = parts[0]
                if snippet_base not in seen:
                    seen.add(snippet_base)
                    snippets.append((lang_dir, snippet_base))
    return snippets


def load_json(path):
    """Load a JSON file, return None if it doesn't exist."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def migrate_snippet(base_dir, lang_dir, snippet_base, dry_run=False):
    """Migrate a single snippet to the multi-level format."""
    l0_path = os.path.join(base_dir, lang_dir, f'{snippet_base}_L0.json')
    l0_data = load_json(l0_path)
    if not l0_data:
        print(f'  SKIP: No L0 file for {snippet_base}')
        return None

    # Already migrated?
    if any(a.get('level_spans') for a in l0_data.get('annotations', [])):
        print(f'  SKIP: {snippet_base} already migrated')
        return None

    # Load sibling data
    siblings = {}
    for level in LEVELS:
        path = os.path.join(base_dir, lang_dir, f'{snippet_base}_{level}.json')
        data = load_json(path)
        if data:
            siblings[level] = data

    # Step 1: Get L0's own annotations (non-mirror ones are the originals)
    l0_anns = l0_data.get('annotations', [])
    original_l0 = [a for a in l0_anns if not a.get('mirror_of')]
    mirror_l0 = [a for a in l0_anns if a.get('mirror_of')]

    # Step 2: Build a map of L0 span → annotation for matching
    l0_by_span = {}
    for ann in original_l0:
        key = span_key(ann.get('span'))
        if key:
            l0_by_span[key] = ann

    # Step 3: For each mirror annotation in L0, find its source in siblings
    # Mirrors have base_ref pointing to the sibling level, and mirror_of = "L1:A3"
    # The mirror's span IS the L0 span, and mirror's base_ref.span IS the sibling span
    for mirror in mirror_l0:
        mirror_span = span_key(mirror.get('span'))
        br = mirror.get('base_ref', {})
        br_level = br.get('level')
        br_span = br.get('span')

        # Check if we already have an L0 annotation at this span
        if mirror_span and mirror_span in l0_by_span:
            # Existing L0 annotation — just note the sibling mapping
            existing = l0_by_span[mirror_span]
            if 'level_spans' not in existing:
                existing['level_spans'] = {lv: None for lv in LEVELS}
            if br_level and br_span:
                existing['level_spans'][br_level] = {
                    'start_line': br_span['start_line'], 'start_col': br_span['start_col'],
                    'end_line': br_span['end_line'], 'end_col': br_span['end_col']
                }
        else:
            # Mirror with no matching original L0 annotation — promote it
            new_ann = {
                'label': mirror.get('label', 'UNKNOWN'),
                'category': mirror.get('category', ''),
                'span': mirror.get('span'),
                'notes': mirror.get('notes', ''),
                'level_spans': {lv: None for lv in LEVELS}
            }
            if br_level and br_span:
                new_ann['level_spans'][br_level] = {
                    'start_line': br_span['start_line'], 'start_col': br_span['start_col'],
                    'end_line': br_span['end_line'], 'end_col': br_span['end_col']
                }
            original_l0.append(new_ann)
            key = span_key(new_ann.get('span'))
            if key:
                l0_by_span[key] = new_ann

    # Step 4: Process sibling files — match their annotations to L0
    level_only = []  # Annotations that exist only in obfuscated levels

    for level, sib_data in siblings.items():
        sib_anns = sib_data.get('annotations', [])
        for sib_ann in sib_anns:
            if sib_ann.get('mirror_of'):
                continue  # Skip mirrors in sibling files

            br = sib_ann.get('base_ref', {})
            br_level = br.get('level', '')
            br_span = br.get('span')

            # Try to match to L0 by base_ref span
            matched = False
            if br_level == 'L0' and br_span:
                l0_key = span_key(br_span)
                if l0_key in l0_by_span:
                    l0_ann = l0_by_span[l0_key]
                    if 'level_spans' not in l0_ann:
                        l0_ann['level_spans'] = {lv: None for lv in LEVELS}
                    l0_ann['level_spans'][level] = {
                        'start_line': sib_ann['span']['start_line'],
                        'start_col': sib_ann['span']['start_col'],
                        'end_line': sib_ann['span']['end_line'],
                        'end_col': sib_ann['span']['end_col']
                    }
                    matched = True

            if not matched:
                # This sibling annotation doesn't point to L0 or doesn't match
                # Check if there's a matching L0 annotation by label + notes
                # If not, treat as level-only
                level_only.append({
                    'label': sib_ann.get('label', 'UNKNOWN'),
                    'category': sib_ann.get('category', ''),
                    'span': None,
                    'origin_level': level,
                    'notes': sib_ann.get('notes', ''),
                    'level_spans': {
                        lv: ({
                            'start_line': sib_ann['span']['start_line'],
                            'start_col': sib_ann['span']['start_col'],
                            'end_line': sib_ann['span']['end_line'],
                            'end_col': sib_ann['span']['end_col']
                        } if lv == level else None)
                        for lv in LEVELS
                    }
                })

    # Step 5: Ensure all L0 annotations have level_spans
    for ann in original_l0:
        if 'level_spans' not in ann:
            ann['level_spans'] = {lv: None for lv in LEVELS}

    # Step 6: Clean up fields and re-number
    final_anns = []
    ann_idx = 1
    for ann in original_l0:
        clean = {
            'ann_id': f'A{ann_idx}',
            'label': ann.get('label', 'UNKNOWN'),
            'category': ann.get('category', ''),
            'span': ann.get('span'),
            'level_spans': ann.get('level_spans', {lv: None for lv in LEVELS}),
            'notes': ann.get('notes', '')
        }
        if ann.get('unit_id'):
            clean['unit_id'] = ann['unit_id']
        final_anns.append(clean)
        ann_idx += 1

    # Add level-only annotations
    lo_idx = 1
    for ann in level_only:
        clean = {
            'ann_id': f'LO{lo_idx}',
            'label': ann.get('label', 'UNKNOWN'),
            'category': ann.get('category', ''),
            'span': None,
            'origin_level': ann.get('origin_level'),
            'level_spans': ann.get('level_spans', {lv: None for lv in LEVELS}),
            'notes': ann.get('notes', '')
        }
        final_anns.append(clean)
        lo_idx += 1

    # Step 7: Save
    l0_data['annotations'] = final_anns

    if dry_run:
        mapped = sum(1 for a in final_anns if a.get('span'))
        lo_count = sum(1 for a in final_anns if not a.get('span'))
        total_spans = sum(
            sum(1 for lv in LEVELS if a.get('level_spans', {}).get(lv))
            for a in final_anns
        )
        print(f'  {snippet_base}: {mapped} L0 annotations + {lo_count} level-only, {total_spans} total level mappings')
        return l0_data

    # Backup original
    backup_path = l0_path + '.bak'
    if not os.path.exists(backup_path):
        shutil.copy2(l0_path, backup_path)

    with open(l0_path, 'w') as f:
        json.dump(l0_data, f, indent=2)
    
    mapped = sum(1 for a in final_anns if a.get('span'))
    lo_count = sum(1 for a in final_anns if not a.get('span'))
    total_spans = sum(
        sum(1 for lv in LEVELS if a.get('level_spans', {}).get(lv))
        for a in final_anns
    )
    print(f'  ✓ {snippet_base}: {mapped} L0 + {lo_count} level-only, {total_spans} level mappings')
    return l0_data


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dry_run = '--dry-run' in sys.argv

    if dry_run:
        print('=== DRY RUN (no files modified) ===\n')
    else:
        print('=== MIGRATING TO MULTI-LEVEL FORMAT ===\n')

    snippets = find_snippets(base_dir)
    print(f'Found {len(snippets)} snippets\n')

    for lang_dir, snippet_base in snippets:
        print(f'{lang_dir}/{snippet_base}:')
        migrate_snippet(base_dir, lang_dir, snippet_base, dry_run=dry_run)

    print(f'\nDone! {"(dry run)" if dry_run else "Files updated."}')


if __name__ == '__main__':
    main()
