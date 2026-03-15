import os
import json
import argparse
import glob
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import seaborn as sns
from collections import defaultdict
from typing import Optional, Tuple
import numpy as np

TAXONOMY_MAP = {
    "HEX_LITERAL": "HEX_LITERAL",
    "BOOL_TRICK": "BOOL_TRICK",
    "RENAME": "RENAME",
    "HEX_RENAME": "HEX_RENAME",
    "ADVERSARIAL_RENAME": "ADVERSARIAL_RENAME",
    "DISPATCH_TABLE": "DISPATCH_TABLE",
    "DISPATCH_CALL": "DISPATCH_CALL",
    "PROP_ACCESS_BRACKET": "PROP_ACCESS_BRACKET",
    "COMMA_EXPR": "COMMA_EXPR",
    "IF_TO_LOGICAL_AND": "IF_TO_LOGICAL_AND",
    "STATE_MACHINE_FLATTEN": "STATE_MACHINE_FLATTEN",
    "INTRO_STATE_VAR": "INTRO_STATE_VAR"
}

TAXONOMY_COLORS = {
    "HEX_LITERAL": "orange",
    "BOOL_TRICK": "darkorange",
    "RENAME": "red",
    "HEX_RENAME": "crimson",
    "ADVERSARIAL_RENAME": "firebrick",
    "DISPATCH_TABLE": "purple",
    "DISPATCH_CALL": "magenta",
    "PROP_ACCESS_BRACKET": "green",
    "COMMA_EXPR": "olive",
    "IF_TO_LOGICAL_AND": "teal",
    "STATE_MACHINE_FLATTEN": "blue",
    "INTRO_STATE_VAR": "cyan",
    "UNMAPPED": "gray"
}

def parse_args():
    parser = argparse.ArgumentParser(description="Generate Viz from AOC Bulk Outputs")
    parser.add_argument("--exp_dir", type=str, required=True, help="Path to timestamped exp folder")
    parser.add_argument("--language", type=str, default=None, choices=["python", "javascript"],
                        help="Filter to only tasks in this language (Python/ or JavaScript/ task_id prefix)")
    return parser.parse_args()

class DummyToken:
    def __init__(self, text, ppl):
        self.text = text
        self.ppl = ppl

def classify_ast_type(ast_type):
    """Fallback taxonomy classifier for automated AST extractions. STRICT MAPPING."""
    if not ast_type: return "UNMAPPED"
    ast_str = getattr(ast_type, "decode", lambda: str(ast_type))().upper() if isinstance(ast_type, bytes) else str(ast_type).upper()
    cat = TAXONOMY_MAP.get(ast_str, "UNMAPPED")
    if cat != "UNMAPPED": return cat
    
    # Heuristics for the exact 12 labels
    lower_ast = ast_str.lower()
    if lower_ast in ["number", "string", "template_string", "true", "false"]:
        return "HEX_LITERAL"
    if lower_ast in ["identifier", "property_identifier", "shorthand_property_identifier"]:
        return "RENAME"
    if lower_ast in ["subscript_expression"]:
        return "PROP_ACCESS_BRACKET"
    if lower_ast in ["call_expression"]:
        return "DISPATCH_CALL"
    
    return "UNMAPPED"

def line_col_to_char_idx(code: str, line: int, col: int) -> int:
    lines = code.split('\n')
    char_count = 0
    for i in range(line - 1):
        if i < len(lines):
            char_count += len(lines[i]) + 1
    return char_count + col


def _char_span_from_line_span(code: str, span: dict) -> Optional[list]:
    """Convert line/col span dict to [start_char, end_char], or None if invalid."""
    if not span:
        return None
    required = {"start_line", "start_col", "end_line", "end_col"}
    if not required.issubset(span.keys()):
        return None
    start_char = line_col_to_char_idx(code, span["start_line"], span["start_col"])
    end_char = line_col_to_char_idx(code, span["end_line"], span["end_col"])
    return [start_char, end_char]

def _load_code_from_annotation(task_id: str, level: str) -> Optional[str]:
    """Load code from annotation file for task_id and level. Returns None if file not found."""
    parts = task_id.split('/')
    if len(parts) != 2:
        return None
    lang_upper, num = parts[0], parts[1]
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ann_path = os.path.join(base_dir, "annotations", lang_upper.lower(), f"{lang_upper}_{num}_{level}.json")
    if not os.path.exists(ann_path):
        return None
    with open(ann_path, 'r') as f:
        data = json.load(f)
    return data.get("code", "")


def _build_token_char_bounds(tokens, code: Optional[str] = None):
    """
    Build (start, end, ppl) per token. Tokens in order reconstruct the input;
    use cumulative length — no code.find() needed.
    Fallback when token_char_bounds from tokenizer offset mapping is unavailable.
    """
    char_pos = 0
    bounds = []
    for t in tokens:
        t_text = t.text.replace("Ġ", " ")  # BPE space -> space
        start = char_pos
        end = char_pos + len(t_text)
        bounds.append((start, end, t.ppl))
        char_pos = end
    return bounds


def _resolve_token_char_bounds(task: dict, tokens: list) -> list:
    """
    Get (start, end, ppl) per token. Prefer stored token_char_bounds from
    tokenizer offset mapping; fall back to cumulative heuristic.
    """
    stored = task.get("token_char_bounds")
    if stored and len(stored) == len(tokens):
        return [(b[0], b[1], t.ppl) for b, t in zip(stored, tokens)]
    return _build_token_char_bounds(tokens)


def load_manual_annotations(task_id, level):
    """Load manual annotations for task_id e.g. "JavaScript/58" and level "L3"."""
    parts = task_id.split('/')
    if len(parts) != 2: return []
    lang_upper = parts[0]
    lang_dir = lang_upper.lower()
    num = parts[1]
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ann_path = os.path.join(base_dir, "annotations", lang_dir, f"{lang_upper}_{num}_{level}.json")
    if not os.path.exists(ann_path):
        return []
        
    with open(ann_path, 'r') as f:
        data = json.load(f)
        
    code = data.get("code", "")
    manual_regions = []
    recovered_from_level_spans = 0
    
    for ann in data.get("annotations", []):
        span = ann.get("span")
        recovered_via_level_span = False
        if span is None:
            level_spans = ann.get("level_spans") or {}
            span = level_spans.get(level)
            recovered_via_level_span = span is not None

        char_span = _char_span_from_line_span(code, span)
        if char_span is None:
            continue
        
        manual_regions.append({
            "char_span": char_span,
            "ast_type": ann["label"],
            "category": ann.get("category", "unknown")
        })
        if recovered_via_level_span:
            recovered_from_level_spans += 1

    if recovered_from_level_spans:
        print(
            f"[manual_annotations] {task_id} {level}: recovered "
            f"{recovered_from_level_spans} regions from level_spans"
        )
        
    return manual_regions


def draw_single_trace(ax, tokens, aoc_regions, level_name, token_char_bounds=None):
    """Draws line trace into a specific matplotlib axis subplot with colored atom bands.
    token_char_bounds: optional list of (start, end) per token; if None, use cumulative heuristic."""
    if not tokens:
        ax.axis('off')
        ax.text(0.5, 0.5, "No Data", ha='center', va='center')
        ax.set_title(f"{level_name}")
        return
        
    y_ppl = [t.ppl for t in tokens]
    x_idx = list(range(len(y_ppl)))
    
    ax.plot(x_idx, y_ppl, marker='.', linestyle='-', color='steelblue', alpha=0.8, linewidth=1, markersize=3)
    
    if token_char_bounds is not None and len(token_char_bounds) == len(tokens):
        bounds = [(b[0], b[1]) for b in token_char_bounds]
    else:
        char_pos = 0
        bounds = []
        for t in tokens:
            t_text = t.text.replace('Ġ', ' ')
            end = char_pos + len(t_text)
            bounds.append((char_pos, end))
            char_pos = end
        
    for i, region in enumerate(aoc_regions):
        r_start, r_end = region["char_span"]
        t_starts = [idx for idx, (ts, te) in enumerate(bounds) if max(ts, r_start) < min(te, r_end)]
        
        if t_starts:
            ast_category = region['ast_type']
            overlay_color = TAXONOMY_COLORS.get(ast_category, "gray")
            ax.axvspan(min(t_starts), max(t_starts), color=overlay_color, alpha=0.2, label=ast_category)
            
    ax.set_yscale('log')
    ax.set_ylabel("Perplexity (Log Scale)", fontsize=8)
    ax.set_title(f"{level_name}", fontsize=10, fontweight='bold')
    ax.grid(True, alpha=0.3)

def plot_stacked_traces(tier_tokens_map, tier_regions_map, task_id, model, out_path, tier_bounds_map=None):
    """Plot line traces for L0 -> L3 vertically stacked in one figure.
    tier_bounds_map: optional dict tier -> [(start,end), ...] from tokenizer offset mapping."""
    tiers = ["L0", "L1", "L1b", "L2", "L3"]
    # Filter only available tiers
    available_tiers = [t for t in tiers if t in tier_tokens_map and len(tier_tokens_map[t]) > 0]
    
    if not available_tiers: return
    
    fig, axes = plt.subplots(len(available_tiers), 1, figsize=(10, 3 * len(available_tiers)), sharex=False)
    if len(available_tiers) == 1:
        axes = [axes]
        
    global_handles = {}
    tier_bounds_map = tier_bounds_map or {}

    for i, tier in enumerate(available_tiers):
        ax = axes[i]
        bounds = tier_bounds_map.get(tier)
        draw_single_trace(ax, tier_tokens_map[tier], tier_regions_map.get(tier, []), tier, token_char_bounds=bounds)
        # Collect deduplicated legend handles
        handles, labels = ax.get_legend_handles_labels()
        for h, l in zip(handles, labels):
            if l not in global_handles:
                global_handles[l] = h
    
    # Unified Legend at bottom
    if global_handles:
        fig.legend(global_handles.values(), global_handles.keys(), loc='upper center', bbox_to_anchor=(0.5, 0.05), ncol=4, title="Atom Categories")
        
    fig.suptitle(f"AOC Perplexity Traces: {task_id} ({model})", fontsize=14, y=1.02)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()


def plot_stacked_traces_by_atom(tier_tokens_map, tier_regions_map, task_id, model, out_dir, tier_bounds_map=None):
    """
    Plot one figure per atom category. Each figure has the same tier subplots as plot_stacked_traces,
    but only overlays bands for regions matching that atom category.
    tier_bounds_map: optional dict tier -> [(start,end), ...] from tokenizer offset mapping.
    """
    tiers = ["L0", "L1", "L1b", "L2", "L3"]
    available_tiers = [t for t in tiers if t in tier_tokens_map and len(tier_tokens_map[t]) > 0]
    if not available_tiers:
        return

    # Collect all atom categories present across tiers
    categories = set()
    for tier in available_tiers:
        for r in tier_regions_map.get(tier, []):
            cat = r.get("ast_type") or r.get("category") or "UNMAPPED"
            categories.add(cat)

    for atom_category in categories:
        # Filter regions to only this category per tier
        filtered_regions = {}
        has_any = False
        for tier in available_tiers:
            regions = tier_regions_map.get(tier, [])
            filt = [r for r in regions if (r.get("ast_type") or r.get("category")) == atom_category]
            filtered_regions[tier] = filt
            if filt:
                has_any = True
        if not has_any:
            continue

        fig, axes = plt.subplots(len(available_tiers), 1, figsize=(10, 3 * len(available_tiers)), sharex=False)
        if len(available_tiers) == 1:
            axes = [axes]

        tier_bounds_map = tier_bounds_map or {}
        for i, tier in enumerate(available_tiers):
            ax = axes[i]
            bounds = tier_bounds_map.get(tier)
            draw_single_trace(ax, tier_tokens_map[tier], filtered_regions[tier], tier, token_char_bounds=bounds)

        fig.suptitle(f"AOC Traces: {task_id} ({model}) — {atom_category} only", fontsize=14, y=1.02)
        plt.tight_layout()
        out_path = os.path.join(out_dir, f"{model}_{atom_category}.png")
        os.makedirs(out_dir, exist_ok=True)
        plt.savefig(out_path, bbox_inches='tight')
        plt.close()


def draw_single_heatmap(ax, tokens, aoc_regions, level_name):
    """Draw textual token heatmap into a specific axis subplot."""
    ax.axis('off')
    if not tokens:
        ax.text(0.5, 0.5, "No Data", ha='center', va='center')
        ax.set_title(f"{level_name}")
        return
        
    y_ppl = [t.ppl for t in tokens]
    vmax = max(y_ppl + [10.0])
    norm = mcolors.LogNorm(vmin=1.0, vmax=vmax)
    cmap = cm.Reds
        
    current_x = 0.02
    current_y = 0.98
    line_height = 0.03
    max_x = 0.98
    font_size = 6
    
    for t in tokens:
        color = cmap(norm(t.ppl))
        text_str = t.text.replace('Ġ', ' ').replace(' ', ' ').replace('\t', '    ')
        
        approx_width = len(text_str) * 0.012
        
        if '\n' in text_str:
            parts = text_str.split('\n')
            for j, p in enumerate(parts):
                if p:
                    ax.text(current_x, current_y, p, fontsize=font_size, family='monospace', 
                            bbox=dict(facecolor=color, edgecolor='none', alpha=0.8, pad=0.1))
                if j < len(parts) - 1:
                    current_x = 0.02
                    current_y -= line_height
        else:
            if current_x + approx_width > max_x:
                current_x = 0.02
                current_y -= line_height
            ax.text(current_x, current_y, text_str, fontsize=font_size, family='monospace',
                    bbox=dict(facecolor=color, edgecolor='none', alpha=0.8, pad=0.1))
            current_x += approx_width
            
        if current_y < 0.02:
            break

    # Colorbar and caption explaining perplexity
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    fig = ax.get_figure()
    fig.colorbar(sm, ax=ax, label="Perplexity")
    ax.set_title(f"{level_name}\ncolor = perplexity (darker red = higher confusion)", fontsize=10, fontweight='bold')

def plot_side_by_side_heatmap(tier_tokens_map, tier_regions_map, task_id, model, out_path):
    """Plot L0 -> L3 side-by-side in one figure."""
    tiers = ["L0", "L1", "L1b", "L2", "L3"]
    # Filter only available tiers
    available_tiers = [t for t in tiers if t in tier_tokens_map and len(tier_tokens_map[t]) > 0]
    
    if not available_tiers: return
    
    fig, axes = plt.subplots(1, len(available_tiers), figsize=(5 * len(available_tiers), 8))
    if len(available_tiers) == 1:
        axes = [axes]
        
    for i, tier in enumerate(available_tiers):
        draw_single_heatmap(axes[i], tier_tokens_map[tier], tier_regions_map.get(tier, []), tier)
        
    fig.suptitle(f"Snippet Perplexity Heatmaps: {task_id} ({model})", fontsize=14, y=1.02)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()

def plot_tiered_boxplots(df: pd.DataFrame, out_dir: str):
    metrics = {"sequence_avg_ppl": "Whole Snippet Level Perplexity", 
               "regions_found": "Number of Confused Atoms Detected"}
    if "max_ppl" not in df.columns:
        df["max_ppl"] = df["regions"].apply(lambda rs: max([r.get("max_ppl", 1.0) for r in rs]) if rs else 1.0)
    metrics["max_ppl"] = "Absolute Maximum Confusion Spike (PPL)"
        
    for metric, title in metrics.items():
        plt.figure(figsize=(12, 6))
        sns.boxplot(data=df, x="level", y=metric, hue="model", 
                    order=["L0", "L1", "L1b", "L2", "L3"], palette="Set2")
        if metric != "regions_found": plt.yscale('log')
        plt.title(f"Cross-Model Comparison: {title}")
        plt.xlabel("Obfuscation Tier")
        plt.ylabel(title)
        plt.legend(title="Model", bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, axis='y', alpha=0.2)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"boxplot_{metric}.png"))
        plt.close()

def plot_taxonomy_macro_clean_vs_obf(df: pd.DataFrame, out_dir: str):
    """Plot Bulk Taxonomy Comparison: Clean vs Obfuscated."""
    regions_list = []
    
    def macro_group(tax_label):
        if tax_label in ["HEX_LITERAL", "BOOL_TRICK"]: return "Literal"
        if tax_label in ["RENAME", "HEX_RENAME", "ADVERSARIAL_RENAME"]: return "Rename"
        return "Structural"
        
    for idx, row in df.iterrows():
        is_obf = "Obfuscated (L1-L3)" if row["level"] != "L0" else "Clean (L0)"
        for r in row["regions"]:
            ast_type = r.get("ast_type", "unknown")
            cat = classify_ast_type(ast_type)
            macro = macro_group(cat)
            
            regions_list.append({
                "model": row["model"],
                "State": is_obf,
                "Taxonomy Category": macro,
                "Atom Max PPL": r.get("max_ppl", 1.0)
            })
            
    if not regions_list: return
    rdf = pd.DataFrame(regions_list)
    
    plt.figure(figsize=(12, 7))
    sns.barplot(data=rdf, x="Taxonomy Category", y="Atom Max PPL", hue="State", palette="coolwarm", errorbar=('ci', 95))
    plt.yscale('log')
    plt.title("Macro Category Impact: Clean Baseline vs. Obfuscated")
    plt.ylabel("Atom Spike Perplexity (Log Scale)")
    plt.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "taxonomy_macro_category_clean_vs_obf.png"))
    plt.close()

TIER_ORDER = ["L0", "L1", "L1b", "L2", "L3"]


def plot_taxonomy_tier_heatmap(df: pd.DataFrame, out_dir: str):
    """Heatmap: Average Perplexity across Tier vs Taxonomy Category. Includes L0 baseline.
    Tiers are ordered L0->L3 for comparison across levels."""
    heatmap_data = []
    total_regions = 0
    dropped_unmapped = 0
    dropped_nan = 0
    for idx, row in df.iterrows():
        for r in row["regions"]:
            total_regions += 1
            ast_type = r.get("ast_type", "unknown")
            cat = classify_ast_type(ast_type)
            if cat == "UNMAPPED":
                dropped_unmapped += 1
                continue
            val = r.get("max_ppl")
            # Skip regions with no valid measurement (no token intersection = NaN was used)
            if val is not None and not (isinstance(val, float) and np.isnan(val)):
                heatmap_data.append({
                    "Tier": row["level"],
                    "Taxonomy Label": cat,
                    "Atom Max PPL": val
                })
            else:
                dropped_nan += 1

    if not heatmap_data:
        print(
            "[taxonomy_tier_heatmap] no valid rows "
            f"(total_regions={total_regions}, dropped_unmapped={dropped_unmapped}, dropped_nan={dropped_nan})"
        )
        return
    hdf = pd.DataFrame(heatmap_data)
    pivot = hdf.pivot_table(index="Taxonomy Label", columns="Tier", values="Atom Max PPL", aggfunc="mean")

    # Always show all obfuscation tiers L0 -> L3 for full comparison
    pivot = pivot.reindex(columns=TIER_ORDER)

    # Do NOT fill NaN with 1.0 — that masquerades missing data as low perplexity.
    # Mask NaN cells and use valid min/max for the color scale.
    mask = pivot.isna()
    valid_min = np.nanmin(pivot.values) if not np.all(mask.values) else 1.0
    valid_max = np.nanmax(pivot.values) if not np.all(mask.values) else 10.0
    observed_cells = int(pivot.notna().sum().sum())
    missing_cells = int(mask.sum().sum())
    print(
        "[taxonomy_tier_heatmap] "
        f"total_regions={total_regions}, kept={len(hdf)}, dropped_unmapped={dropped_unmapped}, "
        f"dropped_nan={dropped_nan}, observed_cells={observed_cells}, missing_cells={missing_cells}"
    )

    plt.figure(figsize=(10, 8))
    ax = plt.gca()
    sns.heatmap(
        pivot, annot=False, cmap="YlOrRd", norm=mcolors.LogNorm(vmin=max(valid_min, 0.1), vmax=valid_max),
        mask=mask, cbar_kws={"label": "Perplexity"}, ax=ax
    )
    plt.title("Expected Confusion (Perplexity) by Obfuscation Tier")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "taxonomy_tier_heatmap.png"))
    plt.close()

    # Ratio vs L0 heatmap: compare perplexity at each level to baseline (fold-increase)
    if "L0" in pivot.columns:
        baseline = pivot["L0"].replace(0, np.nan)
        pivot_ratio = pivot.div(baseline, axis=0)
        pivot_ratio["L0"] = 1.0  # baseline = 1x
        # Do NOT fillna(1.0) — mask missing ratios as "—" like the main heatmap
        ratio_mask = pivot_ratio.isna()

        fig, ax = plt.subplots(figsize=(10, 8))
        valid = pivot_ratio.where(~ratio_mask)
        vmin_val = max(0.1, np.nanmin(valid.values)) if not np.all(ratio_mask.values) else 0.1
        vmax = max(np.nanmax(valid.values), 10) if not np.all(ratio_mask.values) else 10
        sns.heatmap(pivot_ratio, annot=False, cmap="YlOrRd",
                    norm=mcolors.LogNorm(vmin=vmin_val, vmax=vmax), ax=ax, mask=ratio_mask)
        ax.set_title("Perplexity Ratio vs L0 (Baseline) — Fold-Increase in Confusion by Tier")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "taxonomy_tier_heatmap_ratio_vs_L0.png"))
        plt.close()

def _task_matches_language(task_id: str, language_filter: str) -> bool:
    """Check if task_id matches the language filter (Python/ or JavaScript/ prefix)."""
    if not language_filter:
        return True
    prefix = "Python/" if language_filter.lower() == "python" else "JavaScript/"
    return task_id.startswith(prefix)


def load_aoc_results(
    exp_dir: str,
    language: Optional[str] = None,
) -> Tuple[pd.DataFrame, dict]:
    """
    Load AOC bulk JSON results into a DataFrame and snippet dicts.

    Args:
        exp_dir: Path to folder containing aoc_*.json files
        language: If "python" or "javascript", include only tasks with that task_id prefix

    Returns:
        (df, snippet_data) where df is a DataFrame of all tasks and snippet_data contains
        "snippet_tokens" and "snippet_regions" for use in custom visualizations.
    """
    json_files = glob.glob(os.path.join(exp_dir, "*.json"))
    all_data = []
    snippet_tokens = defaultdict(lambda: defaultdict(dict))
    snippet_regions = defaultdict(lambda: defaultdict(dict))

    for fpath in json_files:
        model_name = os.path.basename(fpath).replace("aoc_", "").replace(".json", "")
        with open(fpath, "r") as f:
            data = json.load(f)

        for task in data.get("results", []):
            if not _task_matches_language(task.get("task_id", ""), language):
                continue
            task = dict(task)  # avoid mutating original
            task["model"] = model_name

            safe_task_id = task["task_id"].replace("/", "_")
            level = task.get("level", "L0")

            manual_regions = load_manual_annotations(task["task_id"], level)
            if manual_regions:
                task["regions"] = manual_regions
            else:
                # Fall back to automated AOC regions from JSON when no manual annotations
                task["regions"] = task.get("regions", [])
            task["regions_found"] = len(task["regions"])

            all_data.append(task)

            if "tokens" in task:
                tokens = [DummyToken(t["text"], t["ppl"]) for t in task["tokens"]]
                token_char_bounds = _resolve_token_char_bounds(task, tokens)

                for region in task["regions"]:
                    r_start, r_end = region["char_span"]
                    intersecting_ppls = [
                        ppl
                        for (ts, te, ppl) in token_char_bounds
                        if max(ts, r_start) < min(te, r_end)
                    ]
                    region["max_ppl"] = max(intersecting_ppls) if intersecting_ppls else region.get("max_ppl", np.nan)

                snippet_tokens[safe_task_id][model_name][level] = tokens
                snippet_regions[safe_task_id][model_name][level] = task["regions"]

    df = pd.DataFrame(all_data) if all_data else pd.DataFrame()
    snippet_data = {
        "snippet_tokens": dict(snippet_tokens),
        "snippet_regions": dict(snippet_regions),
    }
    return df, snippet_data


def generate_visualizations(exp_dir: str, language_filter: Optional[str] = None):
    """
    Generate AOC visualizations from bulk JSON outputs.

    Args:
        exp_dir: Path to folder containing aoc_*.json files
        language_filter: If "python" or "javascript", include only tasks with that task_id prefix
    """
    print(f"Loading results from {exp_dir}...")
    if language_filter:
        print(f"  Language filter: {language_filter}")
    json_files = glob.glob(os.path.join(exp_dir, "*.json"))
    
    traces_root = os.path.join(exp_dir, "traces")
    heatmaps_root = os.path.join(exp_dir, "heatmaps")
    plots_dir = os.path.join(exp_dir, "summary_plots")
    if language_filter:
        plots_dir = os.path.join(exp_dir, f"summary_plots_{language_filter}")
    os.makedirs(plots_dir, exist_ok=True)
    
    all_data = []
    
    snippet_tokens = defaultdict(lambda: defaultdict(dict))
    snippet_regions = defaultdict(lambda: defaultdict(dict))
    snippet_bounds = defaultdict(lambda: defaultdict(dict))

    for fpath in json_files:
        model_name = os.path.basename(fpath).replace("aoc_", "").replace(".json", "")
        with open(fpath, "r") as f:
            data = json.load(f)
            
        for task in data.get("results", []):
            if not _task_matches_language(task["task_id"], language_filter):
                continue
            task["model"] = model_name
            
            safe_task_id = task["task_id"].replace("/", "_")
            level = task.get("level", "L0")
            
            # OVERRIDE the tree-sitter automated regions with Ground Truth manual annotations
            manual_regions = load_manual_annotations(task["task_id"], level)
            if manual_regions:
                task["regions"] = manual_regions
            else:
                # Fall back to automated AOC regions from JSON when no manual annotations
                task["regions"] = task.get("regions", [])
            task["regions_found"] = len(task["regions"])

            all_data.append(task)

            if "tokens" in task:
                tokens = [DummyToken(t["text"], t["ppl"]) for t in task["tokens"]]
                token_char_bounds = _resolve_token_char_bounds(task, tokens)

                regions_to_use = task["regions"]
                for region in regions_to_use:
                    r_start, r_end = region["char_span"]
                    intersecting_ppls = [ppl for (ts, te, ppl) in token_char_bounds if max(ts, r_start) < min(te, r_end)]
                    region["max_ppl"] = max(intersecting_ppls) if intersecting_ppls else np.nan
                
                snippet_tokens[safe_task_id][model_name][level] = tokens
                snippet_regions[safe_task_id][model_name][level] = task["regions"]
                if task.get("token_char_bounds"):
                    snippet_bounds[safe_task_id][model_name][level] = task["token_char_bounds"]
    
    print(f"Generating Stacked Line Traces & Side-by-Side Heatmaps for {len(snippet_tokens)} tasks...")
    for task_id, model_dict in snippet_tokens.items():
        for model_name, tiers_dict in model_dict.items():
            regions_dict = snippet_regions[task_id][model_name]
            bounds_dict = snippet_bounds.get(task_id, {}).get(model_name, {})
            if len(tiers_dict) >= 1: 
                # Stacked Traces Generator
                tr_path = os.path.join(traces_root, task_id, f"{model_name}.png")
                plot_stacked_traces(tiers_dict, regions_dict, task_id, model_name, tr_path, tier_bounds_map=bounds_dict)

                # Per-atom-category trace plots
                traces_task_dir = os.path.join(traces_root, task_id)
                plot_stacked_traces_by_atom(tiers_dict, regions_dict, task_id, model_name, traces_task_dir, tier_bounds_map=bounds_dict)

                # Stacked Text Heatmaps Generator
                hm_path = os.path.join(heatmaps_root, task_id, f"{model_name}.png")
                plot_side_by_side_heatmap(tiers_dict, regions_dict, task_id, model_name, hm_path)
    
    df = pd.DataFrame(all_data)
    if df.empty: return
    
    print(f"Generating Summary Plots...")
    plot_tiered_boxplots(df, plots_dir)
    plot_taxonomy_macro_clean_vs_obf(df, plots_dir)
    plot_taxonomy_tier_heatmap(df, plots_dir)
    print("Done!")

if __name__ == "__main__":
    args = parse_args()
    generate_visualizations(args.exp_dir, language_filter=args.language)
