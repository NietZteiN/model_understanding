"""
Uniform Information Density (UID) metrics for LLM reasoning traces.

Implements the methodology from uid.md:
1. Segment CoT trace into reasoning steps (Paragraphs/Logical Blocks)
2. Compute step-level metrics: Average Entropy
3. Compute trace-level uniformity: Variance, Gini, Shannon Evenness
4. Compute local smoothness: Spikes and Falls
"""

import math
import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict

import numpy as np

try:
    from src import config
except ImportError:
    class ConfigMock:
        UID_MIN_STEPS = 3
    config = ConfigMock()


# ═══════════════════════════════════════════════════════════════════════════
# DATA CLASSES
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class Step:
    """A single reasoning step within a CoT trace."""
    index: int
    text: str
    start_token_idx: int
    end_token_idx: int
    entropy: float = 0.0          # Average entropy of tokens in step
    token_count: int = 0          # Number of tokens in step


@dataclass
class UIDScores:
    """Trace-level uniformity scores."""
    variance: float               # Global uniformity (lower = more uniform)
    std_dev: float                # Std dev of normalized IDs
    gini: float                   # Distribution inequality
    shannon_evenness: float       # Balance
    local_smoothness: float       # Sum of spikes and falls (lower = smoother)
    spike_count: int = 0
    fall_count: int = 0
    id_sequence: List[float] = field(default_factory=list)       # Raw ID_i (Entropy) per step
    token_entropy_sequence: List[float] = field(default_factory=list) # Raw Entropy per token
    step_texts: List[str] = field(default_factory=list)          # Text of each step
    n_steps: int = 0


# ═══════════════════════════════════════════════════════════════════════════
# STEP SEGMENTATION
# ═══════════════════════════════════════════════════════════════════════════

# Patterns that indicate a new reasoning step
_STEP_PATTERNS = [
    re.compile(r"^(?:Step\s+\d+[.:])"),          # "Step 1:" or "Step 1."
    re.compile(r"^(?:\d+[.)]\s)"),                # "1. " or "1) "
    re.compile(r"^(?:[-*]\s)"),                   # "- " or "* "
    re.compile(r"^(?:First|Second|Third|Next|Then|Finally|Therefore|So|Thus),?\s", re.IGNORECASE),
]

def segment_reasoning_steps(cot_text: str, tokens: list) -> List[Step]:
    """
    Segment a CoT trace into reasoning steps (paragraphs/blocks).
    """
    if not cot_text or not tokens:
        return []

    # 1. Split text into segments
    segments = _split_into_segments(cot_text)
    
    if len(segments) < getattr(config, 'UID_MIN_STEPS', 3):
        # Fallback: Sentence splitting if not enough paragraphs
        segments = _split_into_sentences(cot_text)

    if not segments:
         return []

    # 2. Map segments to tokens
    steps = _map_segments_to_tokens(segments, tokens)
    return steps


def _split_into_segments(text: str) -> List[str]:
    """Split text on double-newlines or step markers."""
    # Try double-newline first
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(paragraphs) >= getattr(config, 'UID_MIN_STEPS', 3):
        return paragraphs

    # Try line-by-line with step markers
    lines = text.split("\n")
    segments = []
    current = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        
        is_new_step = any(p.match(stripped) for p in _STEP_PATTERNS)
        
        if is_new_step and current:
            segments.append("\n".join(current))
            current = [stripped]
        else:
            current.append(stripped)

    if current:
        segments.append("\n".join(current))

    return segments if len(segments) >= getattr(config, 'UID_MIN_STEPS', 3) else paragraphs


def _split_into_sentences(text: str) -> List[str]:
    """Fallback: split on sentence boundaries."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s for s in sentences if len(s) > 10]


def _map_segments_to_tokens(segments: List[str], tokens: list) -> List[Step]:
    """Map text segments to token index ranges using char offset matching."""
    if not tokens:
        return []

    token_texts = [getattr(t, 'text', '') for t in tokens]
    
    # Calculate start char position for each token
    token_char_starts = []
    curr_pos = 0
    for t_txt in token_texts:
        token_char_starts.append(curr_pos)
        curr_pos += len(t_txt)
        
    full_text = "".join(token_texts)
    
    steps = []
    search_start = 0
    
    for i, seg in enumerate(segments):
        # Find segment in full text
        # We use a relaxed search (first 30 chars) to handle minor spacing diffs
        key = seg[:30].strip()
        start_char = full_text.find(key, search_start)
        
        if start_char == -1:
            # Fallback: just continue from where we are
            start_char = search_start
            
        end_char = start_char + len(seg)
        search_start = end_char
        
        # Find token indices covering this char range
        # Start token: first token that starts at or after start_char
        # (or the one containing it)
        start_tok_idx = 0
        for t_i, t_start in enumerate(token_char_starts):
            if t_start <= start_char:
                start_tok_idx = t_i
            else:
                break
                
        # End token: last token ending before or at end_char
        end_tok_idx = len(tokens) - 1
        for t_i in range(start_tok_idx, len(tokens)):
            t_end = token_char_starts[t_i] + len(token_texts[t_i])
            if t_end >= end_char:
                end_tok_idx = t_i
                break
        
        if start_tok_idx <= end_tok_idx:
            steps.append(Step(
                index=i,
                text=seg[:50] + "...",
                start_token_idx=start_tok_idx,
                end_token_idx=end_tok_idx,
                token_count=(end_tok_idx - start_tok_idx + 1)
            ))
            
    return steps


# ═══════════════════════════════════════════════════════════════════════════
# STEP METRICS & SCORES
# ═══════════════════════════════════════════════════════════════════════════

def compute_step_metrics(steps: List[Step], tokens: list) -> List[Step]:
    """
    Compute Entropy for each step.
    ID_i = Mean(Entropy of tokens in step)
    """
    for step in steps:
        if step.token_count <= 0:
            step.entropy = 0.0
            continue
            
        # Extract entropies
        # Assuming token object has .entropy attribute
        subset = tokens[step.start_token_idx : step.end_token_idx+1]
        entropies = [getattr(t, 'entropy', 0.0) or 0.0 for t in subset]
        
        if entropies:
            step.entropy = sum(entropies) / len(entropies)
        else:
            step.entropy = 0.0
            
    return steps


def _min_max_normalize(values: List[float]) -> List[float]:
    if not values:
        return []
    mn, mx = min(values), max(values)
    if mx == mn:
        return [0.5] * len(values)
    return [(v - mn) / (mx - mn) for v in values]


def _gini_coefficient(values: List[float]) -> float:
    if len(values) < 2: return 0.0
    arr = sorted(values)
    n = len(arr)
    total = sum(arr)
    if total == 0: return 0.0
    
    numer = sum((2 * (i + 1) - n - 1) * val for i, val in enumerate(arr))
    return numer / (n * total)


def _shannon_evenness(values: List[float]) -> float:
    if len(values) < 2: return 0.0
    total = sum(values)
    if total == 0: return 0.0
    
    # Normalize to probability distribution
    probs = [v / total for v in values]
    h = -sum(p * math.log(p) for p in probs if p > 0)
    h_max = math.log(len(values))
    return h / h_max if h_max > 0 else 0.0


def compute_uid_scores(steps: List[Step], token_entropies: List[float] = None) -> UIDScores:
    """
    Compute global UID scores: Variance, Gini, Shannon, Local Smoothness.
    """
    raw_ids = [s.entropy for s in steps]
    texts = [s.text for s in steps]
    if len(steps) < getattr(config, 'UID_MIN_STEPS', 3):
        return UIDScores(0.0, 0.0, 0.0, 0.0, 0.0, n_steps=len(steps), id_sequence=raw_ids, token_entropy_sequence=token_entropies or [], step_texts=texts)
    norm_ids = _min_max_normalize(raw_ids)

    # 1. Global Uniformity
    variance = float(np.var(norm_ids))
    std_dev = float(np.std(norm_ids))
    gini = _gini_coefficient(norm_ids)
    shannon = _shannon_evenness(norm_ids)

    # 2. Local Smoothness (Spikes/Falls)
    # Calculate deltas
    deltas = [norm_ids[i] - norm_ids[i-1] for i in range(1, len(norm_ids))]
    
    spike_count = 0
    fall_count = 0
    
    if deltas:
        mu_d = np.mean(deltas)
        sigma_d = np.std(deltas)
        k = 3.0  # Threshold multiplier (can be moved to config)
        
        upper_thresh = mu_d + k * sigma_d
        lower_thresh = mu_d - k * sigma_d
        
        for d in deltas:
            if d > upper_thresh:
                spike_count += 1
            elif d < lower_thresh:
                fall_count += 1
                
    local_smoothness = float(spike_count + fall_count)

    return UIDScores(
        variance=variance,
        std_dev=std_dev,
        gini=gini,
        shannon_evenness=shannon,
        local_smoothness=local_smoothness,
        spike_count=spike_count,
        fall_count=fall_count,
        id_sequence=raw_ids,
        token_entropy_sequence=token_entropies or [],
        step_texts=texts,
        n_steps=len(steps)
    )


# ═══════════════════════════════════════════════════════════════════════════
# FULL PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

def compute_uid(cot_text: str, tokens: list, weights=None) -> UIDScores:
    """
    Compute UID from text and tokens.
    weights arg is kept for backward compatibility but ignored.
    """
    steps = segment_reasoning_steps(cot_text, tokens)
    steps = compute_step_metrics(steps, tokens)
    
    # Extract all token entropies for storage/plotting
    all_entropies = [getattr(t, 'entropy', 0.0) or 0.0 for t in tokens]
    
    return compute_uid_scores(steps, token_entropies=all_entropies)


def uid_scores_to_dict(scores: UIDScores) -> dict:
    """Convert UIDScores to a dictionary for JSON serialization."""
    if not scores:
        return None
    return {
        "uid_variance": float(scores.variance),
        "uid_std_dev": float(scores.std_dev),
        "uid_gini": float(scores.gini),
        "uid_shannon_evenness": float(scores.shannon_evenness),
        "uid_local_smoothness": float(scores.local_smoothness),
        "uid_spike_count": int(scores.spike_count),
        "uid_fall_count": int(scores.fall_count),
        "uid_id_sequence": [float(x) for x in scores.id_sequence],
        "uid_token_entropy_sequence": [float(x) for x in scores.token_entropy_sequence],
        "uid_step_texts": scores.step_texts,
        "uid_n_steps": int(scores.n_steps),
    }


# ═══════════════════════════════════════════════════════════════════════════
# PLOTTING
# ═══════════════════════════════════════════════════════════════════════════

def _add_text_panel(fig, ax_text, trace_meta, step_data):
    """Add text panel showing small snippet for all plotted traces."""
    if not trace_meta:
        return

    ax_text.axis("off")
    import textwrap
    
    header_y = 1.0
    line_height = 0.045
    text_y = header_y
    
    # 1. Gold Answer Header
    # Get the expected_output from the first trace_meta
    expected_output = "(Unknown)"
    if trace_meta:
        first_meta = list(trace_meta.values())[0]
        expected_output = first_meta.get("expected_output", "(Unknown)")
        
    ax_text.text(0.0, text_y, f"GOLD ANSWER:", fontweight="bold", fontsize=11, transform=ax_text.transAxes)
    text_y -= line_height
    
    expected_lines = textwrap.wrap(str(expected_output), width=120)
    for line in expected_lines[:3]: # limit to 3 lines
        ax_text.text(0.0, text_y, line, fontsize=10, fontfamily="monospace", color="black", transform=ax_text.transAxes)
        text_y -= line_height * 0.8
        
    if len(expected_lines) > 3:
        ax_text.text(0.0, text_y, "...", fontsize=10, fontfamily="monospace", color="black", transform=ax_text.transAxes)
        text_y -= line_height * 0.8
        
    text_y -= 0.02 # Space before conditions
    
    for cond in sorted(trace_meta.keys()):
        meta = trace_meta[cond]
        scores = step_data.get(cond)
        if not scores:
            continue
        
        raw_status = meta.get("status", "unknown").lower()
        
        if raw_status == "correct":
            status = "CORRECT"
            status_color = "green"
        elif raw_status == "incorrect":
            status = "INCORRECT"
            status_color = "red"
        elif raw_status == "time":
            status = "TIME OUT"
            status_color = "blue"
        elif raw_status == "format":
            status = "FORMAT ERROR"
            status_color = "orange"
        else:
            status = "UNKNOWN"
            status_color = "gray"
        
        # Condition Header
        ax_text.text(0.0, text_y, f"[{cond}] STATUS: {status} | Steps: {scores.n_steps} | Var: {scores.variance:.4f}", color=status_color, fontweight="bold", fontsize=10, transform=ax_text.transAxes)
        text_y -= line_height
        
        # Extracted Answer
        ans = meta.get("answer_text", "").strip()
        ans = ans.replace("</think>", "").replace("<think>", "").strip()
        ans_preview = ans.split("\n")[0]
        if len(ans_preview) > 80:
            ans_preview = ans_preview[:80] + "..."
        if not ans_preview:
            ans_preview = "(empty)"
            
        ax_text.text(0.0, text_y, f"EXTRACTED: {ans_preview}", fontsize=9, transform=ax_text.transAxes)
        text_y -= line_height
        
        # Trace Snippet
        cot = meta.get("cot_text", "").strip()
        cot = cot.replace("</think>", "").replace("<think>", "").strip()
        
        if not cot:
            cot = "(no reasoning trace)"
            
        lines = textwrap.wrap(cot, width=120)
        full_len = len(lines)
        lines = lines[:2]
        if full_len > 2:
            lines[-1] += " ... [see trace.md for full text]"
            
        for line in lines:
            ax_text.text(0.0, text_y, line, fontsize=8, fontfamily="monospace", color="#444444", transform=ax_text.transAxes)
            text_y -= line_height * 0.7
            
        text_y -= 0.03 # Space before next condition

def plot_step_entropy(step_data: Dict[str, UIDScores], task_id: str, level: str, output_path: str, trace_meta=None):
    """
    Plot Step vs. Entropy (ID) WITH Text Panel.
    step_data: {condition: UIDScores}
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    import numpy as np
    
    # Taller figure for text panel
    fig = plt.figure(figsize=(14, 16))
    gs = GridSpec(2, 1, height_ratios=[1, 2]) # Plot top (smaller), Text bottom (larger)
    
    ax_plot = fig.add_subplot(gs[0])
    ax_text = fig.add_subplot(gs[1])
    
    colors = {
        "S1": "red", "S2": "blue", "S2+": "green", "BASELINE": "gray",
        "S2_TOKEN_LIMIT_256": "#d62728",
        "S2_TOKEN_LIMIT_512": "#ff7f0e",
        "S2_TOKEN_LIMIT_1024": "#1f77b4",
        "S2_TOKEN_LIMIT_10000": "#2ca02c"
    }
    
    # Check if we only have one trace to plot, or multiple. 
    # If one trace, we can use the exact styling of Figure 11 (green lines, arrows).
    # If multiple, we use the condition-specific colors for the lines.
    is_single_trace = len([s for s in step_data.values() if s.id_sequence]) == 1
    
    # Plotting
    for cond, scores in step_data.items():
        if not scores.id_sequence:
            continue
            
        x = np.arange(1, len(scores.id_sequence) + 1)
        y = np.array(scores.id_sequence)
        
        mu = np.mean(y)
        sigma = np.std(y)
        outlier_thresh = mu + 2 * sigma
        
        # Identify outliers
        outlier_mask = y > outlier_thresh
        outliers_x = x[outlier_mask]
        outliers_y = y[outlier_mask]
        
        line_color = "#2ca02c" if is_single_trace else colors.get(cond, "black")
        
        # Stem plot aesthetics: vertical lines to each point
        ax_plot.vlines(x, 0, y, color=line_color, alpha=0.7, linewidth=2)
        
        # Markers for normal points
        label_text = "Entropy" if is_single_trace else f"{cond} Entropy"
        ax_plot.plot(x, y, marker='^', linestyle='None', color=line_color, markersize=6, label=label_text)
        
        # Threshold line
        thresh_label = f"Threshold ({mu:.3f})" if is_single_trace else f"{cond} Threshold ({mu:.3f})"
        ax_plot.axhline(mu, color='black' if is_single_trace else line_color, linestyle='--', alpha=0.7, label=thresh_label)
        
        # Outlier threshold line
        outlier_thresh_label = f"Outlier Threshold ($\mu+2\sigma$={outlier_thresh:.3f})" if is_single_trace else f"{cond} Outlier Threshold ($\mu+2\sigma$={outlier_thresh:.3f})"
        outlier_color = "#d62728" if is_single_trace else line_color
        ax_plot.axhline(outlier_thresh, color=outlier_color, linestyle=':', linewidth=2, label=outlier_thresh_label)
        
        # Outlier markers
        outlier_label = f"Outliers ({len(outliers_x)})" if is_single_trace else f"{cond} Outliers ({len(outliers_x)})"
        if len(outliers_x) > 0:
            ax_plot.plot(outliers_x, outliers_y, marker='X', linestyle='None', color=outlier_color, markersize=10, label=outlier_label)
            
            # Annotate outliers with yellow box
            for ox, oy in zip(outliers_x, outliers_y):
                ax_plot.annotate(
                    f"Step {ox}", 
                    xy=(ox, oy), 
                    xytext=(5, 5), 
                    textcoords='offset points', 
                    bbox=dict(boxstyle="round,pad=0.3", fc="yellow", ec="black", alpha=0.6, lw=0.5),
                    fontsize=8,
                    color="black",
                    zorder=10
                )
        else:
            # Add to legend even if empty to match style requirements
            ax_plot.plot([], [], marker='X', linestyle='None', color=outlier_color, markersize=10, label=outlier_label)
        
    ax_plot.set_xlabel("Step Index", fontsize=11)
    ax_plot.set_ylabel("ID Score", fontsize=11)
    
    # If trace_meta has model details, we can add it to title
    model_str = ""
    if trace_meta:
        first_cond = list(trace_meta.keys())[0]
        meta = trace_meta[first_cond]
        model_str = meta.get("model", "") + " : " if meta.get("model") else ""
        
    ax_plot.set_title(f"{model_str}ID Scores Across Steps for {task_id}_{level} with Outliers", fontweight="bold", fontsize=13)
    
    # Put legend in upper right
    ax_plot.legend(loc="upper right", framealpha=0.9)
    ax_plot.grid(True, alpha=0.3)
    
    # Text Panel (Show all conditions in snippet format)
    if trace_meta:
        _add_text_panel(fig, ax_text, trace_meta, step_data)
    else:
        ax_text.axis("off")
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_token_entropy(token_metas: list, task_id: str, level: str, output_path: str):
    """
    Plot Token Index vs. Entropy WITH Text Panel.
    token_metas: List of (condition, tokens_list, meta_dict, scores)
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    
    fig = plt.figure(figsize=(12, 14))
    gs = GridSpec(2, 1, height_ratios=[1, 1.5])
    
    ax_plot = fig.add_subplot(gs[0])
    ax_text = fig.add_subplot(gs[1])
    
    colors = {
        "S1": "red", "S2": "blue", "S2+": "green", "BASELINE": "gray",
        "S2_TOKEN_LIMIT_256": "#d62728",
        "S2_TOKEN_LIMIT_512": "#ff7f0e",
        "S2_TOKEN_LIMIT_1024": "#1f77b4",
        "S2_TOKEN_LIMIT_10000": "#2ca02c"
    }
    
    # Plotting
    for cond, tokens, _, _ in token_metas:
        if not tokens:
            continue
            
        # Extract ID (token index) and Entropy
        # Assuming token objects have .entropy
        x = [t.position for t in tokens] if hasattr(tokens[0], 'position') else range(len(tokens))
        y = [getattr(t, 'entropy', 0.0) or 0.0 for t in tokens]
        
        # Smooth with moving average (window 5)
        import pandas as pd
        y_series = pd.Series(y)
        y_smooth = y_series.rolling(window=5, min_periods=1).mean()
        
        ax_plot.plot(x, y_smooth, label=f"{cond} (Smoothed)", color=colors.get(cond, "black"), alpha=0.8, linewidth=1)
        # Also plot raw faint
        ax_plot.plot(x, y, color=colors.get(cond, "black"), alpha=0.15)
        
    ax_plot.set_xlabel("Token Index")
    ax_plot.set_ylabel("Token Entropy")
    ax_plot.set_title(f"Token-Level Entropy: {task_id} ({level})")
    ax_plot.legend()
    ax_plot.grid(True, alpha=0.3)
    
    # Text Panel (Prefer S2 for token plot as it usually has traces)
    target_entry = next((x for x in token_metas if x[0] == "S2"), None)
    if not target_entry and token_metas:
        target_entry = token_metas[0]
        
    if target_entry:
        cond, _, meta, scores = target_entry
        _tm = {cond: meta}
        _sd = {cond: scores}
        _add_text_panel(fig, ax_text, _tm, _sd)
    else:
        ax_text.axis("off")
        
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_uid_comparison(
    summary_df,
    output_path: str,
    title_suffix: str = "",
):
    """
    Bar charts: Comprehensive UID Metrics by condition × obfuscation level.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import math

    metrics = [
        ("uid_variance", "UID Variance"),
        ("uid_std_dev", "Standard Deviation"),
        ("uid_gini", "Gini Coefficient"),
        ("uid_shannon_evenness", "Shannon Evenness"),
        ("uid_spike_count", "Spike Count"),
        ("uid_fall_count", "Fall Count"),
        ("uid_local_smoothness", "Local Smoothness"),
        ("uid_n_steps", "Number of Steps"),
        ("uid_mean_step_entropy", "Mean Step Entropy"),
    ]

    # Filter metrics to only those present in the dataframe
    metrics = [m for m in metrics if m[0] in summary_df.columns]
    
    if not metrics:
        return

    n_metrics = len(metrics)
    n_cols = 3
    n_rows = math.ceil(n_metrics / n_cols)

    conditions = sorted(summary_df["condition"].unique())
    num_conditions = len(conditions)
    fig_width = min(36, max(18, num_conditions * 1.5))
    fig_height = max(6, n_rows * 5)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_width, fig_height))
    if n_rows == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    level_colors = {
        "L0": "#3498db", "L1": "#e67e22", "L1b": "#e74c3c",
        "L2": "#9b59b6", "L3": "#2c3e50",
    }

    levels = sorted(summary_df["obfuscation_level"].unique())
    width = 0.8 / len(levels)

    for i, (col, title) in enumerate(metrics):
        ax = axes[i]
        
        for j, level in enumerate(levels):
            vals = []
            for cond in conditions:
                mask = (summary_df["condition"] == cond) & \
                       (summary_df["obfuscation_level"] == level)
                if mask.any():
                    v = summary_df.loc[mask, col].values
                    vals.append(v[0] if len(v) > 0 else 0)
                else:
                    vals.append(0)

            x = np.arange(len(conditions)) + j * width
            ax.bar(x, vals, width, label=level,
                   color=level_colors.get(level, "#999"), alpha=0.8)

        ax.set_xticks(np.arange(len(conditions)) + width * (len(levels) - 1) / 2)
        ax.set_xticklabels(conditions, rotation=45, ha='right', rotation_mode='anchor')
        ax.set_title(title, fontsize=13)
        if i == 0: # Only put legend on first plot to save space
            ax.legend(title="Level", fontsize=9)
        ax.grid(True, axis="y", alpha=0.3)

    # Hide any unused subplots
    for i in range(n_metrics, len(axes)):
        axes[i].set_visible(False)

    plt.suptitle(f"UID Metrics by Condition × Obfuscation Level{title_suffix}", fontsize=14, y=1.02)
    plt.tight_layout()

    import os

    import os
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")
