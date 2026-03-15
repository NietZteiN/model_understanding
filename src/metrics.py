"""
Metric computation for the Dual-System LLM Smoke Test.

Pure functions: data in → metrics out. No model dependency.
Computes perplexity spikes (atoms), entropy decay (S2 signature),
CoT metrics, and answer correctness.
"""

import math
import re
import ast
from dataclasses import dataclass, field
from typing import List, Optional
from scipy import stats

from src import config
from src.inference import InferenceResult, TokenInfo
from src.uid import UIDScores, compute_uid, uid_scores_to_dict
from src.utils import extract_final_answer, extract_memorized_key


# ═══════════════════════════════════════════════════════════════════════════
# METRIC DATA CLASSES
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class SpikeMetrics:
    """Perplexity spike analysis (Atoms of Confusion)."""
    atom_spike_rate: float              # #spikes / #tokens
    identifier_spike_fraction: float    # #identifier_spikes / #total_spikes
    spike_count: int
    identifier_spike_count: int
    spike_tokens: List[dict] = field(default_factory=list)  # Simplified for JSON
    spike_positions: List[int] = field(default_factory=list)
    median_ppl: float = 0.0
    mad_ppl: float = 0.0


@dataclass
class EntropyDecayMetrics:
    """System 2 signature: smooth entropy decay analysis."""
    decay_rho: float                    # SpearmanCorr(t, H_t) — negative = good
    decay_p_value: float                # p-value for the correlation
    delta_volatility: float             # std(ΔH_t)
    smooth_decay: bool                  # Binary indicator
    mean_entropy: float                 # Macro-level aggregate
    entropy_trace: List[float] = field(default_factory=list)


@dataclass
class CoTMetrics:
    """Chain-of-thought analysis."""
    cot_token_count: int
    cot_char_count: int
    answer_token_count: int
    answer_char_count: int
    generation_time_ms: float


@dataclass
class AocRegion:
    start_char_idx: int
    end_char_idx: int
    text: str
    ast_type: str
    avg_ppl: float
    max_ppl: float
    overlaps_human_annotation: bool = False
    overlapped_label: str = ""


@dataclass
class AocMetrics:
    sequence_avg_ppl: float
    sequence_pr_norm: float
    total_regions_found: int
    regions: List[AocRegion] = field(default_factory=list)


@dataclass
class AllMetrics:
    """Combined metrics for a single run."""
    correct: bool
    spike: SpikeMetrics
    entropy_decay: EntropyDecayMetrics
    cot: CoTMetrics
    loss: float = 0.0
    perplexity_score: float = 0.0
    self_certainty: float = 0.0
    logprob_score: float = 0.0
    uid: Optional[UIDScores] = None
    aoc: Optional[AocMetrics] = None


# ═══════════════════════════════════════════════════════════════════════════
# PERPLEXITY SPIKE DETECTION (Atoms of Confusion)
# ═══════════════════════════════════════════════════════════════════════════

def compute_spike_metrics(tokens: List[TokenInfo],
                          k: float = None,
                          top_percent: float = None) -> SpikeMetrics:
    """
    Detect perplexity spikes in a token sequence.

    A token is flagged as a spike if:
    1. ppl_t > median(ppl) + k * MAD(ppl), OR
    2. ppl_t is in the top X% of all perplexity values

    Args:
        tokens: List of TokenInfo with .ppl and .is_identifier populated
        k: MAD multiplier threshold (default from config)
        top_percent: Top percentile threshold (default from config)

    Returns:
        SpikeMetrics with spike rate and identifier fraction
    """
    if k is None:
        k = config.SPIKE_K
    if top_percent is None:
        top_percent = config.SPIKE_TOP_PERCENT

    if not tokens:
        return SpikeMetrics(
            atom_spike_rate=0.0,
            identifier_spike_fraction=0.0,
            spike_count=0,
            identifier_spike_count=0,
        )

    ppls = [t.ppl for t in tokens]
    n = len(ppls)

    # Robust statistics
    sorted_ppls = sorted(ppls)
    median_ppl = sorted_ppls[n // 2]
    deviations = sorted([abs(p - median_ppl) for p in ppls])
    mad_ppl = deviations[n // 2]  # Median Absolute Deviation

    # Threshold
    spike_threshold = median_ppl + k * mad_ppl

    # Top percentile threshold
    top_n = max(1, int(n * top_percent))
    top_threshold = sorted_ppls[-top_n] if top_n < n else float('inf')

    # Find spikes
    spike_tokens = []
    spike_positions = []
    identifier_spike_count = 0

    for t in tokens:
        is_spike = t.ppl > spike_threshold or t.ppl >= top_threshold
        if is_spike:
            spike_tokens.append({
                "text": t.text,
                "position": t.position,
                "ppl": t.ppl,
                "logprob": t.logprob,
                "is_identifier": t.is_identifier,
            })
            spike_positions.append(t.position)
            if t.is_identifier:
                identifier_spike_count += 1

    spike_count = len(spike_tokens)
    atom_spike_rate = spike_count / n if n > 0 else 0.0
    identifier_spike_fraction = (
        identifier_spike_count / spike_count if spike_count > 0 else 0.0
    )

    return SpikeMetrics(
        atom_spike_rate=atom_spike_rate,
        identifier_spike_fraction=identifier_spike_fraction,
        spike_count=spike_count,
        identifier_spike_count=identifier_spike_count,
        spike_tokens=spike_tokens,
        spike_positions=spike_positions,
        median_ppl=median_ppl,
        mad_ppl=mad_ppl,
    )


# ═══════════════════════════════════════════════════════════════════════════
# ENTROPY DECAY (System 2 Signature)
# ═══════════════════════════════════════════════════════════════════════════

def compute_entropy_decay(tokens: List[TokenInfo],
                          rho_threshold: float = None,
                          vol_threshold: float = None) -> EntropyDecayMetrics:
    """
    Analyze entropy decay pattern in a reasoning trace.

    System 2 signature: entropy decreases smoothly over the trace.
    Failures: entropy is flat (no progress) or has erratic spikes.

    Args:
        tokens: List of TokenInfo with .entropy populated
        rho_threshold: Minimum decay correlation (default from config)
        vol_threshold: Maximum volatility (default from config)

    Returns:
        EntropyDecayMetrics with decay correlation and smooth_decay indicator
    """
    if rho_threshold is None:
        rho_threshold = config.SMOOTH_DECAY_RHO_THRESHOLD
    if vol_threshold is None:
        vol_threshold = config.SMOOTH_DECAY_VOL_THRESHOLD

    entropy_trace = [t.entropy for t in tokens]

    if len(entropy_trace) < 5:
        return EntropyDecayMetrics(
            decay_rho=0.0,
            decay_p_value=1.0,
            delta_volatility=0.0,
            smooth_decay=False,
            mean_entropy=sum(entropy_trace) / max(len(entropy_trace), 1),
            entropy_trace=entropy_trace,
        )

    n = len(entropy_trace)

    # Spearman correlation between position and entropy
    positions = list(range(n))
    rho, p_value = stats.spearmanr(positions, entropy_trace)

    # Volatility: std of first differences
    deltas = [entropy_trace[i+1] - entropy_trace[i] for i in range(n - 1)]
    delta_volatility = (sum(d**2 for d in deltas) / len(deltas)) ** 0.5  # std

    # Smooth decay indicator
    smooth_decay = (rho < rho_threshold) and (delta_volatility < vol_threshold)

    mean_entropy = sum(entropy_trace) / n

    return EntropyDecayMetrics(
        decay_rho=rho,
        decay_p_value=p_value,
        delta_volatility=delta_volatility,
        smooth_decay=smooth_decay,
        mean_entropy=mean_entropy,
        entropy_trace=entropy_trace,
    )


# ═══════════════════════════════════════════════════════════════════════════
# COT METRICS
# ═══════════════════════════════════════════════════════════════════════════

def compute_cot_metrics(result: InferenceResult) -> CoTMetrics:
    """Compute chain-of-thought metrics from an inference result."""
    # Estimate answer tokens if not provided (approx 4 chars/token or whitespace split)
    # Since metrics.py doesn't have the tokenizer, we use a simple heuristic or just split
    answer_tokens = len(result.answer_text.split()) if result.answer_text else 0
    
    return CoTMetrics(
        cot_token_count=result.cot_token_count,
        cot_char_count=len(result.cot_text),
        answer_token_count=answer_tokens,
        answer_char_count=len(result.answer_text),
        generation_time_ms=result.generation_time_ms,
    )


# ═══════════════════════════════════════════════════════════════════════════
# ANSWER CORRECTNESS
# ═══════════════════════════════════════════════════════════════════════════

def normalize_for_compare(x: str) -> str:
    """Normalize a string for comparison: strip, lowercase, remove quotes."""
    x = str(x).strip()
    # Remove surrounding quotes
    if (x.startswith('"') and x.endswith('"')) or \
       (x.startswith("'") and x.endswith("'")):
        x = x[1:-1]
    return x.lower().strip()


def extract_answer(raw_output: str) -> str:
    """
    Extract the final answer from model output.

    Tries multiple strategies:
    0. Look for <final_answer> XML tag (highest priority)
    1. Look for "output:" or "answer:" markers
    2. Take the last line
    3. Return the whole thing
    """
    text = raw_output.strip()

    # Strategy 0: XML tag extraction (highest priority)
    xml_answer = extract_final_answer(text)
    # Only use XML answer if it differs from the full text (i.e. tag was found)
    if xml_answer and xml_answer != text:
        return xml_answer

    # Strategy 0b: \boxed{} pattern (common in math-trained models like DeepSeek-R1)
    boxed_match = re.search(r'\\boxed\{(.+?)\}', text)
    if boxed_match:
        return boxed_match.group(1).strip()

    # Strategy 0c: JSON answer format (from FORMAT_TAX condition)
    json_match = re.search(r'\{\s*"answer"\s*:\s*"([^"]+)"\s*\}', text, re.IGNORECASE)
    if json_match:
        return json_match.group(1).strip()

    # Strategy 1: Explicit markers
    for marker in ["output:", "answer:", "result:", "the output is", "returns"]:
        idx = text.lower().rfind(marker)
        if idx != -1:
            answer = text[idx + len(marker):].strip()
            # Take first line after marker
            answer = answer.split("\n")[0].strip()
            if answer:
                return answer

    # Strategy 2: Last non-empty line
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if lines:
        return lines[-1]

    return text


def is_answer_correct(predicted: str, gold: str) -> bool:
    """
    Multi-stage comparison between predicted and gold answer.

    Args:
        predicted: Raw model output (will be extracted)
        gold: Expected answer string

    Returns:
        True if the prediction matches the gold answer
    """
    pred_extracted = extract_answer(predicted)

    # Stage 1: Exact match after normalization
    if normalize_for_compare(pred_extracted) == normalize_for_compare(gold):
        return True

    # Stage 2: Try parsing as Python literals
    try:
        pred_val = ast.literal_eval(pred_extracted)
        gold_val = ast.literal_eval(gold)
        if pred_val == gold_val:
            return True
    except (ValueError, SyntaxError):
        pass

    # Stage 3: Numeric comparison with tolerance
    try:
        pred_num = float(pred_extracted)
        gold_num = float(gold)
        if abs(pred_num - gold_num) < 1e-6:
            return True
    except (ValueError, TypeError):
        pass

    # Stage 4: String containment (gold in prediction)
    gold_norm = normalize_for_compare(gold)
    pred_norm = normalize_for_compare(pred_extracted)
    if gold_norm and gold_norm in pred_norm:
        return True

    return False


# ═══════════════════════════════════════════════════════════════════════════
# COMBINED METRICS
# ═══════════════════════════════════════════════════════════════════════════

def compute_all_metrics(result: InferenceResult,
                        gold_answer: str) -> AllMetrics:
    """
    Compute all metrics for a single inference result.

    Args:
        result: InferenceResult from inference.py
        gold_answer: Expected answer string

    Returns:
        AllMetrics combining correctness, spikes, entropy, and CoT
    """
    correct = is_answer_correct(result.answer_text, gold_answer)
    spike = compute_spike_metrics(result.tokens)
    entropy_decay = compute_entropy_decay(result.tokens)
    cot = compute_cot_metrics(result)

    # UID — requires CoT text and tokens with logprobs
    uid_scores = None
    if result.cot_text and result.tokens:
        uid_scores = compute_uid(result.cot_text, result.tokens)

    # Compute average self_certainty and logprob_score
    self_certainty = 0.0
    if result.tokens:
        self_certainty = sum(t.self_certainty for t in result.tokens) / len(result.tokens)
        
    logprob_score = 0.0
    if result.raw_logprobs:
        logprob_score = sum(result.raw_logprobs) / len(result.raw_logprobs)

    # Compute loss (mean NLL) and perplexity score (exp(loss))
    loss = 0.0
    perplexity_score = 0.0
    
    if result.raw_logprobs:
        # loss = -1 * mean(logprobs)
        loss = -logprob_score
        perplexity_score = math.exp(loss)

    return AllMetrics(
        correct=correct,
        spike=spike,
        entropy_decay=entropy_decay,
        cot=cot,
        loss=loss,
        perplexity_score=perplexity_score,
        self_certainty=self_certainty,
        logprob_score=logprob_score,
        uid=uid_scores,
    )


# ═══════════════════════════════════════════════════════════════════════════
# SERIALIZATION
# ═══════════════════════════════════════════════════════════════════════════

def metrics_to_dict(metrics: AllMetrics) -> dict:
    """Convert AllMetrics to a JSON-serializable dictionary."""
    return {
        "correct": bool(metrics.correct),
        "spike": {
            "atom_spike_rate": float(metrics.spike.atom_spike_rate),
            "identifier_spike_fraction": float(metrics.spike.identifier_spike_fraction),
            "spike_count": int(metrics.spike.spike_count),
            "identifier_spike_count": int(metrics.spike.identifier_spike_count),
            "spike_positions": [int(p) for p in metrics.spike.spike_positions],
            "spike_tokens": metrics.spike.spike_tokens,  # Tokens are already dicts with std types
            "median_ppl": float(metrics.spike.median_ppl),
            "mad_ppl": float(metrics.spike.mad_ppl),
        },
        "entropy_decay": {
            "decay_rho": float(metrics.entropy_decay.decay_rho),
            "decay_p_value": float(metrics.entropy_decay.decay_p_value),
            "delta_volatility": float(metrics.entropy_decay.delta_volatility),
            "smooth_decay": bool(metrics.entropy_decay.smooth_decay),
            "mean_entropy": float(metrics.entropy_decay.mean_entropy),
            # entropy_trace omitted by default (large) — save separately
        },
        "cot": {
            "cot_token_count": int(metrics.cot.cot_token_count),
            "cot_char_count": int(metrics.cot.cot_char_count),
            "answer_token_count": int(metrics.cot.answer_token_count),
            "answer_char_count": int(metrics.cot.answer_char_count),
            "generation_time_ms": float(metrics.cot.generation_time_ms),
        },
        "loss": float(metrics.loss),
        "perplexity_score": float(metrics.perplexity_score),
        "self_certainty": float(metrics.self_certainty),
        "logprob_score": float(metrics.logprob_score),
        "uid": uid_scores_to_dict(metrics.uid) if metrics.uid else None,
        "aoc": {
            "sequence_avg_ppl": float(metrics.aoc.sequence_avg_ppl),
            "sequence_pr_norm": float(metrics.aoc.sequence_pr_norm),
            "total_regions_found": int(metrics.aoc.total_regions_found),
            "regions": [
                {
                    "start_char_idx": r.start_char_idx,
                    "end_char_idx": r.end_char_idx,
                    "text": r.text,
                    "ast_type": r.ast_type,
                    "avg_ppl": r.avg_ppl,
                    "max_ppl": r.max_ppl,
                    "overlaps_human_annotation": r.overlaps_human_annotation,
                    "overlapped_label": r.overlapped_label
                } for r in metrics.aoc.regions
            ]
        } if metrics.aoc else None,
    }
