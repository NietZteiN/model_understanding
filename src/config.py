"""
Central configuration for the Dual-System LLM Smoke Test pipeline.

All experimental parameters (models, prompts, thresholds, paths) live here.
Other modules import from this file — change once, update everywhere.
"""

import os

# ═══════════════════════════════════════════════════════════════════════════
# PROJECT PATHS
# ═══════════════════════════════════════════════════════════════════════════

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PROMPTS_DIR = os.path.join(PROJECT_ROOT, "prompts")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "figures")

# ── Experiment-scoped result directories ──
DEFAULT_EXPERIMENT = "default"

def get_experiment_dirs(experiment: str = None) -> dict:
    """Get result directories scoped to an experiment name.

    Args:
        experiment: Experiment name (e.g. "pilot_feb13", "exp_a_accuracy").
                    Creates results/{experiment}/raw/ and results/{experiment}/processed/.

    Returns:
        Dict with keys: 'raw', 'processed', 'root'
    """
    if experiment is None:
        experiment = DEFAULT_EXPERIMENT
    exp_root = os.path.join(RESULTS_DIR, experiment)
    return {
        "root": exp_root,
        "raw": os.path.join(exp_root, "raw"),
        "processed": os.path.join(exp_root, "processed"),
    }

# Backward-compatible defaults (point to results/default/)
RAW_RESULTS_DIR = get_experiment_dirs()["raw"]
PROCESSED_RESULTS_DIR = get_experiment_dirs()["processed"]

SMOKE_TEST_TASKS_FILE = os.path.join(DATA_DIR, "smoke_test_tasks.json")
MANUAL_LABELS_FILE = os.path.join(DATA_DIR, "manual_labels.json")

# ═══════════════════════════════════════════════════════════════════════════
# DATASET SOURCES (via symlinks in data/)
# ═══════════════════════════════════════════════════════════════════════════

DATASET_PATHS = {
    "cruxeval_python": os.path.join(DATA_DIR, "cruxeval_python"),
    "humaneval_js": os.path.join(DATA_DIR, "humaneval_js"),
    "humaneval_python": os.path.join(DATA_DIR, "humaneval_python"),
    "javascript_human": os.path.join(DATA_DIR, "javascript_human"),
    "python_human": os.path.join(DATA_DIR, "python_human"),
}

# Filename patterns per dataset source and obfuscation level
DATASET_FILE_PATTERNS = {
    "cruxeval_python": "cruxeval_io_dataset_{level}.json",
    "humaneval_js": "js_io_dataset_{level}.json",
    "humaneval_python": "python_io_dataset_{level}.json",
    # Human datasets have more varied naming — handled in data_loader.py
}

OBFUSCATION_LEVELS = ["L0", "L1", "L1b", "L2", "L3"]

# ═══════════════════════════════════════════════════════════════════════════
# MODEL REGISTRY
# ═══════════════════════════════════════════════════════════════════════════

MODELS = {
    # Primary 7B models (local inference with logprobs)
    "deepseek-r1-distill-qwen-7b": {
        "hf_name": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "backend": "local",       # "local" | "api"
        "logprobs": True,
        "role": "reasoning",
    },
    "deepseek-r1-distill-qwen-1.5b": {
        "hf_name": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        "backend": "local",
        "logprobs": True,
        "role": "reasoning",
    },
    "phi-4-mini-flash-reasoning": {
        "hf_name": "microsoft/Phi-4-mini-flash-reasoning",
        "backend": "local",
        "logprobs": True,
        "role": "reasoning",
    },
    "smollm3-3b": {
        "hf_name": "HuggingFaceTB/SmolLM3-3B",
        "backend": "local",
        "logprobs": True,
        "role": "reasoning",
    },
    "qwen3-0.6b": {
        "hf_name": "Qwen/Qwen3-0.6B",
        "backend": "local",
        "logprobs": True,
        "role": "reasoning",
    },
    "qwen-0.5b": {
        "hf_name": "Qwen/Qwen2.5-0.5B-Instruct",
        "backend": "local",
        "logprobs": True,
        "role": "baseline",
    },
    "qwen-7b": {
        "hf_name": "Qwen/Qwen2.5-7B-Instruct",
        "backend": "local",
        "logprobs": True,
        "role": "baseline",
    },
    "qwen-7b-coder": {
        "hf_name": "Qwen/Qwen2.5-Coder-7B-Instruct",
        "backend": "local",
        "logprobs": True,
        "role": "code-specialist",
    },
    "deepseek-coder-6.7b": {
        "hf_name": "deepseek-ai/deepseek-coder-6.7b-instruct",
        "backend": "local",
        "logprobs": True,
        "role": "code-specialist",
    },
    "codellama-7b": {
        "hf_name": "codellama/CodeLlama-7b-Instruct-hf",
        "backend": "local",
        "logprobs": True,
        "role": "code-specialist",
    },
    "meta-llama-3-8b-instruct": {
        "hf_name": "meta-llama/Meta-Llama-3-8B-Instruct",
        "backend": "local",
        "logprobs": True,
        "role": "baseline",
    },
    "llama-3.1-8b-instruct": {
        "hf_name": "meta-llama/Llama-3.1-8B-Instruct",
        "backend": "local",
        "logprobs": True,
        "role": "baseline",
    },
    "phi-3.5-mini-instruct": {
        "hf_name": "microsoft/Phi-3.5-mini-instruct",
        "backend": "local",
        "logprobs": True,
        "role": "baseline",
    },

    # Fallback models (API inference)
    "qwen-72b": {
        "hf_name": "Qwen/Qwen2.5-72B-Instruct",
        "backend": "api",
        "api_provider": "fireworks",
        "logprobs": True,         # Fireworks supports logprobs
        "role": "large-baseline",
    },
}

# ═══════════════════════════════════════════════════════════════════════════
# INFERENCE SETTINGS
# ═══════════════════════════════════════════════════════════════════════════

TEMPERATURE = 0.0           # Deterministic outputs
MAX_TOKENS = 2048           # Consistent across all conditions
TOP_P = 1.0                 # No nucleus sampling at T=0
SEED = 42                   # Reproducibility
TOP_K_LOGPROBS = 10         # Number of top-k alternatives to save per token

# ═══════════════════════════════════════════════════════════════════════════
# PROMPT CONDITIONS
# ═══════════════════════════════════════════════════════════════════════════

CONDITIONS = ["NO_COT", "BASELINE", "S1", "S2", "S2+", "TOKEN_UNLIMITED", "TOKEN_CONSTRAINED",
              "CONTEXT_LOAD", "WM_TAX", "FORMAT_TAX", "HINT", "REPEAT",
              "S2_TOKEN_LIMIT_256", "S2_TOKEN_LIMIT_512", "S2_TOKEN_LIMIT_1024", "S2_TOKEN_LIMIT_10000",
              "S2_SINGLE_PASS_VERIFY", "TOKEN_LIMIT_50",
              # One-shot + nudge variants
              "S2_ONESHOT", "S2_SINGLE_PASS_VERIFY_ONESHOT", "WM_TAX_ONESHOT",
              # Two-pass mode
              "TWO_PASS_THINKING", "TWO_PASS_ANSWER",
              "TOKEN_UNLIMITED_ONESHOT"]

# Conditions where the prompt ends with an unclosed opening tag (suffix nudge).
# For these conditions, the generated text will NOT contain the opening <thinking> tag,
# so the XML parser must handle this via close-tag fallback.
PROMPT_SUFFIX_NUDGE_CONDITIONS = {
    "S2_ONESHOT",
    "S2_SINGLE_PASS_VERIFY_ONESHOT",
    "WM_TAX_ONESHOT",
    "TOKEN_UNLIMITED_ONESHOT",
}

# Thinking Control
# Defines whether a condition should explicitly instruct the model to think (/think) or not (/no_think).
CONDITION_THINKING_MODE = {
    # Think Modes
    "S2": True,
    "S2+": True,
    "S2_ONESHOT": True,
    "S2_SINGLE_PASS_VERIFY": True,
    "S2_SINGLE_PASS_VERIFY_ONESHOT": True,
    "TWO_PASS_THINKING": True,
    "REPEAT": True,
    "S2_TOKEN_LIMIT_256": True,
    "S2_TOKEN_LIMIT_512": True,
    "S2_TOKEN_LIMIT_1024": True,
    "S2_TOKEN_LIMIT_10000": True,
    "S2+_PASS2": True,
    "WM_TAX": True,
    "WM_TAX_ONESHOT": True,
    "FORMAT_TAX": True,
    "HINT": True,
    "TOKEN_UNLIMITED": True,
    "TOKEN_UNLIMITED_ONESHOT": True,
    "TWO_PASS_ANSWER": True,

    # No Think Modes
    "S1": False,
    "S1-constrained": False,
    "BASELINE": False,
    "NO_COT": False,
    "CONTEXT_LOAD": False,
    "TOKEN_LIMIT_50": False,
    "TOKEN_CONSTRAINED": False,
}

CONDITION_PROMPT_FILES = {
    "BASELINE": os.path.join(PROMPTS_DIR, "baseline_20260218.txt"),
    "S1": os.path.join(PROMPTS_DIR, "s1_heuristic_20260218.txt"),
    "S2": os.path.join(PROMPTS_DIR, "s2_tracing_20260218.txt"),
    "S2+": os.path.join(PROMPTS_DIR, "s2plus_verify_20260218.txt"),
    "S1-constrained": os.path.join(PROMPTS_DIR, "s1_constrained_20260218.txt"),
    "TOKEN_UNLIMITED": os.path.join(PROMPTS_DIR, "token_unlimited_20260218.txt"),
    "TOKEN_CONSTRAINED": os.path.join(PROMPTS_DIR, "token_constrained_simple_20260218.txt"),
    # New conditions
    "NO_COT": os.path.join(PROMPTS_DIR, "no_cot.txt"),
    "CONTEXT_LOAD": os.path.join(PROMPTS_DIR, "context_load.txt"),
    "WM_TAX": os.path.join(PROMPTS_DIR, "working_memory_tax.txt"),
    "FORMAT_TAX": os.path.join(PROMPTS_DIR, "format_tax.txt"),
    "HINT": os.path.join(PROMPTS_DIR, "hint.txt"),
    "REPEAT": os.path.join(PROMPTS_DIR, "repeat_trial.txt"),
    "S2+_PASS2": os.path.join(PROMPTS_DIR, "s2plus_pass2.txt"),
    # Token Limit Experiment
    "S2_TOKEN_LIMIT_256": os.path.join(PROMPTS_DIR, "s2_tracing_20260218.txt"),
    "S2_TOKEN_LIMIT_512": os.path.join(PROMPTS_DIR, "s2_tracing_20260218.txt"),
    "S2_TOKEN_LIMIT_1024": os.path.join(PROMPTS_DIR, "s2_tracing_20260218.txt"),
    "S2_TOKEN_LIMIT_10000": os.path.join(PROMPTS_DIR, "s2_tracing_20260218.txt"),
    "TOKEN_LIMIT_50": os.path.join(PROMPTS_DIR, "token_limit_50.txt"),
    "S2_SINGLE_PASS_VERIFY": os.path.join(PROMPTS_DIR, "s2_single_pass_verify.txt"),
    # One-shot + suffix-nudge variants
    "S2_ONESHOT": os.path.join(PROMPTS_DIR, "s2_tracing_oneshot.txt"),
    "S2_SINGLE_PASS_VERIFY_ONESHOT": os.path.join(PROMPTS_DIR, "s2_single_pass_verify_oneshot.txt"),
    "WM_TAX_ONESHOT": os.path.join(PROMPTS_DIR, "wm_tax_oneshot.txt"),
    "TOKEN_UNLIMITED_ONESHOT": os.path.join(PROMPTS_DIR, "token_unlimited_oneshot.txt"),
    "TWO_PASS_THINKING": os.path.join(PROMPTS_DIR, "s2_twopass_thinking.txt"),
    "TWO_PASS_ANSWER": os.path.join(PROMPTS_DIR, "s2_twopass_answer.txt"),
}

def load_prompt_template(condition: str) -> str:
    """Load a prompt template string for the given condition."""
    path = CONDITION_PROMPT_FILES[condition]
    with open(path, "r") as f:
        return f.read()

# ═══════════════════════════════════════════════════════════════════════════
# METRIC THRESHOLDS
# ═══════════════════════════════════════════════════════════════════════════

# Spike detection (Atoms of Confusion)
SPIKE_K = 3.0               # MAD multiplier for spike threshold
SPIKE_TOP_PERCENT = 0.02    # Top 2% of perplexity values also flagged

# Entropy decay (System 2 signature)
SMOOTH_DECAY_RHO_THRESHOLD = -0.2   # decay_rho must be below this
SMOOTH_DECAY_VOL_THRESHOLD = 1.5    # delta_volatility must be below this

# Self-consistency
SELF_CONSISTENCY_REPEATS = 5        # Number of repeats for Experiment C

# Repeat trial settings
REPEAT_TRIAL_COUNT = 5              # Number of independent trials per task
REPEAT_TRIAL_TEMPERATURE = 0.7      # Temperature for repeat trials (non-deterministic)

# ═══════════════════════════════════════════════════════════════════════════
# SMOKE TEST PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════

SMOKE_TEST_TOTAL_TASKS = 60
PILOT_TASK_LIMIT = 5

# Task selection tiers
TIER1_HUMAN_JS_COUNT = 10      # All 10 JavaScript human problems
TIER1_HUMAN_PY_COUNT = 10      # 10 of ~13 Python human problems
TIER2_EXTENDED_COUNT = 40      # Fill remaining from HumanEval pools

# ═══════════════════════════════════════════════════════════════════════════
# PARALLEL EXECUTION
# ═══════════════════════════════════════════════════════════════════════════

NUM_GPUS = 4                    # Default number of GPUs for parallel runs

# ═══════════════════════════════════════════════════════════════════════════
# UID (Uniform Information Density) — per uid_20260218.md
# ═══════════════════════════════════════════════════════════════════════════

UID_WEIGHTS = (1/3, 1/3, 1/3)  # Equal weights for LP, H, D components
UID_MIN_STEPS = 3              # Minimum reasoning steps required for UID

