#!/bin/bash
# Run full_human_experiment_v2.json across all 8 models.
#
# Usage:
#   bash scripts/run_humanexp_v2.sh [TIME_LIMIT_HOURS]
#
# Arguments:
#   TIME_LIMIT_HOURS  Max hours per model before graceful stop (default: 48)
#
# Runs models sequentially; launch in separate tmux windows for parallel execution:
#   tmux new-session -d -s model1 "bash scripts/run_humanexp_v2.sh 48"
#
# Results land in: results/humanexp_v2_{model}/raw/
# After all models finish, aggregate with:
#   python -m src.aggregate_all_experiments --dataset humanexp_v2

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

# ── Environment ───────────────────────────────────────────────────────────────
# Override CONDA_ENV and TMPDIR via environment variables if needed:
#   export CONDA_ENV=/path/to/your/conda/env
#   export TMPDIR=/path/to/tmp
CONDA_ENV="${CONDA_ENV:-dualsystem}"
export TMPDIR="${TMPDIR:-/tmp}"

eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"

# ── Parameters ────────────────────────────────────────────────────────────────
DATASET="data/full_human_experiment_v2.json"
NUM_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l || echo 1)
TIME_LIMIT="${1:-48}"

# Full condition set matching the paper experiment
CONDITIONS=(
    BASELINE S1 S2 "S2+" S2_ONESHOT
    WM_TAX WM_TAX_ONESHOT CONTEXT_LOAD FORMAT_TAX HINT REPEAT
    TOKEN_LIMIT_50 TOKEN_CONSTRAINED TOKEN_UNLIMITED
    S2_TOKEN_LIMIT_256 S2_TOKEN_LIMIT_512 S2_TOKEN_LIMIT_1024 S2_TOKEN_LIMIT_10000
    TWO_PASS_THINKING S2_SINGLE_PASS_VERIFY S2_SINGLE_PASS_VERIFY_ONESHOT
)

# Model key → experiment name mapping
declare -a MODELS=(
    "phi-4-mini-flash-reasoning:humanexp_v2_phi4"
    "qwen3-0.6b:humanexp_v2_qwen3_0.6b"
    "qwen-7b:humanexp_v2_qwen2.5-7b"
    "smollm3-3b:humanexp_v2_smollm3"
    "deepseek-r1-distill-qwen-7b:humanexp_v2_deepseek7b"
    "deepseek-coder-6.7b:humanexp_v2_deepseek_coder6.7b"
    "codellama-7b:humanexp_v2_codellama7b"
    "llama-3.1-8b-instruct:humanexp_v2_llama3.1-8b"
)

echo "═══════════════════════════════════════════════════════════════"
echo "  HUMAN EXPERIMENT V2  —  All 8 models"
echo "  Dataset    : $DATASET"
echo "  GPUs       : $NUM_GPUS"
echo "  Time limit : ${TIME_LIMIT}h per model"
echo "  Conda env  : $CONDA_ENV"
echo "═══════════════════════════════════════════════════════════════"

for entry in "${MODELS[@]}"; do
    MODEL="${entry%%:*}"
    EXPERIMENT="${entry##*:}"

    echo ""
    echo ">>> [$MODEL]  experiment: $EXPERIMENT"

    python -u -m src.batch_runner \
        --model "$MODEL" \
        --conditions "${CONDITIONS[@]}" \
        --dataset "$DATASET" \
        --experiment "$EXPERIMENT" \
        --num-gpus "$NUM_GPUS" \
        --time-limit "$TIME_LIMIT"

    echo ">>> Completed: $EXPERIMENT"
done

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo "  All models finished."
echo "  Aggregate results with:"
echo "    python -m src.aggregate_all_experiments --dataset humanexp_v2"
echo "═══════════════════════════════════════════════════════════════"
