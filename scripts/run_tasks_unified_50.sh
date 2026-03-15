#!/bin/bash
# Run tasks_unified_50.json (50-task paper subset) across all 8 models.
#
# Usage:
#   bash scripts/run_tasks_unified_50.sh [TIME_LIMIT_HOURS]
#
# Arguments:
#   TIME_LIMIT_HOURS  Max hours per model before graceful stop (default: 12)
#
# This is a faster sweep using the core conditions only.
# For the full condition set, use run_humanexp_v2.sh instead.
#
# Results land in: results/tasks50_{model}/raw/
# After all models finish, aggregate with:
#   python -m src.aggregate_all_experiments --dataset tasks50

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
DATASET="data/paper_sets/tasks_unified_50.json"
NUM_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l || echo 1)
TIME_LIMIT="${1:-12}"

# Core condition set for the 50-task sweep
CONDITIONS=(
    BASELINE S1 S2 "S2+"
    TOKEN_UNLIMITED WM_TAX FORMAT_TAX HINT
    NO_COT TOKEN_CONSTRAINED
)

# Model key → experiment name mapping
declare -a MODELS=(
    "phi-4-mini-flash-reasoning:tasks50_phi4"
    "qwen3-0.6b:tasks50_qwen3_0.6b"
    "qwen-7b:tasks50_qwen2.5-7b"
    "smollm3-3b:tasks50_smollm3"
    "deepseek-r1-distill-qwen-7b:tasks50_deepseek7b"
    "deepseek-coder-6.7b:tasks50_deepseek_coder6.7b"
    "codellama-7b:tasks50_codellama7b"
    "llama-3.1-8b-instruct:tasks50_llama3.1-8b"
)

echo "═══════════════════════════════════════════════════════════════"
echo "  TASKS UNIFIED 50  —  All 8 models"
echo "  Dataset    : $DATASET"
echo "  GPUs       : $NUM_GPUS"
echo "  Time limit : ${TIME_LIMIT}h per model"
echo "  Conda env  : $CONDA_ENV"
echo "  Conditions : ${CONDITIONS[*]}"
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
echo "    python -m src.aggregate_all_experiments --dataset tasks50"
echo "═══════════════════════════════════════════════════════════════"
