# Running Experiments

This guide covers everything you need to run experiments end-to-end: launching inference, understanding conditions, using the CLI, checkpointing, parallel execution, and reading results.

---

## The entry point: `src/batch_runner.py`

All experiments go through a single command:

```bash
python -m src.batch_runner \
    --model <model-key> \
    --conditions <cond1> <cond2> ... \
    --dataset <path-to-tasks.json> \
    --experiment <name> \
    --num-gpus <N> \
    --time-limit <hours>
```

The runner:
1. Loads the model once into GPU memory
2. Iterates tasks × conditions, running inference and saving one JSON per run
3. Auto-skips runs that already have output files (crash-safe checkpointing)
4. On completion (or timeout), auto-runs `scripts/aggregate_results.py` and `scripts/generate_verification_json.py`

---

## Full CLI reference

| Flag | Type | Default | Description |
|:-----|:-----|:--------|:------------|
| `--model` | str | **required** | Model key from `src/config.py MODELS` dict |
| `--conditions` | list | all conditions | Prompt condition names (space-separated) |
| `--dataset` | path | `data/smoke_test_tasks.json` | Path to task JSON file |
| `--experiment` | str | auto-timestamped | Name for `results/{experiment}/` output dir |
| `--output` | path | — | Override output dir directly (skips experiment naming) |
| `--limit` | int | None | Cap on number of tasks (for pilot runs) |
| `--num-gpus` | int | 1 | Number of GPUs for parallel execution |
| `--time-limit` | float | None | Global max hours before graceful stop |
| `--temperature` | float | 0.0 | Sampling temperature (0 = deterministic) |

---

## Available models

| Model key | HuggingFace name | Role |
|:----------|:-----------------|:-----|
| `deepseek-r1-distill-qwen-7b` | deepseek-ai/DeepSeek-R1-Distill-Qwen-7B | reasoning |
| `deepseek-r1-distill-qwen-1.5b` | deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B | reasoning (small) |
| `phi-4-mini-flash-reasoning` | microsoft/Phi-4-mini-flash-reasoning | reasoning |
| `smollm3-3b` | HuggingFaceTB/SmolLM3-3B | reasoning |
| `qwen3-0.6b` | Qwen/Qwen3-0.6B | reasoning (tiny) |
| `qwen-0.5b` | Qwen/Qwen2.5-0.5B-Instruct | baseline (tiny) |
| `qwen-7b` | Qwen/Qwen2.5-7B-Instruct | baseline |
| `qwen-7b-coder` | Qwen/Qwen2.5-Coder-7B-Instruct | code-specialist |
| `deepseek-coder-6.7b` | deepseek-ai/deepseek-coder-6.7b-instruct | code-specialist |
| `codellama-7b` | codellama/CodeLlama-7b-Instruct-hf | code-specialist |
| `llama-3.1-8b-instruct` | meta-llama/Llama-3.1-8B-Instruct | baseline |
| `phi-3.5-mini-instruct` | microsoft/Phi-3.5-mini-instruct | baseline |
| `qwen-72b` | Qwen/Qwen2.5-72B-Instruct | large baseline (API) |

Add new models by adding an entry to `src/config.py MODELS`.

---

## Prompt conditions explained

Each condition maps to a `.txt` prompt template in `prompts/`. The template contains `{code}` and `{input}` placeholders filled at runtime.

| Condition | Prompt file | Think mode | Description |
|:----------|:------------|:-----------|:------------|
| `BASELINE` | `baseline_20260218.txt` | off | Simple answer-only prompt |
| `NO_COT` | `no_cot.txt` | off | Explicit no chain-of-thought |
| `S1` | `s1_heuristic_20260218.txt` | off | Heuristic/pattern-matching nudge (fast, intuitive) |
| `S2` | `s2_tracing_20260218.txt` | on | Line-by-line execution trace with XML reasoning tags |
| `S2+` | `s2plus_verify_20260218.txt` | on | S2 + self-verification step |
| `S2_ONESHOT` | `s2_tracing_oneshot.txt` | on | S2 with a one-shot example |
| `S2_SINGLE_PASS_VERIFY` | `s2_single_pass_verify.txt` | on | Single-pass verify in XML |
| `S2_SINGLE_PASS_VERIFY_ONESHOT` | `s2_single_pass_verify_oneshot.txt` | on | One-shot version |
| `TOKEN_UNLIMITED` | `token_unlimited_20260218.txt` | on | No token budget constraint |
| `TOKEN_UNLIMITED_ONESHOT` | `token_unlimited_oneshot.txt` | on | One-shot version |
| `TOKEN_CONSTRAINED` | `token_constrained_simple_20260218.txt` | off | Explicit token budget limit |
| `TOKEN_LIMIT_50` | `token_limit_50.txt` | off | Hard 50-token output limit |
| `S2_TOKEN_LIMIT_256` | `s2_tracing_20260218.txt` | on | S2 with max_new_tokens=256 |
| `S2_TOKEN_LIMIT_512` | `s2_tracing_20260218.txt` | on | S2 with max_new_tokens=512 |
| `S2_TOKEN_LIMIT_1024` | `s2_tracing_20260218.txt` | on | S2 with max_new_tokens=1024 |
| `S2_TOKEN_LIMIT_10000` | `s2_tracing_20260218.txt` | on | S2 uncapped (10k tokens) |
| `CONTEXT_LOAD` | `context_load.txt` | off | Adds irrelevant context to increase cognitive load |
| `WM_TAX` | `working_memory_tax.txt` | on | Working memory load (memorize a key) |
| `WM_TAX_ONESHOT` | `wm_tax_oneshot.txt` | on | One-shot version |
| `FORMAT_TAX` | `format_tax.txt` | on | Output format overhead |
| `HINT` | `hint.txt` | on | Provides a hint about the answer type |
| `REPEAT` | `repeat_trial.txt` | on | 5 independent trials at temperature=0.7 |
| `TWO_PASS_THINKING` | `s2_twopass_thinking.txt` | on | Pass 1: reasoning only; Pass 2: answer only |
| `TWO_PASS_ANSWER` | `s2_twopass_answer.txt` | on | The answer pass of TWO_PASS |

**Think mode** controls whether the model is prompted with `/think` (enables internal reasoning chain for models that support it, e.g. DeepSeek-R1).

---

## Common workflows

### Pilot run (5 tasks, quick sanity check)

```bash
python -m src.batch_runner \
    --model qwen3-0.6b \
    --conditions BASELINE S1 S2 \
    --dataset data/paper_sets/tasks_unified_50.json \
    --experiment pilot_test \
    --limit 5
```

### Run one model on the human_v2 dataset

```bash
python -m src.batch_runner \
    --model deepseek-r1-distill-qwen-7b \
    --conditions BASELINE S1 S2 "S2+" \
    --dataset data/full_human_experiment_v2.json \
    --experiment humanexp_v2_deepseek7b \
    --num-gpus 2 \
    --time-limit 48
```

### Run all 8 models on human_v2 (sequential)

```bash
bash scripts/run_humanexp_v2.sh 48
```

### Run all 8 models on the 50-task subset

```bash
bash scripts/run_tasks_unified_50.sh 12
```

### Resume an interrupted run

Just re-run the exact same command. The runner checks for existing output files and skips completed runs automatically:

```bash
# Same command as before — picks up where it left off
python -m src.batch_runner \
    --model qwen-7b \
    --conditions BASELINE S1 S2 \
    --dataset data/full_human_experiment_v2.json \
    --experiment humanexp_v2_qwen7b \
    --num-gpus 2
```

### Token budget experiment

```bash
python -m src.batch_runner \
    --model deepseek-r1-distill-qwen-7b \
    --conditions S2_TOKEN_LIMIT_256 S2_TOKEN_LIMIT_512 S2_TOKEN_LIMIT_1024 S2_TOKEN_LIMIT_10000 \
    --dataset data/paper_sets/tasks_unified_50.json \
    --experiment token_experiment_deepseek7b
```

### REPEAT condition (self-consistency)

```bash
python -m src.batch_runner \
    --model qwen-7b \
    --conditions REPEAT \
    --dataset data/paper_sets/tasks_unified_50.json \
    --experiment repeat_qwen7b \
    --temperature 0.7
```

The REPEAT condition runs 5 independent trials per task at the specified temperature, saving `{task}_{level}_REPEAT_trial{0-4}.json`.

---

## Parallel execution

With `--num-gpus N`, the runner splits tasks across N GPU workers using tmux sessions. Each worker handles a shard of the task list independently and saves to the same output directory (no collisions since filenames are unique).

```bash
# 4-GPU parallel run
python -m src.batch_runner \
    --model deepseek-r1-distill-qwen-7b \
    --conditions S1 S2 "S2+" \
    --dataset data/full_human_experiment_v2.json \
    --experiment humanexp_v2_deepseek7b \
    --num-gpus 4 \
    --time-limit 12
```

For running multiple models in parallel across GPUs, launch each model in a separate tmux window:

```bash
tmux new-session -d -s phi4    "bash scripts/run_humanexp_v2.sh 48"
# Each model run auto-detects available GPUs
```

---

## Output structure

```
results/
└── {experiment_name}/
    ├── raw/
    │   └── {model_name}/
    │       └── {task_id}_{level}_{condition}.json   ← one file per run
    └── processed/
        ├── all_results.csv           ← aggregated DataFrame
        ├── global_uid_stats.json
        └── extremal_traces_summary.txt
```

### Single result JSON schema

Each raw JSON file contains:

```json
{
  "task_id": "Python_101",
  "dataset_source": "python_human",
  "language": "python",
  "fn_name": "solution",
  "obfuscation_level": "L2",
  "question_number": 101,
  "io_index": 0,
  "human_accuracy": 0.65,
  "condition": "S2",
  "model": "deepseek-r1-distill-qwen-7b",
  "temperature": 0.0,
  "max_tokens": 2048,
  "seed": 42,
  "answer_text": "...",
  "extracted_final_answer": "42",
  "cot_text": "...",
  "prompt_text": "...",
  "correct": true,
  "cot_token_count": 312,
  "spike_count": 3,
  "identifier_spike_fraction": 0.67,
  "decay_rho": -0.45,
  "smooth_decay": true,
  "uid_score": 0.82,
  "timestamp": "2026-03-14T12:00:00+00:00"
}
```

---

## Post-run aggregation

After runs complete, aggregate all results into a CSV:

```bash
python scripts/aggregate_results.py --experiment humanexp_v2_deepseek7b
```

Or aggregate across all experiments for a dataset at once:

```bash
python -m src.aggregate_all_experiments --dataset humanexp_v2
```

This produces `results/{experiment}/processed/all_results.csv` and summary plots in `results/{experiment}/figures/`.

---

## Verification

Generate a structured verification JSON for manual answer review:

```bash
python scripts/generate_verification_json.py \
    --experiment humanexp_v2_deepseek7b \
    --dataset data/full_human_experiment_v2.json
```

Then open the interactive verification tool:

```bash
python scripts/interactive_verification.py \
    --experiment humanexp_v2_deepseek7b
```
