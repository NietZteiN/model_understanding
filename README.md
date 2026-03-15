# Dual-System LLM Analysis

Investigating System 1 (heuristic) vs. System 2 (deliberative) reasoning in LLMs using code comprehension tasks under progressive obfuscation.

---

## Research questions

1. **Mode switching** — Can prompts reliably trigger S1 (pattern-matching) vs. S2 (step-by-step simulation) reasoning?
2. **Measurement** — Do internal metrics (entropy decay, perplexity spikes) and output metrics (CoT length, UID score) capture these differences?
3. **Obfuscation effects** — How do obfuscation levels L0–L3 affect model failure modes and confusion localization?
4. **Model scale** — Are 7B reasoning models (DeepSeek-R1, Phi-4) capable of meaningful deliberative reasoning?

---

## Quick start

```bash
# 1. Set up environment (see SETUP.md for full instructions)
conda activate dualsystem

# 2. Run a fast pilot (5 tasks, core 5 conditions, tiny model — completes in minutes)
python -m src.batch_runner \
    --model qwen3-0.6b \
    --conditions BASELINE S1 S2_ONESHOT WM_TAX_ONESHOT TOKEN_UNLIMITED_ONESHOT \
    --dataset data/paper_sets/tasks_unified_50.json \
    --experiment pilot \
    --limit 5

# 3. Run all models on the 50-task subset (~12h total)
bash scripts/run_tasks_unified_50.sh 12

# 4. Run all models on the full human_v2 dataset (~48h total)
bash scripts/run_humanexp_v2.sh 48
```

See [SETUP.md](SETUP.md) for environment setup and [docs/running_experiments.md](docs/running_experiments.md) for the full CLI reference.

---

## Project structure

```
model_understanding_release/
├── src/                   ← pipeline source (inference, metrics, aggregation, AoC, UID)
├── data/                  ← datasets
├── prompts/               ← prompt templates (22 conditions)
├── notebooks/             ← analysis notebooks
├── scripts/               ← experiment run scripts and post-processing
├── dataset_tools/         ← dataset cleaning and verification utilities
├── annotations/           ← human annotation data and tools
└── docs/                  ← detailed documentation
```

---

## Datasets

### `data/full_human_experiment_v2.json` (63K)

The primary dataset. Python and JavaScript code tasks at obfuscation levels L0–L3, each with:
- Input/output examples
- Human accuracy scores per task × level
- Structured task metadata (function name, dataset source, language)

Run with: `bash scripts/run_humanexp_v2.sh`

### `data/paper_sets/tasks_unified_50.json` (203K)

A curated 50-task subset spanning Python and JavaScript, balanced across obfuscation levels. Designed for faster sweeps and ablations.

Run with: `bash scripts/run_tasks_unified_50.sh`

---

## Models

All models run locally via HuggingFace `transformers` with full per-token logprob collection. The `qwen-72b` model uses the Fireworks API.

| Model key | HuggingFace name | Params | Type | VRAM |
|:----------|:-----------------|:------:|:-----|:----:|
| `qwen3-0.6b` | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | 0.6B | Reasoning | ~2 GB |
| `deepseek-r1-distill-qwen-1.5b` | [deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) | 1.5B | Reasoning | ~4 GB |
| `phi-4-mini-flash-reasoning` | [microsoft/Phi-4-mini-flash-reasoning](https://huggingface.co/microsoft/Phi-4-mini-flash-reasoning) | 3.8B | Reasoning | ~8 GB |
| `smollm3-3b` | [HuggingFaceTB/SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) | 3B | Reasoning | ~8 GB |
| `deepseek-r1-distill-qwen-7b` | [deepseek-ai/DeepSeek-R1-Distill-Qwen-7B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B) | 7B | Reasoning | ~15 GB |
| `qwen-0.5b` | [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | 0.5B | Instruct | ~2 GB |
| `phi-3.5-mini-instruct` | [microsoft/Phi-3.5-mini-instruct](https://huggingface.co/microsoft/Phi-3.5-mini-instruct) | 3.8B | Instruct | ~8 GB |
| `qwen-7b` | [Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | 7B | Instruct | ~15 GB |
| `llama-3.1-8b-instruct` | [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | 8B | Instruct | ~16 GB |
| `meta-llama-3-8b-instruct` | [meta-llama/Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) | 8B | Instruct | ~16 GB |
| `qwen-7b-coder` | [Qwen/Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct) | 7B | Coder | ~15 GB |
| `deepseek-coder-6.7b` | [deepseek-ai/deepseek-coder-6.7b-instruct](https://huggingface.co/deepseek-ai/deepseek-coder-6.7b-instruct) | 6.7B | Coder | ~14 GB |
| `codellama-7b` | [codellama/CodeLlama-7b-Instruct-hf](https://huggingface.co/codellama/CodeLlama-7b-Instruct-hf) | 7B | Coder | ~15 GB |
| `qwen-72b` | [Qwen/Qwen2.5-72B-Instruct](https://huggingface.co/Qwen/Qwen2.5-72B-Instruct) | 72B | Instruct (API) | — |

**Model types:**
- **Reasoning** — models trained with reinforcement learning for explicit chain-of-thought reasoning (DeepSeek-R1, Phi-4, SmolLM3, Qwen3). These are the primary subjects of the S1/S2 study.
- **Instruct** — standard instruction-tuned models used as baselines (Llama, Qwen-Instruct, Phi-3.5).
- **Coder** — code-specialized fine-tunes used as domain-expert baselines (Qwen-Coder, DeepSeek-Coder, CodeLlama).

### Running a single model

The 5 core experiment conditions are `BASELINE S1 S2_ONESHOT WM_TAX_ONESHOT TOKEN_UNLIMITED_ONESHOT`.

```bash
# Reasoning model (7B) — core 5 conditions on human_v2
python -m src.batch_runner \
    --model deepseek-r1-distill-qwen-7b \
    --conditions BASELINE S1 S2_ONESHOT WM_TAX_ONESHOT TOKEN_UNLIMITED_ONESHOT \
    --dataset data/full_human_experiment_v2.json \
    --experiment humanexp_v2_deepseek7b \
    --num-gpus 2 --time-limit 48

# Instruct model (7B) — core 5 conditions on 50-task subset
python -m src.batch_runner \
    --model qwen-7b \
    --conditions BASELINE S1 S2_ONESHOT WM_TAX_ONESHOT TOKEN_UNLIMITED_ONESHOT \
    --dataset data/paper_sets/tasks_unified_50.json \
    --experiment tasks50_qwen7b \
    --num-gpus 1 --time-limit 12

# Coder model — code-specialist baseline, core 5 conditions
python -m src.batch_runner \
    --model qwen-7b-coder \
    --conditions BASELINE S1 S2_ONESHOT WM_TAX_ONESHOT TOKEN_UNLIMITED_ONESHOT \
    --dataset data/paper_sets/tasks_unified_50.json \
    --experiment tasks50_qwen7b_coder \
    --num-gpus 1 --time-limit 12

# Small reasoning model (0.6B) — fast pilot, any GPU
python -m src.batch_runner \
    --model qwen3-0.6b \
    --conditions BASELINE S1 S2_ONESHOT WM_TAX_ONESHOT TOKEN_UNLIMITED_ONESHOT \
    --dataset data/paper_sets/tasks_unified_50.json \
    --experiment pilot_qwen3_0.6b \
    --limit 10

# Large API model (72B via Fireworks)
python -m src.batch_runner \
    --model qwen-72b \
    --conditions BASELINE S1 S2_ONESHOT WM_TAX_ONESHOT TOKEN_UNLIMITED_ONESHOT \
    --dataset data/paper_sets/tasks_unified_50.json \
    --experiment tasks50_qwen72b
```

---

## Pipeline

```
Task JSON  →  data_loader.py  →  batch_runner.py  →  inference.py
                                       │                    │
                                  checkpointing         logprobs +
                                  (skip completed)      entropy traces
                                       │
                               metrics.py + uid.py + aoc.py
                                       │
                               results/{exp}/raw/{model}/*.json
                                       │
                               aggregate_results.py
                                       │
                               results/{exp}/processed/
                               all_results.csv + figures/
```

---

## Notebooks

| Notebook | Description |
|:---------|:------------|
| [human_vs_model_comparison_v3.ipynb](notebooks/human_vs_model_comparison_v3.ipynb) | Main analysis: human vs. model accuracy across conditions and obfuscation levels |
| [aggregate_performance_analysis.ipynb](notebooks/aggregate_performance_analysis.ipynb) | Cross-model performance aggregation and statistical comparisons |
| [aoc_comparison_python.ipynb](notebooks/aoc_comparison_python.ipynb) | Atoms of Confusion analysis for Python tasks |
| [human_data_workflow_20260218.ipynb](notebooks/human_data_workflow_20260218.ipynb) | Human annotation data processing workflow |
| [human_analysis_20260216_093346.ipynb](notebooks/human_analysis_20260216_093346.ipynb) | Exploratory human experiment analysis |

```bash
jupyter notebook notebooks/human_vs_model_comparison_v3.ipynb
```

---

## Conditions

### Core experiment conditions ★

These are the 5 conditions used in the primary paper experiments. Every model is evaluated on all 5.

| Condition | Think | Prompt style | Description |
|:----------|:-----:|:------------|:------------|
| **`BASELINE`** | — | Answer only, no reasoning instruction | *"What does this code output? Respond with ONLY the output value."* No reasoning tags. |
| **`S1`** (heuristic) | — | Intuition/pattern-match nudge | *"Use intuition and heuristics. You MUST NOT use rigorous logic or step-by-step reasoning. Give your best intuitive guess quickly."* |
| **`S2_ONESHOT`** | ✓ | Line-by-line trace with a worked example | Full S2 execution trace prompt prepended with a complete worked example. Uses suffix-nudge: opens `<reasoning>` tag at the end of the prompt so the model continues the trace inline. |
| **`WM_TAX_ONESHOT`** | ✓ | Working memory load + one-shot example | Asks the model to memorize a key string (`"K7x-Q2m-9Tn"`) and reproduce it after answering — taxes working memory while solving. One-shot version. |
| **`TOKEN_UNLIMITED_ONESHOT`** | ✓ | Unconstrained CoT + one-shot example | Explicitly permits unlimited token output for the reasoning trace. One-shot version with a worked example. |

### Additional conditions (ablations and extensions)

#### S2 family — deliberative reasoning variants

| Condition | Think | Description |
|:----------|:-----:|:------------|
| `S2` | ✓ | Line-by-line execution trace with XML `<reasoning>` + `<final_answer>` tags. No example. |
| `S2+` | ✓ | S2 + explicit self-verification: *"double-check and verify your reasoning step-by-step. Catch any potential mistakes."* |
| `S2_SINGLE_PASS_VERIFY` | ✓ | Single pass with `<reasoning>` + `<check_work>` + `<final_answer>` XML structure |
| `S2_SINGLE_PASS_VERIFY_ONESHOT` | ✓ | One-shot version of S2_SINGLE_PASS_VERIFY |
| `TWO_PASS_THINKING` | ✓ | Two model calls: Pass 1 generates reasoning trace only; Pass 2 uses that trace to produce the answer |

#### Baseline / suppression variants

| Condition | Think | Description |
|:----------|:-----:|:------------|
| `NO_COT` | — | *"Answer ONLY with the output value. Do NOT include any reasoning, explanation, or code tracing."* |
| `S1` (base, no example) | — | Same heuristic nudge as above but without a worked example |

#### Cognitive load conditions

| Condition | Think | Description |
|:----------|:-----:|:------------|
| `WM_TAX` | ✓ | Working memory tax without one-shot example |
| `CONTEXT_LOAD` | — | Prepends irrelevant code context — forces the model to filter noise |
| `FORMAT_TAX` | ✓ | Requires final answer in JSON format (`{"answer": "..."}`) instead of XML |
| `HINT` | ✓ | Provides an answer-type hint alongside the code (`<hint>{hints}</hint>`) |

#### Token budget conditions

| Condition | Think | Description |
|:----------|:-----:|:------------|
| `TOKEN_UNLIMITED` | ✓ | Unconstrained CoT, no example |
| `TOKEN_CONSTRAINED` | — | Instructs the model to be concise and brief |
| `TOKEN_LIMIT_50` | — | Hard cap of 50 generated tokens |
| `S2_TOKEN_LIMIT_256/512/1024/10000` | ✓ | S2 prompt with `max_new_tokens` set to 256, 512, 1024, or 10000 |

#### Reliability

| Condition | Think | Description |
|:----------|:-----:|:------------|
| `REPEAT` | ✓ | 5 independent trials at temperature=0.7 — measures self-consistency and output variance |

---

> **Think mode**: conditions marked ✓ append `/think` to the prompt for models that support explicit reasoning chains (e.g. DeepSeek-R1, Phi-4). Conditions marked — append `/no_think` to suppress it.

---

## Output

```
results/{experiment}/
├── raw/{model_name}/
│   └── {task_id}_{level}_{condition}.json   ← one file per run
└── processed/
    ├── all_results.csv
    ├── global_uid_stats.json
    └── figures/
```

Each JSON contains task metadata, full model output, extracted final answer, correctness flag, and all computed metrics (logprob entropy, perplexity spikes, UID score, CoT token count, smooth decay).

---

## Documentation

| File | Contents |
|:-----|:---------|
| [SETUP.md](SETUP.md) | Environment setup, GPU requirements, HPC notes, troubleshooting |
| [docs/running_experiments.md](docs/running_experiments.md) | Full CLI reference, all conditions, parallel execution, result JSON schema |
| [docs/architecture.md](docs/architecture.md) | Module architecture and data flow |
| [docs/metrics.md](docs/metrics.md) | Perplexity spikes, entropy decay, UID score formulas |
| [docs/prompts.md](docs/prompts.md) | Prompt engineering details for each condition |
| [docs/uid_reference.md](docs/uid_reference.md) | UID (Uniform Information Density) technical reference |
| [docs/manual_verification.md](docs/manual_verification.md) | Human verification workflow |
| [docs/research_plan.md](docs/research_plan.md) | Project research plan and hypotheses |
| [docs/dataset_report.md](docs/dataset_report.md) | Dataset construction and statistics |
| [annotations/README.md](annotations/README.md) | Annotation schema and tools |
