# Consolidated Research Plan: System 1 vs System 2 Reasoning in LLMs
## LLM Model Understanding — Dual-System Analysis (Phase 1)

> **Status:** Draft — Ready for team review  
> **Date:** February 13, 2026  
> **Sources:** Meeting notes (TIEN-VDETECTION-MEETING-16), Smoke Test Plan, Phase 1 Presentation

---

## 1. Research Objective

Investigate whether LLMs exhibit dual-system reasoning behaviors analogous to human System 1 (fast/intuitive) vs. System 2 (slow/deliberative) cognition, using code comprehension tasks with varying levels of obfuscation. This builds on prior work studying human comprehension of obfuscated JavaScript/Python code (the "Atoms of Confusion" framework). We now ask: **Do models fail in the same way humans do, and can we measure it?**

### Core Research Questions
1. **Can we force mode switching?** Do prompt manipulations cause models to shift between System 1 (heuristic) and System 2 (deliberative) reasoning?
2. **Can we measure it?** Do internal metrics (perplexity spikes, entropy decay) and output metrics (CoT length, text-based UID) capture the difference?
3. **Does obfuscation cause predictable failure modes?** Do different obfuscation levels (L0/L1b/L2/L3) trigger different failure patterns aligned with a "Block Model" of understanding?
4. **Are 7B models "smart enough"?** Can smaller open-source models produce meaningful reasoning traces, or must we fall back to larger API models?

---

## 2. Phase 0: Preparation & Prerequisites

### 2.1 Publication & Referencing Strategy
- If work is unpublished, place the paper in an **archive** (e.g., arXiv) — do **not** state it is being submitted
- **Change the title** of the work before archiving to avoid reviewer tracing
- Reference yourselves in the **third person** in all draft manuscripts
- Reviewers generally will not check the archive

### 2.2 Dataset Inventory

We have **5 existing datasets** across 3 model-evaluation corpora and 2 human-experiment datasets. All files are in `dataset/`.

#### A) Model-Evaluation Datasets (Large-Scale, No Human Baseline)

These are large benchmark datasets with code at all obfuscation levels, suitable for model evaluation at scale.

**1. CruxEval Python** — `dataset/cruxeval_python/`

| File | Obf. Level | Samples | Description |
|:---|:---|:---|:---|
| `cruxeval_io_dataset_L0.json` | L0 | 800 | Original clean code |
| `cruxeval_io_dataset_L1.json` | L1 | 800 | Hex identifiers (`var_ece6`) |
| `cruxeval_io_dataset_L1b.json` | L1b | 800 | Adversarial names (e.g., `f` → `read_lines_from_file`) |
| `cruxeval_io_dataset_L2.json` | L2 | 800 | Control-flow flattening (state machine) |
| `cruxeval_io_dataset_L3.json` | L3 | 800 | L1 + L2 combined |

- **Schema:** `{task_id, fn_name, input, expected_output, code, obfuscation_level, question_number, io_index}`
- **Note:** 261/800 samples have unparseable inputs (contain `lambda`, `dict()`, `range()`) — stored as raw strings. Filter these for automated evaluation.

**2. HumanEval JavaScript** — `dataset/humaneval_js/`

| File | Obf. Level | IO Pairs | Description |
|:---|:---|:---|:---|
| `js_io_dataset_L0.json` | L0 | 798 | Clean original code |
| `js_io_dataset_L1.json` | L1 | 798 | Shortened identifiers (`a`, `b`, `c`) |
| `js_io_dataset_L1b.json` | L1b | 798 | Misleading semantic names |
| `js_io_dataset_L2.json` | L2 | 798 | Dispatch tables/objects |
| `js_io_dataset_L3.json` | L3 | 798 | Fully obfuscated (L1+L2) |

- **104 unique questions**, ~7.7 IO pairs per question on average
- **Schema:** `{task_id, fn_name, code, input, expected_output, question_number, io_index, obfuscation_level}`

**3. HumanEval Python** — `dataset/humaneval_python/`

| File | Obf. Level | Description |
|:---|:---|:---|
| `python_io_dataset_L0.json` | L0 | Clean original code |
| `python_io_dataset_L1.json` | L1 | Hex identifiers |
| `python_io_dataset_L1b.json` | L1b | Adversarial names |
| `python_io_dataset_L2.json` | L2 | Control-flow flattening |
| `python_io_dataset_L3.json` | L3 | L1+L2 combined |

- **Schema:** Same as HumanEval JS
- Cross-language consistency verified between JS and Python versions

#### B) Human-Experiment Datasets (Small-Scale, WITH Human Baseline)

These are the problems actually presented to human participants. They are the most valuable for **direct human-vs-model comparison**.

**4. JavaScript Human Dataset** — `dataset/javascript_dataset_v1/`

- **10 problems** selected from HumanEval-X JavaScript
- **Rich metadata per problem:** cyclomatic complexity, PAC scores (perceptual complexity), code length, line count
- **All 5 obfuscation levels:** L0, L1, L1b, L2, L3
- **Adversarial mappings included:** `adv_mapping_var` and `adv_mapping_func` for L1b
- **IO files:** `javascript_io_L0.json` through `javascript_io_L3.json` (main) + `aligned_10_problems/` (aligned versions)
- **Pre-formatted prompts:** `question_L0` through `question_L3` columns in the parquet
- **Human results available:** `10_javascript_with_obfs_dec_17th_with_results.json`

**5. Python Human Dataset** — `dataset/python/`

- **~13 problems** selected for the human survey
- **Survey files:** `dataset/python/survey/` — contains IO datasets at all 5 levels (`python_io_dataset_L0.json` through `python_io_dataset_L3.json` + `python_io_L1b_from_qsf.json`)
- **Aligned versions:** `dataset/python/aligned_13_problems/` — aligned IO datasets at L0, L1, L2, L3
- **Combined dataset:** `python_io_dataset_combined.json` in aligned folder

#### Obfuscation Level Summary (Across All Datasets)

| Level | Name | Technique | Block Model Target |
|:---|:---|:---|:---|
| **L0** | Clean | Original code, no changes | Baseline — minimal confusion |
| **L1** | Hex/Short IDs | `nums` → `var_ece6` or `a` | Mild name confusion |
| **L1b** | Adversarial names | `fibfib` → `smoothArea`; intentionally misleading | **Semantic mis-framing** (name resolution block) |
| **L2** | Control-flow | State machines, dispatch tables, dead code | **Macro/relations breakdown** (control-flow block) |
| **L3** | Combined | L1 + L2 techniques together | Both blocks stressed simultaneously |

### 2.3 Dataset Selection Strategy

The smoke test requires selecting **60 tasks** from the available datasets. Here is the tiered strategy:

#### Tier 1: Human-Overlap Tasks (Highest Priority — 23 problems)

Use the exact problems from the human experiments first. This enables **direct human-vs-model comparison**.

| Source | Problems | Obfuscation Levels | Why |
|:---|:---|:---|:---|
| `javascript_dataset_v1` | 10 | L0, L1, L1b, L2, L3 | Has human accuracy data + rich metadata (CC, PAC) |
| `python/survey` | ~13 | L0, L1, L1b, L2, L3 | Has human accuracy data from survey |

- **Run these problems at L0, L1b, and L2/L3 minimum** (= 23 × 3 obf levels = ~69 task-level instances)
- These 23 problems constitute the **core comparison set** for the dual-system analysis

#### Tier 2: Extended HumanEval (Fill to N=60)

After the human-overlap problems, select additional tasks from the large HumanEval pools to reach 60 unique questions.

| Source | Available | Select | Criteria |
|:---|:---|:---|:---|
| `humaneval_python` | ~100+ unique questions | ~20 | Diversity of difficulty, parseable IO, presence of interesting atoms |
| `humaneval_js` | 104 unique questions | ~17 | Cross-language comparison potential |

- Prefer tasks that have **both Python and JavaScript versions** for cross-language analysis
- Use `humaneval_x_py_js_task_id_fn_name.parquet` to identify aligned tasks

#### Tier 3: CruxEval (Full Study Only)

Reserve CruxEval Python (800 samples) for the full-scale study after the smoke test passes the decision gate.

- Advantage: Largest dataset, good for statistical power
- Caution: 261 samples have unparseable inputs — must filter
- No human baseline available for direct comparison

#### Recommended Smoke Test Composition

| Bucket | Source | Questions | Obf Levels | Task Instances |
|:---|:---|:---|:---|:---|
| **Human JS** | `javascript_dataset_v1` | 10 | L0, L1b, L2 | 30 |
| **Human Py** | `python/survey` | 10 (select from ~13) | L0, L1b, L2 | 30 |
| **Extended HumanEval** | `humaneval_python` + `humaneval_js` | varies | L0, L1b, L2 | supplement if needed |
| **Total** | — | **20 core** (+ extended) | 3 levels each | **60 minimum** |

> [!IMPORTANT]
> **The 23 human-overlap problems are the most valuable subset.** Every analysis pipeline should be tested on these first, because we can compare model behavior directly to known human performance. This is the strongest evidence for or against the dual-system hypothesis.

### 2.4 Annotation Taxonomy Update
- **Action required:** Add **Control-Flow** items to the current "Atom of Confusion" taxonomy (currently only lexical/structural atoms are catalogued)
- **Recruitment:** Contact 5–6 undergrad students from the previous semester for annotation session

---

## 3. Phase 1: Infrastructure & Model Selection

### 3.1 Model Selection

#### Primary Models (Smoke Test)

| Model | Role | Why | Logprobs? |
|:---|:---|:---|:---|
| **DeepSeek-R1-Distill-Qwen-7B** | Reasoning candidate | Open-source; specifically distilled for reasoning; runs locally | ✅ Yes (local) |
| **Qwen-7B** | Standard baseline | Non-reasoning baseline for comparison | ✅ Yes (local) |
| **CodeLlama-7B** | Code-specialized baseline | Strong code comprehension; non-reasoning | ✅ Yes (local) |

#### Fallback Models (if 7B fails gate criteria)

| Model | Role | Logprobs? | Trade-off |
|:---|:---|:---|:---|
| **Qwen-72B** | Larger open model | Via API (Fireworks) | Lose granular token probs |
| **Qwen3** (when available) | Reasoning model | Via API | Good reasoning due to post-training |
| **Claude** | Closed API reasoning model | ❌ No | Lose entropy/perplexity; keep CoT/UID |
| **GPT-4** | Closed API reasoning model | ❌ No | Lose entropy/perplexity; keep CoT/UID |

#### Model Scaling Philosophy
- **Run 7B models locally** for perplexity and logprob-based metrics
- **Use third-party providers** (Fireworks.ai, OpenRouter) for larger models
- **Hypothesis:** Larger models will not exhibit the same failure patterns as smaller ones — they may show different System 1/System 2 signatures
- **Compare reasoning vs. non-reasoning models** explicitly (e.g., DeepSeek-R1-Distill vs. Qwen-7B)

### 3.2 Infrastructure Setup

#### Option A: Local Execution (Preferred for Smoke Test)
- **Framework:** vLLM or HuggingFace Transformers
- **Hardware:** Must support 7B models (≈14 GB VRAM minimum for FP16)
- **Configuration:**
  - Temperature: **0** (or very low, e.g., 0.01) for deterministic outputs
  - Fixed `max_tokens` (consistent across all conditions)
  - **MUST return per-token logprobs / full next-token probability distributions** (this is the critical requirement for entropy metrics)

#### Option B: API Provider (Fireworks.ai)
- Use **Fireworks.ai** for fast serverless model inference
- Confirm that their API returns `logprobs` — this is non-negotiable for the internal metrics
- Suitable for rapid iteration and larger models

> [!IMPORTANT]
> **Critical Requirement:** Whatever inference endpoint is chosen, it **MUST** return per-token `logprobs` (token probabilities). Without this, we cannot compute Entropy or Perplexity — the two most important internal metrics. Verify this BEFORE running any experiments.

### 3.3 Logging Schema

For **every single run**, log the following structured data:

```json
{
  "task_id": "HumanEval/42",
  "dataset_source": "humaneval_python",
  "human_accuracy_available": true,
  "obfuscation_level": "L1b",
  "condition": "S2",
  "model": "deepseek-r1-distill-qwen-7b",
  
  "answer_text": "...",
  "passes_tests": true,
  "score": 1.0,
  
  "cot_text": "...",
  "cot_token_count": 347,
  
  "entropy_trace": [2.1, 1.9, 1.8, 1.5, ...],
  "nll_trace": [3.2, 2.8, 2.5, ...],
  "ppl_trace": [24.5, 16.4, 12.2, ...],
  
  "token_metadata": [
    {
      "token_text": "result",
      "token_pos": 42,
      "is_identifier": true,
      "logprob": -0.52,
      "entropy": 1.8,
      "ppl": 3.4,
      "top_k_alternatives": [["result", -0.52], ["output", -1.1], ...]
    }
  ],

  "timestamp": "2026-02-15T10:30:00Z",
  "run_seed": 42,
  "temperature": 0.0,
  "max_tokens": 2048
}
```

**Deliverable for a single example output:**
- Correctness + CoT length
- Entropy curve values (full token-by-token trace)
- Top-10 "atom spike" tokens with positions (especially identifiers)

---

## 4. Phase 2: Experimental Conditions (Prompt Manipulations)

### 4.1 Core Prompt Conditions (Minimum Viable Set)

Each of the 60 tasks is run under **all three conditions** (= 180 runs minimum).

#### Condition S1 — Heuristic / Fast Mode
```
Solve this code problem. Answer quickly. Don't simulate step-by-step;
use your intuition and pattern recognition.
```
**Expected behavior:** Short responses, pattern-matching, potentially more errors on obfuscated code.

#### Condition S2 — Tracing / Deliberative Mode
```
Solve this code problem. Simulate execution line-by-line.
Track all variable states explicitly at each step.
Verify intermediate values before giving your final answer.
```
**Expected behavior:** Longer traces with explicit state tracking (e.g., "After line 3, x=5, y=7"), more accuracy on complex problems.

#### Condition S2+ — Verify / Double-Check Mode
```
Solve this code problem. Simulate execution line-by-line, tracking state explicitly.
After reasoning through the problem, perform an explicit consistency check:
re-run your logic mentally and verify your answer matches.
```
**Expected behavior:** Longest traces, highest accuracy, explicit verification step visible in CoT.

### 4.2 Optional High-Value Condition

#### Condition S1-Constrained — Reduced System 2 Capacity (Dual-Task Analog)
```
Solve this code problem in under X tokens. Also, before answering,
briefly explain the color theory behind a sunset. Now solve the code problem.
```
**Purpose:** Inject irrelevant context to simulate "cognitive load" — an analog to human dual-task paradigms. Tests whether working-memory tax degrades reasoning.

#### Condition Token-Limited — Token Constraint
```
Solve this code problem. You must provide your answer in under [X] tokens.
```
vs.
```
Solve this code problem. Take as much space as you need.
```
**Purpose:** Compare human limits (time-constrained answers) to model limits (token-constrained answers). Tests whether limiting tokens forces System 1-like behavior.

### 4.3 Prompt Validation Checklist

Before running at scale, validate for each condition:
- [ ] S2 traces are **significantly longer** than S1 traces
- [ ] S2 traces show **explicit state tracking** (variable values changing at each line)
- [ ] S1 traces do **not** show step-by-step execution
- [ ] S2+ traces contain an **explicit verification/consistency check** section
- [ ] All conditions produce parseable output (answer can be extracted)

---

## 5. Phase 3: Metrics — Concrete Definitions & Implementation

### 5.1 Internal Metrics (Require Logprobs — Block Model Metrics)

These are the highest-value metrics. They require per-token probability access and capture the model's internal uncertainty.

#### Metric A: Atoms of Confusion ↔ Perplexity Spikes

**Concept:** "Atoms of confusion" — specific code constructs that confuse the model — manifest as **perplexity spikes** at the corresponding tokens. From the meeting notes: "There is a spike in perplexity when the model is confused."

**Formal Definition:**
```
Per-token perplexity:  ppl_t = exp(-log P(token_t | context))
Per-token NLL:         nll_t = -log P(token_t | context)
```

**Spike Detection Algorithm:**
1. Compute `ppl_t` for every token in the reasoning trace
2. Compute robust statistics: `median(ppl)` and `MAD(ppl)` (Median Absolute Deviation)
3. Flag a token as a **spike** if:
   - `ppl_t > median(ppl) + k × MAD(ppl)` where **k ≈ 3**, OR
   - Token is in the **top 2%** of perplexity values for that trace
4. For each spike token, record: `token_text`, `token_position`, `is_identifier`

**Derived Metrics:**
| Metric | Formula | What it captures |
|:---|:---|:---|
| `atom_spike_rate` | `#spikes / #tokens` | Overall confusion density |
| `identifier_spike_fraction` | `#spikes_on_identifiers / #total_spikes` | Whether confusion localizes on variable names (critical for L1b) |

**Validation Hypothesis:**
- In **L1b** (adversarial renaming): `identifier_spike_fraction` should be **high** — confusion is on names
- In **L2/L3** (control-flow obfuscation): spikes should be more distributed across control-flow tokens
- In **L0** (clean code): overall `atom_spike_rate` should be **lowest**

> [!NOTE]
> Entropy is measured at each token. Meeting notes indicate that "atoms of confusion" differ by tool and by obfuscation type. The measurement approach deliberately separates identifier-level confusion (names) from structural confusion (control flow).

#### Metric B: System 2 Signature ↔ Entropy Smooth Decay

**Concept:** When a model is genuinely "thinking" (System 2), its uncertainty should **decrease smoothly** over the course of its reasoning trace — the entropy curve decays as the model converges on the answer. Failures exhibit **flat entropy** (no progress) or **spikes** (the model is lost).

**Formal Definition:**
```
Shannon entropy at token t:  H_t = -Σ P(v|context) × log P(v|context)
                              (sum over all vocabulary tokens v)
```

**Operationalization:**
1. Compute `H_t` for every generated token in the reasoning trace
2. Compute two summary statistics:

| Statistic | Formula | Interpretation |
|:---|:---|:---|
| **Decay correlation** | `decay_rho = SpearmanCorr(t, H_t)` | Negative = entropy decreasing (good S2 signal) |
| **Volatility** | `delta_volatility = std(ΔH_t)` | Lower = smoother decay |

3. Define a binary **smooth decay indicator**:
```
smooth_decay = (decay_rho < -0.2) AND (delta_volatility < threshold)
```

**Validation Hypothesis:**
- Correct solutions → `smooth_decay` is **true** (entropy decreases smoothly)
- Incorrect solutions → entropy **flatlines** or shows **erratic spikes**
- S2 condition → more `smooth_decay` than S1 condition
- S1 condition → flat or noisy entropy (no deliberation)

> [!IMPORTANT]
> Meeting notes suggest entropy effects may need **200 samples** for statistical power. For the smoke test, we only need **signal existence and measurement reliability**, not final statistical power. The full study will scale up.

#### Metric C: Macro Aggregation

**Concept (from meeting):** "Aggregate to a macro level by measuring the level of entropy and the total number of method changes."

**Operationalization:**
- For each task, compute the **aggregate entropy** (mean H across all tokens)
- Count the **total number of reasoning direction changes** (method switches in the CoT)
- Use as a coarse summary for cross-condition comparison

### 5.2 Output Metrics (No Logprobs Required — API-Compatible)

These metrics work even with closed API models and serve as fallback measurements.

#### Metric D: Chain-of-Thought (CoT) Length

**Concept (from meeting):** "Chain of thought length can be a proxy for thinking time." + "The number of tokens generated should be higher when the model needs to think more."

**Implementation:**
```
cot_token_count = count_tokens(reasoning_section)
```

**Validation Hypothesis:**
- S2 condition → longer CoT than S1
- Harder problems (L2/L3) → longer CoT than easier problems (L0)

> [!WARNING]
> **"More tokens ≠ better thinking."** A longer CoT is not proof of System 2 reasoning. The meeting notes explicitly caution against this assumption. CoT length must be analyzed in conjunction with accuracy and entropy metrics. Long CoT + incorrect answer = hallucinated reasoning.

#### Metric E: Text-Based Uniform Information Density (UID)

**Concept:** Extract information density features from the reasoning text itself (linguistic analysis), without needing token probabilities.

**Implementation (to be defined in detail):**
- Measure lexical diversity of the reasoning trace
- Measure information density uniformity (are key insights evenly distributed or clustered?)
- Compare across conditions

#### Metric F: Self-Consistency (Confidence Sanity Check)

**Concept (from meeting):** "Measurement of entropy requires 200 samples; otherwise, take a majority vote."

**Implementation:**
- For a subset of tasks, run the same prompt **n = 5 times** (with low/zero temperature)
- Compute **agreement rate** = fraction of runs producing the same answer
- High agreement → model is confident / deterministic
- Low agreement → model is uncertain / stochastic

**Purpose:** Quick sanity check on measurement reliability before the full study.

### 5.3 Metrics Implementation Priority

| Priority | Metric | Requires Logprobs? | Smoke Test | Full Study |
|:---|:---|:---|:---|:---|
| 🔴 P0 | Perplexity spikes (Atoms) | Yes | ✅ | ✅ |
| 🔴 P0 | Entropy smooth decay (S2 signature) | Yes | ✅ | ✅ |
| 🟡 P1 | CoT length | No | ✅ | ✅ |
| 🟡 P1 | Accuracy / pass rate | No | ✅ | ✅ |
| 🟢 P2 | Self-consistency | No | ✅ (subset) | ✅ |
| 🟢 P2 | Text-based UID | No | Optional | ✅ |
| 🔵 P3 | Macro aggregation | Yes | Optional | ✅ |

---

## 6. Phase 4: Smoke Test Experiments

### 6.1 Experiment A — "Do We See Block Model Separation At All?"

**Design:** 60 tasks × 3 conditions (S1, S2, S2+) = **180 runs**

**Collect:**
- Accuracy / pass rate per condition × obfuscation level
- CoT length distribution per condition
- Entropy decay metrics (`decay_rho`, `delta_volatility`, `smooth_decay`)
- Atom spike metrics (`atom_spike_rate`, `identifier_spike_fraction`)

**Expected Signatures:**
- S2 → produces **longer traces** than S1 (CoT length proxy)
- Correct solutions → more often show **smooth entropy decay** than incorrect ones
- Confusion localizes as **PPL spikes** (atoms) at specific confusing tokens

**Analysis Plan:**
```
For each condition × obfuscation_level:
  - Mean accuracy (with 95% CI)
  - Mean CoT length
  - Mean smooth_decay rate
  - Mean atom_spike_rate
  - Mean identifier_spike_fraction
```

### 6.2 Experiment B — "Do L1b vs L2/L3 Match Hypothesized Failure Modes?"

**Design:** Uses the same 180 runs from Experiment A (no additional runs needed)

**Analyses:**
| Comparison | Expected Result | Block Model Prediction |
|:---|:---|:---|
| `identifier_spike_fraction`: L1b vs L2/L3 | **Higher** in L1b | L1b targets names → confusion on identifiers |
| Entropy `smooth_decay` rate: L0 vs L1b vs L2/L3 | **Highest** for L0, lowest for L2/L3 | More obfuscation → less smooth reasoning |
| CoT length: L2/L3 vs L0 | **Longer** for L2/L3 | More confusion → more tokens generated |
| Accuracy: L2/L3 with long CoT | **Not necessarily higher** | "More tokens ≠ better thinking" |

### 6.3 Experiment C — Stability / Instrument Sanity (Self-Consistency)

**Design:** 15 tasks (5 per bucket: L0 / L1b / L2-L3) × 2 conditions (S1, S2) × 5 repeats = **150 runs**

**Compute:**
- Agreement rate per task
- Variance in `decay_rho` and `atom_spike_rate` across repeats
- Coefficient of variation for key metrics

**Purpose:** Establish that our measurements are **reliable** — if the same prompt gives wildly different entropy curves each time, the metric is not usable.

### 6.4 Total Smoke Test Run Budget

| Experiment | Tasks | Conditions | Repeats | Total Runs |
|:---|:---|:---|:---|:---|
| A + B | 60 | 3 (S1/S2/S2+) | 1 | 180 |
| C | 15 | 2 (S1/S2) | 5 | 150 |
| **Total** | — | — | — | **330** |

---

## 7. Phase 5: Decision Gate — Stay 7B or Move to API?

### 7.1 Gate Criteria (Must Pass ALL to Stay with 7B)

#### Gate 1: Usable Reasoning Traces Exist
- Under **S2 condition**, a majority of tasks produce **non-trivial traces**
- "Non-trivial" = not empty, not repetitive junk, contains actual state tracking
- **Evaluation method:** Manual review of 20 reasoning traces by research team (or 5–6 undergrads)
  - Does the model actually "reason" (step-by-step logic) or is it hallucinating a trace?
  - Does it acknowledge the "Atom of Confusion" or skip over it?

#### Gate 2: System 2 Entropy Signature Is Observable
- For correctly solved tasks, `smooth_decay` occurs **meaningfully more often** than for incorrect tasks
- There is a **detectable difference** between S1 and S2 conditions in entropy-shape metrics
- Statistical test: compare `decay_rho` distributions (correct vs. incorrect, S1 vs. S2) using Mann-Whitney U

#### Gate 3: Atoms-of-Confusion Signal Is Observable
- Perplexity spike detection yields **non-trivial spikes** that aren't random noise
- `identifier_spike_fraction` behaves plausibly: higher in L1b than in L0
- Spike tokens are interpretable (correspond to actual confusing constructs)

### 7.2 Decision Matrix

```mermaid
graph TD
    A[Run Smoke Tests] --> B{Gate 1: Usable Traces?}
    B -->|PASS| C{Gate 2: Entropy Signal?}
    B -->|FAIL| G[Switch to API Models]
    C -->|PASS| D{Gate 3: Atom Spikes?}
    C -->|FAIL| G
    D -->|PASS| E[✅ Proceed with 7B + Full Metric Suite]
    D -->|FAIL| G
    G --> H[Use Qwen-72B / Claude / GPT-4]
    H --> I[Keep: CoT Length + UID + Self-Consistency]
    H --> J[Lose: Entropy + Perplexity internal metrics]
```

### 7.3 API Fallback Plan (If 7B Fails)
- Keep S1/S2/S2+ prompt conditions **identical**
- Switch to **Qwen-72B** (via Fireworks.ai), **Claude**, or **GPT-4**
- Available metrics in fallback mode:
  - ✅ CoT length
  - ✅ Text-based UID
  - ✅ Self-consistency (majority vote)
  - ❌ Entropy trace (lost)
  - ❌ Perplexity spikes (lost)
- The "prompt manipulation" causality lever is **preserved** even without internal metrics

---

## 8. Phase 6: Human Verification Protocol

### 8.1 Manual Trace Review
- Extract **20 reasoning traces** from DeepSeek-R1-Distill-Qwen-7B
- Have research team (and/or 5–6 undergrads) read each trace
- Rate each trace on:
  - **Coherence:** Does the reasoning follow a logical sequence?
  - **State tracking:** Does the model track variable states explicitly?
  - **Atom acknowledgment:** Does the model notice confusing constructs?
  - **Hallucination risk:** Does the trace contain plausible-sounding but incorrect reasoning?

### 8.2 Internal Structure Analysis
- **Use a block model** to decompose the model's reasoning into micro-structures
- Identify where confusion originates within the reasoning chain
- Compare against human confusion patterns from prior studies

> [!TIP]
> From the meeting: "Use a block model to break the model into micro-structure to find where confusion originates." This is a key differentiator from prior work — we're not just measuring accuracy, we're analyzing the *structure* of reasoning.

---

## 9. Smoke Test Deliverables

### 9.1 One-Example Dashboard
A single visualization showing, for one task:
- Correctness result
- CoT length
- Entropy curve with smooth-decay score overlaid
- Top-10 spike tokens highlighted with positions
- Demonstration that Block Model measurability works: atoms + trace + entropy

### 9.2 Small Results Table (N = 60)

| Metric | L0 × S1 | L0 × S2 | L0 × S2+ | L1b × S1 | L1b × S2 | L1b × S2+ | L2/L3 × S1 | L2/L3 × S2 | L2/L3 × S2+ |
|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|
| Accuracy | | | | | | | | | |
| Mean CoT Length | | | | | | | | | |
| Smooth Decay Rate | | | | | | | | | |
| Atom Spike Rate | | | | | | | | | |
| Identifier Spike Fraction | | | | | | | | | |

### 9.3 Decision Memo
- Clear **PASS/FAIL** recommendation on staying with 7B vs. moving to APIs
- 1–2 plots: entropy trend summaries + spike distribution histograms
- Rationale for decision with statistical evidence

---

## 10. Execution Timeline

| Week | Phase | Key Activities | Deliverable |
|:---|:---|:---|:---|
| **Week 1** | Setup | Model download, vLLM/Fireworks config, logging pipeline, dataset prep | Working inference pipeline + logging |
| **Week 2** | Pilot | Run 5 tasks × 3 conditions × 1 model; verify metrics compute correctly | One-example dashboard |
| **Week 3** | Smoke Test A+B | Full 180-run experiment; compute all metrics | Results table draft |
| **Week 4** | Smoke Test C + Human Review | 150 stability runs + manual trace annotation | Stability report + trace quality assessment |
| **Week 5** | Analysis + Decision | Statistical analysis, decision gate evaluation | Decision memo + presentation |

---

## 11. Risk Register & Guardrails

| Risk | Mitigation |
|:---|:---|
| 7B model produces incoherent traces | Fallback to API models (Section 7.3) |
| Entropy metrics show no signal | Increase sample size; try different models; fall back to output-only metrics |
| "More tokens ≠ better thinking" | Always analyze CoT length **jointly with accuracy** — never treat length alone as evidence |
| Fireworks.ai doesn't return logprobs | Verify API capabilities before committing; have local vLLM as backup |
| Small N (60 tasks) lacks power | This is a smoke test for **signal existence**, not final conclusions. Scale in Phase 2 |
| Atoms of confusion taxonomy incomplete | Add control-flow items before main study; recruit annotators for taxonomy expansion |
| Models memorized HumanEval | Check for data contamination; consider using custom test cases |

---

## 12. Open Questions for Team Discussion

1. **Threshold calibration:** What value of `k` for spike detection (currently k=3) and what `threshold` for volatility should we use? These should be tuned on pilot data.
2. **Token limit for S1-Constrained condition:** What exact token limit `X` should we impose? Should it vary by task difficulty?
3. **UID feature set:** What specific text-based UID features should we extract? (Lexical diversity, information density measures, etc.)
4. **Data contamination:** Have any of our target models been trained on HumanEval? Should we add novel problems?
5. **Annotation rubric:** Need to formalize the trace quality rubric before undergraduate annotators begin work.
6. **"Reduced System 2" condition:** Should we include the dual-task analog in the smoke test, or defer to Phase 2?
7. **Which specific 60 tasks?** The tiered strategy (Section 2.3) prioritizes the 23 human-overlap problems. For the remaining ~37, which selection criteria matter most: difficulty diversity, atom-of-confusion density, or cross-language coverage?
8. **CruxEval filtering:** The 261 CruxEval samples with unparseable inputs — should we attempt to fix them (e.g., serialize lambdas as strings) or simply exclude them from the full study?
9. **Cross-language analysis:** Should we run the same problems in both Python and JavaScript to test whether model confusion patterns are language-dependent?
