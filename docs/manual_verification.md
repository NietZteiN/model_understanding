# Manual Verification Workflow

The `model_understanding_dualsystem` pipeline incorporates an unavoidable manual review step. Due to the diverse ways LLMs might output reasoning traces and final answers (especially in `<think>` tags), automated extraction isn't always 100% accurate. We use a human-in-the-loop verification process to ensure plot and metric integrity.

## The 3-Step Lifecycle
A complete experiment cycle follows this pattern:
1. **Execution**: Generation of raw outputs across prompts and obfuscation levels.
2. **Manual Verification**: Human review of model outputs against gold standards.
3. **Aggregation & Visualization**: Syncing manual labels directly into final dataset metrics and statistical plots.

---

## 1. Generating the Verification File
Once your primary experiment (e.g., `full_human_experiment_real`) finishes writing base `.json` files to `results/{experiment}/raw`, you generate the review file:

```bash
python scripts/generate_verification_json.py \
  --results results/full_human_experiment_real \
  --output results/full_human_experiment_real/verification.json
```

## 2. Reviewing `verification.json`
The resulting `verification.json` contains a flattened list of all model generations. Opening this file, you'll see blocks structure like this:

```json
{
  "task_id": "JavaScript/136",
  "level": "L0",
  "condition": "S1",
  "model": "deepseek-r1-distill-qwen-7b",
  "expected_output": "return x + y;",
  "extracted_answer": "return x+y",
  "correct": true,
  "cot_preview": "The input asks for... \n\n Therefore the answer is return x+y",
  "MANUAL_CORRECT_OVERRIDE": true
}
```

### The Role of `MANUAL_CORRECT_OVERRIDE`
The system attempts to auto-grade the `extracted_answer` against the `expected_output` (setting the local `"correct"` flag). 

However, you must manually read the `cot_preview` and `extracted_answer`. **If the model actually arrived at the correct logic but the automated parsing failed, you change `"MANUAL_CORRECT_OVERRIDE": true`.** Conversely, if it's evaluated as true but is factually hallucinated, set it to `false`.

## 3. Aggregating the Overrides
After saving your changes to `verification.json`, you run the final aggregation:

```bash
python scripts/aggregate_results.py --experiment full_human_experiment_real
```

### What Happens During Aggregation?
1. **Data Ingestion**: The `load_raw_uid_data` function reads all the raw JSONs, but immediately cross-references `verification.json`.
2. **Override Application**: If `MANUAL_CORRECT_OVERRIDE` is set to `true` or `false` in the verification file, this value *permanently overwrites* the raw JSON's automated `correct` flag in memory.
3. **Metric Calculation & Plotting**: The newly overridden labels are actively used to generate:
   - `all_results.csv` (the final dataset for R statistical testing)
   - Box plots and accuracy distributions (e.g., `uid_comparison_correct.png`)
   - The synchronized S1/S2 text panels inside the step plot figures (e.g., `JavaScript_136_L0_steps.png` will show `[S1] STATUS: CORRECT` based on your manual review).
