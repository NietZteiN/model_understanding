# System Architecture

The `model_understanding_dualsystem` pipeline is designed for high-throughput LLM experimentation with access to internal token probabilities.

## Core Modules (`src/`)

### `inference.py`
The primary interface for model interaction. It supports:
- **Local Backend:** Uses `vLLM` or `Transformers` to run models (like 7B candidates) with full `logprobs` access.
- **API Backend:** Integration with providers like `Fireworks.ai` for larger models (e.g., Qwen-72B).

### `metrics.py`
Implementation of the project's analytical framework:
- **Perplexity Spikes:** Detecting "Atoms of Confusion" in the reasoning trace.
- **Entropy Analysis:** Computing Shannon entropy and "Smooth Decay" signatures.
- **UID Calculation:** Implementing the Uniform Information Density composite score.

### `uid.py`
Specialized logic for the UID metric, handling step-level density and trace-level uniformity (Variance, Gini, Shannon Evenness).

### `data_loader.py`
Handles loading tasks from various sources (CruxEval, HumanEval, and Human datasets) and obfuscation levels (L0-L3).

### `batch_runner.py` & `parallel.py`
Infrastructure for running thousands of task instances across multiple GPUs using worker pools and structured logging.

### `results_aggregator.py`
Post-processing logic to collect raw JSON outputs and generate summary stats and CSVs for analysis.

## Experimental Pipeline

1. **Task Selection:** `scripts/select_tasks.py` identifies suitable problems from the source datasets.
2. **Inference:** `batch_runner.py` executes prompts against the selected models and conditions.
3. **Metric Extraction:** `metrics.py` processes the resulting traces and token probabilities.
4. **Aggregation:** Data is merged into a single structured dataset for R/Python analysis.
5. **Visualization:** `generate_plots.py` creates standardized dashboards.

## Configuration

All parameters are centralized in `src/config.py`. This includes model definitions, prompt file mappings, and statistical thresholds for spike detection.
