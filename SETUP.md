# Environment Setup

This project requires Python 3.11, PyTorch with CUDA support, and a CUDA-capable GPU.

---

## Quick Start

```bash
# 1. Create and activate a conda environment
conda create -n dualsystem python=3.11 -y
conda activate dualsystem

# 2. Install PyTorch (adjust the --index-url for your CUDA version — see pytorch.org)
pip install torch --index-url https://download.pytorch.org/whl/cu128

# 3. Install remaining dependencies
pip install transformers accelerate scipy pandas numpy matplotlib pyarrow \
    tqdm huggingface-hub tree-sitter tree-sitter-python tree-sitter-javascript jupyter

# 4. Verify GPU availability
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())"
```

---

## Environment details

| Item | Value |
|:-----|:------|
| Python | 3.11 |
| PyTorch | 2.4+ (CUDA 12.x recommended) |
| CUDA | 12.1 or 12.8 |
| HF model cache | `~/.cache/huggingface/` (or set `HF_HOME`) |

---

## Dependencies

### Core

| Package | Purpose |
|:--------|:--------|
| `torch` | Local model inference |
| `transformers` | HuggingFace model loading and logprob collection |
| `accelerate` | Multi-GPU and device-map support |

### Analysis

| Package | Purpose |
|:--------|:--------|
| `scipy` | Statistical tests (Spearman, MAD) |
| `pandas` | DataFrame aggregation |
| `numpy` | Numeric ops |
| `matplotlib` | Plotting |
| `pyarrow` | Parquet I/O |

### Code analysis

| Package | Purpose |
|:--------|:--------|
| `tree-sitter` | AST parsing for Atoms of Confusion detection |
| `tree-sitter-python` | Python grammar |
| `tree-sitter-javascript` | JavaScript grammar |

### Utilities

| Package | Purpose |
|:--------|:--------|
| `tqdm` | Progress bars |
| `huggingface-hub` | Model download and auth |
| `jupyter` | Notebook support |

---

## GPU requirements per model

| Model | Params | Approx VRAM | Notes |
|:------|:------:|:-----------:|:------|
| `qwen3-0.6b` | 0.6B | ~2 GB | Fits on any modern GPU |
| `deepseek-r1-distill-qwen-1.5b` | 1.5B | ~4 GB | |
| `phi-4-mini-flash-reasoning` | 3.8B | ~8 GB | |
| `smollm3-3b` | 3B | ~8 GB | |
| `deepseek-coder-6.7b` | 6.7B | ~14 GB | |
| `qwen-7b` | 7B | ~15 GB | |
| `qwen-7b-coder` | 7B | ~15 GB | |
| `deepseek-r1-distill-qwen-7b` | 7B | ~15 GB | |
| `codellama-7b` | 7B | ~15 GB | |
| `llama-3.1-8b-instruct` | 8B | ~16 GB | |

All 7–8B models fit on an A100 40GB. For parallel runs with `--num-gpus 2`, each GPU handles a shard of tasks independently.

---

## Installing on an HPC with limited home/root space

If your root or home partition is near-full, store the conda env and pip cache on a larger partition:

```bash
# Create env on a large partition
conda create --prefix /large/partition/envs/dualsystem python=3.11 -y

# Use a TMPDIR on the large partition for pip
export TMPDIR=/large/partition/tmp_pip
mkdir -p $TMPDIR

TMPDIR=/large/partition/tmp_pip \
  conda run -p /large/partition/envs/dualsystem \
  pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128

TMPDIR=/large/partition/tmp_pip \
  conda run -p /large/partition/envs/dualsystem \
  pip install --no-cache-dir \
    transformers accelerate \
    scipy pandas numpy matplotlib pyarrow \
    tqdm huggingface-hub \
    tree-sitter tree-sitter-python tree-sitter-javascript \
    jupyter

# Then set the env var in your run scripts:
export CONDA_ENV=/large/partition/envs/dualsystem
```

The run scripts (`scripts/run_humanexp_v2.sh`, `scripts/run_tasks_unified_50.sh`) read `CONDA_ENV` from the environment, so setting this variable is all that's needed.

---

## Configuring TMPDIR and HF_HOME in run scripts

Both run scripts pick up these environment variables automatically:

```bash
export CONDA_ENV=/path/to/your/conda/env   # default: "dualsystem" (name-based)
export TMPDIR=/path/to/tmp                  # default: /tmp
export HF_HOME=/path/to/hf/cache           # default: ~/.cache/huggingface/
```

Set them in your shell profile or before launching the script.

---

## HuggingFace model downloads

Models are downloaded automatically on first use. To change the cache location:

```bash
export HF_HOME=/path/to/hf_cache
```

Some models (e.g. `meta-llama/Llama-3.1-8B-Instruct`) require accepting a gated license on huggingface.co before downloading. Authenticate first:

```bash
huggingface-cli login
```

---

## Troubleshooting

**"No space left on device" during pip install**: Set `TMPDIR` and use `--no-cache-dir` (see HPC section above).

**Slow first import**: On HPC, the first `import torch` per session can take ~30s due to filesystem caching. This is normal.

**CUDA mismatch**: If you see `CUDA error: no kernel image is available`, your torch CUDA build doesn't match the driver. Check with:

```bash
python -c "import torch; print(torch.version.cuda)"
nvidia-smi | grep 'Driver Version'
```

Then reinstall torch with the matching `--index-url` from [pytorch.org/get-started](https://pytorch.org/get-started/locally/).

**tmux for long runs**: Experiment runs take hours. Always launch inside tmux:

```bash
tmux new-session -s exp1
bash scripts/run_humanexp_v2.sh 48
# Ctrl+B, D to detach; tmux attach -t exp1 to reattach
```
