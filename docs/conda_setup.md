# Conda Environment Setup — Dual-System LLM Analysis

## Quick Start

```bash
# Activate the environment
conda activate dualsystem

# Run experiments from the project root
cd /path/to/model_understanding_release
python -m src.batch_runner --model qwen3-0.6b --experiment pilot --limit 5

# Run in parallel across all available GPUs
python -m src.batch_runner --model deepseek-r1-distill-qwen-7b --experiment full_run --num-gpus 4
```

## Environment Details

| Item | Value |
|:-----|:------|
| **Python** | 3.11 |
| **PyTorch** | 2.4+ with CUDA 12.x |
| **CUDA** | 12.1 or 12.8 |

> **Tip for HPC users**: If your home or root partition is near-full, create the conda environment and pip cache on a larger data partition. See [SETUP.md](../SETUP.md) for full instructions.

## Installed Packages

Core:
- `torch` (with NVIDIA CUDA libraries)
- `transformers`
- `accelerate`

Scientific:
- `scipy`, `pandas`, `pyarrow`, `numpy`, `matplotlib`

Code analysis:
- `tree-sitter`, `tree-sitter-python`, `tree-sitter-javascript`

Utilities:
- `tqdm`, `huggingface-hub`, `jupyter`

## Creating the Environment

```bash
# Standard setup (home partition has enough space)
conda create -n dualsystem python=3.11 -y
conda activate dualsystem

# Install PyTorch (adjust URL for your CUDA version — see pytorch.org)
pip install torch --index-url https://download.pytorch.org/whl/cu128

# Install remaining dependencies
pip install transformers accelerate \
    scipy pandas pyarrow matplotlib numpy \
    tqdm huggingface-hub jupyter \
    tree-sitter tree-sitter-python tree-sitter-javascript
```

For HPC-specific setup with limited root/home space, see [SETUP.md](../SETUP.md).

## Troubleshooting

**Slow imports**: First import on HPC may be slow (~30s) due to filesystem I/O. Subsequent imports are faster once files are cached.

**CUDA mismatch**: Run `python -c "import torch; print(torch.version.cuda)"` and compare to `nvidia-smi`. Reinstall torch with the matching `--index-url` if they differ.
