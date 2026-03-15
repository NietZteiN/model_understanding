# Metrics Guide

This project employs a multi-tiered measurement system to capture the internal and external signatures of LLM reasoning.

## 1. Internal Metrics (Logprob-Based)

These metrics require access to the model's next-token probability distributions (e.g., via vLLM's `logprobs` parameter).

### Perplexity Spikes (Atoms of Confusion)
- **Concept:** Specific code constructs (Atoms of Confusion) trigger sudden increases in model uncertainty.
- **Detection Algorithm:**
    - Calculate per-token perplexity: `ppl_t = exp(-log P(token_t | context))`.
    - Flag as a spike if `ppl_t > median(ppl) + 3 * MAD(ppl)` or if the token is in the top 2% of surprisal values.
- **Metric:** `identifier_spike_fraction` measures how much confusion localizes on variable names (critical for L1b obfuscation).

### Entropy Smooth Decay (System 2 Signature)
- **Concept:** Successful deliberative reasoning should show a smooth decrease in uncertainty (entropy) over the trace.
- **Metrics:**
    - `decay_rho`: Spearman correlation between token position and entropy (Expect negative for S2).
    - `delta_volatility`: Standard deviation of the change in entropy (Lower = smoother).
- **Pass Indicator:** `smooth_decay` is true if `decay_rho < -0.2` and volatility is below a threshold (default 1.5).

## 2. UID (Uniform Information Density)

The project applies the UID hypothesis from psycholinguistics to LLM reasoning traces.

### Step-Level Information Density ($ID_i$)
For each reasoning step $i$, we compute a composite score:
$$ID_{i} = w_{LP}LP_{i} - w_{H}H_{i} + w_{D}D_{i}$$
- **$LP_i$ (Log-Probability):** Average token log-prob (confidence signal).
- **$H_i$ (Entropy):** Average token entropy (uncertainty signal).
- **$D_i$ (Confidence Gap):** $LP_i - LP_{i-1}$ (divergence signal).
- **Weights:** Equally weighted (1/3 each) by default.

### Trace-Level Uniformity
- **Variance & Std Dev:** Measures global instability ($\sigma = \sqrt{Var}$) of the surprisal distribution.
- **Gini Coefficient:** Captures unevenness of information distribution.
- **Shannon Evenness:** Measures balance normalized for sequence length.
- **Local Smoothness:** Sum of "Spikes" and "Falls" exceeding dynamic thresholds ($T = \mu_\Delta \pm k \sigma_\Delta$).

### Outlier Detection
Steps exceeding $\mu + 2\sigma$ of the entropy sequence are automatically flagged as processing outliers, visually marked in default plots, and isolated in Reasoning Outlier Reports.

## 3. Output Metrics

Metrics observable from the generated text alone.

### CoT (Chain-of-Thought) Length
- **Metric:** `cot_token_count`.
- **Note:** While S2 usually produces longer traces, more tokens do not always mean better thinking (hallucination risk). Length must be evaluated alongside accuracy.

### Accuracy / Pass Rate
- Standard binary metric for whether the model's final answer matches the gold output across unit tests.
