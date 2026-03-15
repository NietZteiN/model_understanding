# Prompt Engineering Strategy

We use prompt manipulations to influence the model's reasoning mode, shifting between System 1 (heuristic/fast) and System 2 (deliberative/slow).

## Core Prompt Conditions (S1, S2, S2+)

All prompt templates are stored in the `prompts/` directory.

### S1: Heuristic / Fast Mode
**Goal:** Force the model to use pattern recognition and avoid step-by-step tracing.
- **Template:** `s1_heuristic_20260218.txt`
- **Key Instruction:** "Answer quickly. Don’t simulate step-by-step; use your intuition and pattern recognition."

### S2: Tracing / Deliberative Mode
**Goal:** Force the model into explicit line-by-line simulation.
- **Template:** `s2_tracing_20260218.txt`
- **Key Instruction:** "Simulate execution line-by-line. Track all variable states explicitly at each step."

### S2+: Verify / Double-Check Mode
**Goal:** Highest level of deliberation, including an explicit consistency check.
- **Template:** `s2plus_verify_20260218.txt`
- **Key Instruction:** "After reasoning through the problem, perform an explicit consistency check: re-run your logic mentally and verify your answer matches."

### Two-Pass Thinking Mode
**Goal:** True multi-pass generation explicitly isolating reasoning from final answer derivation in separate context requests.
- **Pass 1 Template:** `s2_twopass_thinking.txt`
- **Pass 2 Template:** `s2_twopass_answer.txt`
- **Technique:** First query the model to produce only `<reasoning>`. A second independent query supplies this extracted reasoning back as read-only context to extract strictly the `<final_answer>`.

## Specialized Conditions

### S1-Constrained (Cognitive Load)
**Goal:** Simulate human cognitive load / dual-task paradigms.
- **Template:** `s1_constrained_20260218.txt`
- **Technique:** Injects an irrelevant task (e.g., explaining color theory) before the code problem and imposes a token limit.

## Implementation Details

The `src/config.py` file maps condition names to their respective template files:

```python
CONDITION_PROMPT_FILES = {
    "S1": "prompts/s1_heuristic_20260218.txt",
    "S2": "prompts/s2_tracing_20260218.txt",
    "S2+": "prompts/s2plus_verify_20260218.txt",
    "S1-constrained": "prompts/s1_constrained_20260218.txt",
    "TWO_PASS_THINKING": "prompts/s2_twopass_thinking.txt",
    "TWO_PASS_ANSWER": "prompts/s2_twopass_answer.txt",
}
```

Prompts are loaded and formatted with `{code}` and `{input}` variables during the inference loop.
