"""
Model inference with full logprob and entropy collection.

Supports local models (via HuggingFace/vLLM) and API models (Fireworks/OpenAI).
Returns structured InferenceResult with token-by-token entropy traces.
"""

import math
import time
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

import torch
from src import config


# ═══════════════════════════════════════════════════════════════════════════
# DATA CLASSES
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class TokenInfo:
    """Per-token information collected during inference."""
    text: str
    position: int
    logprob: float
    entropy: float                          # Shannon entropy of next-token distribution
    ppl: float                              # exp(-logprob)
    self_certainty: float = 0.0             # KL divergence from uniform distribution
    top_k: List[Tuple[str, float]] = field(default_factory=list)  # Top-k alternatives
    is_identifier: bool = False             # Set later by token_analysis


@dataclass
class InferenceResult:
    """Structured output from a single inference run."""
    answer_text: str
    cot_text: str                           # Full reasoning trace
    cot_token_count: int
    tokens: List[TokenInfo]                 # Full token-by-token data
    raw_logprobs: Optional[List[float]]     # None for API models without logprobs
    generation_time_ms: float
    prompt_text: str = ""                   # The prompt that was used


# ═══════════════════════════════════════════════════════════════════════════
# MODEL LOADING
# ═══════════════════════════════════════════════════════════════════════════

_loaded_models = {}  # Cache to avoid reloading


def load_model(model_name: str):
    """
    Load a model and tokenizer.

    Args:
        model_name: Key from config.MODELS

    Returns:
        (model, tokenizer) tuple
    """
    if model_name in _loaded_models:
        return _loaded_models[model_name]

    model_info = config.MODELS[model_name]

    if model_info["backend"] == "api":
        # API models don't need local loading
        _loaded_models[model_name] = (None, None)
        return (None, None)

    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    
    # Patch DynamicCache for custom models that might still use it
    if not hasattr(DynamicCache, "seen_tokens"):
        def get_seen_tokens(self):
            return self.get_seq_length()
        DynamicCache.seen_tokens = property(get_seen_tokens)

    hf_name = model_info["hf_name"]
    print(f"Loading model: {hf_name}...")

    trust_remote = True
    attn_impl = "sdpa"
    if "phi-3" in model_name.lower():
        # native transformers Phi3 implementation is more stable with DynamicCache
        trust_remote = False
        attn_impl = "eager"

    tokenizer = AutoTokenizer.from_pretrained(hf_name, trust_remote_code=trust_remote)

    model = AutoModelForCausalLM.from_pretrained(
        hf_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=trust_remote,
        attn_implementation=attn_impl,
    )
    model.eval()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    _loaded_models[model_name] = (model, tokenizer)
    print(f"Model loaded: {hf_name}")
    return (model, tokenizer)


# ═══════════════════════════════════════════════════════════════════════════
# PROMPT BUILDING
# ═══════════════════════════════════════════════════════════════════════════

def build_prompt(task: dict, condition: str, model_name: str = None, **kwargs) -> str:
    """
    Build a formatted prompt for a task under a given condition.

    Args:
        task: Standardized task dict from data_loader
        condition: One of "S1", "S2", "S2+", "S1-constrained", etc.
        model_name: Name of the model to inject specific think/no_think tags.
        **kwargs: Extra format variables (e.g. first_pass_answer for S2+_PASS2)

    Returns:
        Formatted prompt string ready for the model
    """
    # Special case: TWO_PASS_ANSWER takes thinking_text instead of first_pass_answer
    template = config.load_prompt_template(condition)
    
    irrelevant_context = ""
    if condition == "CONTEXT_LOAD":
        # Inject ~3k tokens of genuinely irrelevant boilerplate
        irrelevant_context = "\n".join(
            f"class DummyIrrelevantClass{i}:\n    def do_nothing_{i}(self):\n        return {i}\n" 
            for i in range(300)
        )

    prompt = template.format(
        code=task["code"],
        input=task["input"],
        max_tokens=config.MAX_TOKENS,  # For S1-constrained
        first_pass_answer=kwargs.get("first_pass_answer", ""),
        thinking_text=kwargs.get("thinking_text", ""),
        hints=task.get("hints", "Look closely at the logic and potential edge cases."),
        irrelevant_context=irrelevant_context,
    )

    # Inject thinking control tags based on model and condition
    if model_name:
        is_think_mode = config.CONDITION_THINKING_MODE.get(condition)
        if is_think_mode is not None:
            tag = "/think" if is_think_mode else "/no_think"
            # If the prompt has </system_instructions>, place it inside, otherwise append.
            if "</system_instructions>" in prompt:
                prompt = prompt.replace("</system_instructions>", f"\n{tag}\n</system_instructions>")
            else:
                prompt = prompt + f"\n{tag}\n"

    return prompt


# ═══════════════════════════════════════════════════════════════════════════
# LOCAL INFERENCE (HuggingFace)
# ═══════════════════════════════════════════════════════════════════════════

def run_inference(model, tokenizer, prompt: str, max_new_tokens: int = config.MAX_TOKENS) -> InferenceResult:
    """
    Run local inference with full logprob/entropy collection.

    Args:
        model: HuggingFace model
        tokenizer: HuggingFace tokenizer
        prompt: Formatted prompt string
        max_new_tokens: Maximum number of tokens to generate

    Returns:
        InferenceResult with complete token-by-token data
    """
    # Tokenize
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    # Generate with scores for entropy computation
    start_time = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=config.TEMPERATURE if config.TEMPERATURE > 0 else None,
            do_sample=config.TEMPERATURE > 0,
            top_p=config.TOP_P,
            return_dict_in_generate=True,
            output_scores=True,
        )
    generation_time_ms = (time.time() - start_time) * 1000

    # Extract generated tokens (excluding prompt)
    generated_ids = outputs.sequences[0][input_len:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

    # Process token-by-token logprobs and entropy
    tokens = []
    raw_logprobs = []

    for i, (token_id, scores) in enumerate(zip(generated_ids, outputs.scores)):
        # scores[i] shape: [1, vocab_size] — logits for step i
        logits = scores[0]  # Remove batch dim

        # Compute probabilities and entropy
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = torch.softmax(logits, dim=-1)

        # Shannon entropy: H = -Σ p * log(p)
        entropy = -(probs * log_probs).sum().item()
        # Handle NaN from log(0)
        if math.isnan(entropy):
            entropy = 0.0

        # Self-Certainty: KL(u || p) = -(log|V| + 1/|V| * Σ log(p))
        vocab_size = logits.shape[-1]
        token_self_certainty = -(math.log(vocab_size) + log_probs.mean().item())

        # This token's logprob
        token_logprob = log_probs[token_id].item()
        token_ppl = math.exp(-token_logprob)

        # Top-k alternatives
        top_k_values, top_k_indices = torch.topk(log_probs, config.TOP_K_LOGPROBS)
        top_k = [
            (tokenizer.decode([idx.item()]), val.item())
            for val, idx in zip(top_k_values, top_k_indices)
        ]

        token_text = tokenizer.decode([token_id.item()])
        token_info = TokenInfo(
            text=token_text,
            position=i,
            logprob=token_logprob,
            entropy=entropy,
            ppl=token_ppl,
            self_certainty=token_self_certainty,
            top_k=top_k,
        )
        tokens.append(token_info)
        raw_logprobs.append(token_logprob)

    return InferenceResult(
        answer_text=generated_text,
        cot_text=generated_text,
        cot_token_count=len(tokens),
        tokens=tokens,
        raw_logprobs=raw_logprobs,
        generation_time_ms=generation_time_ms,
        prompt_text=prompt,
    )


def get_token_char_bounds(tokenizer, text: str) -> Optional[List[Tuple[int, int]]]:
    """
    Return (start_char, end_char) per token, aligning with score_sequence output.
    Uses the tokenizer's offset mapping for authoritative character alignment.
    Returns None if offset mapping is unavailable (e.g., legacy tokenizer).

    Args:
        tokenizer: HuggingFace tokenizer
        text: Raw string that was or will be tokenized

    Returns:
        List of [start, end] per token, or None if unsupported
    """
    try:
        enc = tokenizer(text, return_offsets_mapping=True)
        mapping = enc["offset_mapping"]
        if not mapping:
            return None
        # score_sequence uses input_ids[1:], so skip first token if it's special (0,0)
        if len(mapping) > 1 and mapping[0] == (0, 0):
            mapping = mapping[1:]
        return [list(m) for m in mapping]
    except (TypeError, KeyError) as e:
        import warnings
        warnings.warn(f"get_token_char_bounds: offset mapping unavailable ({e})")
        return None


def score_sequence(model, tokenizer, text: str) -> List[TokenInfo]:
    """
    Score a raw text sequence (e.g., input code) without generating new tokens.
    Extracts token-by-token perplexity, entropy, and logprobs.

    Args:
        model: HuggingFace model
        tokenizer: HuggingFace tokenizer
        text: Raw string to score

    Returns:
        List of TokenInfo objects for the input text.
    """
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"][0]
    
    with torch.no_grad():
        outputs = model(**inputs)
        
    logits = outputs.logits[0, :-1, :]  # Shifted logits
    target_ids = input_ids[1:]          # Shifted target ids
    
    tokens = []
    
    for i, target_id in enumerate(target_ids):
        step_logits = logits[i]
        
        log_probs = torch.log_softmax(step_logits, dim=-1)
        probs = torch.softmax(step_logits, dim=-1)
        
        entropy = -(probs * log_probs).sum().item()
        if math.isnan(entropy):
            entropy = 0.0
            
        vocab_size = step_logits.shape[-1]
        token_self_certainty = -(math.log(vocab_size) + log_probs.mean().item())
        
        token_logprob = log_probs[target_id].item()
        token_ppl = math.exp(-token_logprob)
        
        top_k_values, top_k_indices = torch.topk(log_probs, config.TOP_K_LOGPROBS)
        top_k = [
            (tokenizer.decode([idx.item()]), val.item())
            for val, idx in zip(top_k_values, top_k_indices)
        ]
        
        token_text = tokenizer.decode([target_id.item()])
        token_info = TokenInfo(
            text=token_text,
            position=i,
            logprob=token_logprob,
            entropy=entropy,
            ppl=token_ppl,
            self_certainty=token_self_certainty,
            top_k=top_k,
        )
        tokens.append(token_info)
        
    return tokens


# ═══════════════════════════════════════════════════════════════════════════
# API INFERENCE (Fireworks / OpenAI-compatible)
# ═══════════════════════════════════════════════════════════════════════════

def run_inference_api(model_name: str, prompt: str, max_new_tokens: int = config.MAX_TOKENS) -> InferenceResult:
    """
    Run API inference (Fireworks.ai / OpenAI-compatible).

    Args:
        model_name: Key from config.MODELS
        prompt: Formatted prompt string
        max_new_tokens: Maximum number of tokens to generate

    Returns:
        InferenceResult (tokens/entropy may be empty if API doesn't support logprobs)
    """
    import openai

    model_info = config.MODELS[model_name]
    provider = model_info.get("api_provider", "openai")

    # Configure client based on provider
    if provider == "fireworks":
        client = openai.OpenAI(
            base_url="https://api.fireworks.ai/inference/v1",
            api_key=os.environ.get("FIREWORKS_API_KEY", ""),
        )
        api_model = f"accounts/fireworks/models/{model_info['hf_name']}"
    else:
        client = openai.OpenAI()
        api_model = model_info["hf_name"]

    start_time = time.time()
    response = client.chat.completions.create(
        model=api_model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_new_tokens,
        temperature=config.TEMPERATURE,
        logprobs=model_info.get("logprobs", False),
        top_logprobs=config.TOP_K_LOGPROBS if model_info.get("logprobs") else None,
    )
    generation_time_ms = (time.time() - start_time) * 1000

    answer_text = response.choices[0].message.content or ""

    # Extract logprobs if available
    tokens = []
    raw_logprobs = []

    if response.choices[0].logprobs and response.choices[0].logprobs.content:
        for i, token_data in enumerate(response.choices[0].logprobs.content):
            logprob = token_data.logprob
            ppl = math.exp(-logprob)

            # Top-k from API
            top_k = []
            if token_data.top_logprobs:
                top_k = [
                    (alt.token, alt.logprob)
                    for alt in token_data.top_logprobs
                ]

            token_info = TokenInfo(
                text=token_data.token,
                position=i,
                logprob=logprob,
                entropy=0.0,  # API doesn't give full distribution for entropy
                ppl=ppl,
                self_certainty=0.0,
                top_k=top_k,
            )
            tokens.append(token_info)
            raw_logprobs.append(logprob)

    return InferenceResult(
        answer_text=answer_text,
        cot_text=answer_text,
        cot_token_count=len(tokens) if tokens else len(answer_text.split()),
        tokens=tokens,
        raw_logprobs=raw_logprobs if raw_logprobs else None,
        generation_time_ms=generation_time_ms,
        prompt_text=prompt,
    )


# ═══════════════════════════════════════════════════════════════════════════
# CONVENIENCE
# ═══════════════════════════════════════════════════════════════════════════

def run_task(model_name: str, task: dict, condition: str,
             model=None, tokenizer=None, max_new_tokens: int = config.MAX_TOKENS) -> InferenceResult:
    """
    High-level convenience: build prompt and run inference for a task.

    Args:
        model_name: Key from config.MODELS
        task: Standardized task dict
        condition: "S1", "S2", "S2+", etc.
        model: Pre-loaded model (optional, avoids reloading)
        tokenizer: Pre-loaded tokenizer (optional)
        max_new_tokens: Sequence generation limit

    Returns:
        InferenceResult
    """
    prompt = build_prompt(task, condition, model_name=model_name)
    model_info = config.MODELS[model_name]

    if model_info["backend"] == "api":
        return run_inference_api(model_name, prompt, max_new_tokens=max_new_tokens)
    else:
        if model is None or tokenizer is None:
            model, tokenizer = load_model(model_name)
        return run_inference(model, tokenizer, prompt, max_new_tokens=max_new_tokens)


def run_task_s2plus(model_name: str, task: dict,
                    model=None, tokenizer=None):
    """
    True two-pass S2+: generate an answer, then verify it.

    Pass 1: Generate answer using BASELINE prompt.
    Pass 2: Send answer back with S2+_PASS2 verification prompt.

    Args:
        model_name: Key from config.MODELS
        task: Standardized task dict
        model: Pre-loaded model (optional)
        tokenizer: Pre-loaded tokenizer (optional)

    Returns:
        Tuple of (pass1_result, pass2_result) InferenceResults.
        pass2_result.answer_text is the verified/corrected answer.
    """
    # Pass 1: generate answer using BASELINE
    pass1_result = run_task(model_name, task, "BASELINE",
                            model=model, tokenizer=tokenizer)

    # Pass 2: verify the answer
    pass2_prompt = build_prompt(task, "S2+_PASS2", model_name=model_name,
                                first_pass_answer=pass1_result.answer_text)
    model_info = config.MODELS[model_name]

    if model_info["backend"] == "api":
        pass2_result = run_inference_api(model_name, pass2_prompt)
    else:
        if model is None or tokenizer is None:
            model, tokenizer = load_model(model_name)
        pass2_result = run_inference(model, tokenizer, pass2_prompt)

    return pass1_result, pass2_result

def run_task_twopass_thinking(model_name: str, task: dict,
                              model=None, tokenizer=None):
    """
    Two-pass inference focusing on generating thinking first, then answering.

    Pass 1: Generate reasoning using TWO_PASS_THINKING prompt.
    Pass 2: Send reasoning back with TWO_PASS_ANSWER prompt.

    Args:
        model_name: Key from config.MODELS
        task: Standardized task dict
        model: Pre-loaded model (optional)
        tokenizer: Pre-loaded tokenizer (optional)

    Returns:
        Tuple of (pass1_result, pass2_result) InferenceResults.
        pass2_result.answer_text is the final answer.
    """
    from src.utils import extract_thinking

    # Pass 1: generate reasoning
    pass1_result = run_task(model_name, task, "TWO_PASS_THINKING",
                            model=model, tokenizer=tokenizer)

    # Extract the reasoning to feed into pass 2
    thinking_text = extract_thinking(pass1_result.answer_text)
    # Fallback to full text if tags missing
    if not thinking_text:
        thinking_text = pass1_result.answer_text

    # Pass 2: generate final answer
    pass2_prompt = build_prompt(task, "TWO_PASS_ANSWER", model_name=model_name,
                                thinking_text=thinking_text)
    model_info = config.MODELS[model_name]

    if model_info["backend"] == "api":
        pass2_result = run_inference_api(model_name, pass2_prompt)
    else:
        if model is None or tokenizer is None:
            model, tokenizer = load_model(model_name)
        pass2_result = run_inference(model, tokenizer, pass2_prompt)

    return pass1_result, pass2_result
