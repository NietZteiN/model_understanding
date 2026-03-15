import os
import subprocess
import json
import argparse
import sys
from datetime import datetime, timezone
from src import config

def get_git_info():
    """Retrieves the current git commit hash and diff."""
    try:
        # Get current commit hash
        commit_hash = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()

        # Get current diff (uncommitted changes)
        git_diff = subprocess.check_output(
            ["git", "diff", "HEAD"], stderr=subprocess.DEVNULL
        ).decode("utf-8")
        
        # Get current branch
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()

        return {
            "commit_hash": commit_hash,
            "branch": branch,
            "git_diff": git_diff,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    except Exception as e:
        print(f"Warning: Failed to retrieve git info: {e}")
        return {
            "error": str(e),
            "timestamp": datetime.now(timezone.utc).isoformat()
        }

def save_experiment_metadata(experiment_name):
    """Saves experiment metadata (git info, etc.) to the experiment directory."""
    exp_dirs = config.get_experiment_dirs(experiment_name)
    output_dir = exp_dirs["root"]
    os.makedirs(output_dir, exist_ok=True)
    
    metadata = get_git_info()
    metadata["experiment_name"] = experiment_name
    
    metadata_path = os.path.join(output_dir, "metadata.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Saved experiment metadata to {metadata_path}")
    
# ═══════════════════════════════════════════════════════════════════════════
# XML TAG EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════

import re


def strip_think_tag(text: str) -> str:
    """
    Strip DeepSeek-R1's native </think> prefix from model output.

    DeepSeek-R1-Distill models always emit </think> at the start of their
    visible output (closing their internal reasoning block). This pollutes
    extraction if not removed.

    Returns:
        The text with leading </think> (and surrounding whitespace) removed.
    """
    stripped = text.strip()
    if stripped.startswith('</think>'):
        stripped = stripped[len('</think>'):].strip()
    return stripped

def extract_xml_tag(text: str, tag: str, nudge_fallback: bool = False) -> str:
    """
    Extract the content of an XML tag from model output.

    Supports both <tag>content</tag> and multiline content.
    Returns empty string if the tag is not found.

    Args:
        text: The full model output string
        tag: The tag name (e.g. 'final_answer', 'thinking', 'check_work')
        nudge_fallback: If True, and the opening tag is absent but the closing
            tag is present, treat the text from the beginning up to the closing
            tag as the content. Use this for suffix-nudged prompts where the
            opening tag was appended to the prompt itself and is NOT part of the
            generated tokens.

    Returns:
        The extracted content, stripped of leading/trailing whitespace.
    """
    pattern = rf'<{tag}>(.*?)</{tag}>'
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()

    # Nudge fallback: opening tag was provided by the prompt (suffix nudge),
    # so it won't appear in the generated text.
    if nudge_fallback:
        close_tag = f'</{tag}>'
        if close_tag in text:
            # Everything before the first closing tag is the content
            content = text.split(close_tag)[0]
            return content.strip()

    return ""


def extract_xml_tag_nudged(text: str, tag: str) -> str:
    """Convenience wrapper for extract_xml_tag with nudge_fallback=True."""
    return extract_xml_tag(text, tag, nudge_fallback=True)


def extract_final_answer(text: str, nudge: bool = False) -> str:
    """
    Extract the final answer from model output.

    Tries <final_answer> tag first. Falls back to the full text
    if the tag is not found (backward compatibility).

    Args:
        text: The full model output string
        nudge: If True, apply suffix-nudge fallback for opening tag.

    Returns:
        The extracted final answer string.
    """
    # Strip DeepSeek's native </think> prefix before extraction
    cleaned = strip_think_tag(text)
    answer = extract_xml_tag(cleaned, "final_answer", nudge_fallback=nudge)
    if answer:
        return answer
    # Fallback: try \boxed{} pattern (common in math-trained models)
    boxed_match = re.search(r'\\boxed\{(.+?)\}', cleaned)
    if boxed_match:
        return boxed_match.group(1).strip()
    # Fallback: return the full text (backward compat with unstructured outputs)
    return cleaned


def extract_thinking(text: str, nudge: bool = False) -> str:
    """
    Extract thinking/reasoning from model output.

    Supports <reasoning>, <thinking>, and DeepSeek-R1's native <think> tags.
    Optionally handles suffix-nudged prompts where the tag was the prompt suffix.

    Args:
        text: The full model output string
        nudge: If True, apply suffix-nudge fallback for the opening tag.

    Returns:
        The extracted reasoning content, or empty string.
    """
    # Try <reasoning> first (new standard)
    result = extract_xml_tag(text, "reasoning", nudge_fallback=nudge)
    if result:
        return result
    # Try <thinking> (legacy standard)
    result = extract_xml_tag(text, "thinking", nudge_fallback=nudge)
    if result:
        return result
    # Fallback: try DeepSeek-R1's native <think> tag
    return extract_xml_tag(text, "think", nudge_fallback=nudge)


def extract_check_work(text: str, nudge: bool = False) -> str:
    """Extract self-verification content from <check_work> tags."""
    return extract_xml_tag(text, "check_work", nudge_fallback=nudge)


def extract_memorized_key(text: str, nudge: bool = False) -> str:
    """Extract the memorized key from <memorized_key> tags."""
    return extract_xml_tag(text, "memorized_key", nudge_fallback=nudge)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Experiment Utilities")
    parser.add_argument("--save-metadata", action="store_true", help="Save experiment metadata")
    parser.add_argument("--experiment", required=True, help="Experiment name")
    
    args = parser.parse_args()
    
    if args.save_metadata:
        save_experiment_metadata(args.experiment)
