import math
from typing import List, Tuple, Dict
import numpy as np
from scipy.signal import find_peaks

from tree_sitter import Language, Parser
import tree_sitter_python
import tree_sitter_javascript

from src.inference import TokenInfo
from src.metrics import AocMetrics, AocRegion

# Initialize Tree-sitter parsers
PY_LANGUAGE = Language(tree_sitter_python.language())
JS_LANGUAGE = Language(tree_sitter_javascript.language())

def get_parser(language: str) -> Parser:
    parser = Parser()
    if language.lower() == "python":
        parser.language = PY_LANGUAGE
    elif language.lower() in ["javascript", "js"]:
        parser.language = JS_LANGUAGE
    else:
        raise ValueError(f"Unsupported language for AOC: {language}")
    return parser

def calculate_sequence_metrics(tokens: List[TokenInfo]) -> Dict[str, float]:
    """Calculate sequence-level perplexity metrics."""
    if not tokens:
        return {"sequence_pr_norm": 0.0, "sequence_avg_ppl": 0.0}
    
    logprobs = [t.logprob for t in tokens]
    n = len(logprobs)
    sum_logprobs = sum(logprobs)
    
    # Pr_norm(T) = exp(sum(logprob) / n)
    # Average PPL = exp(-sum(logprob) / n)
    pr_norm = math.exp(sum_logprobs / n)
    avg_ppl = math.exp(-sum_logprobs / n)
    
    return {
        "sequence_pr_norm": pr_norm,
        "sequence_avg_ppl": avg_ppl
    }

def detect_peaks(tokens: List[TokenInfo], prominence: float = 0.8, span: int = 1) -> List[int]:
    """Detect sharp peaks in the token perplexity sequence."""
    if not tokens:
        return []
        
    ppls = np.array([t.ppl for t in tokens])
    
    # find_peaks returns a tuple: (peak_indices, properties_dict)
    peaks, _ = find_peaks(ppls, prominence=prominence, distance=span)
    return peaks.tolist()

def expand_lexically(peak_indices: List[int], tokens: List[TokenInfo]) -> List[Tuple[int, int]]:
    """
    Expand single-token peaks into logical expressions using lexical rules.
    Returns a list of (start_idx, end_idx) tuples (inclusive bounds).
    """
    regions = []
    n = len(tokens)
    
    for i in peak_indices:
        start = i
        end = i
        
        # Current token text
        curr_text = tokens[i].text.strip()
        
        if i < n - 1:
            next_text = tokens[i+1].text.strip()
            # Rule 1: Compound operators
            if curr_text == "-" and next_text == "-":
                end = i + 1
            elif curr_text == "+" and next_text == "+":
                end = i + 1
            elif curr_text in [">", "<", "=", "!"] and next_text == "=":
                end = i + 1
            elif curr_text in ["+", "-", "*", "/", "%"] and next_text == "=":
                end = i + 1
                
        if i > 0:
            prev_text = tokens[i-1].text.strip()
            # Rule 2: Property Access
            if prev_text == "." or prev_text.endswith("['") or prev_text.endswith('["'):
                start = i - 1
            # Assignment or attribute access where the peak is the dot or equal
            elif curr_text == ".":
                start = i - 1
                if i < n - 1:
                    end = i + 1
            elif curr_text == "=":
                start = i - 1
                if i < n - 1:
                    end = i + 1
                    
        regions.append((start, end))
        
    return regions

def merge_regions(regions: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Merge adjacent or overlapping token regions."""
    if not regions:
        return []
        
    # Sort by start index
    sorted_regions = sorted(regions, key=lambda x: x[0])
    
    merged = [list(sorted_regions[0])]
    for current in sorted_regions[1:]:
        last_merged = merged[-1]
        
        # If current region overlaps or is adjacent
        if current[0] <= last_merged[1] + 1:
            last_merged[1] = max(last_merged[1], current[1])
        else:
            merged.append(list(current))
            
    return [(r[0], r[1]) for r in merged]

def get_character_bounds(tokens: List[TokenInfo], start_idx: int, end_idx: int, full_code: str) -> Tuple[int, int]:
    """Calculate the character bounds for a token sequence with greedy search."""
    char_pos = 0
    token_char_bounds = []
    
    for t in tokens:
        # HuggingFace tokenizers have varied prefix characters for spaces (e.g., ' ')
        t_text = t.text.replace(' ', ' ').replace('Ġ', ' ')
        
        if not t_text.strip():
            token_char_bounds.append((char_pos, char_pos + len(t_text)))
            char_pos += len(t_text)
            continue
            
        # Find exactly where it is
        idx = full_code.find(t_text.strip(), char_pos)
        if idx == -1:
            idx = char_pos
            
        start = idx
        end = idx + len(t_text.strip())
        token_char_bounds.append((start, end))
        char_pos = end
        
    if not token_char_bounds:
        return 0, 0
        
    start_idx = max(0, start_idx)
    end_idx = min(len(token_char_bounds)-1, end_idx)
    
    c_start = token_char_bounds[start_idx][0]
    c_end = token_char_bounds[end_idx][1]
    
    return c_start, c_end


def filter_by_ast(code: str, language: str, regions: List[Tuple[int, int]], tokens: List[TokenInfo]) -> List[AocRegion]:
    """Filter regions based on AST representation."""
    parser = get_parser(language)
    tree = parser.parse(bytes(code, "utf8"))
    
    valid_regions = []
    
    DROP_TYPES = {
        "identifier", "type_identifier", "property_identifier",
        "if_statement", "for_statement", "while_statement", "function_declaration",
        "comment", "{", "}", "(", ")", ";", "," 
    }
    
    for (t_start, t_end) in regions:
        c_start, c_end = get_character_bounds(tokens, t_start, t_end, code)
        
        # We want the smallest node that fully contains [c_start, c_end]
        node = tree.root_node.descendant_for_byte_range(c_start, c_end)
        
        if node is None:
            continue
            
        # Traverse up if we landed on a raw string or bare operator
        while node.parent and node.type in ["+", "-", "*", "/", "=", "==", "===", "!=", "!==", "<", ">", "<=", ">="]:
            node = node.parent
            
        if node.type in DROP_TYPES:
            continue
            
        region_tokens = tokens[t_start:t_end+1]
        if not region_tokens:
            continue
            
        region_ppls = [t.ppl for t in region_tokens]
        avg_ppl = sum(region_ppls) / len(region_ppls)
        max_ppl = max(region_ppls)
        
        region_text = code[node.start_byte:node.end_byte]
        
        valid_regions.append(AocRegion(
            start_char_idx=node.start_byte,
            end_char_idx=node.end_byte,
            text=region_text,
            ast_type=node.type,
            avg_ppl=avg_ppl,
            max_ppl=max_ppl
        ))
        
    return valid_regions


def compute_aoc_metrics(code: str, language: str, tokens: List[TokenInfo]) -> AocMetrics:
    """Orchestrator to compute all AOC metrics."""
    # 1. Sequence metrics
    seq_metrics = calculate_sequence_metrics(tokens)
    
    # 2. Peak detection
    peak_indices = detect_peaks(tokens, prominence=0.8, span=1)
    
    # 3. Lexical Expansion
    expanded = expand_lexically(peak_indices, tokens)
    
    # 4. Merging
    merged = merge_regions(expanded)
    
    # 5. AST filtering
    aoc_regions = filter_by_ast(code, language, merged, tokens)
    
    return AocMetrics(
        sequence_avg_ppl=seq_metrics["sequence_avg_ppl"],
        sequence_pr_norm=seq_metrics["sequence_pr_norm"],
        total_regions_found=len(aoc_regions),
        regions=aoc_regions
    )
