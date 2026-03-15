"""
Token-level classification for code snippets.

Classifies tokens as identifiers, keywords, operators, etc.
Used by metrics.py to determine which perplexity spikes occur on identifiers
(critical for the L1b adversarial naming analysis).
"""

import re
from typing import Set, Dict

# ═══════════════════════════════════════════════════════════════════════════
# LANGUAGE KEYWORDS
# ═══════════════════════════════════════════════════════════════════════════

PYTHON_KEYWORDS = {
    "False", "None", "True", "and", "as", "assert", "async", "await",
    "break", "class", "continue", "def", "del", "elif", "else", "except",
    "finally", "for", "from", "global", "if", "import", "in", "is",
    "lambda", "nonlocal", "not", "or", "pass", "raise", "return",
    "try", "while", "with", "yield",
}

PYTHON_BUILTINS = {
    "print", "len", "range", "int", "str", "float", "list", "dict",
    "set", "tuple", "bool", "type", "input", "open", "map", "filter",
    "zip", "sorted", "reversed", "enumerate", "sum", "min", "max",
    "abs", "round", "hex", "oct", "bin", "ord", "chr", "isinstance",
    "issubclass", "hasattr", "getattr", "setattr", "delattr", "super",
    "property", "staticmethod", "classmethod", "any", "all", "iter",
    "next", "id", "hash", "repr", "format",
}

JS_KEYWORDS = {
    "abstract", "arguments", "await", "boolean", "break", "byte", "case",
    "catch", "char", "class", "const", "continue", "debugger", "default",
    "delete", "do", "double", "else", "enum", "export", "extends", "false",
    "final", "finally", "float", "for", "function", "goto", "if",
    "implements", "import", "in", "instanceof", "int", "interface", "let",
    "long", "native", "new", "null", "package", "private", "protected",
    "public", "return", "short", "static", "super", "switch",
    "synchronized", "this", "throw", "throws", "transient", "true", "try",
    "typeof", "undefined", "var", "void", "volatile", "while", "with",
    "yield",
}

JS_BUILTINS = {
    "console", "Math", "JSON", "Array", "Object", "String", "Number",
    "Boolean", "Date", "RegExp", "Error", "Map", "Set", "Promise",
    "Symbol", "parseInt", "parseFloat", "isNaN", "isFinite",
    "encodeURI", "decodeURI", "setTimeout", "setInterval", "log",
    "push", "pop", "shift", "unshift", "slice", "splice", "concat",
    "join", "indexOf", "includes", "forEach", "map", "filter",
    "reduce", "find", "some", "every", "sort", "reverse", "keys",
    "values", "entries", "length", "toString", "valueOf",
}

# Regex for identifier-like tokens
_IDENTIFIER_RE = re.compile(r'^[a-zA-Z_][a-zA-Z0-9_]*$')


# ═══════════════════════════════════════════════════════════════════════════
# TOKEN CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════════════

def get_keywords(language: str) -> Set[str]:
    """Get the keyword set for a language."""
    if language == "python":
        return PYTHON_KEYWORDS
    elif language == "javascript":
        return JS_KEYWORDS
    return set()


def get_builtins(language: str) -> Set[str]:
    """Get the built-in names for a language."""
    if language == "python":
        return PYTHON_BUILTINS
    elif language == "javascript":
        return JS_BUILTINS
    return set()


def is_identifier_token(token_text: str, language: str) -> bool:
    """
    Check if a token text looks like a user-defined identifier.

    An identifier is a valid name that is NOT a keyword or built-in.
    This is a heuristic — it works on individual tokens, not full AST.

    Args:
        token_text: The token string (stripped of whitespace)
        language: "python" or "javascript"

    Returns:
        True if the token looks like a user-defined identifier
    """
    text = token_text.strip()

    # Must look like a valid identifier
    if not _IDENTIFIER_RE.match(text):
        return False

    # Must not be a keyword or built-in
    keywords = get_keywords(language)
    builtins = get_builtins(language)

    if text in keywords or text in builtins:
        return False

    # Single-char tokens that are likely variables (a, b, x, etc.)
    # or multi-char names — both count as identifiers
    return True


def classify_tokens(code: str, language: str) -> Dict[str, str]:
    """
    Classify all identifier-like tokens in a code string.

    Args:
        code: The code string to analyze
        language: "python" or "javascript"

    Returns:
        Dict mapping token text -> type ("identifier", "keyword", "builtin", "other")
    """
    keywords = get_keywords(language)
    builtins = get_builtins(language)
    classifications = {}

    # Extract all word-like tokens
    word_tokens = re.findall(r'[a-zA-Z_][a-zA-Z0-9_]*', code)

    for token in set(word_tokens):
        if token in keywords:
            classifications[token] = "keyword"
        elif token in builtins:
            classifications[token] = "builtin"
        elif _IDENTIFIER_RE.match(token):
            classifications[token] = "identifier"
        else:
            classifications[token] = "other"

    return classifications


def get_identifier_set(code: str, language: str) -> Set[str]:
    """
    Get the set of all user-defined identifiers in a code snippet.

    Args:
        code: The code string
        language: "python" or "javascript"

    Returns:
        Set of identifier strings
    """
    classifications = classify_tokens(code, language)
    return {tok for tok, typ in classifications.items() if typ == "identifier"}


def annotate_inference_tokens(tokens, code: str, language: str):
    """
    Annotate a list of TokenInfo objects with is_identifier flags.

    This modifies the tokens in-place.

    Args:
        tokens: List of TokenInfo from inference.py
        code: The code snippet (for extracting identifier names)
        language: "python" or "javascript"
    """
    identifier_set = get_identifier_set(code, language)

    for token in tokens:
        text = token.text.strip()
        token.is_identifier = text in identifier_set
