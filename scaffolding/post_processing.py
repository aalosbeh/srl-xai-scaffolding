"""
Post-processing filters for generated scaffold messages.

Validates scaffold content against non-manipulation constraints,
checks token length, and applies text cleanup.

Author: Anas Alsobeh (anas.alsobeh@uvu.edu)
"""

import re
from typing import List, Tuple

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ScaffoldConfig


DEFAULT_BANNED_PHRASES = ScaffoldConfig().banned_phrases


def validate_scaffold(
    text: str,
    banned_phrases: List[str] = None,
    max_tokens: int = 80,
) -> Tuple[bool, List[str]]:
    """Validate a scaffold message against quality and safety constraints.

    Args:
        text: The generated scaffold text.
        banned_phrases: List of phrases that should not appear.
        max_tokens: Maximum token count (approximate by word count).

    Returns:
        Tuple of (is_valid, list_of_violations).
    """
    if banned_phrases is None:
        banned_phrases = DEFAULT_BANNED_PHRASES

    violations = []
    text_lower = text.lower()

    # Check banned phrases
    for phrase in banned_phrases:
        if phrase.lower() in text_lower:
            violations.append(f"Contains banned phrase: '{phrase}'")

    # Check approximate token length (rough: 1 token ~ 0.75 words)
    word_count = len(text.split())
    approx_tokens = int(word_count / 0.75)
    if approx_tokens > max_tokens * 1.2:  # 20% tolerance
        violations.append(
            f"Exceeds token limit: ~{approx_tokens} tokens (max {max_tokens})"
        )

    # Check for empty or very short messages
    if len(text.strip()) < 20:
        violations.append("Message is too short (less than 20 characters)")

    # Check for social comparison patterns
    comparison_patterns = [
        r"\bother\s+students?\b",
        r"\byour\s+peers?\b",
        r"\bclassmates?\b",
        r"\beveryone\s+else\b",
        r"\bmost\s+students?\b",
        r"\bbetter\s+than\b",
        r"\bworse\s+than\b",
        r"\branking\b",
        r"\bpercentile\b",
    ]
    for pattern in comparison_patterns:
        if re.search(pattern, text_lower):
            violations.append(f"Social comparison detected: '{pattern}'")

    # Check for urgency/pressure language
    urgency_patterns = [
        r"\bhurry\b",
        r"\brush\b",
        r"\bimmediately\b",
        r"\burgent\b",
        r"\btime\s+is\s+running\s+out\b",
        r"\bdon'?t\s+waste\b",
        r"\blast\s+chance\b",
        r"\bfalling\s+behind\b",
    ]
    for pattern in urgency_patterns:
        if re.search(pattern, text_lower):
            violations.append(f"Urgency pressure detected: '{pattern}'")

    # Check for guilt/shame language
    guilt_patterns = [
        r"\bashamed\b",
        r"\bshame\b",
        r"\bdisappoint\b",
        r"\bfailure\b(?!\s+to)",  # "failure" but not "failure to"
        r"\blet\s+down\b",
        r"\bwasted\b",
        r"\bnot\s+good\s+enough\b",
    ]
    for pattern in guilt_patterns:
        if re.search(pattern, text_lower):
            violations.append(f"Guilt/shame language detected: '{pattern}'")

    is_valid = len(violations) == 0
    return is_valid, violations


def filter_scaffold(text: str) -> str:
    """Apply text cleanup to a validated scaffold message.

    Removes extra whitespace, ensures proper sentence endings, and
    trims to appropriate length.

    Args:
        text: The validated scaffold text.

    Returns:
        Cleaned scaffold text.
    """
    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Remove any markdown formatting
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"\*(.+?)\*", r"\1", text)
    text = re.sub(r"^#+\s*", "", text, flags=re.MULTILINE)

    # Remove any role-play prefixes
    text = re.sub(r"^(As a learning coach,?\s*)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^(Here'?s?\s+a?\s*scaffold:?\s*)", "", text, flags=re.IGNORECASE)

    # Ensure the text ends with proper punctuation
    if text and text[-1] not in ".?!":
        text += "."

    return text


def compute_filter_statistics(
    scaffolds: List[str],
    banned_phrases: List[str] = None,
) -> dict:
    """Compute validation statistics over a batch of scaffolds.

    Args:
        scaffolds: List of scaffold text strings.
        banned_phrases: Banned phrase list.

    Returns:
        Dictionary of statistics.
    """
    total = len(scaffolds)
    valid_count = 0
    violation_types = {}

    for text in scaffolds:
        is_valid, violations = validate_scaffold(text, banned_phrases)
        if is_valid:
            valid_count += 1
        for v in violations:
            category = v.split(":")[0] if ":" in v else v
            violation_types[category] = violation_types.get(category, 0) + 1

    return {
        "total": total,
        "valid": valid_count,
        "invalid": total - valid_count,
        "validity_rate": valid_count / max(total, 1),
        "violation_breakdown": violation_types,
    }
