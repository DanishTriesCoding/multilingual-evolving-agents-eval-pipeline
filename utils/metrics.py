"""
metrics.py
==========
Scoring functions. DROP uses SQuAD-style normalized Exact Match + F1 (with strict numeracy penalty).
SNIPS uses strict normalized accuracy on the intent label.
"""

import re
import string
from collections import Counter

URDU_DIGITS = str.maketrans('۰۱۲۳۴۵۶۷۸۹', '0123456789')

def _normalize(text: str) -> str:
    text = str(text).lower()
    
    # [CRITICAL FIX]: Translate Urdu numerals to standard Latin numerals
    text = text.translate(URDU_DIGITS)
    
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = " ".join(text.split())
    return text

def _extract_numbers(text: str) -> list[str]:
    return re.findall(r"\b\d+(?:\.\d+)?\b", text)

def f1_score(prediction: str, gold: str) -> float:
    pred_norm = _normalize(prediction)
    gold_norm = _normalize(gold)

    pred_tokens = pred_norm.split()
    gold_tokens = gold_norm.split()

    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)

    # DROP strict numeracy rule: if numbers in gold are missing or mismatched in pred, F1 = 0.0
    gold_nums = _extract_numbers(gold_norm)
    pred_nums = _extract_numbers(pred_norm)
    if gold_nums and gold_nums != pred_nums:
        return 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: str, gold: str) -> int:
    """Strict exact match post-normalization."""
    return int(_normalize(prediction) == _normalize(gold))


def snips_accuracy(prediction: str, gold: str) -> int:
    """Strict exact accuracy post-normalization."""
    return int(_normalize(prediction) == _normalize(gold))