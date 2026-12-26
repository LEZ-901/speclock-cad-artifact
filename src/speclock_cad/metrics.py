"""Evaluation metrics for RAG faithfulness, abstention, citations, exactness parity,
and paired bootstrap statistical significance.
"""

from __future__ import annotations

from collections import Counter
import math
import re
import string
from typing import Iterable, Sequence

import numpy as np


_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_CIT_BRACKET_RE = re.compile(r"\[([\d,\s]+)\]")
_ABSTAIN_PATTERNS = (
    "cannot be answered",
    "can't be answered",
    "not enough information",
    "not enough context",
    "insufficient information",
    "no relevant information",
    "does not provide",
    "doesn't provide",
    "do not provide",
    "don't provide",
    "does not mention",
    "doesn't mention",
    "do not mention",
    "don't mention",
    "does not contain",
    "do not contain",
    "no information",
    "not mentioned",
    "not specified",
    "not stated",
    "unanswerable",
    "unknown based on the context",
    "cannot determine",
    "cannot answer",
    "i cannot answer",
    "none of the passages",
)


def normalize_answer(text: str) -> str:
    """Standard SQuAD/NQ answer normalization."""
    s = str(text or "").lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = _ARTICLES_RE.sub(" ", s)
    return " ".join(s.split())


def exact_match(prediction: str, references: Sequence[str]) -> float:
    pred_n = normalize_answer(prediction)
    return 1.0 if any(pred_n == normalize_answer(r) for r in references) else 0.0


def substring_match(prediction: str, references: Sequence[str]) -> float:
    """Word-boundary generative QA accuracy (prevents 'Paris' matching 'Parisian')."""
    pred_n = normalize_answer(prediction)
    if not pred_n:
        return 0.0
    for r in references:
        ref_n = normalize_answer(r)
        if not ref_n:
            continue
        pattern = r"(?<!\w)" + re.escape(ref_n) + r"(?!\w)"
        if re.search(pattern, pred_n):
            return 1.0
    return 0.0


def token_f1(prediction: str, references: Sequence[str]) -> float:
    pred_toks = normalize_answer(prediction).split()
    best = 0.0
    for r in references:
        ref_toks = normalize_answer(r).split()
        if not pred_toks and not ref_toks:
            return 1.0
        if not pred_toks or not ref_toks:
            continue
        common = Counter(pred_toks) & Counter(ref_toks)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        prec = num_same / len(pred_toks)
        rec = num_same / len(ref_toks)
        best = max(best, 2.0 * prec * rec / (prec + rec))
    return best


def is_abstention(prediction: str) -> bool:
    low = str(prediction or "").lower()
    return any(pat in low for pat in _ABSTAIN_PATTERNS)


def citation_precision_recall(
    prediction: str, gold_citation_indices: Iterable[int]
) -> tuple[float, float, float]:
    """Compute (precision, recall, f1) over inline [1] / [1, 2] passage citations."""
    cited: set[int] = set()
    for grp in _CIT_BRACKET_RE.findall(str(prediction or "")):
        for num in re.findall(r"\d+", grp):
            cited.add(int(num))
    gold = {int(g) for g in gold_citation_indices}
    if not gold and not cited:
        return 1.0, 1.0, 1.0
    if not cited:
        return 0.0, 0.0, 0.0
    if not gold:
        return 0.0, 0.0, 0.0
    tp = len(cited & gold)
    prec = tp / len(cited)
    rec = tp / len(gold)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def token_exact_agreement(
    seq_a: Sequence[int], seq_b: Sequence[int]
) -> dict[str, float | bool | int]:
    """Compare two generated token sequences for exact sequence and prefix parity."""
    la, lb = len(seq_a), len(seq_b)
    n_min = min(la, lb)
    prefix_match = 0
    for a, b in zip(seq_a, seq_b):
        if a == b:
            prefix_match += 1
        else:
            break
    pos_matches = sum(1 for a, b in zip(seq_a, seq_b) if a == b)
    n_max = max(la, lb)
    return {
        "exact_seq_match": list(seq_a) == list(seq_b),
        "token_agreement_rate": (pos_matches / n_max) if n_max > 0 else 1.0,
        "prefix_match_len": prefix_match,
        "len_a": la,
        "len_b": lb,
    }


def total_variation_distance(p: Sequence[float], q: Sequence[float]) -> float:
    pa = np.asarray(p, dtype=np.float64)
    qa = np.asarray(q, dtype=np.float64)
    return float(0.5 * np.sum(np.abs(pa - qa)))


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_resamples: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap CI and two-sided p-value for delta = mean(A) - mean(B)."""
    if n_resamples <= 0:
        raise ValueError(f"n_resamples must be > 0, got {n_resamples}")
    if not math.isfinite(ci) or not (0.0 < ci < 1.0):
        raise ValueError(f"ci must be in (0, 1), got {ci}")
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError("scores_a and scores_b must be non-empty 1D arrays of equal length")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("scores_a and scores_b must contain only finite values")
    n = a.size
    diff = a - b
    obs = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot = np.mean(diff[idx], axis=1)
    alpha = (1.0 - ci) / 2.0
    lo = float(np.quantile(boot, alpha))
    hi = float(np.quantile(boot, 1.0 - alpha))
    # Two-sided bootstrap p-value under H0: delta = 0
    centered = boot - obs
    p_val = float(np.mean(np.abs(centered) >= abs(obs)))
    return {
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "delta": obs,
        "ci_low": lo,
        "ci_high": hi,
        "p_value": max(p_val, 1.0 / (n_resamples + 1)),
    }


def percentile_summary(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0}
    return {
        "mean": round(float(np.mean(arr)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
    }
