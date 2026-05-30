"""
metrics.py
Custom evaluation metrics and analysis utilities for CyberLLM-NER.

Includes:
  - Span-level P/R/F1 (exact and partial match)
  - Per-entity-type breakdown
  - Confusion matrix over entity types
  - McNemar's significance test between two models
  - Bootstrap confidence intervals
"""

import math
import random
from collections import defaultdict
from typing import List, Dict, Tuple, Set, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

Span = Tuple[int, int, str]        # (start, end, entity_type)
BIOSeq = List[str]


# ---------------------------------------------------------------------------
# BIO → spans
# ---------------------------------------------------------------------------

def bio_to_spans(labels: BIOSeq) -> List[Span]:
    """
    Convert a BIO label sequence to a list of (start, end, type) spans.
    end is exclusive.
    """
    spans = []
    i = 0
    while i < len(labels):
        if labels[i].startswith("B-"):
            etype = labels[i][2:]
            j = i + 1
            while j < len(labels) and labels[j] == f"I-{etype}":
                j += 1
            spans.append((i, j, etype))
            i = j
        else:
            i += 1
    return spans


# ---------------------------------------------------------------------------
# Exact span match
# ---------------------------------------------------------------------------

def _count_exact(gold: List[BIOSeq], pred: List[BIOSeq]):
    tp = fp = fn = 0
    for g_seq, p_seq in zip(gold, pred):
        g_spans: Set[Span] = set(bio_to_spans(g_seq))
        p_spans: Set[Span] = set(bio_to_spans(p_seq))
        tp += len(g_spans & p_spans)
        fp += len(p_spans - g_spans)
        fn += len(g_spans - p_spans)
    return tp, fp, fn


def prf1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f1


def evaluate_exact(
    gold: List[BIOSeq],
    pred: List[BIOSeq],
) -> Dict:
    """
    Compute micro-averaged exact-match Precision, Recall, and F1.

    Returns:
        dict with keys 'precision', 'recall', 'f1', 'tp', 'fp', 'fn'
    """
    tp, fp, fn = _count_exact(gold, pred)
    p, r, f1 = prf1(tp, fp, fn)
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


# ---------------------------------------------------------------------------
# Per-entity-type breakdown
# ---------------------------------------------------------------------------

def evaluate_per_type(
    gold: List[BIOSeq],
    pred: List[BIOSeq],
) -> Dict[str, Dict]:
    """
    Compute P/R/F1 for each entity type separately.

    Returns:
        dict mapping entity_type → {'precision', 'recall', 'f1', 'support'}
    """
    counts: Dict[str, Dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    for g_seq, p_seq in zip(gold, pred):
        g_spans: Set[Span] = set(bio_to_spans(g_seq))
        p_spans: Set[Span] = set(bio_to_spans(p_seq))

        for span in p_spans:
            if span in g_spans:
                counts[span[2]]["tp"] += 1
            else:
                counts[span[2]]["fp"] += 1
        for span in g_spans:
            if span not in p_spans:
                counts[span[2]]["fn"] += 1

    results = {}
    for etype, c in counts.items():
        p, r, f1 = prf1(c["tp"], c["fp"], c["fn"])
        results[etype] = {
            "precision": p, "recall": r, "f1": f1,
            "support": c["tp"] + c["fn"],
        }
    return results


def print_per_type_table(results: Dict[str, Dict]):
    header = f"{'Entity Type':20s}  {'P':>7}  {'R':>7}  {'F1':>7}  {'Support':>8}"
    print(header)
    print("-" * len(header))
    for etype, r in sorted(results.items(), key=lambda x: -x[1]["f1"]):
        print(f"{etype:20s}  {r['precision']:7.4f}  {r['recall']:7.4f}  "
              f"{r['f1']:7.4f}  {r['support']:8d}")


# ---------------------------------------------------------------------------
# Partial match (type-only or boundary-only)
# ---------------------------------------------------------------------------

def evaluate_partial(
    gold: List[BIOSeq],
    pred: List[BIOSeq],
    mode: str = "type",          # "type" | "boundary" | "overlap"
) -> Dict:
    """
    Partial-match evaluation.

    mode="type":     credit if predicted type matches gold type (boundary can differ)
    mode="boundary": credit if token span overlaps gold span (type can differ)
    mode="overlap":  credit if both type matches and spans overlap
    """
    tp = fp = fn = 0
    for g_seq, p_seq in zip(gold, pred):
        g_spans = bio_to_spans(g_seq)
        p_spans = bio_to_spans(p_seq)

        matched_g = set()
        matched_p = set()

        for pi, ps in enumerate(p_spans):
            for gi, gs in enumerate(g_spans):
                if gi in matched_g:
                    continue
                match = False
                if mode == "type":
                    match = ps[2] == gs[2]
                elif mode == "boundary":
                    match = ps[0] < gs[1] and gs[0] < ps[1]   # overlap
                elif mode == "overlap":
                    match = ps[2] == gs[2] and ps[0] < gs[1] and gs[0] < ps[1]
                if match:
                    matched_g.add(gi)
                    matched_p.add(pi)
                    break

        tp += len(matched_p)
        fp += len(p_spans) - len(matched_p)
        fn += len(g_spans) - len(matched_g)

    p, r, f1 = prf1(tp, fp, fn)
    return {"precision": p, "recall": r, "f1": f1, "mode": mode}


# ---------------------------------------------------------------------------
# Entity confusion matrix
# ---------------------------------------------------------------------------

def entity_confusion_matrix(
    gold: List[BIOSeq],
    pred: List[BIOSeq],
    entity_types: Optional[List[str]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    Build a confusion matrix over entity types (for misclassified entities).
    Rows = gold type, Columns = predicted type.
    An extra column/row "O" represents missed/spurious entities.
    """
    if entity_types is None:
        entity_types = sorted({s[2] for seq in gold for s in bio_to_spans(seq)} |
                               {s[2] for seq in pred for s in bio_to_spans(seq)})
    labels = entity_types + ["O"]
    lbl2idx = {l: i for i, l in enumerate(labels)}
    n = len(labels)
    matrix = np.zeros((n, n), dtype=int)

    for g_seq, p_seq in zip(gold, pred):
        g_spans = {(s[0], s[1]): s[2] for s in bio_to_spans(g_seq)}
        p_spans = {(s[0], s[1]): s[2] for s in bio_to_spans(p_seq)}
        all_positions = set(g_spans) | set(p_spans)
        for pos in all_positions:
            g_type = g_spans.get(pos, "O")
            p_type = p_spans.get(pos, "O")
            if g_type != "O" or p_type != "O":
                matrix[lbl2idx[g_type], lbl2idx[p_type]] += 1

    return matrix, labels


def print_confusion_matrix(matrix: np.ndarray, labels: List[str]):
    w = max(len(l) for l in labels) + 2
    header = " " * w + "  ".join(f"{l:>{w}}" for l in labels)
    print(header)
    for i, row in enumerate(matrix):
        print(f"{labels[i]:>{w}}" + "  ".join(f"{v:>{w}}" for v in row))


# ---------------------------------------------------------------------------
# McNemar's test (model comparison)
# ---------------------------------------------------------------------------

def mcnemar_test(
    gold: List[BIOSeq],
    pred_a: List[BIOSeq],
    pred_b: List[BIOSeq],
) -> Tuple[float, float]:
    """
    McNemar's test for statistical significance between two NER models.

    Returns:
        (chi2_statistic, p_value)
    """
    from scipy.stats import chi2 as chi2_dist

    correct_a = []
    correct_b = []
    for g, a, b in zip(gold, pred_a, pred_b):
        g_spans = set(bio_to_spans(g))
        ca = set(bio_to_spans(a)) == g_spans
        cb = set(bio_to_spans(b)) == g_spans
        correct_a.append(ca)
        correct_b.append(cb)

    n01 = sum(1 for ca, cb in zip(correct_a, correct_b) if not ca and cb)
    n10 = sum(1 for ca, cb in zip(correct_a, correct_b) if ca and not cb)

    if n01 + n10 == 0:
        return 0.0, 1.0

    # With continuity correction
    chi2 = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    p_value = 1.0 - chi2_dist.cdf(chi2, df=1)
    return chi2, p_value


# ---------------------------------------------------------------------------
# Bootstrap confidence interval for F1
# ---------------------------------------------------------------------------

def bootstrap_f1(
    gold: List[BIOSeq],
    pred: List[BIOSeq],
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """
    Bootstrap confidence interval for the micro-averaged F1 score.

    Returns:
        (f1_mean, lower_bound, upper_bound)
    """
    rng = random.Random(seed)
    n = len(gold)
    f1_scores = []

    for _ in range(n_bootstrap):
        indices = [rng.randint(0, n - 1) for _ in range(n)]
        g_sample = [gold[i] for i in indices]
        p_sample = [pred[i] for i in indices]
        tp, fp, fn = _count_exact(g_sample, p_sample)
        _, _, f1 = prf1(tp, fp, fn)
        f1_scores.append(f1)

    f1_scores.sort()
    alpha = 1 - confidence
    lower = f1_scores[int(alpha / 2 * n_bootstrap)]
    upper = f1_scores[int((1 - alpha / 2) * n_bootstrap)]
    return float(np.mean(f1_scores)), lower, upper
