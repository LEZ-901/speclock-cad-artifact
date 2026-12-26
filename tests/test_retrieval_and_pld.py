"""Unit tests for IR retrieval (BM25, RRF, Recall@k/MRR/nDCG@k), gold-rank
arrangement, EvidenceSuffixDrafter priority, and QA/citation/bootstrap metrics.
"""

from __future__ import annotations

import math

from speclock_cad.drafters import EvidenceSuffixDrafter
from speclock_cad.metrics import (
    citation_precision_recall,
    exact_match,
    is_abstention,
    paired_bootstrap_ci,
    substring_match,
    token_f1,
)
from speclock_cad.retrieval import (
    BM25Retriever,
    Passage,
    arrange_passages_by_gold_rank,
    compute_retrieval_metrics,
    format_cited_context,
    rrf_fuse,
)


def test_bm25_and_retrieval_metrics_exact() -> None:
    passages = [
        Passage("d1", "Saturn", "Titan is the largest moon of Saturn discovered by Huygens."),
        Passage("d2", "Mars", "Phobos and Deimos are the two small moons of Mars."),
        Passage("d3", "Jupiter", "Europa is an icy moon orbiting Jupiter."),
        Passage("d4", "Coffee", "Arabica beans grow at high elevation."),
    ]
    bm25 = BM25Retriever(passages)
    hits = bm25.search("Which moon orbits Saturn and was discovered by Huygens?", top_k=3)
    assert hits[0].doc_id == "d1"

    m = compute_retrieval_metrics(["d2", "d1", "d3"], relevant_doc_ids=["d1"], ks=(1, 3))
    assert m["recall@1"] == 0.0
    assert m["recall@3"] == 1.0
    assert abs(m["mrr"] - 0.5) < 1e-12
    assert abs(m["ndcg@3"] - (1.0 / math.log2(3.0))) < 1e-12

    fused = rrf_fuse([hits, list(reversed(hits))], top_k=3)
    assert len(fused) == 3


def test_gold_rank_arrangement_and_citations() -> None:
    gold = [Passage("g1", "Gold", "The capital of Wonderland is Emerald.")]
    distractors = [Passage(f"x{i}", f"Dist{i}", f"Unrelated fact {i}.") for i in range(1, 6)]

    r1 = arrange_passages_by_gold_rank(gold, distractors, top_k=5, gold_rank=1)
    assert r1[0].doc_id == "g1" and len(r1) == 5

    r3 = arrange_passages_by_gold_rank(gold, distractors, top_k=5, gold_rank=3)
    assert r3[2].doc_id == "g1" and len(r3) == 5

    r_none = arrange_passages_by_gold_rank(gold, distractors, top_k=5, gold_rank=None)
    assert all(p.doc_id != "g1" for p in r_none) and len(r_none) == 5

    ctx = format_cited_context(r3)
    assert "[3] Gold:" in ctx
    prec, rec, f1 = citation_precision_recall("According to [3], the capital is Emerald.", [3])
    assert prec == 1.0 and rec == 1.0 and f1 == 1.0


def test_evidence_suffix_drafter_context_priority() -> None:
    pld = EvidenceSuffixDrafter(max_ngram=4, min_ngram=2)
    # Same prefix [10, 20] appears in prompt -> [99, 98] and in context -> [30, 40, 50]
    prompt = [10, 20, 99, 98, 1, 2, 10, 20, 30, 40, 50]
    context = [10, 20, 30, 40, 50]
    pld.reset(grounded_prompt_ids=prompt, context_token_ids=context, first_token=20)
    prop = pld.propose([10, 20], k_eff=3)
    assert prop.source == "context_pld"
    assert prop.tokens == [30, 40, 50]

    # When not in context, falls back to prompt
    prop2 = pld.propose([99, 98], k_eff=2)
    assert prop2.source == "prompt_pld"
    assert prop2.tokens == [1, 2]


def test_qa_abstention_and_paired_bootstrap() -> None:
    import pytest

    assert exact_match("The Eiffel Tower!", ["Eiffel Tower"]) == 1.0
    assert substring_match("Based on [1], the answer is Paris.", ["Paris"]) == 1.0
    # Word-boundary protection: 'Paris' must NOT falsely match 'Parisian'
    assert substring_match("She is Parisian.", ["Paris"]) == 0.0
    assert token_f1("New York City", ["New York"]) > 0.7
    assert is_abstention("The provided passages do not mention the author's birth year.")
    assert not is_abstention("The author was born in 1942.")

    # Multi-citation bracket parsing
    p, r, f = citation_precision_recall("Supported by [1, 3] and [2].", [1, 2, 3])
    assert p == 1.0 and r == 1.0 and f == 1.0

    # Duplicate ranked_doc_ids cannot inflate Recall@k or nDCG@k above 1.0
    dup_m = compute_retrieval_metrics(["d1", "d1", "d1"], relevant_doc_ids=["d1"], ks=(1, 3))
    assert dup_m["recall@3"] == 1.0 and dup_m["ndcg@3"] == 1.0

    # Overlapping gold/distractor IDs rejected
    g = [Passage("same", "G", "Gold text")]
    d = [Passage("same", "D", "Distractor text")]
    with pytest.raises(ValueError):
        arrange_passages_by_gold_rank(g, d, top_k=2, gold_rank=1)

    # Unicode accented token preservation in BM25
    bm25_uni = BM25Retriever([Passage("u1", "Rhône", "François lives near the Rhône river.")])
    assert bm25_uni.search("Rhône François", top_k=1)[0].score > 0.0

    res = paired_bootstrap_ci([1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0], n_resamples=500)
    assert res["delta"] == 1.0 and res["ci_low"] == 1.0 and res["p_value"] < 0.01
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1.0, float("nan")], [0.0, 0.0])
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1.0, 0.0], [0.0, 0.0], n_resamples=0)
