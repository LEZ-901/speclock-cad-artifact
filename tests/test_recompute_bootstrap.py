"""Tests for fast inverted-index BM25 equivalence and fail-closed CPU-only recompute_bootstrap."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

from speclock_cad.retrieval import BM25Retriever, Passage, tokenize_ir


def _load_recompute_mod():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "recompute_bootstrap.py"
    spec = importlib.util.spec_from_file_location("recompute_bootstrap", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _naive_bm25_scores(passages: list[Passage], query: str, k1: float = 1.5, b: float = 0.75) -> list[tuple[str, float]]:
    doc_tfs = []
    doc_lens = []
    df: dict[str, int] = {}
    for p in passages:
        toks = tokenize_ir(f"{p.title} {p.text}")
        doc_lens.append(len(toks))
        tf: dict[str, int] = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        doc_tfs.append(tf)
        for t in tf:
            df[t] = df.get(t, 0) + 1
    avgdl = sum(doc_lens) / len(passages)
    idf = {t: math.log(1.0 + (len(passages) - f + 0.5) / (f + 0.5)) for t, f in df.items()}
    scores = np.zeros(len(passages), dtype=np.float64)
    for t in tokenize_ir(query):
        if t not in idf:
            continue
        for idx in range(len(passages)):
            tf = doc_tfs[idx].get(t, 0)
            if tf == 0:
                continue
            denom = tf + k1 * (1.0 - b + b * (doc_lens[idx] / avgdl))
            scores[idx] += idf[t] * (tf * (k1 + 1.0)) / denom
    order = np.argsort(-scores, kind="stable")
    return [(passages[int(i)].doc_id, float(scores[int(i)])) for i in order]


def test_inverted_index_bm25_exact_equivalence_ties_and_edge_cases() -> None:
    passages = [
        Passage(f"d{i:02d}", f"Title {i}", f"Alpha beta gamma term{i % 5} shared token token {i}")
        for i in range(40)
    ]
    bm25 = BM25Retriever(passages)
    for q in ["beta term2 token token", "missingword", "Title 17 gamma"]:
        fast = bm25.search(q, top_k=10)
        naive = _naive_bm25_scores(passages, q)[:10]
        assert [h.doc_id for h in fast] == [d for d, _ in naive]
        for h, (_, sc) in zip(fast, naive):
            assert h.score == sc  # bit-for-bit identical float64!

    # Zero-score exclusion (include_zero=False) returns empty on unmatched/empty queries
    assert bm25.search("nonexistent_xyz", top_k=5, include_zero=False) == []
    assert bm25.search("", top_k=5, include_zero=False) == []
    assert BM25Retriever([]).search("alpha", top_k=5) == []

    # Deterministic doc_id tie-break independent of insertion order
    tied_passages = [
        Passage("doc_b", "Same", "identical text body"),
        Passage("doc_a", "Same", "identical text body"),
        Passage("doc_c", "Other", "unrelated"),
    ]
    bm_tied = BM25Retriever(tied_passages)
    hits_tied = bm_tied.search("identical body", top_k=2, tie_break_by_doc_id=True, include_zero=False)
    assert [h.doc_id for h in hits_tied] == ["doc_a", "doc_b"]


def _make_item(
    qid: str,
    method: str,
    repeat: int,
    *,
    hw_class: str = "h100_80gb",
    gpu_name: str = "NVIDIA H100 80GB",
    total_ns: int = 100_000_000,
    ttft_ns: int = 10_000_000,
    text: str = "According to [1], the answer is Paris.",
    doc_ids: list[str] | None = None,
    gold_doc_ids: list[str] | None = None,
    gold_cite_indices: list[int] | None = None,
) -> dict:
    dids = ["d1", "d2"] if doc_ids is None else doc_ids
    gids = ["d1"] if gold_doc_ids is None else gold_doc_ids
    gc = [1] if gold_cite_indices is None else gold_cite_indices
    return {
        "schema": "speclock.item.v1",
        "run_id": "test",
        "hardware": {"class": hw_class, "name": gpu_name, "dtype": "torch.bfloat16"},
        "config": {"family": "qwen3_8b", "suite": "hotpot_global", "top_k": 5},
        "query_id": qid,
        "repeat": repeat,
        "method": method,
        "retrieval": {"doc_ids": dids, "gold_doc_ids": gids, "gold_cite_indices": gc},
        "generation": {
            "text": text,
            "num_tokens": 20,
            "ttft_ns": ttft_ns,
            "total_ns": total_ns,
            "mean_accept_len": 1.5,
        },
        "references": ["Paris"],
    }


def test_recompute_bootstrap_deterministic_holm_and_fail_closed(tmp_path: Path) -> None:
    mod = _load_recompute_mod()

    # 0. Known-answer Holm-Bonferroni vector: sorted (0.01*4=0.04, 0.03*3=0.09, max(0.09,0.04*2)=0.09, 0.20*1=0.20)
    adj = mod.holm_bonferroni([0.04, 0.01, 0.03, 0.20])
    assert [round(x, 4) for x in adj] == [0.09, 0.04, 0.09, 0.20]

    # 1. Valid 10-query x 5-repeat dataset (with 1 no-gold query verifying conditional cite_f1!)
    rows = []
    for i in range(10):
        qid = f"q{i}"
        gids = ["d1"] if i < 9 else ["d99"]  # q9 has no gold in top-k!
        gc = [1] if i < 9 else []
        for rep in range(1, 6):
            rows.append(_make_item(qid, "batched_adacad", rep, total_ns=200_000_000 + rep * 1000, gold_doc_ids=gids, gold_cite_indices=gc))
            rows.append(_make_item(qid, "speclock_adacad_pld", rep, total_ns=100_000_000 + rep * 500, gold_doc_ids=gids, gold_cite_indices=gc))
    p = tmp_path / "valid.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps({"files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()}}), encoding="utf-8")

    recs = mod.load_and_validate_items([p], manifest_path=man)
    r1 = mod.analyze_items(recs, n_resamples=2000, seed=2027)
    r2 = mod.analyze_items(recs, n_resamples=2000, seed=2027)
    assert r1 == r2
    sp = r1["paired_comparisons"]["vs_batched_adacad"]["speclock_adacad_pld"]["speedup_vs_baseline"]
    assert 1.99 <= sp["geo_mean_speedup"] <= 2.01
    assert r1["gold_in_top_k_queries"] == 9
    assert r1["methods"]["speclock_adacad_pld"]["cite_f1_gold_present"] == 1.0
    assert "p_value_holm" in r1["paired_comparisons"]["vs_batched_adacad"]["speclock_adacad_pld"]["cite_f1_gold_present_diff_vs_baseline"]

    # 2. Missing manifest entry rejected (fail closed!)
    bad_man = tmp_path / "bad_man.json"
    bad_man.write_text(json.dumps({"files": {}}), encoding="utf-8")
    with pytest.raises(mod.BootstrapValidationError, match="absent from manifest"):
        mod.load_and_validate_items([p], manifest_path=bad_man)

    # 3. Same hardware class but DIFFERENT GPU model rejected!
    bad_hw = tmp_path / "bad_hw.jsonl"
    bad_hw.write_text(
        json.dumps(_make_item("q0", "batched_adacad", 1, gpu_name="NVIDIA H100 80GB")) + "\n"
        + json.dumps(_make_item("q0", "speclock_adacad_pld", 1, gpu_name="NVIDIA A100 80GB")) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(mod.BootstrapValidationError, match="Mixed hardware"):
        mod.load_and_validate_items([bad_hw])

    # 4. Boolean timing or ttft > total rejected
    bad_bool = tmp_path / "bad_bool.jsonl"
    rec_b = _make_item("q0", "batched_adacad", 1)
    rec_b["generation"]["total_ns"] = True
    bad_bool.write_text(json.dumps(rec_b) + "\n", encoding="utf-8")
    with pytest.raises(mod.BootstrapValidationError, match="Invalid timing"):
        mod.load_and_validate_items([bad_bool])

    bad_ttft = tmp_path / "bad_ttft.jsonl"
    bad_ttft.write_text(
        json.dumps(_make_item("q0", "batched_adacad", 1, total_ns=100, ttft_ns=200)) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(mod.BootstrapValidationError, match="Invalid timing"):
        mod.load_and_validate_items([bad_ttft])

    # 5. Non-1..R repeat IDs rejected
    with pytest.raises(mod.BootstrapValidationError, match="1..R"):
        mod.analyze_items([_make_item("q0", "batched_adacad", 2)], n_resamples=200)

    # 6. Greedy text drift across repeats rejected
    with pytest.raises(mod.BootstrapValidationError, match="drifted"):
        mod.analyze_items(
            [
                _make_item("q0", "batched_adacad", 1, text="Paris"),
                _make_item("q0", "batched_adacad", 2, text="Lyon"),
            ],
            n_resamples=200,
        )

    # 7. Mismatched gold_cite_indices rejected
    with pytest.raises(mod.BootstrapValidationError, match="gold_cite_indices mismatch"):
        mod.analyze_items(
            [_make_item("q0", "batched_adacad", 1, doc_ids=["d1", "d2"], gold_doc_ids=["d2"], gold_cite_indices=[1])],
            n_resamples=200,
        )
