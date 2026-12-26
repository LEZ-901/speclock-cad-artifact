#!/usr/bin/env python3
"""Build immutable global HotpotQA validation corpus (~66k unique Wikipedia passages)
with sentence-aligned supporting-facts qrels, full-corpus BM25, full-corpus Dense
(BAAI/bge-small-en-v1.5, deterministic (-score, doc_id) tie-breaking), and Hybrid RRF
retrieval evaluation across all 7,405 queries.

Outputs under --out-dir:
  - corpus_stats.json         (dedup, collision, truncation, and model/dataset provenance)
  - ir_eval_summary.json      (7,405-query Recall@5/10/20, MRR, nDCG@10, Unique-Title@20, paired CIs)
  - top20_rankings_80q.json   (exact 80 generation queries from seed=2027 with sentence-level
                               supporting-fact metadata and verified deeper-RRF Top-20)
  - manifest.json             (SHA-256 hashes of all archived artifacts)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import time
import unicodedata
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from speclock_cad.metrics import paired_bootstrap_ci
from speclock_cad.retrieval import (
    BM25Retriever,
    Passage,
    RankedHit,
    compute_retrieval_metrics,
    rrf_fuse,
)


_WS_RE = re.compile(r"\s+")


def norm_text(s: str) -> str:
    return _WS_RE.sub(" ", unicodedata.normalize("NFKC", str(s or ""))).strip()


def norm_title(s: str) -> str:
    return norm_text(s).lower()


def canonical_doc_id(title_norm: str, text_norm: str) -> str:
    h = hashlib.sha256(f"{title_norm}\0{text_norm}".encode("utf-8")).hexdigest()[:16]
    return f"hp_{h}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_corpus_and_qrels(ds: Any) -> tuple[
    list[Passage],
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    """Deduplicate exact (normalized_title, normalized_text) passages and align supporting facts
    preserving original sentence indices (never shifting sent_id by dropping empty strings!).
    """
    docs_by_id: dict[str, dict[str, Any]] = {}
    title_to_doc_ids: dict[str, set[str]] = defaultdict(set)
    raw_passage_count = 0

    queries: list[dict[str, Any]] = []
    total_sf = 0
    mapped_sf = 0
    unmapped_sf = 0
    queries_with_unmapped_sf = 0

    for row_idx in range(len(ds)):
        row = ds[row_idx]
        titles = row["context"]["title"]
        sents_list = row["context"]["sentences"]
        if len(titles) != len(sents_list):
            raise ValueError(f"Row {row_idx} context title/sentences length mismatch")

        local_title_to_entries: dict[str, list[tuple[str, list[str]]]] = defaultdict(list)
        for t_raw, sents_raw in zip(titles, sents_list):
            raw_passage_count += 1
            t_disp = norm_text(t_raw)
            t_norm = norm_title(t_raw)
            # Preserve exact original sent_id positions; join only non-empty sentences for text
            sents_indexed = [norm_text(s) for s in sents_raw]
            text_norm = " ".join(s for s in sents_indexed if s)
            if not text_norm:
                continue
            did = canonical_doc_id(t_norm, text_norm)
            title_to_doc_ids[t_norm].add(did)
            if did not in docs_by_id:
                docs_by_id[did] = {
                    "doc_id": did,
                    "title": t_disp,
                    "title_norm": t_norm,
                    "text": text_norm,
                    "sentences": sents_indexed,
                }
            local_title_to_entries[t_norm].append((did, sents_indexed))

        sf_titles = row["supporting_facts"]["title"]
        sf_sent_ids = row["supporting_facts"]["sent_id"]
        if len(sf_titles) != len(sf_sent_ids):
            raise ValueError(f"Row {row_idx} supporting_facts title/sent_id length mismatch")

        rel_doc_ids: set[str] = set()
        gold_sent_map: dict[str, list[int]] = defaultdict(list)
        gold_sent_texts: dict[str, list[str]] = defaultdict(list)
        row_unmapped = 0

        for sf_t, sf_sid in zip(sf_titles, sf_sent_ids):
            total_sf += 1
            sid_int = int(sf_sid)
            tn = norm_title(sf_t)
            cands = local_title_to_entries.get(tn, [])
            matched_did: str | None = None
            matched_sent_txt: str | None = None
            for did, sents_idx in cands:
                if 0 <= sid_int < len(sents_idx) and sents_idx[sid_int]:
                    matched_did = did
                    matched_sent_txt = sents_idx[sid_int]
                    break
            if matched_did is None and len(cands) == 1:
                matched_did = cands[0][0]
                if 0 <= sid_int < len(cands[0][1]) and cands[0][1][sid_int]:
                    matched_sent_txt = cands[0][1][sid_int]
            if matched_did is not None:
                mapped_sf += 1
                rel_doc_ids.add(matched_did)
                if sid_int not in gold_sent_map[matched_did]:
                    gold_sent_map[matched_did].append(sid_int)
                if matched_sent_txt and matched_sent_txt not in gold_sent_texts[matched_did]:
                    gold_sent_texts[matched_did].append(matched_sent_txt)
            else:
                unmapped_sf += 1
                row_unmapped += 1

        if row_unmapped > 0:
            queries_with_unmapped_sf += 1

        queries.append(
            {
                "row_idx": row_idx,
                "id": f"hotpot_{row['id']}",
                "raw_id": str(row["id"]),
                "question": str(row["question"]),
                "answers": [str(row["answer"])],
                "gold_doc_ids": sorted(rel_doc_ids),
                "gold_supporting_sent_ids": {k: sorted(v) for k, v in gold_sent_map.items()},
                "gold_supporting_sent_texts": dict(gold_sent_texts),
                "n_supporting_facts": len(sf_titles),
                "unmapped_supporting_facts": row_unmapped,
            }
        )

    # Sort corpus deterministically by canonical doc_id (guarantees stable sort == (-score, doc_id)!)
    sorted_ids = sorted(docs_by_id.keys())
    passages = [
        Passage(
            doc_id=did,
            title=docs_by_id[did]["title"],
            text=docs_by_id[did]["text"],
        )
        for did in sorted_ids
    ]

    collision_titles = {t: len(dids) for t, dids in title_to_doc_ids.items() if len(dids) > 1}
    queries_zero_gold = sum(1 for q in queries if not q["gold_doc_ids"])
    stats = {
        "dataset": "hotpotqa/hotpot_qa",
        "config": "distractor",
        "split": "validation",
        "total_queries": len(queries),
        "queries_zero_mapped_gold": queries_zero_gold,
        "raw_passage_occurrences": raw_passage_count,
        "exact_unique_passages": len(passages),
        "unique_normalized_titles": len(title_to_doc_ids),
        "collision_titles_count": len(collision_titles),
        "max_variants_per_title": max((len(v) for v in title_to_doc_ids.values()), default=0),
        "duplicate_occurrence_rate": round(1.0 - (len(passages) / max(1, raw_passage_count)), 4),
        "total_supporting_facts": total_sf,
        "mapped_supporting_facts": mapped_sf,
        "unmapped_supporting_facts": unmapped_sf,
        "queries_with_unmapped_sf": queries_with_unmapped_sf,
        "mean_relevant_docs_per_query": round(
            float(np.mean([len(q["gold_doc_ids"]) for q in queries])), 4
        ),
    }
    return passages, docs_by_id, queries, stats


def select_exact_80_generation_query_ids(ds: Any, limit: int = 80, seed: int = 2027) -> list[str]:
    """Reproduce the EXACT 80 HotpotQA validation query IDs selected by run_main_benchmark.py!"""
    rng = random.Random(seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    chosen_ids: list[str] = []
    for idx in indices:
        row = ds[idx]
        titles = row["context"]["title"]
        sents_list = row["context"]["sentences"]
        gold_titles = set(row["supporting_facts"]["title"])
        seen_t: set[str] = set()
        n_gold = 0
        n_dist = 0
        for t, sents in zip(titles, sents_list):
            text = " ".join(s.strip() for s in sents if s.strip())
            if not text or t in seen_t:
                continue
            seen_t.add(t)
            if t in gold_titles:
                n_gold += 1
            else:
                n_dist += 1
        if n_gold < 1 or n_dist < 6:
            continue
        chosen_ids.append(f"hotpot_{row['id']}")
        if len(chosen_ids) >= limit:
            break
    return chosen_ids


def deterministic_dense_topk(
    sims_row: np.ndarray, doc_ids_sorted: list[str], k: int
) -> list[RankedHit]:
    """Exact deterministic (-score, doc_id) top-k over a corpus already sorted by doc_id."""
    n = sims_row.shape[0]
    k_eff = min(k, n)
    if k_eff <= 0:
        return []
    # Stable descending argsort on corpus sorted ascending by doc_id guarantees exact (-score, doc_id) order!
    order = np.argsort(-sims_row, kind="stable")[:k_eff]
    return [
        RankedHit(doc_id=doc_ids_sorted[int(di)], score=float(sims_row[int(di)]), rank=r + 1)
        for r, di in enumerate(order)
    ]


def encode_dense_gpu(
    model_name: str,
    texts: list[str],
    *,
    batch_size: int = 256,
    max_length: int = 512,
    device: str = "cuda",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Encode texts in exact FP32 (allow_tf32=False) with L2 normalization and truncation stats."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, dtype=torch.float32).to(device).eval()

    embs: list[np.ndarray] = []
    truncated_count = 0
    total_count = len(texts)

    with torch.no_grad():
        for start in range(0, total_count, batch_size):
            batch = texts[start : start + batch_size]
            raw_enc = tok(batch, padding=False, truncation=False, add_special_tokens=True)
            for ids in raw_enc["input_ids"]:
                if len(ids) > max_length:
                    truncated_count += 1
            enc = tok(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            out = model(**enc)
            cls = out.last_hidden_state[:, 0, :].float()
            cls = torch.nn.functional.normalize(cls, p=2, dim=-1)
            embs.append(cls.cpu().numpy().astype(np.float32))

    rev = getattr(model.config, "_commit_hash", None)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    mat = np.concatenate(embs, axis=0)
    info = {
        "model_name": model_name,
        "commit_hash": rev,
        "batch_size": batch_size,
        "dim": int(mat.shape[1]),
        "max_length": max_length,
        "total_encoded": total_count,
        "truncated_count": truncated_count,
        "truncation_rate": round(truncated_count / max(1, total_count), 4),
    }
    return mat, info


def main() -> int:
    parser = argparse.ArgumentParser(description="Build global HotpotQA corpus & evaluate BM25/Dense/Hybrid RRF.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dense-model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--rrf-depth", type=int, default=1000)
    parser.add_argument("--gen-limit", type=int, default=80)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    import torch
    from datasets import load_dataset

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Loading hotpotqa/hotpot_qa (distractor, validation)...", flush=True)
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    passages, docs_by_id, queries, corpus_stats = build_corpus_and_qrels(ds)
    print(f"Corpus stats: {json.dumps(corpus_stats, indent=2)}", flush=True)

    if corpus_stats["queries_zero_mapped_gold"] != 0:
        raise RuntimeError(
            f"Found {corpus_stats['queries_zero_mapped_gold']} queries with zero mapped gold docs!"
        )

    gen_qids = select_exact_80_generation_query_ids(ds, limit=args.gen_limit, seed=args.seed)
    del ds
    gc.collect()

    gen_qid_set = set(gen_qids)
    q_by_id = {q["id"]: q for q in queries}
    for qid in gen_qids:
        if q_by_id[qid]["unmapped_supporting_facts"] != 0 or not q_by_id[qid]["gold_doc_ids"]:
            raise RuntimeError(f"Generation query {qid} failed supporting-fact mapping gate!")

    # 1. Build compact inverted-index BM25 over ALL ~66k passages
    t_bm0 = time.perf_counter()
    bm25 = BM25Retriever(passages, k1=1.5, b=0.75)
    bm25_index_s = round(time.perf_counter() - t_bm0, 3)
    print(f"BM25 indexed {len(passages)} passages in {bm25_index_s}s", flush=True)

    # 2. Encode ALL ~66k passages + ALL 7,405 queries with BGE-small-en-v1.5 in FP32
    t_d0 = time.perf_counter()
    passage_texts = [f"{p.title}: {p.text}" for p in passages]
    bge_q_prefix = "Represent this sentence for searching relevant passages: "
    query_texts = [bge_q_prefix + q["question"] for q in queries]
    doc_embs, doc_enc_info = encode_dense_gpu(
        args.dense_model, passage_texts, batch_size=args.batch_size, max_length=512, device=device
    )
    q_embs, q_enc_info = encode_dense_gpu(
        args.dense_model, query_texts, batch_size=args.batch_size, max_length=512, device=device
    )
    del passage_texts, query_texts
    dense_encode_s = round(time.perf_counter() - t_d0, 3)
    print(
        f"Dense encoded {len(passages)} docs (trunc={doc_enc_info['truncation_rate']*100:.2f}%) "
        f"& {len(queries)} queries in {dense_encode_s}s",
        flush=True,
    )

    # 3. Full-corpus search & evaluation across ALL 7,405 queries
    doc_ids_arr = [p.doc_id for p in passages]
    doc_embs_t = torch.from_numpy(doc_embs).to(device)
    rrf_depth = min(args.rrf_depth, len(passages))
    deep_check_depth = min(max(5000, rrf_depth), len(passages))
    mrr_key = f"mrr@{rrf_depth}"

    metrics_per_q: dict[str, dict[str, list[float]]] = {
        r: defaultdict(list) for r in ("bm25", "dense", "hybrid_rrf")
    }
    gen_rankings: dict[str, dict[str, Any]] = {}
    rrf_depth_top20_agreements: list[float] = []

    t_eval0 = time.perf_counter()
    q_batch = 128
    for start in range(0, len(queries), q_batch):
        end = min(len(queries), start + q_batch)
        qb_t = torch.from_numpy(q_embs[start:end]).to(device)
        with torch.no_grad():
            sims_np = (qb_t @ doc_embs_t.T).cpu().numpy()  # Exact FP32 [B, N]

        for local_i, q_idx in enumerate(range(start, end)):
            q = queries[q_idx]
            gold_ids = q["gold_doc_ids"]

            # Positive-score BM25 hits only (include_zero=False) with deterministic doc_id tie-break
            bm_hits = bm25.search(
                q["question"], top_k=rrf_depth, tie_break_by_doc_id=True, include_zero=False
            )
            dense_hits = deterministic_dense_topk(sims_np[local_i], doc_ids_arr, rrf_depth)
            hyb_hits = rrf_fuse([bm_hits, dense_hits], top_k=rrf_depth, rrf_k=60)

            for rname, hits in (("bm25", bm_hits), ("dense", dense_hits), ("hybrid_rrf", hyb_hits)):
                ranked_ids = [h.doc_id for h in hits]
                m = compute_retrieval_metrics(ranked_ids, gold_ids, ks=(5, 10, 20))
                top20_titles = [docs_by_id[d]["title_norm"] for d in ranked_ids[:20]]
                uniq_titles_20 = len(set(top20_titles))
                denom_20 = max(1, len(top20_titles))
                metrics_per_q[rname]["recall@5"].append(m["recall@5"])
                metrics_per_q[rname]["recall@10"].append(m["recall@10"])
                metrics_per_q[rname]["recall@20"].append(m["recall@20"])
                metrics_per_q[rname]["ndcg@10"].append(m["ndcg@10"])
                metrics_per_q[rname][mrr_key].append(m["mrr"])
                metrics_per_q[rname]["unique_titles@20"].append(float(uniq_titles_20))
                metrics_per_q[rname]["dup_title_rate@20"].append(1.0 - (uniq_titles_20 / denom_20))

            if q["id"] in gen_qid_set:
                bm_deep = bm25.search(
                    q["question"], top_k=deep_check_depth, tie_break_by_doc_id=True, include_zero=False
                )
                dense_deep = deterministic_dense_topk(sims_np[local_i], doc_ids_arr, deep_check_depth)
                hyb_deep = rrf_fuse([bm_deep, dense_deep], top_k=20, rrf_k=60)
                top20_main = [h.doc_id for h in hyb_hits[:20]]
                top20_deep = [h.doc_id for h in hyb_deep[:20]]
                rrf_depth_top20_agreements.append(1.0 if top20_main == top20_deep else 0.0)
                # Always archive the deeper verified RRF Top-20 if any tail tie differed
                hyb_archive = hyb_deep if top20_main != top20_deep else hyb_hits[:20]

                gold_set = set(gold_ids)
                sf_id_map = q["gold_supporting_sent_ids"]
                sf_txt_map = q["gold_supporting_sent_texts"]

                def _pack_top20(hits_list: list[RankedHit]) -> list[dict[str, Any]]:
                    return [
                        {
                            "doc_id": h.doc_id,
                            "rank": h.rank,
                            "score": round(h.score, 6),
                            "title": docs_by_id[h.doc_id]["title"],
                            "text": docs_by_id[h.doc_id]["text"],
                            "sentences": docs_by_id[h.doc_id]["sentences"],
                            "is_gold": h.doc_id in gold_set,
                            "supporting_sent_ids": sf_id_map.get(h.doc_id, []),
                            "supporting_sent_texts": sf_txt_map.get(h.doc_id, []),
                        }
                        for h in hits_list[:20]
                    ]

                gen_rankings[q["id"]] = {
                    "id": q["id"],
                    "question": q["question"],
                    "answers": q["answers"],
                    "gold_doc_ids": gold_ids,
                    "bm25_top20": _pack_top20(bm_hits),
                    "dense_top20": _pack_top20(dense_hits),
                    "hybrid_rrf_top20": _pack_top20(hyb_archive),
                }

    del doc_embs_t, doc_embs, q_embs, bm25, passages
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    eval_s = round(time.perf_counter() - t_eval0, 3)

    summary_retrievers: dict[str, dict[str, float]] = {}
    for rname in ("bm25", "dense", "hybrid_rrf"):
        summary_retrievers[rname] = {
            k: round(float(np.mean(v)), 4) for k, v in metrics_per_q[rname].items()
        }

    paired_cis: dict[str, dict[str, Any]] = {}
    for comp_name, a_name, b_name in (
        ("hybrid_vs_bm25", "hybrid_rrf", "bm25"),
        ("hybrid_vs_dense", "hybrid_rrf", "dense"),
    ):
        paired_cis[comp_name] = {}
        for metric_k in ("recall@5", "recall@10", "recall@20", "ndcg@10", mrr_key):
            ci = paired_bootstrap_ci(
                metrics_per_q[a_name][metric_k],
                metrics_per_q[b_name][metric_k],
                n_resamples=10000,
                seed=args.seed,
            )
            paired_cis[comp_name][metric_k] = {k: round(float(v), 6) for k, v in ci.items()}

    ordered_gen = [gen_rankings[qid] for qid in gen_qids]
    agree_rate = round(float(np.mean(rrf_depth_top20_agreements)), 4)

    corpus_meta = {
        "corpus_stats": corpus_stats,
        "bm25_index_s": bm25_index_s,
        "dense_doc_encoding": doc_enc_info,
        "dense_query_encoding": q_enc_info,
        "dense_encode_s": dense_encode_s,
        "full_eval_s": eval_s,
        "rrf_fusion_depth": rrf_depth,
        "rrf_deep_check_depth": deep_check_depth,
        "rrf_depth_vs_deep_top20_exact_match_80q": agree_rate,
        "total_elapsed_s": round(time.perf_counter() - t0, 3),
    }
    ir_summary = {
        "n_evaluated_queries": len(metrics_per_q["bm25"]["recall@5"]),
        "corpus_passages": corpus_stats["exact_unique_passages"],
        "rrf_fusion_label": (
            f"full-corpus BM25 (positive-score) + full-corpus Dense ({args.dense_model}) "
            f"with {rrf_depth}-deep RRF (k=60)"
        ),
        "retrievers": summary_retrievers,
        "paired_bootstrap_10k": paired_cis,
        "dense_passage_truncation_rate_512": doc_enc_info["truncation_rate"],
        "rrf_depth_vs_deep_top20_exact_match_80q": agree_rate,
    }

    p_stats = args.out_dir / "corpus_stats.json"
    p_ir = args.out_dir / "ir_eval_summary.json"
    p_gen = args.out_dir / "top20_rankings_80q.json"
    p_stats.write_text(json.dumps(corpus_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    p_ir.write_text(json.dumps(ir_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    p_gen.write_text(json.dumps(ordered_gen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest = {
        "files": {
            p_stats.name: sha256_file(p_stats),
            p_ir.name: sha256_file(p_ir),
            p_gen.name: sha256_file(p_gen),
        }
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("\n=== GLOBAL HOTPOTQA IR EVALUATION SUMMARY ===", flush=True)
    print(json.dumps(ir_summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
