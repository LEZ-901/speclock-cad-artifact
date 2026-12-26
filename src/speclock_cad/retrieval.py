"""Real multi-document IR retrieval (BM25 + optional Dense + RRF) and
controlled gold-rank / distractor evaluation utilities for SIGIR RAG experiments.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Iterable, Sequence

import numpy as np


_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize_ir(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text or "").lower())


@dataclass(frozen=True)
class Passage:
    doc_id: str
    title: str
    text: str


@dataclass(frozen=True)
class RankedHit:
    doc_id: str
    score: float
    rank: int  # 1-indexed


class BM25Retriever:
    """Zero-dependency BM25Okapi retriever over a corpus of Passages."""

    def __init__(
        self,
        passages: Sequence[Passage],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if not math.isfinite(k1) or k1 <= 0.0:
            raise ValueError(f"BM25 k1 must be finite and > 0, got {k1}")
        if not math.isfinite(b) or not (0.0 <= b <= 1.0):
            raise ValueError(f"BM25 b must be in [0, 1], got {b}")
        seen_ids = set()
        for p in passages:
            if p.doc_id in seen_ids:
                raise ValueError(f"Duplicate doc_id in BM25 corpus: {p.doc_id!r}")
            seen_ids.add(p.doc_id)
        self.passages = list(passages)
        self.k1 = float(k1)
        self.b = float(b)
        self._n_docs = len(self.passages)
        doc_tfs: list[dict[str, int]] = []
        doc_lens: list[int] = []
        df: dict[str, int] = {}

        for p in self.passages:
            toks = tokenize_ir(f"{p.title} {p.text}")
            doc_lens.append(len(toks))
            tf: dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            doc_tfs.append(tf)
            for t in tf:
                df[t] = df.get(t, 0) + 1

        self._avgdl = (sum(doc_lens) / self._n_docs) if self._n_docs > 0 else 1.0
        self._idf: dict[str, float] = {
            t: math.log(1.0 + (self._n_docs - f + 0.5) / (f + 0.5))
            for t, f in df.items()
        }
        # Precompute BM25-weighted inverted posting lists and release raw token/TF structures
        # to keep memory compact on 66k+ passage corpora while staying bit-identical to BM25Okapi.
        raw_post_docs: dict[str, list[int]] = {}
        raw_post_wts: dict[str, list[float]] = {}
        for idx, (tf_map, dl) in enumerate(zip(doc_tfs, doc_lens)):
            norm_dl = self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
            for t, tf in tf_map.items():
                w = self._idf[t] * (tf * (self.k1 + 1.0)) / (tf + norm_dl)
                raw_post_docs.setdefault(t, []).append(idx)
                raw_post_wts.setdefault(t, []).append(w)
        del doc_tfs, doc_lens, df
        self._postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for t in list(raw_post_docs.keys()):
            d_arr = np.asarray(raw_post_docs.pop(t), dtype=np.int32)
            w_arr = np.asarray(raw_post_wts.pop(t), dtype=np.float64)
            self._postings[t] = (d_arr, w_arr)
        self._by_id: dict[str, Passage] = {p.doc_id: p for p in self.passages}

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        tie_break_by_doc_id: bool = False,
        include_zero: bool = True,
    ) -> list[RankedHit]:
        if top_k <= 0 or self._n_docs == 0:
            return []
        q_toks = tokenize_ir(query)
        if not q_toks and not include_zero:
            return []
        scores = np.zeros(self._n_docs, dtype=np.float64)
        for t in q_toks:
            posting = self._postings.get(t)
            if posting is None:
                continue
            doc_idxs, weights = posting
            scores[doc_idxs] += weights

        k = min(top_k, self._n_docs)
        nz = np.flatnonzero(scores > 0.0)

        if not tie_break_by_doc_id:
            if not include_zero:
                if nz.size == 0:
                    return []
                local_order = np.argsort(-scores[nz], kind="stable")[:k]
                order = nz[local_order]
            elif nz.size >= k:
                local_order = np.argsort(-scores[nz], kind="stable")[:k]
                order = nz[local_order]
            else:
                order = np.argsort(-scores, kind="stable")[:k]
            return [
                RankedHit(
                    doc_id=self.passages[int(i)].doc_id,
                    score=float(scores[int(i)]),
                    rank=r + 1,
                )
                for r, i in enumerate(order)
            ]

        cand = [(float(scores[int(i)]), self.passages[int(i)].doc_id) for i in nz]
        cand.sort(key=lambda x: (-x[0], x[1]))
        if include_zero and len(cand) < k:
            seen = {d for _, d in cand}
            zero_ids = sorted(p.doc_id for p in self.passages if p.doc_id not in seen)
            for did in zero_ids[: k - len(cand)]:
                cand.append((0.0, did))
        return [
            RankedHit(doc_id=did, score=sc, rank=r + 1)
            for r, (sc, did) in enumerate(cand[:k])
        ]

    def get(self, doc_id: str) -> Passage:
        return self._by_id[doc_id]


def rrf_fuse(
    ranked_lists: Sequence[Sequence[RankedHit]],
    *,
    top_k: int = 5,
    rrf_k: int = 60,
) -> list[RankedHit]:
    """Reciprocal Rank Fusion over multiple retriever rankings (deduplicated per list)."""
    if top_k < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k}")
    if rrf_k <= 0:
        raise ValueError(f"rrf_k must be > 0, got {rrf_k}")
    if top_k == 0:
        return []
    fused: dict[str, float] = {}
    for hits in ranked_lists:
        seen_in_list: set[str] = set()
        for h in hits:
            if h.doc_id in seen_in_list:
                continue
            seen_in_list.add(h.doc_id)
            fused[h.doc_id] = fused.get(h.doc_id, 0.0) + 1.0 / (rrf_k + h.rank)
    ordered = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
    return [
        RankedHit(doc_id=doc_id, score=float(sc), rank=i + 1)
        for i, (doc_id, sc) in enumerate(ordered)
    ]


def compute_retrieval_metrics(
    ranked_doc_ids: Sequence[str],
    relevant_doc_ids: Iterable[str],
    *,
    ks: Sequence[int] = (1, 3, 5, 10),
) -> dict[str, float]:
    """Compute exact Recall@k, MRR, and nDCG@k for one query (deduplicating ranked_doc_ids)."""
    # Deduplicate while preserving first-occurrence rank so Recall/nDCG stay strictly in [0, 1].
    deduped: list[str] = []
    seen: set[str] = set()
    for d in ranked_doc_ids:
        if d not in seen:
            seen.add(d)
            deduped.append(d)

    rel = set(relevant_doc_ids)
    out: dict[str, float] = {}
    if not rel:
        for k in ks:
            out[f"recall@{k}"] = 0.0
            out[f"ndcg@{k}"] = 0.0
        out["mrr"] = 0.0
        return out

    mrr = 0.0
    for idx, doc_id in enumerate(deduped, start=1):
        if doc_id in rel:
            mrr = 1.0 / idx
            break
    out["mrr"] = mrr

    for k in ks:
        top = deduped[:k]
        hits = sum(1 for d in top if d in rel)
        out[f"recall@{k}"] = hits / len(rel)
        dcg = sum(
            (1.0 / math.log2(i + 1)) for i, d in enumerate(top, start=1) if d in rel
        )
        ideal_n = min(k, len(rel))
        idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_n + 1))
        out[f"ndcg@{k}"] = (dcg / idcg) if idcg > 0.0 else 0.0

    return out


def arrange_passages_by_gold_rank(
    gold_passages: Sequence[Passage],
    distractor_passages: Sequence[Passage],
    *,
    top_k: int,
    gold_rank: int | None,
) -> list[Passage]:
    """Place gold passage(s) at controlled 1-indexed `gold_rank` (or omit if None)
    among `distractor_passages` up to `top_k` total slots.
    """
    if top_k <= 0:
        return []
    gold_ids = {p.doc_id for p in gold_passages}
    overlap = gold_ids & {p.doc_id for p in distractor_passages}
    if overlap:
        raise ValueError(f"gold_passages and distractor_passages overlap on doc_ids: {sorted(overlap)}")
    distractors = list(distractor_passages)
    if gold_rank is None or not gold_passages:
        return distractors[:top_k]

    pos0 = max(0, min(gold_rank - 1, top_k - 1))
    golds = list(gold_passages)
    max_golds = min(len(golds), top_k - pos0)
    golds_used = golds[:max_golds]
    needed_distractors = top_k - len(golds_used)
    d_before = distractors[:pos0]
    d_after = distractors[pos0:needed_distractors]
    return (d_before + golds_used + d_after)[:top_k]


def format_cited_context(passages: Sequence[Passage]) -> str:
    """Format ranked passages with explicit [1]..[k] citation tags."""
    lines = []
    for idx, p in enumerate(passages, start=1):
        title = p.title.strip()
        text = p.text.strip()
        if title:
            lines.append(f"[{idx}] {title}: {text}")
        else:
            lines.append(f"[{idx}] {text}")
    return "\n".join(lines)
