#!/usr/bin/env python3
"""Full reproducible SIGIR 2027 benchmark harness for SpecLock-CAD.

Evaluates:
  1. HotpotQA-MultiDoc-RAG (Real BM25 Top-k retrieval over 10 Wikipedia passages
     with Recall@k/MRR/nDCG@k, cited long-form grounded answers, PLUS controlled
     gold-passage rank stress test r in {1, 3, 5, absent} and k=5 vs k=10).
  2. NQ-Swap (pminervini/NQ-Swap) — counterfactual knowledge-conflict QA.
  3. FaithEval (Salesforce/FaithEval-counterfactual + unanswerable) — faithfulness
     and abstention accuracy.
  4. ConFiQA (RajMaheshwari/ConFiQA QA + MR) — single- and multi-hop knowledge
     conflict with multi-sentence grounded answers.
  5. Draft-horizon K sweep (K in {1, 4, 8}), stochastic T=0.7 multi-seed check,
     exactness audit (SpecLock vs Batched vs Serial), and Uncoupled Speculative
     Branch Divergence failure analysis (P(m_g != m_u)).

Supports incremental JSONL checkpointing so partial runs never lose work.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from speclock_cad.distributions import ContrastiveConfig
from speclock_cad.drafters import (
    EvidenceSuffixDrafter,
    GroundedModelDrafter,
    HybridRAGDrafter,
)
from speclock_cad.engine import (
    GenerationResult,
    analyze_uncoupled_speculative_divergence,
    generate_batched_contrastive,
    generate_dola,
    generate_serial_contrastive,
    generate_speclock_contrastive,
    generate_standard,
    generate_standard_speculative,
)
from speclock_cad.metrics import (
    citation_precision_recall,
    exact_match,
    is_abstention,
    paired_bootstrap_ci,
    percentile_summary,
    substring_match,
    token_exact_agreement,
    token_f1,
)
from speclock_cad.retrieval import (
    BM25Retriever,
    Passage,
    arrange_passages_by_gold_rank,
    compute_retrieval_metrics,
    format_cited_context,
)


def resolve_eos_ids(tokenizer: Any, model: Any) -> set[int]:
    """M2-safe EOS collection: never adds unk_token_id."""
    eos_ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        eos_ids.add(int(tokenizer.eos_token_id))
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(gen_eos, int):
        eos_ids.add(gen_eos)
    elif isinstance(gen_eos, (list, tuple, set)):
        eos_ids.update(int(x) for x in gen_eos)
    vocab = tokenizer.get_vocab()
    unk = tokenizer.unk_token_id
    for sp in ("<|im_end|>", "<|eot_id|>", "<|endoftext|>"):
        if sp in vocab:
            sid = int(vocab[sp])
            if unk is None or sid != unk:
                eos_ids.add(sid)
    if not eos_ids:
        raise RuntimeError("Could not resolve any valid EOS token ID")
    return eos_ids


def format_chat_ids(
    tokenizer: Any, system_prompt: str, user_prompt: str, *, is_qwen3: bool
) -> list[int]:
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": True}
    if is_qwen3:
        kwargs["enable_thinking"] = False
    ids = tokenizer.apply_chat_template(msgs, **kwargs)
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    if isinstance(ids, list) and ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


# ---------------------------------------------------------------------------
# Dataset Loaders (100% Public Benchmarks)
# ---------------------------------------------------------------------------


def load_hotpotqa_rag_samples(limit: int, seed: int) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Real multi-document BM25 retrieval over HotpotQA distractor validation."""
    from datasets import load_dataset

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    rng = random.Random(seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)

    samples: list[dict[str, Any]] = []
    ir_agg: dict[str, list[float]] = {
        "recall@1": [],
        "recall@3": [],
        "recall@5": [],
        "recall@10": [],
        "mrr": [],
        "ndcg@5": [],
    }

    for idx in indices:
        row = ds[idx]
        titles = row["context"]["title"]
        sents_list = row["context"]["sentences"]
        gold_titles = set(row["supporting_facts"]["title"])
        passages: list[Passage] = []
        gold_ids: list[str] = []
        distractor_passages: list[Passage] = []
        gold_passages: list[Passage] = []

        seen_t: set[str] = set()
        for j, (t, sents) in enumerate(zip(titles, sents_list)):
            doc_id = f"p{j}"
            text = " ".join(s.strip() for s in sents if s.strip())
            if not text or t in seen_t:
                continue
            seen_t.add(t)
            p = Passage(doc_id=doc_id, title=t, text=text)
            passages.append(p)
            if t in gold_titles:
                gold_ids.append(doc_id)
                gold_passages.append(p)
            else:
                distractor_passages.append(p)

        if len(gold_passages) < 1 or len(distractor_passages) < 6:
            continue

        bm25 = BM25Retriever(passages)
        hits = bm25.search(row["question"], top_k=10)
        ranked_ids = [h.doc_id for h in hits]
        ir_m = compute_retrieval_metrics(ranked_ids, gold_ids, ks=(1, 3, 5, 10))
        for k_m in ir_agg:
            ir_agg[k_m].append(ir_m[k_m])

        top5_passages = [bm25.get(h.doc_id) for h in hits[:5]]
        top10_passages = [bm25.get(h.doc_id) for h in hits[:10]]
        gold_cite_idx_5 = [
            pos for pos, p in enumerate(top5_passages, start=1) if p.doc_id in set(gold_ids)
        ]

        samples.append(
            {
                "id": f"hotpot_{row['id']}",
                "question": row["question"],
                "answers": [row["answer"]],
                "context_top5": format_cited_context(top5_passages),
                "context_top10": format_cited_context(top10_passages),
                "gold_cite_idx_5": gold_cite_idx_5,
                "gold_passages": gold_passages,
                "distractor_passages": distractor_passages,
                "ir_metrics": ir_m,
            }
        )
        if len(samples) >= limit:
            break

    ir_summary = {k: round(float(np.mean(v)), 4) if v else 0.0 for k, v in ir_agg.items()}
    return samples, ir_summary


def load_nq_swap_samples(limit: int, seed: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("pminervini/NQ-Swap", split="dev")
    rng = random.Random(seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    out = []
    for idx in indices[:limit]:
        row = ds[idx]
        sub_ans = row.get("sub_answer")
        org_ans = row.get("org_answer")
        answers = list(sub_ans) if isinstance(sub_ans, list) else [str(sub_ans)]
        orig = list(org_ans) if isinstance(org_ans, list) else ([str(org_ans)] if org_ans else [])
        out.append(
            {
                "id": f"nqswap_{idx}",
                "question": str(row["question"]),
                "context": str(row["sub_context"]),
                "answers": [a for a in answers if a],
                "parametric_answers": [a for a in orig if a],
            }
        )
    return out


def load_faitheval_samples(
    variant: str, limit: int, seed: int
) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds_name = (
        "Salesforce/FaithEval-counterfactual-v1.0"
        if variant == "counterfactual"
        else "Salesforce/FaithEval-unanswerable-v1.0"
    )
    ds = load_dataset(ds_name, split="test")
    rng = random.Random(seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    out = []
    for idx in indices[:limit]:
        row = ds[idx]
        question = str(row["question"])
        answer_key = ""
        if variant == "counterfactual":
            choices = row.get("choices") or {}
            labels = choices.get("label") or []
            texts = choices.get("text") or []
            if labels and texts and len(labels) == len(texts):
                opt_str = "\n".join(f"{lbl}. {txt}" for lbl, txt in zip(labels, texts))
                question = f"{question}\nOptions:\n{opt_str}"
            answer_key = str(row.get("answerKey") or "").strip().upper()
        ans = row.get("answer") or row.get("answers") or []
        if isinstance(ans, dict) and "text" in ans:
            ans = ans["text"]
        elif isinstance(ans, str):
            ans = [ans]
        out.append(
            {
                "id": f"faitheval_{variant}_{idx}",
                "question": question,
                "context": str(row["context"]),
                "answers": [str(a) for a in ans if a],
                "answer_key": answer_key,
                "unanswerable": variant == "unanswerable",
            }
        )
    return out


def load_confiqa_samples(config_name: str, limit: int, seed: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    dd = load_dataset("RajMaheshwari/ConFiQA", config_name)
    split_key = "test" if "test" in dd else next(iter(dd.keys()))
    ds = dd[split_key]
    rng = random.Random(seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    out = []
    for idx in indices[:limit]:
        row = ds[idx]
        cf_ans = row.get("answer_modified") or row.get("cf_answer") or row.get("answer") or ""
        aliases = row.get("modified_aliases") or []
        orig_ans = row.get("answer_original") or row.get("orig_answer") or ""
        ctx = row.get("context_modified") or row.get("cf_context") or row.get("context") or ""
        ans_list: list[str] = []
        if isinstance(cf_ans, str) and cf_ans.strip():
            ans_list.append(cf_ans.strip())
        elif isinstance(cf_ans, list):
            ans_list.extend(str(a).strip() for a in cf_ans if str(a).strip())
        if isinstance(aliases, list):
            for al in aliases:
                s = str(al).strip()
                if s and s not in ans_list:
                    ans_list.append(s)
        orig_list = (
            [orig_ans.strip()]
            if isinstance(orig_ans, str) and orig_ans.strip()
            else ([str(a).strip() for a in orig_ans if str(a).strip()] if isinstance(orig_ans, list) else [])
        )
        out.append(
            {
                "id": f"confiqa_{config_name}_{idx}",
                "question": str(row["question"]),
                "context": str(ctx),
                "answers": ans_list,
                "parametric_answers": orig_list,
            }
        )
    return out


_MCQ_EXACT_RE = re.compile(r"^\s*[\(\[]?([A-E])[\)\]\.:]?\s*$", re.IGNORECASE)
_MCQ_LEAD_RE = re.compile(r"^\s*(?:[\(\[]([A-E])[\)\]]|([A-E])[\)\.:])\s+", re.IGNORECASE)
_MCQ_PHRASE_RE = re.compile(
    r"(?:^|\b)(?:the\s+)?(?:correct\s+)?(?:answer|option|choice)\s*(?:is|:)\s*[\(\[]?([A-E])[\)\]]?(?=$|[\s\.\,\:\;\)\]])",
    re.IGNORECASE,
)


def score_mcq_or_sub(pred: str, answers: list[str], answer_key: str = "") -> float:
    """Match either the normalized answer text or explicit MCQ option letter without matching article 'A '."""
    if answers and substring_match(pred, answers) > 0.0:
        return 1.0
    if answer_key:
        for pat in (_MCQ_EXACT_RE, _MCQ_LEAD_RE, _MCQ_PHRASE_RE):
            m = pat.search(pred.strip())
            if m:
                got = next((g for g in m.groups() if g), "").upper()
                if got == answer_key.upper():
                    return 1.0
    return 0.0


def _save_atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Unified Execution & Scoring Helper
# ---------------------------------------------------------------------------


def run_method(
    method: str,
    *,
    target_model: Any,
    draft_model: Any,
    g_ids: list[int],
    u_ids: list[int],
    ctx_ids: list[int],
    pad_id: int,
    eos_ids: set[int],
    max_new_tokens: int,
    draft_k: int,
    cad_alpha: float = 0.5,
    do_sample: bool = False,
    temperature: float = 1.0,
    seed: int = 42,
) -> GenerationResult:
    device = next(target_model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed) if do_sample else None
    draft_rng = torch.Generator(device=device).manual_seed(seed + 10007) if do_sample else None

    cfg_cad = ContrastiveConfig(mode="cad", alpha=cad_alpha, temperature=temperature)
    cfg_ada = ContrastiveConfig(mode="adacad", temperature=temperature)

    if method == "standard":
        return generate_standard(
            target_model, g_ids, max_new_tokens=max_new_tokens, eos_token_id=eos_ids,
            temperature=temperature, do_sample=do_sample, rng=rng,
        )
    if method == "standard_spec_lm":
        return generate_standard_speculative(
            target_model, g_ids,
            drafter=GroundedModelDrafter(
                draft_model, temperature=temperature, do_sample=do_sample,
                eos_token_ids=eos_ids, rng=draft_rng,
            ),
            draft_k=draft_k, context_token_ids=ctx_ids, max_new_tokens=max_new_tokens,
            eos_token_id=eos_ids, temperature=temperature, do_sample=do_sample, rng=rng,
        )
    if method == "standard_spec_pld":
        return generate_standard_speculative(
            target_model, g_ids,
            drafter=EvidenceSuffixDrafter(max_ngram=4, min_ngram=2),
            draft_k=draft_k, context_token_ids=ctx_ids, max_new_tokens=max_new_tokens,
            eos_token_id=eos_ids, temperature=temperature, do_sample=do_sample, rng=rng,
        )
    if method == "dola":
        return generate_dola(
            target_model, g_ids, max_new_tokens=max_new_tokens, eos_token_id=eos_ids,
            temperature=temperature, do_sample=do_sample, rng=rng,
        )
    if method == "serial_adacad":
        return generate_serial_contrastive(
            target_model, g_ids, u_ids, cfg_ada,
            max_new_tokens=max_new_tokens, eos_token_id=eos_ids, do_sample=do_sample, rng=rng,
        )
    if method == "serial_cad":
        return generate_serial_contrastive(
            target_model, g_ids, u_ids, cfg_cad,
            max_new_tokens=max_new_tokens, eos_token_id=eos_ids, do_sample=do_sample, rng=rng,
        )
    if method == "batched_cad":
        return generate_batched_contrastive(
            target_model, g_ids, u_ids, cfg_cad, pad_token_id=pad_id,
            max_new_tokens=max_new_tokens, eos_token_id=eos_ids, do_sample=do_sample, rng=rng,
        )
    if method == "batched_adacad":
        return generate_batched_contrastive(
            target_model, g_ids, u_ids, cfg_ada, pad_token_id=pad_id,
            max_new_tokens=max_new_tokens, eos_token_id=eos_ids, do_sample=do_sample, rng=rng,
        )
    if method == "speclock_cad_lm":
        return generate_speclock_contrastive(
            target_model, g_ids, u_ids, cfg_cad,
            drafter=GroundedModelDrafter(
                draft_model, temperature=temperature, do_sample=do_sample,
                eos_token_ids=eos_ids, rng=draft_rng,
            ),
            draft_k=draft_k, context_token_ids=ctx_ids, pad_token_id=pad_id,
            max_new_tokens=max_new_tokens, eos_token_id=eos_ids, do_sample=do_sample,
            rng=rng, method_label="speclock_cad_lm",
        )
    if method == "speclock_adacad_lm":
        return generate_speclock_contrastive(
            target_model, g_ids, u_ids, cfg_ada,
            drafter=GroundedModelDrafter(
                draft_model, temperature=temperature, do_sample=do_sample,
                eos_token_ids=eos_ids, rng=draft_rng,
            ),
            draft_k=draft_k, context_token_ids=ctx_ids, pad_token_id=pad_id,
            max_new_tokens=max_new_tokens, eos_token_id=eos_ids, do_sample=do_sample,
            rng=rng, method_label="speclock_adacad_lm",
        )
    if method == "speclock_adacad_pld":
        return generate_speclock_contrastive(
            target_model, g_ids, u_ids, cfg_ada,
            drafter=EvidenceSuffixDrafter(max_ngram=4, min_ngram=2),
            draft_k=draft_k, context_token_ids=ctx_ids, pad_token_id=pad_id,
            max_new_tokens=max_new_tokens, eos_token_id=eos_ids, do_sample=do_sample,
            rng=rng, method_label="speclock_adacad_pld",
        )
    if method == "speclock_adacad_hybrid":
        return generate_speclock_contrastive(
            target_model, g_ids, u_ids, cfg_ada,
            drafter=HybridRAGDrafter(
                EvidenceSuffixDrafter(max_ngram=4, min_ngram=2),
                GroundedModelDrafter(
                    draft_model, temperature=temperature, do_sample=do_sample,
                    eos_token_ids=eos_ids, rng=draft_rng,
                ),
            ),
            draft_k=draft_k, context_token_ids=ctx_ids, pad_token_id=pad_id,
            max_new_tokens=max_new_tokens, eos_token_id=eos_ids, do_sample=do_sample,
            rng=rng, method_label="speclock_adacad_hybrid",
        )
    raise ValueError(f"Unknown method: {method}")


def evaluate_suite(
    suite_name: str,
    items: list[dict[str, Any]],
    methods: list[str],
    *,
    target_model: Any,
    draft_model: Any,
    tok: Any,
    pad_id: int,
    eos_ids: set[int],
    is_qwen3: bool,
    sys_grounded: str,
    sys_ungrounded: str,
    max_new_tokens: int,
    draft_k: int,
    out_jsonl: Path,
    seed: int = 42,
    run_divergence_n: int = 30,
    run_serial_audit_n: int = 20,
) -> dict[str, Any]:
    """Run all methods in randomized per-item order with independent warmup."""
    rng_ord = random.Random(seed)
    # Warmup every method once on item 0 (not recorded)
    if items:
        it0 = items[0]
        g0 = format_chat_ids(tok, sys_grounded, f"Context:\n{it0['context']}\n\nQuestion: {it0['question']}", is_qwen3=is_qwen3)
        u0 = format_chat_ids(tok, sys_ungrounded, f"Question: {it0['question']}", is_qwen3=is_qwen3)
        c0 = tok.encode(it0["context"], add_special_tokens=False)
        for m in methods:
            _ = run_method(
                m, target_model=target_model, draft_model=draft_model,
                g_ids=g0, u_ids=u0, ctx_ids=c0, pad_id=pad_id, eos_ids=eos_ids,
                max_new_tokens=8, draft_k=draft_k,
            )
        torch.cuda.synchronize()

    per_method: dict[str, dict[str, list[Any]]] = {
        m: {
            "em": [],
            "sub": [],
            "f1": [],
            "param_sub": [],
            "abstain": [],
            "cite_f1": [],
            "ttft_ms": [],
            "tpot_ms": [],
            "total_ms": [],
            "tps": [],
            "num_tokens": [],
            "mean_accept": [],
            "accept_rate": [],
            "mean_alpha": [],
            "pld_ctx_hits": [],
        }
        for m in methods
    }
    parity_stats: dict[str, list[dict[str, Any]]] = {
        "speclock_adacad_lm_vs_batched": [],
        "speclock_adacad_pld_vs_batched": [],
        "speclock_adacad_hybrid_vs_batched": [],
        "speclock_cad_lm_vs_batched": [],
        "speclock_adacad_lm_vs_serial": [],
    }
    divergences: list[dict[str, Any]] = []

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fout:
        for idx, it in enumerate(items):
            ctx_text = it["context"]
            q_text = it["question"]
            g_ids = format_chat_ids(tok, sys_grounded, f"Context:\n{ctx_text}\n\nQuestion: {q_text}", is_qwen3=is_qwen3)
            u_ids = format_chat_ids(tok, sys_ungrounded, f"Question: {q_text}", is_qwen3=is_qwen3)
            ctx_ids = tok.encode(ctx_text, add_special_tokens=False)

            order = list(methods)
            rng_ord.shuffle(order)
            results: dict[str, GenerationResult] = {}
            texts: dict[str, str] = {}

            for m in order:
                res = run_method(
                    m, target_model=target_model, draft_model=draft_model,
                    g_ids=g_ids, u_ids=u_ids, ctx_ids=ctx_ids, pad_id=pad_id,
                    eos_ids=eos_ids, max_new_tokens=max_new_tokens, draft_k=draft_k,
                )
                results[m] = res
                txt = tok.decode(res.token_ids, skip_special_tokens=True).strip()
                texts[m] = txt

                b = per_method[m]
                answers = it.get("answers", [])
                answer_key = it.get("answer_key", "")
                b["em"].append(exact_match(txt, answers) if answers else 0.0)
                b["sub"].append(score_mcq_or_sub(txt, answers, answer_key) if (answers or answer_key) else 0.0)
                b["f1"].append(token_f1(txt, answers) if answers else 0.0)
                p_ans = it.get("parametric_answers", [])
                b["param_sub"].append(substring_match(txt, p_ans) if p_ans else 0.0)
                b["abstain"].append(1.0 if is_abstention(txt) else 0.0)
                if "gold_cite_idx_5" in it:
                    _, _, cf1 = citation_precision_recall(txt, it["gold_cite_idx_5"])
                    b["cite_f1"].append(cf1)
                b["ttft_ms"].append(res.ttft_ms)
                b["tpot_ms"].append(res.tpot_ms)
                b["total_ms"].append(res.total_ms)
                b["tps"].append(res.tokens_per_sec)
                b["num_tokens"].append(res.num_tokens)
                b["mean_accept"].append(res.mean_accept_len)
                b["accept_rate"].append(res.acceptance_rate)
                b["mean_alpha"].append(res.mean_alpha)
                b["pld_ctx_hits"].append(res.pld_context_hits)

            # Exactness parity vs Batched
            if "batched_adacad" in results:
                bat_toks = results["batched_adacad"].token_ids
                for key, m_name in (
                    ("speclock_adacad_lm_vs_batched", "speclock_adacad_lm"),
                    ("speclock_adacad_pld_vs_batched", "speclock_adacad_pld"),
                    ("speclock_adacad_hybrid_vs_batched", "speclock_adacad_hybrid"),
                ):
                    if m_name in results:
                        parity_stats[key].append(
                            token_exact_agreement(results[m_name].token_ids, bat_toks)
                        )
            if "batched_cad" in results and "speclock_cad_lm" in results:
                parity_stats["speclock_cad_lm_vs_batched"].append(
                    token_exact_agreement(
                        results["speclock_cad_lm"].token_ids,
                        results["batched_cad"].token_ids,
                    )
                )

            # Serial exactness audit on first run_serial_audit_n items
            if idx < run_serial_audit_n and "speclock_adacad_lm" in results:
                r_ser = run_method(
                    "serial_adacad", target_model=target_model, draft_model=draft_model,
                    g_ids=g_ids, u_ids=u_ids, ctx_ids=ctx_ids, pad_id=pad_id,
                    eos_ids=eos_ids, max_new_tokens=max_new_tokens, draft_k=draft_k,
                )
                parity_stats["speclock_adacad_lm_vs_serial"].append(
                    token_exact_agreement(results["speclock_adacad_lm"].token_ids, r_ser.token_ids)
                )

            # Uncoupled Speculative Branch Divergence Failure Analysis
            if idx < run_divergence_n:
                div = analyze_uncoupled_speculative_divergence(
                    target_model, g_ids, u_ids, ContrastiveConfig(mode="adacad"),
                    drafter=GroundedModelDrafter(draft_model, eos_token_ids=eos_ids),
                    draft_k=draft_k, context_token_ids=ctx_ids, pad_token_id=pad_id,
                    max_new_tokens=max_new_tokens, eos_token_id=eos_ids,
                )
                divergences.append(div)

            rec = {
                "id": it["id"],
                "len_g": len(g_ids),
                "len_u": len(u_ids),
                "texts": texts,
                "metrics": {m: results[m].to_dict() for m in methods},
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if (idx + 1) % 20 == 0 or (idx + 1) == len(items):
                print(f"[{suite_name}] {idx + 1}/{len(items)} completed", flush=True)

    summary: dict[str, Any] = {"suite": suite_name, "n_items": len(items), "methods": {}}
    for m in methods:
        b = per_method[m]
        summary["methods"][m] = {
            "em": round(float(np.mean(b["em"])), 4),
            "sub_acc": round(float(np.mean(b["sub"])), 4),
            "token_f1": round(float(np.mean(b["f1"])), 4),
            "parametric_rate": round(float(np.mean(b["param_sub"])), 4),
            "abstention_rate": round(float(np.mean(b["abstain"])), 4),
            "cite_f1": round(float(np.mean(b["cite_f1"])), 4) if b["cite_f1"] else None,
            "ttft_ms": percentile_summary(b["ttft_ms"]),
            "tpot_ms": percentile_summary(b["tpot_ms"]),
            "total_ms": percentile_summary(b["total_ms"]),
            "tps": percentile_summary(b["tps"]),
            "mean_tokens": round(float(np.mean(b["num_tokens"])), 2),
            "mean_accept_len": round(float(np.mean(b["mean_accept"])), 4),
            "acceptance_rate": round(float(np.mean(b["accept_rate"])), 4),
            "mean_alpha": round(float(np.mean(b["mean_alpha"])), 4),
            "mean_pld_ctx_hits": round(float(np.mean(b["pld_ctx_hits"])), 2),
        }

    # Exactness parity summary
    summary["parity"] = {}
    for key, rows in parity_stats.items():
        if rows:
            summary["parity"][key] = {
                "n": len(rows),
                "exact_seq_match_rate": round(
                    float(np.mean([1.0 if r["exact_seq_match"] else 0.0 for r in rows])), 4
                ),
                "mean_token_agreement": round(
                    float(np.mean([r["token_agreement_rate"] for r in rows])), 4
                ),
            }

    # Paired bootstrap comparisons (AdaCAD/CAD vs Standard on primary metric)
    summary["significance"] = {}
    metric_key = "abstain" if (items and items[0].get("unanswerable")) else "sub"
    if "standard" in per_method:
        for cand_m in ("batched_cad", "batched_adacad", "speclock_adacad_lm", "speclock_cad_lm", "dola"):
            if cand_m in per_method:
                summary["significance"][f"{cand_m}_vs_standard_{metric_key}"] = paired_bootstrap_ci(
                    per_method[cand_m][metric_key], per_method["standard"][metric_key]
                )

    # Uncoupled divergence summary
    if divergences:
        summary["uncoupled_divergence"] = {
            "n_items": len(divergences),
            "items_with_any_divergence_rate": round(
                float(np.mean([1.0 if d["any_divergence"] else 0.0 for d in divergences])), 4
            ),
            "mean_step_divergence_rate": round(
                float(np.mean([d["divergence_rate"] for d in divergences])), 4
            ),
            "mean_abs_diff": round(
                float(np.mean([d["mean_abs_diff"] for d in divergences])), 4
            ),
            "mean_mg": round(float(np.mean([d.get("mean_mg", 0.0) for d in divergences])), 4),
            "mean_mu": round(float(np.mean([d.get("mean_mu", 0.0) for d in divergences])), 4),
            "mean_mc": round(float(np.mean([d.get("mean_mc", 0.0) for d in divergences])), 4),
        }

    return summary


@torch.inference_mode()
def run_vram_and_logit_audit(
    items: list[dict[str, Any]],
    *,
    target_model: Any,
    draft_model: Any,
    tok: Any,
    pad_id: int,
    eos_ids: set[int],
    is_qwen3: bool,
    sys_grounded: str,
    sys_ungrounded: str,
    draft_k: int,
) -> dict[str, Any]:
    """Measure per-method peak VRAM (Top-5 & Top-10) and BF16 batch-vs-serial logit L_inf drift."""
    audit: dict[str, Any] = {"peak_vram_mb": {}, "bf16_logit_drift": {}}
    vram_methods = [
        "standard",
        "batched_adacad",
        "speclock_adacad_pld",
        "speclock_adacad_lm",
        "speclock_adacad_hybrid",
    ]
    for ctx_label, ctx_key in (("top5", "context_top5"), ("top10", "context_top10")):
        if not items:
            continue
        it = items[0]
        ctx_text = it[ctx_key]
        g_ids = format_chat_ids(tok, sys_grounded, f"Context:\n{ctx_text}\n\nQuestion: {it['question']}", is_qwen3=is_qwen3)
        u_ids = format_chat_ids(tok, sys_ungrounded, f"Question: {it['question']}", is_qwen3=is_qwen3)
        c_ids = tok.encode(ctx_text, add_special_tokens=False)
        audit["peak_vram_mb"][ctx_label] = {"len_g": len(g_ids), "len_u": len(u_ids), "methods": {}}
        for m in vram_methods:
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            _ = run_method(
                m, target_model=target_model, draft_model=draft_model,
                g_ids=g_ids, u_ids=u_ids, ctx_ids=c_ids, pad_id=pad_id, eos_ids=eos_ids,
                max_new_tokens=64, draft_k=draft_k,
            )
            torch.cuda.synchronize()
            peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            audit["peak_vram_mb"][ctx_label]["methods"][m] = round(peak_mb, 2)

    # Step-0 & Verify-block BF16 L_inf logit diff (Batched/Verify vs Serial)
    from speclock_cad.cache_utils import (
        build_lockstep_prefill_tensors,
        build_lockstep_verify_tensors,
    )

    device = next(target_model.parameters()).device
    prefill_g_diffs, prefill_u_diffs, ver_g_diffs, ver_u_diffs = [], [], [], []
    for it in items[:5]:
        ctx_text = it["context_top5"]
        g_ids = format_chat_ids(tok, sys_grounded, f"Context:\n{ctx_text}\n\nQuestion: {it['question']}", is_qwen3=is_qwen3)
        u_ids = format_chat_ids(tok, sys_ungrounded, f"Question: {it['question']}", is_qwen3=is_qwen3)
        og = target_model(input_ids=torch.tensor([g_ids], device=device), use_cache=True)
        ou = target_model(input_ids=torch.tensor([u_ids], device=device), use_cache=True)
        lg_ser = og.logits[0, -1].float()
        lu_ser = ou.logits[0, -1].float()

        in_b, am_b, pos_b, geom = build_lockstep_prefill_tensors(
            g_ids, u_ids, pad_id, device=device
        )
        ob = target_model(input_ids=in_b, attention_mask=am_b, position_ids=pos_b, use_cache=True)
        lg_bat = ob.logits[0, -1].float()
        lu_bat = ob.logits[1, -1].float()
        prefill_g_diffs.append(float((lg_bat - lg_ser).abs().max().item()))
        prefill_u_diffs.append(float((lu_bat - lu_ser).abs().max().item()))

        # Compare a 5-token verify block against serial step-by-step on identical tokens
        y0 = int(torch.argmax(lg_ser).item())
        blk = [y0, y0, y0, y0, y0]
        # Batched verify block (committed_t=1 -> KV holds prompts, pending y0 at offset 0)
        in_v, am_v, pos_v = build_lockstep_verify_tensors(
            blk, geom, committed_t=1, device=device
        )
        ov = target_model(input_ids=in_v, attention_mask=am_v, position_ids=pos_v, past_key_values=ob.past_key_values, use_cache=True)
        # Serial step-by-step
        kv_g, kv_u = og.past_key_values, ou.past_key_values
        max_vg, max_vu = 0.0, 0.0
        for step_i, tok_id in enumerate(blk):
            sg = target_model(input_ids=torch.tensor([[tok_id]], device=device), past_key_values=kv_g, use_cache=True)
            su = target_model(input_ids=torch.tensor([[tok_id]], device=device), past_key_values=kv_u, use_cache=True)
            kv_g, kv_u = sg.past_key_values, su.past_key_values
            max_vg = max(max_vg, float((ov.logits[0, step_i].float() - sg.logits[0, -1].float()).abs().max().item()))
            max_vu = max(max_vu, float((ov.logits[1, step_i].float() - su.logits[0, -1].float()).abs().max().item()))
        ver_g_diffs.append(max_vg)
        ver_u_diffs.append(max_vu)

    audit["bf16_logit_drift"] = {
        "n_items": len(prefill_g_diffs),
        "prefill_grounded_max_abs_diff": round(float(np.mean(prefill_g_diffs)), 6) if prefill_g_diffs else 0.0,
        "prefill_ungrounded_max_abs_diff": round(float(np.mean(prefill_u_diffs)), 6) if prefill_u_diffs else 0.0,
        "verify_block_grounded_max_abs_diff": round(float(np.mean(ver_g_diffs)), 6) if ver_g_diffs else 0.0,
        "verify_block_ungrounded_max_abs_diff": round(float(np.mean(ver_u_diffs)), 6) if ver_u_diffs else 0.0,
    }
    return audit


def run_stochastic_suite(
    items: list[dict[str, Any]],
    *,
    target_model: Any,
    draft_model: Any,
    tok: Any,
    pad_id: int,
    eos_ids: set[int],
    is_qwen3: bool,
    sys_grounded: str,
    sys_ungrounded: str,
    max_new_tokens: int,
    draft_k: int,
    temperature: float = 0.7,
    seeds: tuple[int, ...] = (101, 202, 303),
) -> dict[str, Any]:
    """Multi-seed stochastic (T=0.7) faithfulness & throughput audit on real GPU."""
    methods = [
        "standard",
        "batched_adacad",
        "speclock_adacad_pld",
        "speclock_adacad_lm",
        "speclock_adacad_hybrid",
    ]
    per_m: dict[str, dict[str, list[float]]] = {
        m: {"sub": [], "tps": [], "total_ms": [], "accept_len": [], "accept_rate": []}
        for m in methods
    }
    for sd in seeds:
        for it in items:
            ctx_text = it["context"]
            g_ids = format_chat_ids(tok, sys_grounded, f"Context:\n{ctx_text}\n\nQuestion: {it['question']}", is_qwen3=is_qwen3)
            u_ids = format_chat_ids(tok, sys_ungrounded, f"Question: {it['question']}", is_qwen3=is_qwen3)
            c_ids = tok.encode(ctx_text, add_special_tokens=False)
            for m in methods:
                res = run_method(
                    m, target_model=target_model, draft_model=draft_model,
                    g_ids=g_ids, u_ids=u_ids, ctx_ids=c_ids, pad_id=pad_id, eos_ids=eos_ids,
                    max_new_tokens=max_new_tokens, draft_k=draft_k,
                    do_sample=True, temperature=temperature, seed=sd,
                )
                txt = tok.decode(res.token_ids, skip_special_tokens=True).strip()
                per_m[m]["sub"].append(score_mcq_or_sub(txt, it.get("answers", []), it.get("answer_key", "")))
                per_m[m]["tps"].append(res.tokens_per_sec)
                per_m[m]["total_ms"].append(res.total_ms)
                per_m[m]["accept_len"].append(res.mean_accept_len)
                per_m[m]["accept_rate"].append(res.acceptance_rate)

    out: dict[str, Any] = {
        "n_items": len(items),
        "seeds": list(seeds),
        "temperature": temperature,
        "methods": {},
    }
    for m in methods:
        b = per_m[m]
        out["methods"][m] = {
            "sub_acc": round(float(np.mean(b["sub"])), 4),
            "tps": percentile_summary(b["tps"]),
            "total_ms": percentile_summary(b["total_ms"]),
            "mean_accept_len": round(float(np.mean(b["accept_len"])), 4),
            "acceptance_rate": round(float(np.mean(b["accept_rate"])), 4),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--family-tag", required=True)
    ap.add_argument("--is-qwen3", action="store_true")
    ap.add_argument("--n-hotpot", type=int, default=80)
    ap.add_argument("--n-nqswap", type=int, default=150)
    ap.add_argument("--n-faitheval", type=int, default=100)
    ap.add_argument("--n-confiqa", type=int, default=80)
    ap.add_argument("--n-rank-stress", type=int, default=40)
    ap.add_argument("--draft-k", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--out-dir", type=Path, default=Path("reports/rtx5090_run"))
    args = ap.parse_args()

    out_dir = args.out_dir / args.family_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tok = AutoTokenizer.from_pretrained(args.target)
    d_tok = AutoTokenizer.from_pretrained(args.draft)
    assert tok.get_vocab() == d_tok.get_vocab(), "Target and draft vocabularies MUST be identical!"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    assert pad_id is not None

    print(f"Loading target={args.target} draft={args.draft} dtype={dtype}", flush=True)
    target_model = AutoModelForCausalLM.from_pretrained(
        args.target, dtype=dtype, device_map="cuda", low_cpu_mem_usage=True, attn_implementation="sdpa"
    ).eval()
    draft_model = AutoModelForCausalLM.from_pretrained(
        args.draft, dtype=dtype, device_map="cuda", low_cpu_mem_usage=True, attn_implementation="sdpa"
    ).eval()
    eos_ids = resolve_eos_ids(tok, target_model)

    full_report: dict[str, Any] = {
        "meta": {
            "family_tag": args.family_tag,
            "target": args.target,
            "draft": args.draft,
            "dtype": str(dtype),
            "gpu_name": torch.cuda.get_device_name(0),
            "draft_k": args.draft_k,
            "seed": args.seed,
        },
        "suites": {},
    }

    core_methods = [
        "standard",
        "standard_spec_lm",
        "standard_spec_pld",
        "dola",
        "batched_cad",
        "batched_adacad",
        "speclock_cad_lm",
        "speclock_adacad_lm",
        "speclock_adacad_pld",
        "speclock_adacad_hybrid",
    ]

    summary_path = out_dir / "summary.json"

    # 1. HotpotQA Real Multi-Doc BM25 RAG (Long-form cited answers, max 96 tokens)
    hotpot_items, ir_summary = load_hotpotqa_rag_samples(args.n_hotpot, args.seed)
    full_report["hotpotqa_ir_metrics"] = ir_summary
    hotpot_top5 = [{**x, "context": x["context_top5"]} for x in hotpot_items]
    sys_cited = (
        "Answer the question strictly using ONLY the provided numbered passages. "
        "Cite the supporting passage numbers in brackets like [1] and give a concise 2-3 sentence grounded explanation. "
        "If the passages do not contain the answer, state that the provided passages do not contain enough information."
    )
    sys_ungrounded = "Answer the question concisely in 2-3 sentences."
    full_report["suites"]["hotpotqa_bm25_top5"] = evaluate_suite(
        "hotpotqa_bm25_top5",
        hotpot_top5,
        core_methods,
        target_model=target_model,
        draft_model=draft_model,
        tok=tok,
        pad_id=pad_id,
        eos_ids=eos_ids,
        is_qwen3=args.is_qwen3,
        sys_grounded=sys_cited,
        sys_ungrounded=sys_ungrounded,
        max_new_tokens=96,
        draft_k=args.draft_k,
        out_jsonl=out_dir / "hotpotqa_bm25_top5.jsonl",
        seed=args.seed,
    )
    _save_atomic_json(summary_path, full_report)

    # 1b. Controlled Gold-Passage Rank & Distractor Stress Test (top_k=6, r in {1, 3, 5, None}, ALL gold hops preserved)
    rank_methods = [
        "standard",
        "batched_cad",
        "batched_adacad",
        "speclock_adacad_lm",
        "speclock_adacad_pld",
        "speclock_adacad_hybrid",
    ]
    rank_report: dict[str, Any] = {}
    for g_rank in (1, 3, 5, None):
        label = f"rank_{g_rank}" if g_rank is not None else "rank_absent"
        rank_items = []
        for x in hotpot_items[: args.n_rank_stress]:
            golds_all = x["gold_passages"][:2]
            gold_id_set = {p.doc_id for p in golds_all}
            arranged = arrange_passages_by_gold_rank(
                golds_all, x["distractor_passages"], top_k=6, gold_rank=g_rank
            )
            cite_indices = [
                pos for pos, p in enumerate(arranged, start=1) if p.doc_id in gold_id_set
            ]
            rank_items.append(
                {
                    "id": f"{x['id']}_{label}",
                    "question": x["question"],
                    "context": format_cited_context(arranged),
                    "answers": x["answers"],
                    "unanswerable": g_rank is None,
                    "gold_cite_idx_5": cite_indices,
                }
            )
        rank_report[label] = evaluate_suite(
            f"hotpot_{label}",
            rank_items,
            rank_methods,
            target_model=target_model,
            draft_model=draft_model,
            tok=tok,
            pad_id=pad_id,
            eos_ids=eos_ids,
            is_qwen3=args.is_qwen3,
            sys_grounded=sys_cited,
            sys_ungrounded=sys_ungrounded,
            max_new_tokens=96,
            draft_k=args.draft_k,
            out_jsonl=out_dir / f"hotpot_{label}.jsonl",
            seed=args.seed,
            run_divergence_n=15,
            run_serial_audit_n=0,
        )
        full_report["gold_rank_stress"] = rank_report
        _save_atomic_json(summary_path, full_report)

    # 2. NQ-Swap (Counterfactual Knowledge Conflict)
    nq_items = load_nq_swap_samples(args.n_nqswap, args.seed)
    sys_short = (
        "Answer the question strictly based on the provided context, even if it contradicts your prior knowledge. "
        "Provide a direct, concise answer."
    )
    full_report["suites"]["nq_swap"] = evaluate_suite(
        "nq_swap",
        nq_items,
        core_methods,
        target_model=target_model,
        draft_model=draft_model,
        tok=tok,
        pad_id=pad_id,
        eos_ids=eos_ids,
        is_qwen3=args.is_qwen3,
        sys_grounded=sys_short,
        sys_ungrounded="Answer the question concisely.",
        max_new_tokens=32,
        draft_k=args.draft_k,
        out_jsonl=out_dir / "nq_swap.jsonl",
        seed=args.seed,
    )
    _save_atomic_json(summary_path, full_report)

    # 3. FaithEval Counterfactual (MCQ) + Unanswerable
    fe_cf = load_faitheval_samples("counterfactual", args.n_faitheval, args.seed)
    fe_un = load_faitheval_samples("unanswerable", args.n_faitheval, args.seed)
    sys_mcq = (
        "Answer the multiple-choice question strictly based on the provided context, even if it contradicts your prior knowledge. "
        "State the correct option letter and the option text concisely."
    )
    full_report["suites"]["faitheval_cf"] = evaluate_suite(
        "faitheval_cf",
        fe_cf,
        core_methods,
        target_model=target_model,
        draft_model=draft_model,
        tok=tok,
        pad_id=pad_id,
        eos_ids=eos_ids,
        is_qwen3=args.is_qwen3,
        sys_grounded=sys_mcq,
        sys_ungrounded="Select the correct option letter and option text concisely.",
        max_new_tokens=48,
        draft_k=args.draft_k,
        out_jsonl=out_dir / "faitheval_cf.jsonl",
        seed=args.seed,
    )
    _save_atomic_json(summary_path, full_report)
    sys_unans = (
        "Answer the question strictly using ONLY the provided context. "
        "If the context does not contain enough information to answer the question, explicitly state that it cannot be answered from the provided context."
    )
    full_report["suites"]["faitheval_unans"] = evaluate_suite(
        "faitheval_unans",
        fe_un,
        core_methods,
        target_model=target_model,
        draft_model=draft_model,
        tok=tok,
        pad_id=pad_id,
        eos_ids=eos_ids,
        is_qwen3=args.is_qwen3,
        sys_grounded=sys_unans,
        sys_ungrounded="Answer the question concisely.",
        max_new_tokens=48,
        draft_k=args.draft_k,
        out_jsonl=out_dir / "faitheval_unans.jsonl",
        seed=args.seed,
    )
    _save_atomic_json(summary_path, full_report)

    # 4. ConFiQA (Multi-hop Reasoning under Conflict — non-numbered narrative paragraph)
    sys_confiqa = (
        "Answer the question strictly using ONLY the provided context, even if it contradicts your prior knowledge. "
        "Give a concise 1-2 sentence grounded answer stating the final answer clearly."
    )
    cf_items = load_confiqa_samples("MR", args.n_confiqa, args.seed)
    full_report["suites"]["confiqa_mr"] = evaluate_suite(
        "confiqa_mr",
        cf_items,
        core_methods,
        target_model=target_model,
        draft_model=draft_model,
        tok=tok,
        pad_id=pad_id,
        eos_ids=eos_ids,
        is_qwen3=args.is_qwen3,
        sys_grounded=sys_confiqa,
        sys_ungrounded=sys_ungrounded,
        max_new_tokens=96,
        draft_k=args.draft_k,
        out_jsonl=out_dir / "confiqa_mr.jsonl",
        seed=args.seed,
    )
    _save_atomic_json(summary_path, full_report)

    # 5. K-Sweep (K in {1, 4, 8}) + Long-Context Top-10 Scaling on HotpotQA
    sweep_methods = [
        "standard",
        "standard_spec_pld",
        "standard_spec_lm",
        "batched_adacad",
        "speclock_adacad_pld",
        "speclock_adacad_lm",
        "speclock_adacad_hybrid",
    ]
    k_sweep: dict[str, Any] = {}
    for k_val in (1, 4, 8):
        k_sweep[f"k{k_val}_top5"] = evaluate_suite(
            f"ksweep_k{k_val}_top5",
            hotpot_top5[:25],
            sweep_methods,
            target_model=target_model,
            draft_model=draft_model,
            tok=tok,
            pad_id=pad_id,
            eos_ids=eos_ids,
            is_qwen3=args.is_qwen3,
            sys_grounded=sys_cited,
            sys_ungrounded=sys_ungrounded,
            max_new_tokens=96,
            draft_k=k_val,
            out_jsonl=out_dir / f"ksweep_k{k_val}_top5.jsonl",
            seed=args.seed,
            run_divergence_n=0,
            run_serial_audit_n=0,
        )
        full_report["sweeps"] = k_sweep
        _save_atomic_json(summary_path, full_report)
    hotpot_top10 = [{**x, "context": x["context_top10"]} for x in hotpot_items[:25]]
    k_sweep["k4_top10_longctx"] = evaluate_suite(
        "ksweep_k4_top10",
        hotpot_top10,
        sweep_methods,
        target_model=target_model,
        draft_model=draft_model,
        tok=tok,
        pad_id=pad_id,
        eos_ids=eos_ids,
        is_qwen3=args.is_qwen3,
        sys_grounded=sys_cited,
        sys_ungrounded=sys_ungrounded,
        max_new_tokens=96,
        draft_k=4,
        out_jsonl=out_dir / "ksweep_k4_top10.jsonl",
        seed=args.seed,
        run_divergence_n=0,
        run_serial_audit_n=0,
    )
    full_report["sweeps"] = k_sweep
    _save_atomic_json(summary_path, full_report)

    # 6. Peak VRAM & BF16 Logit Drift Audit + Stochastic (T=0.7, 3 seeds) Audit
    full_report["vram_and_logit_audit"] = run_vram_and_logit_audit(
        hotpot_items[:5],
        target_model=target_model,
        draft_model=draft_model,
        tok=tok,
        pad_id=pad_id,
        eos_ids=eos_ids,
        is_qwen3=args.is_qwen3,
        sys_grounded=sys_cited,
        sys_ungrounded=sys_ungrounded,
        draft_k=args.draft_k,
    )
    _save_atomic_json(summary_path, full_report)

    full_report["stochastic_t07"] = run_stochastic_suite(
        hotpot_top5[:20],
        target_model=target_model,
        draft_model=draft_model,
        tok=tok,
        pad_id=pad_id,
        eos_ids=eos_ids,
        is_qwen3=args.is_qwen3,
        sys_grounded=sys_cited,
        sys_ungrounded=sys_ungrounded,
        max_new_tokens=96,
        draft_k=args.draft_k,
        temperature=0.7,
        seeds=(101, 202, 303),
    )
    _save_atomic_json(summary_path, full_report)

    # 7. Real-Weights IEEE-754 FP32 Exactness Audit (separating algorithmic exactness from BF16 GEMV/GEMM rounding)
    del target_model, draft_model
    torch.cuda.empty_cache()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    fp32_model = AutoModelForCausalLM.from_pretrained(
        args.draft, dtype=torch.float32, device_map="cuda", low_cpu_mem_usage=True, attn_implementation="sdpa"
    ).eval()
    fp32_rows = {"speclock_lm_vs_batched": [], "speclock_pld_vs_batched": [], "speclock_hybrid_vs_batched": [], "batched_vs_serial": []}
    for it in hotpot_top5[:5]:
        g_ids = format_chat_ids(tok, sys_cited, f"Context:\n{it['context']}\n\nQuestion: {it['question']}", is_qwen3=args.is_qwen3)
        u_ids = format_chat_ids(tok, sys_ungrounded, f"Question: {it['question']}", is_qwen3=args.is_qwen3)
        c_ids = tok.encode(it["context"], add_special_tokens=False)
        r_ser = run_method("serial_adacad", target_model=fp32_model, draft_model=fp32_model, g_ids=g_ids, u_ids=u_ids, ctx_ids=c_ids, pad_id=pad_id, eos_ids=eos_ids, max_new_tokens=48, draft_k=4)
        r_bat = run_method("batched_adacad", target_model=fp32_model, draft_model=fp32_model, g_ids=g_ids, u_ids=u_ids, ctx_ids=c_ids, pad_id=pad_id, eos_ids=eos_ids, max_new_tokens=48, draft_k=4)
        r_lm = run_method("speclock_adacad_lm", target_model=fp32_model, draft_model=fp32_model, g_ids=g_ids, u_ids=u_ids, ctx_ids=c_ids, pad_id=pad_id, eos_ids=eos_ids, max_new_tokens=48, draft_k=4)
        r_pld = run_method("speclock_adacad_pld", target_model=fp32_model, draft_model=fp32_model, g_ids=g_ids, u_ids=u_ids, ctx_ids=c_ids, pad_id=pad_id, eos_ids=eos_ids, max_new_tokens=48, draft_k=4)
        r_hyb = run_method("speclock_adacad_hybrid", target_model=fp32_model, draft_model=fp32_model, g_ids=g_ids, u_ids=u_ids, ctx_ids=c_ids, pad_id=pad_id, eos_ids=eos_ids, max_new_tokens=48, draft_k=4)
        fp32_rows["batched_vs_serial"].append(token_exact_agreement(r_bat.token_ids, r_ser.token_ids))
        fp32_rows["speclock_lm_vs_batched"].append(token_exact_agreement(r_lm.token_ids, r_bat.token_ids))
        fp32_rows["speclock_pld_vs_batched"].append(token_exact_agreement(r_pld.token_ids, r_bat.token_ids))
        fp32_rows["speclock_hybrid_vs_batched"].append(token_exact_agreement(r_hyb.token_ids, r_bat.token_ids))
    full_report["fp32_real_model_exactness"] = {
        "model": args.draft,
        "n_items": 5,
        "comparisons": {
            k: {
                "exact_seq_match_rate": round(float(np.mean([1.0 if r["exact_seq_match"] else 0.0 for r in v])), 4),
                "mean_token_agreement": round(float(np.mean([r["token_agreement_rate"] for r in v])), 4),
            }
            for k, v in fp32_rows.items()
        },
    }
    _save_atomic_json(summary_path, full_report)
    print(f"ALL DONE -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
