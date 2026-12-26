#!/usr/bin/env python3
"""SIGIR 2027 GPU Strengthening Suite (Hardware-Separated H100/A100 80GB).

Executes all three GPU strengthening experiments for one model family per run:
  Exp 1 — Global-Corpus HotpotQA Hybrid-RRF Top-5 & Top-20-4k (exact <=4,096
          chat-templated token budget with evidence-preserving sentence truncation)
          across 5 balanced Latin-square repeats, raw integer nanosecond archiving
          in speclock.item.v1 JSONL, SHA-256 manifest, and offline recompute_bootstrap.py.
  Exp 2 — Full 8B IEEE-754 FP32 Exactness Audit (actual 8B target + small draft
          loaded in FP32 with CUBLAS_WORKSPACE_CONFIG=:4096:8, allow_tf32=False,
          matmul_precision='highest', use_deterministic_algorithms(True, warn_only=False),
          zero CPU offload) across 15 queries comparing Serial, Batched, SpecLock-PLD,
          SpecLock-LM, and SpecLock-Hybrid with low-VRAM last-logit divergence diagnostics.
  Exp 3 — Counterbalanced Stage-Gated torch.compile Ablation on 25 Global Top-5 queries
          (5 repeats interleaved across variants, multi-length warmup) comparing Eager
          SpecLock-LM vs Compiled Draft (default / reduce-overhead) and Compiled
          Draft+Target (default), reporting latency CIs, compile time, graph breaks,
          recompilations, token parity vs eager, and peak VRAM.

All outputs are stored under --out-dir tagged with full hardware/software fingerprint
so H100/A100 numbers are NEVER mixed into RTX 5090 primary tables.
"""
from __future__ import annotations

import os

# MUST be set BEFORE torch / cuBLAS initialization for strict deterministic FP32 GEMM!
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import gc
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from speclock_cad.distributions import ContrastiveConfig, compute_contrastive_probs_torch
from speclock_cad.drafters import (
    EvidenceSuffixDrafter,
    GroundedModelDrafter,
    HybridRAGDrafter,
)
from speclock_cad.engine import (
    GenerationResult,
    _prefill_logits_kwarg,
    generate_batched_contrastive,
    generate_serial_contrastive,
    generate_speclock_contrastive,
    generate_standard,
)
from speclock_cad.metrics import token_exact_agreement
from speclock_cad.retrieval import Passage, format_cited_context


SYS_CITED = (
    "You are a factual QA assistant. Answer the question concisely in 2-3 sentences "
    "using ONLY the provided passages. Cite supporting passages inline as [1], [2], etc. "
    "Do not rely on outside knowledge."
)
SYS_UNGROUNDED = (
    "You are a concise QA assistant. Answer the question briefly in 2-3 sentences."
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_eos_ids(tokenizer: Any, model: Any) -> set[int]:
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
        raise RuntimeError("Could not resolve valid EOS token ID")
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


def validate_rankings_80q(rankings: list[dict[str, Any]]) -> None:
    """Fail-closed preflight on archived top20_rankings_80q.json."""
    if not isinstance(rankings, list) or len(rankings) == 0:
        raise ValueError("rankings_80q must be a non-empty list")
    seen_qids: set[str] = set()
    for row in rankings:
        qid = str(row["id"])
        if qid in seen_qids:
            raise ValueError(f"Duplicate query_id in rankings: {qid}")
        seen_qids.add(qid)
        gold_set = set(row["gold_doc_ids"])
        top20 = row["hybrid_rrf_top20"]
        if len(top20) != 20:
            raise ValueError(f"Query {qid} expected 20 hybrid_rrf docs, got {len(top20)}")
        seen_dids: set[str] = set()
        for expected_rank, d in enumerate(top20, start=1):
            if d["rank"] != expected_rank:
                raise ValueError(f"Query {qid} non-sequential rank {d['rank']} != {expected_rank}")
            if d["doc_id"] in seen_dids:
                raise ValueError(f"Query {qid} duplicate doc_id {d['doc_id']}")
            seen_dids.add(d["doc_id"])
            if bool(d["is_gold"]) != (d["doc_id"] in gold_set):
                raise ValueError(f"Query {qid} is_gold mismatch for {d['doc_id']}")


def build_budgeted_prompt(
    tokenizer: Any,
    question: str,
    ranked_docs: Sequence[dict[str, Any]],
    *,
    top_k: int,
    max_prompt_tokens: int,
    is_qwen3: bool,
) -> dict[str, Any]:
    """Build [1]..[k] cited prompt guaranteed <= max_prompt_tokens after chat templating.

    Evidence-preserving sentence-level truncation:
      1. Preserves ALL passages intact whenever total chat-templated tokens <= max_prompt_tokens.
      2. If overflow occurs, drops non-supporting sentences from tail passages (lowest rank first),
         strictly protecting sentences listed in `supporting_sent_ids`.
      3. Only if non-supporting sentence drops are insufficient, drops whole lowest-ranked
         non-gold passages and renumbers citations cleanly (never corrupting gold text or tags!).
      4. Computes BOTH `gold_doc_in_top_k` AND `gold_evidence_retained` (verifying every
         supporting sentence substring survives verbatim in the displayed context!).
    """
    selected = [dict(d) for d in ranked_docs[:top_k]]
    u_ids = format_chat_ids(
        tokenizer, SYS_UNGROUNDED, f"Question: {question}", is_qwen3=is_qwen3
    )

    # Track per-passage kept sentences (non-empty) and which indices are protected supporting sentences
    per_doc_sents: list[list[tuple[int, str, bool]]] = []
    for d in selected:
        supp_ids = set(int(x) for x in d.get("supporting_sent_ids", []))
        raw_sents = d.get("sentences")
        if isinstance(raw_sents, list) and raw_sents:
            entries = [
                (i, str(s).strip(), i in supp_ids)
                for i, s in enumerate(raw_sents)
                if str(s).strip()
            ]
        else:
            entries = [(0, str(d["text"]).strip(), bool(d.get("is_gold")))]
        per_doc_sents.append(entries)

    def _render(docs_cur: list[dict[str, Any]], sents_cur: list[list[tuple[int, str, bool]]]) -> tuple[str, list[int]]:
        passages = [
            Passage(
                doc_id=d["doc_id"],
                title=d["title"],
                text=" ".join(txt for _, txt, _ in slist),
            )
            for d, slist in zip(docs_cur, sents_cur)
        ]
        ctx = format_cited_context(passages)
        g = format_chat_ids(
            tokenizer, SYS_CITED, f"Context:\n{ctx}\n\nQuestion: {question}", is_qwen3=is_qwen3
        )
        return ctx, g

    ctx_str, g_ids = _render(selected, per_doc_sents)
    trimmed_doc_indices: set[int] = set()
    dropped_passages = 0

    # Phase 1: Drop trailing NON-supporting sentences from tail passages (rank k down to 1)
    while len(g_ids) > max_prompt_tokens:
        changed = False
        for idx in range(len(per_doc_sents) - 1, -1, -1):
            slist = per_doc_sents[idx]
            if len(slist) <= 1:
                continue
            # Find last non-supporting sentence in this passage
            drop_pos = next((j for j in range(len(slist) - 1, -1, -1) if not slist[j][2]), None)
            if drop_pos is not None:
                slist.pop(drop_pos)
                trimmed_doc_indices.add(idx)
                changed = True
                break
        if not changed:
            break
        ctx_str, g_ids = _render(selected, per_doc_sents)

    # Phase 2: If still > max_prompt_tokens, drop whole lowest-ranked non-gold passage and renumber
    while len(g_ids) > max_prompt_tokens and len(selected) > 1:
        drop_idx = next(
            (idx for idx in range(len(selected) - 1, -1, -1) if not selected[idx].get("is_gold")),
            len(selected) - 1,
        )
        selected.pop(drop_idx)
        per_doc_sents.pop(drop_idx)
        dropped_passages += 1
        ctx_str, g_ids = _render(selected, per_doc_sents)

    if len(g_ids) > max_prompt_tokens:
        raise RuntimeError(
            f"Unable to fit prompt within {max_prompt_tokens} tokens without destroying gold evidence ({len(g_ids)})"
        )

    # Build RAG-PLD token IDs strictly from the exact DISPLAYED truncated context
    ctx_ids = tokenizer.encode(ctx_str, add_special_tokens=False)
    gold_cite_indices = [
        pos for pos, d in enumerate(selected, start=1) if d.get("is_gold")
    ]
    # Verify actual supporting sentence survival (not merely gold header presence!)
    gold_docs_present = [d for d in selected if d.get("is_gold")]
    all_supp_texts = [
        st for d in gold_docs_present for st in d.get("supporting_sent_texts", []) if st
    ]
    gold_evidence_retained = bool(gold_docs_present) and all(st in ctx_str for st in all_supp_texts)

    return {
        "context": ctx_str,
        "g_ids": g_ids,
        "u_ids": u_ids,
        "ctx_ids": ctx_ids,
        "len_g": len(g_ids),
        "len_u": len(u_ids),
        "padded_len": max(len(g_ids), len(u_ids)),
        "context_tokens": len(ctx_ids),
        "truncated_docs": len(trimmed_doc_indices),
        "dropped_passages": dropped_passages,
        "doc_ids": [d["doc_id"] for d in selected],
        "gold_cite_indices": gold_cite_indices,
        "gold_doc_in_top_k": len(gold_cite_indices) > 0,
        "gold_evidence_retained": gold_evidence_retained,
    }


def hw_metadata(hw_class: str, dtype_str: str, tf32: bool, *, det_algos: bool = False) -> dict[str, Any]:
    import transformers

    return {
        "class": hw_class,
        "name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda or "none",
        "cudnn": str(torch.backends.cudnn.version()) if torch.cuda.is_available() else "none",
        "dtype": dtype_str,
        "attention": "sdpa",
        "tf32": tf32,
        "deterministic_algorithms": det_algos,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
    }


def run_one_method(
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
) -> tuple[GenerationResult, int]:
    """Run one greedy generation method and return (GenerationResult, wall_total_ns)."""
    cfg_cad = ContrastiveConfig(mode="cad", alpha=0.5, temperature=1.0)
    cfg_ada = ContrastiveConfig(mode="adacad", temperature=1.0)

    torch.cuda.synchronize()
    t0_ns = time.perf_counter_ns()
    if method == "standard":
        res = generate_standard(
            target_model, g_ids, max_new_tokens=max_new_tokens, eos_token_id=eos_ids
        )
    elif method == "serial_adacad":
        res = generate_serial_contrastive(
            target_model, g_ids, u_ids, cfg_ada, max_new_tokens=max_new_tokens, eos_token_id=eos_ids
        )
    elif method == "batched_cad":
        res = generate_batched_contrastive(
            target_model, g_ids, u_ids, cfg_cad, pad_token_id=pad_id,
            max_new_tokens=max_new_tokens, eos_token_id=eos_ids,
        )
    elif method == "batched_adacad":
        res = generate_batched_contrastive(
            target_model, g_ids, u_ids, cfg_ada, pad_token_id=pad_id,
            max_new_tokens=max_new_tokens, eos_token_id=eos_ids,
        )
    elif method == "speclock_cad_pld":
        res = generate_speclock_contrastive(
            target_model, g_ids, u_ids, cfg_cad,
            drafter=EvidenceSuffixDrafter(max_ngram=4, min_ngram=2),
            draft_k=draft_k, context_token_ids=ctx_ids, pad_token_id=pad_id,
            max_new_tokens=max_new_tokens, eos_token_id=eos_ids,
            method_label="speclock_cad_pld",
        )
    elif method == "speclock_adacad_pld":
        res = generate_speclock_contrastive(
            target_model, g_ids, u_ids, cfg_ada,
            drafter=EvidenceSuffixDrafter(max_ngram=4, min_ngram=2),
            draft_k=draft_k, context_token_ids=ctx_ids, pad_token_id=pad_id,
            max_new_tokens=max_new_tokens, eos_token_id=eos_ids,
            method_label="speclock_adacad_pld",
        )
    elif method == "speclock_adacad_lm":
        res = generate_speclock_contrastive(
            target_model, g_ids, u_ids, cfg_ada,
            drafter=GroundedModelDrafter(draft_model, eos_token_ids=eos_ids),
            draft_k=draft_k, context_token_ids=ctx_ids, pad_token_id=pad_id,
            max_new_tokens=max_new_tokens, eos_token_id=eos_ids,
            method_label="speclock_adacad_lm",
        )
    elif method == "speclock_adacad_hybrid":
        res = generate_speclock_contrastive(
            target_model, g_ids, u_ids, cfg_ada,
            drafter=HybridRAGDrafter(
                EvidenceSuffixDrafter(max_ngram=4, min_ngram=2),
                GroundedModelDrafter(draft_model, eos_token_ids=eos_ids),
            ),
            draft_k=draft_k, context_token_ids=ctx_ids, pad_token_id=pad_id,
            max_new_tokens=max_new_tokens, eos_token_id=eos_ids,
            method_label="speclock_adacad_hybrid",
        )
    else:
        raise ValueError(f"Unknown method: {method}")
    torch.cuda.synchronize()
    total_ns = time.perf_counter_ns() - t0_ns
    return res, total_ns


def run_exp1_global_rag_5repeat(
    *,
    family: str,
    hw_class: str,
    target_model: Any,
    draft_model: Any,
    tok: Any,
    pad_id: int,
    eos_ids: set[int],
    is_qwen3: bool,
    rankings_80q: list[dict[str, Any]],
    rankings_sha256: str,
    out_dir: Path,
    repeats: int = 5,
    max_new_tokens: int = 96,
    draft_k: int = 4,
    seed: int = 2027,
) -> dict[str, Any]:
    """Exp 1: Global Hybrid-RRF Top-5 and Top-20-4k with 5-repeat Latin-square CIs."""
    methods = [
        "standard",
        "batched_cad",
        "batched_adacad",
        "speclock_cad_pld",
        "speclock_adacad_pld",
    ]
    hw = hw_metadata(hw_class, "torch.bfloat16", tf32=False)
    exp_summary: dict[str, Any] = {}
    manifest_files: dict[str, str] = {}

    for top_k in (5, 20):
        print(f"\n=== [Exp 1: {family} Global Hybrid-RRF Top-{top_k}, {len(rankings_80q)}q x {repeats}rep] ===", flush=True)
        prompts = [
            build_budgeted_prompt(
                tok,
                row["question"],
                row["hybrid_rrf_top20"],
                top_k=top_k,
                max_prompt_tokens=4096,
                is_qwen3=is_qwen3,
            )
            for row in rankings_80q
        ]
        prompt_stats = {
            "top_k": top_k,
            "max_prompt_budget": 4096,
            "len_g_median": int(np.median([p["len_g"] for p in prompts])),
            "len_g_min": int(min(p["len_g"] for p in prompts)),
            "len_g_max": int(max(p["len_g"] for p in prompts)),
            "len_u_median": int(np.median([p["len_u"] for p in prompts])),
            "queries_with_sentence_truncation": sum(1 for p in prompts if p["truncated_docs"] > 0),
            "queries_with_dropped_passages": sum(1 for p in prompts if p["dropped_passages"] > 0),
            "gold_doc_in_top_k_queries": sum(1 for p in prompts if p["gold_doc_in_top_k"]),
            "gold_evidence_retained_queries": sum(1 for p in prompts if p["gold_evidence_retained"]),
        }
        print(f"Prompt stats Top-{top_k}: {json.dumps(prompt_stats)}", flush=True)

        # Untimed warmup on query 0
        p0 = prompts[0]
        for m in methods:
            run_one_method(
                m, target_model=target_model, draft_model=draft_model,
                g_ids=p0["g_ids"], u_ids=p0["u_ids"], ctx_ids=p0["ctx_ids"],
                pad_id=pad_id, eos_ids=eos_ids, max_new_tokens=16, draft_k=draft_k,
            )
        torch.cuda.synchronize()

        jsonl_path = out_dir / f"{family}_global_hybrid_top{top_k}_5rep.jsonl"
        n_m = len(methods)
        rep1_tokens: dict[tuple[str, str], list[int]] = {}
        cfg_block = {
            "family": family,
            "suite": "hotpot_global",
            "retriever": "hybrid_rrf",
            "top_k": top_k,
            "draft_k": draft_k,
            "max_new_tokens": max_new_tokens,
            "seed": seed,
            "rankings_sha256": rankings_sha256,
        }

        with jsonl_path.open("w", encoding="utf-8") as fh:
            for rep in range(1, repeats + 1):
                for q_idx, (row, pr) in enumerate(zip(rankings_80q, prompts)):
                    shift = (q_idx + rep - 1) % n_m
                    order = methods[shift:] + methods[:shift]
                    for pos_i, m in enumerate(order):
                        res, total_ns = run_one_method(
                            m,
                            target_model=target_model,
                            draft_model=draft_model,
                            g_ids=pr["g_ids"],
                            u_ids=pr["u_ids"],
                            ctx_ids=pr["ctx_ids"],
                            pad_id=pad_id,
                            eos_ids=eos_ids,
                            max_new_tokens=max_new_tokens,
                            draft_k=draft_k,
                        )
                        text = tok.decode(res.token_ids, skip_special_tokens=True).strip()
                        if rep == 1:
                            rep1_tokens[(row["id"], m)] = list(res.token_ids)
                        # Clamp ttft_ns <= total_ns defensively (both measured with perf_counter)
                        ttft_ns_raw = min(int(res.ttft_ns), int(total_ns))
                        rec = {
                            "schema": "speclock.item.v1",
                            "run_id": f"{family}_top{top_k}_5rep",
                            "hardware": hw,
                            "config": cfg_block,
                            "query_id": row["id"],
                            "repeat": rep,
                            "order_position": pos_i,
                            "method": m,
                            "prompt": {
                                "len_g": pr["len_g"],
                                "len_u": pr["len_u"],
                                "padded_len": pr["padded_len"],
                                "context_tokens": pr["context_tokens"],
                                "truncated_docs": pr["truncated_docs"],
                                "dropped_passages": pr["dropped_passages"],
                            },
                            "retrieval": {
                                "doc_ids": pr["doc_ids"],
                                "gold_doc_ids": row["gold_doc_ids"],
                                "gold_cite_indices": pr["gold_cite_indices"],
                            },
                            "generation": {
                                "text": text,
                                "token_ids": res.token_ids,
                                "num_tokens": res.num_tokens,
                                "ttft_ns": ttft_ns_raw,
                                "total_ns": int(total_ns),
                                "draft_ns": int(res.draft_ns),
                                "verify_ns": int(res.verify_ns),
                                "mean_accept_len": res.mean_accept_len,
                                "pld_context_hits": res.pld_context_hits,
                            },
                            "references": row["answers"],
                        }
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                print(f"  completed Top-{top_k} repeat {rep}/{repeats}", flush=True)

        manifest_files[jsonl_path.name] = sha256_file(jsonl_path)
        tmp_manifest = out_dir / f"{family}_top{top_k}_manifest.json"
        tmp_manifest.write_text(
            json.dumps({"files": {jsonl_path.name: manifest_files[jsonl_path.name]}}, indent=2) + "\n",
            encoding="utf-8",
        )

        parity_cad = [
            token_exact_agreement(
                rep1_tokens[(r["id"], "speclock_cad_pld")],
                rep1_tokens[(r["id"], "batched_cad")],
            )
            for r in rankings_80q
        ]
        parity_ada = [
            token_exact_agreement(
                rep1_tokens[(r["id"], "speclock_adacad_pld")],
                rep1_tokens[(r["id"], "batched_adacad")],
            )
            for r in rankings_80q
        ]

        # Run standalone CPU-only recompute_bootstrap.py WITH manifest SHA-256 verification!
        boot_out = out_dir / f"{family}_global_hybrid_top{top_k}_bootstrap.json"
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "recompute_bootstrap.py"),
                "--jsonl",
                str(jsonl_path),
                "--manifest",
                str(tmp_manifest),
                "--n-resamples",
                "10000",
                "--seed",
                str(seed),
                "--output",
                str(boot_out),
            ],
            check=True,
        )
        boot_data = json.loads(boot_out.read_text(encoding="utf-8"))
        manifest_files[boot_out.name] = sha256_file(boot_out)

        exp_summary[f"top{top_k}"] = {
            "prompt_stats": prompt_stats,
            "bf16_parity_rep1": {
                "speclock_cad_pld_vs_batched_cad": {
                    "exact_seq_match_rate": round(float(np.mean([1.0 if x["exact_seq_match"] else 0.0 for x in parity_cad])), 4),
                    "mean_token_agreement": round(float(np.mean([x["token_agreement_rate"] for x in parity_cad])), 4),
                },
                "speclock_adacad_pld_vs_batched_adacad": {
                    "exact_seq_match_rate": round(float(np.mean([1.0 if x["exact_seq_match"] else 0.0 for x in parity_ada])), 4),
                    "mean_token_agreement": round(float(np.mean([x["token_agreement_rate"] for x in parity_ada])), 4),
                },
            },
            "bootstrap": boot_data,
        }

    (out_dir / f"{family}_exp1_manifest.json").write_text(
        json.dumps({"files": manifest_files}, indent=2) + "\n", encoding="utf-8"
    )
    return exp_summary


def _diagnose_first_divergence(
    model: Any,
    g_ids: list[int],
    u_ids: list[int],
    seq_a: list[int],
    seq_b: list[int],
    cfg: ContrastiveConfig,
    pad_id: int,
) -> dict[str, Any]:
    """Low-VRAM teacher-forced logit L_inf & argmax margin at the first divergent token."""
    agree = token_exact_agreement(seq_a, seq_b)
    if agree["exact_seq_match"]:
        return {**agree, "first_diff_idx": None, "argmax_margin_serial": None, "logit_linf_at_diff": None}

    k = int(agree["prefix_match_len"])
    prefix = seq_a[:k]
    device = next(model.parameters()).device
    full_g = g_ids + prefix
    full_u = u_ids + prefix
    lk_kwarg = _prefill_logits_kwarg(model)

    with torch.no_grad():
        # Serial logits (free each immediately before allocating batched!)
        og = model(
            input_ids=torch.tensor([full_g], dtype=torch.long, device=device),
            attention_mask=torch.ones((1, len(full_g)), dtype=torch.long, device=device),
            position_ids=torch.arange(len(full_g), dtype=torch.long, device=device).unsqueeze(0),
            use_cache=False,
            return_dict=True,
            **lk_kwarg,
        )
        lg_s = og.logits[0, -1, :].float().clone()
        del og

        ou = model(
            input_ids=torch.tensor([full_u], dtype=torch.long, device=device),
            attention_mask=torch.ones((1, len(full_u)), dtype=torch.long, device=device),
            position_ids=torch.arange(len(full_u), dtype=torch.long, device=device).unsqueeze(0),
            use_cache=False,
            return_dict=True,
            **lk_kwarg,
        )
        lu_s = ou.logits[0, -1, :].float().clone()
        del ou

        p_s, _, _ = compute_contrastive_probs_torch(lg_s, lu_s, cfg)
        top2 = torch.topk(p_s, k=2).values
        margin = float((top2[0] - top2[1]).item())

        # Batched lockstep logits
        max_l = max(len(full_g), len(full_u))
        pad_g = max_l - len(full_g)
        pad_u = max_l - len(full_u)
        inp = torch.full((2, max_l), int(pad_id), dtype=torch.long, device=device)
        inp[0, pad_g:] = torch.tensor(full_g, dtype=torch.long, device=device)
        inp[1, pad_u:] = torch.tensor(full_u, dtype=torch.long, device=device)
        mask = torch.zeros((2, max_l), dtype=torch.long, device=device)
        mask[0, pad_g:] = 1
        mask[1, pad_u:] = 1
        pos = torch.zeros((2, max_l), dtype=torch.long, device=device)
        pos[0, pad_g:] = torch.arange(len(full_g), dtype=torch.long, device=device)
        pos[1, pad_u:] = torch.arange(len(full_u), dtype=torch.long, device=device)
        ob = model(
            input_ids=inp, attention_mask=mask, position_ids=pos,
            use_cache=False, return_dict=True, **lk_kwarg,
        )
        lg_b = ob.logits[0, -1, :].float()
        lu_b = ob.logits[1, -1, :].float()
        linf = float(max((lg_s - lg_b).abs().max().item(), (lu_s - lu_b).abs().max().item()))
        del ob, lg_s, lu_s, lg_b, lu_b

    return {
        **agree,
        "first_diff_idx": k,
        "argmax_margin_serial": round(margin, 8),
        "logit_linf_at_diff": round(linf, 8),
    }


def _from_pretrained_kwargs() -> dict[str, Any]:
    from transformers import PreTrainedModel

    if hasattr(PreTrainedModel, "set_use_kernels"):
        return {"use_kernels": False}
    return {}


def run_exp2_fp32_8b_exactness(
    *,
    family: str,
    hw_class: str,
    target_id: str,
    draft_id: str,
    tok: Any,
    pad_id: int,
    is_qwen3: bool,
    rankings_80q: list[dict[str, Any]],
    n_queries: int = 15,
    max_new_tokens: int = 48,
    draft_k: int = 4,
) -> dict[str, Any]:
    """Exp 2: Strict fail-closed 8B target + small draft IEEE-754 FP32 exactness audit."""
    print(f"\n=== [Exp 2: Full 8B FP32 Exactness Audit: {target_id} + {draft_id}, n={n_queries}] ===", flush=True)
    free_gb, total_gb = (x / (1024 ** 3) for x in torch.cuda.mem_get_info())
    print(f"  VRAM preflight before FP32 load: {free_gb:.1f}/{total_gb:.1f} GiB free", flush=True)
    if free_gb < 45.0:
        raise RuntimeError(f"Insufficient free VRAM ({free_gb:.1f} GiB) for full 8B+draft FP32 audit")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    # Fail-closed deterministic algorithms (no silent nondeterministic fallback!)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.cuda.reset_peak_memory_stats()

    try:
        extra_fp = _from_pretrained_kwargs()
        target_fp32 = AutoModelForCausalLM.from_pretrained(
            target_id, dtype=torch.float32, device_map="cuda:0", low_cpu_mem_usage=True, attn_implementation="sdpa", **extra_fp
        ).eval()
        draft_fp32 = AutoModelForCausalLM.from_pretrained(
            draft_id, dtype=torch.float32, device_map="cuda:0", low_cpu_mem_usage=True, attn_implementation="sdpa", **extra_fp
        ).eval()

        for name, mdl in (("target", target_fp32), ("draft", draft_fp32)):
            for p in mdl.parameters():
                if p.device.type != "cuda" or p.dtype != torch.float32:
                    raise RuntimeError(f"{name} parameter invalid placement/dtype: {p.device}/{p.dtype}")

        eos_ids = resolve_eos_ids(tok, target_fp32)
        cfg_ada = ContrastiveConfig(mode="adacad", temperature=1.0)
        sub_rows = rankings_80q[:n_queries]

        comp_keys = (
            "batched_vs_serial",
            "speclock_pld_vs_batched",
            "speclock_lm_vs_batched",
            "speclock_hybrid_vs_batched",
            "speclock_pld_vs_serial",
        )
        details: dict[str, list[dict[str, Any]]] = {k: [] for k in comp_keys}

        for i, row in enumerate(sub_rows):
            pr = build_budgeted_prompt(
                tok, row["question"], row["hybrid_rrf_top20"],
                top_k=5, max_prompt_tokens=4096, is_qwen3=is_qwen3,
            )
            r_ser, _ = run_one_method(
                "serial_adacad", target_model=target_fp32, draft_model=draft_fp32,
                g_ids=pr["g_ids"], u_ids=pr["u_ids"], ctx_ids=pr["ctx_ids"],
                pad_id=pad_id, eos_ids=eos_ids, max_new_tokens=max_new_tokens, draft_k=draft_k,
            )
            r_bat, _ = run_one_method(
                "batched_adacad", target_model=target_fp32, draft_model=draft_fp32,
                g_ids=pr["g_ids"], u_ids=pr["u_ids"], ctx_ids=pr["ctx_ids"],
                pad_id=pad_id, eos_ids=eos_ids, max_new_tokens=max_new_tokens, draft_k=draft_k,
            )
            r_pld, _ = run_one_method(
                "speclock_adacad_pld", target_model=target_fp32, draft_model=draft_fp32,
                g_ids=pr["g_ids"], u_ids=pr["u_ids"], ctx_ids=pr["ctx_ids"],
                pad_id=pad_id, eos_ids=eos_ids, max_new_tokens=max_new_tokens, draft_k=draft_k,
            )
            r_lm, _ = run_one_method(
                "speclock_adacad_lm", target_model=target_fp32, draft_model=draft_fp32,
                g_ids=pr["g_ids"], u_ids=pr["u_ids"], ctx_ids=pr["ctx_ids"],
                pad_id=pad_id, eos_ids=eos_ids, max_new_tokens=max_new_tokens, draft_k=draft_k,
            )
            r_hyb, _ = run_one_method(
                "speclock_adacad_hybrid", target_model=target_fp32, draft_model=draft_fp32,
                g_ids=pr["g_ids"], u_ids=pr["u_ids"], ctx_ids=pr["ctx_ids"],
                pad_id=pad_id, eos_ids=eos_ids, max_new_tokens=max_new_tokens, draft_k=draft_k,
            )

            pairs = {
                "batched_vs_serial": (r_bat.token_ids, r_ser.token_ids),
                "speclock_pld_vs_batched": (r_pld.token_ids, r_bat.token_ids),
                "speclock_lm_vs_batched": (r_lm.token_ids, r_bat.token_ids),
                "speclock_hybrid_vs_batched": (r_hyb.token_ids, r_bat.token_ids),
                "speclock_pld_vs_serial": (r_pld.token_ids, r_ser.token_ids),
            }
            for ck, (sa, sb) in pairs.items():
                diag = _diagnose_first_divergence(
                    target_fp32, pr["g_ids"], pr["u_ids"], sa, sb, cfg_ada, pad_id
                )
                diag["query_id"] = row["id"]
                details[ck].append(diag)
            if (i + 1) % 5 == 0:
                print(f"  FP32 8B audit progress: {i + 1}/{n_queries}", flush=True)

        peak_alloc_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
        peak_res_gb = round(torch.cuda.max_memory_reserved() / (1024 ** 3), 2)
        tgt_rev = getattr(target_fp32.config, "_commit_hash", None)
        drf_rev = getattr(draft_fp32.config, "_commit_hash", None)

        summary = {}
        for ck, rows_c in details.items():
            n_exact = sum(1 for r in rows_c if r["exact_seq_match"])
            mismatches = [r for r in rows_c if not r["exact_seq_match"]]
            summary[ck] = {
                "exact_matches": n_exact,
                "n_queries": len(rows_c),
                "exact_seq_match_rate": round(n_exact / max(1, len(rows_c)), 4),
                "mean_token_agreement": round(float(np.mean([r["token_agreement_rate"] for r in rows_c])), 4),
                "mean_common_prefix": round(float(np.mean([r["prefix_match_len"] for r in rows_c])), 2),
                "mismatches": mismatches,
            }

        return {
            "hardware": hw_metadata(hw_class, "torch.float32_upcast_from_bf16_ckpt", tf32=False, det_algos=True),
            "target_model": target_id,
            "target_commit": tgt_rev,
            "draft_model": draft_id,
            "draft_commit": drf_rev,
            "n_queries": n_queries,
            "max_new_tokens": max_new_tokens,
            "draft_k": draft_k,
            "zero_cpu_offload_verified": True,
            "strict_deterministic_algorithms": True,
            "peak_allocated_gb": peak_alloc_gb,
            "peak_reserved_gb": peak_res_gb,
            "comparisons": summary,
        }
    finally:
        for var_name in ("target_fp32", "draft_fp32"):
            if var_name in locals():
                del locals()[var_name]
        gc.collect()
        torch.cuda.empty_cache()
        torch.use_deterministic_algorithms(False)


def run_exp3_torch_compile_ablation(
    *,
    family: str,
    hw_class: str,
    target_model: Any,
    draft_model: Any,
    tok: Any,
    pad_id: int,
    eos_ids: set[int],
    is_qwen3: bool,
    rankings_80q: list[dict[str, Any]],
    n_queries: int = 25,
    repeats: int = 5,
    max_new_tokens: int = 96,
    draft_k: int = 4,
    seed: int = 2027,
) -> dict[str, Any]:
    """Exp 3: Counterbalanced stage-gated torch.compile ablation on Draft-LM & Target-LM."""
    print(f"\n=== [Exp 3: Counterbalanced torch.compile Ablation: {family}, {n_queries}q x {repeats}rep] ===", flush=True)
    sub_rows = rankings_80q[:n_queries]
    prompts = [
        build_budgeted_prompt(
            tok, r["question"], r["hybrid_rrf_top20"],
            top_k=5, max_prompt_tokens=4096, is_qwen3=is_qwen3,
        )
        for r in sub_rows
    ]
    # Pick 5 warmup prompts spanning min..max prompt lengths so dynamic shapes compile BEFORE timing
    len_order = sorted(range(len(prompts)), key=lambda idx: prompts[idx]["len_g"])
    warmup_indices = sorted({len_order[0], len_order[len(len_order) // 4], len_order[len(len_order) // 2], len_order[3 * len(len_order) // 4], len_order[-1]})

    variant_specs = [
        ("eager_speclock_lm", None, None),
        ("compiled_draft_default", None, "default"),
        ("compiled_draft_reduce_overhead", None, "reduce-overhead"),
        ("compiled_draft_and_target_default", "default", "default"),
    ]

    # Stage A: Preflight & warmup each variant independently, recording compile time & compatibility.
    # Reset Dynamo ONCE before Stage A (NOT between variants!) so all warmed OptimizedModules stay
    # cached for counterbalanced Stage B without triggering mid-measurement recompilations!
    torch._dynamo.reset()
    active_variants: dict[str, tuple[Any, Any]] = {}
    variant_meta: dict[str, dict[str, Any]] = {}

    for vname, tgt_mode, drf_mode in variant_specs:
        torch.cuda.reset_peak_memory_stats()
        gb_before = int(sum(torch._dynamo.utils.counters.get("graph_break", {}).values()))
        ft_before = int(torch._dynamo.utils.counters.get("frames", {}).get("total", 0))
        fo_before = int(torch._dynamo.utils.counters.get("frames", {}).get("ok", 0))
        t_c0 = time.perf_counter()
        try:
            tgt_m = torch.compile(target_model, mode=tgt_mode, dynamic=True) if tgt_mode else target_model
            drf_m = torch.compile(draft_model, mode=drf_mode, dynamic=True) if drf_mode else draft_model
            for wi in warmup_indices:
                pw = prompts[wi]
                run_one_method(
                    "speclock_adacad_lm", target_model=tgt_m, draft_model=drf_m,
                    g_ids=pw["g_ids"], u_ids=pw["u_ids"], ctx_ids=pw["ctx_ids"],
                    pad_id=pad_id, eos_ids=eos_ids, max_new_tokens=24, draft_k=draft_k,
                )
            torch.cuda.synchronize()
            compile_s = round(time.perf_counter() - t_c0, 2)
            gb_total = int(sum(torch._dynamo.utils.counters.get("graph_break", {}).values())) - gb_before
            frames_total = int(torch._dynamo.utils.counters.get("frames", {}).get("total", 0)) - ft_before
            frames_ok = int(torch._dynamo.utils.counters.get("frames", {}).get("ok", 0)) - fo_before
            active_variants[vname] = (tgt_m, drf_m)
            variant_meta[vname] = {
                "variant": vname,
                "status": "ok",
                "compile_warmup_s": compile_s,
                "warmup_graph_breaks": gb_total,
                "warmup_frames_total": frames_total,
                "warmup_frames_ok": frames_ok,
            }
            print(f"  warmed {vname}: compile_s={compile_s}s, graph_breaks={gb_total}, frames={frames_ok}/{frames_total}", flush=True)
        except Exception as exc:
            variant_meta[vname] = {
                "variant": vname,
                "status": "oom" if isinstance(exc, torch.cuda.OutOfMemoryError) else "failed_or_incompatible",
                "compile_warmup_s": round(time.perf_counter() - t_c0, 2),
                "error_type": type(exc).__name__,
                "error_msg": str(exc)[:400],
            }
            print(f"  variant {vname} incompatible: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

    # Stage B: Counterbalanced interleaved measurement across all working variants (Latin-square shift!)
    ok_names = [v[0] for v in variant_specs if v[0] in active_variants]
    lats_by_v_q: dict[str, dict[str, list[int]]] = {vn: {r["id"]: [] for r in sub_rows} for vn in ok_names}
    tps_by_v_q: dict[str, dict[str, list[float]]] = {vn: {r["id"]: [] for r in sub_rows} for vn in ok_names}
    rep1_toks: dict[str, dict[str, list[int]]] = {vn: {} for vn in ok_names}
    peak_gb_by_v: dict[str, float] = {vn: 0.0 for vn in ok_names}

    n_v = len(ok_names)
    for rep in range(1, repeats + 1):
        for q_idx, (r, pr) in enumerate(zip(sub_rows, prompts)):
            shift = (q_idx + rep - 1) % n_v
            order = ok_names[shift:] + ok_names[:shift]
            for vn in order:
                tgt_m, drf_m = active_variants[vn]
                torch.cuda.reset_peak_memory_stats()
                res, tot_ns = run_one_method(
                    "speclock_adacad_lm", target_model=tgt_m, draft_model=drf_m,
                    g_ids=pr["g_ids"], u_ids=pr["u_ids"], ctx_ids=pr["ctx_ids"],
                    pad_id=pad_id, eos_ids=eos_ids, max_new_tokens=max_new_tokens, draft_k=draft_k,
                )
                pk = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
                if pk > peak_gb_by_v[vn]:
                    peak_gb_by_v[vn] = pk
                if rep == 1:
                    rep1_toks[vn][r["id"]] = list(res.token_ids)
                lats_by_v_q[vn][r["id"]].append(tot_ns)
                tps_by_v_q[vn][r["id"]].append(res.num_tokens / (tot_ns / 1e9))

    eager_q_med_ns = np.asarray([float(np.median(lats_by_v_q["eager_speclock_lm"][r["id"]])) for r in sub_rows])
    final_results: list[dict[str, Any]] = []
    for vname, _, _ in variant_specs:
        meta = dict(variant_meta[vname])
        if meta["status"] != "ok":
            final_results.append(meta)
            continue
        q_med_ns = np.asarray([float(np.median(lats_by_v_q[vname][r["id"]])) for r in sub_rows])
        q_med_tps = np.asarray([float(np.median(tps_by_v_q[vname][r["id"]])) for r in sub_rows])
        ratios = eager_q_med_ns / q_med_ns
        log_r = np.log(ratios)
        rng = np.random.default_rng(seed)
        bidx = rng.integers(0, len(ratios), size=(10000, len(ratios)))
        b_geo = np.exp(np.mean(log_r[bidx], axis=1))
        exact_hits = 0
        tok_agrees: list[float] = []
        for r in sub_rows:
            ag = token_exact_agreement(rep1_toks[vname][r["id"]], rep1_toks["eager_speclock_lm"][r["id"]])
            if ag["exact_seq_match"]:
                exact_hits += 1
            tok_agrees.append(float(ag["token_agreement_rate"]))
        meta.update(
            {
                "median_latency_ms": round(float(np.median(q_med_ns)) / 1e6, 3),
                "median_tps": round(float(np.median(q_med_tps)), 2),
                "geo_mean_speedup_vs_eager": round(float(np.exp(np.mean(log_r))), 4),
                "speedup_ci_low": round(float(np.quantile(b_geo, 0.025)), 4),
                "speedup_ci_high": round(float(np.quantile(b_geo, 0.975)), 4),
                "exact_seq_match_vs_eager": f"{exact_hits}/{len(sub_rows)}",
                "mean_token_agreement_vs_eager": round(float(np.mean(tok_agrees)), 4),
                "peak_allocated_gb": peak_gb_by_v[vname],
            }
        )
        final_results.append(meta)

    active_variants.clear()
    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "hardware": hw_metadata(hw_class, "torch.bfloat16", tf32=False),
        "n_queries": n_queries,
        "repeats": repeats,
        "counterbalanced_interleaved": True,
        "warmup_prompt_count": len(warmup_indices),
        "variants": final_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="SIGIR 2027 GPU Strengthening Suite.")
    parser.add_argument("--family", required=True, choices=["qwen3_8b", "llama3_8b"])
    parser.add_argument("--target", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--rankings-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--hw-class", default="h100_80gb")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--fp32-n", type=int, default=15)
    parser.add_argument("--compile-n", type=int, default=25)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    is_qwen3 = args.family == "qwen3_8b"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rankings_sha256 = sha256_file(args.rankings_json)
    rankings_80q = json.loads(args.rankings_json.read_text(encoding="utf-8"))
    validate_rankings_80q(rankings_80q)

    # Hardware & tokenizer preflight (fail-closed!)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU detected: {gpu_name} | hw_class={args.hw_class}", flush=True)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    tok = AutoTokenizer.from_pretrained(args.target)
    tok_draft = AutoTokenizer.from_pretrained(args.draft)
    if tok.get_vocab() != tok_draft.get_vocab():
        raise RuntimeError(
            f"Target ({args.target}) and draft ({args.draft}) vocabularies do NOT match!"
        )
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    if pad_id is None:
        raise RuntimeError("Could not resolve pad_token_id")

    print(f"Loading BF16 target={args.target} & draft={args.draft}...", flush=True)
    extra_bf = _from_pretrained_kwargs()
    target_bf16 = AutoModelForCausalLM.from_pretrained(
        args.target, dtype=torch.bfloat16, device_map="cuda:0", low_cpu_mem_usage=True, attn_implementation="sdpa", **extra_bf
    ).eval()
    draft_bf16 = AutoModelForCausalLM.from_pretrained(
        args.draft, dtype=torch.bfloat16, device_map="cuda:0", low_cpu_mem_usage=True, attn_implementation="sdpa", **extra_bf
    ).eval()
    eos_ids = resolve_eos_ids(tok, target_bf16)

    t0 = time.perf_counter()
    summary: dict[str, Any] = {
        "family": args.family,
        "target_model": args.target,
        "target_commit": getattr(target_bf16.config, "_commit_hash", None),
        "draft_model": args.draft,
        "draft_commit": getattr(draft_bf16.config, "_commit_hash", None),
        "rankings_sha256": rankings_sha256,
        "hw_class": args.hw_class,
        "gpu_name": gpu_name,
    }

    summary["exp1_global_rag_5repeat"] = run_exp1_global_rag_5repeat(
        family=args.family,
        hw_class=args.hw_class,
        target_model=target_bf16,
        draft_model=draft_bf16,
        tok=tok,
        pad_id=int(pad_id),
        eos_ids=eos_ids,
        is_qwen3=is_qwen3,
        rankings_80q=rankings_80q,
        rankings_sha256=rankings_sha256,
        out_dir=args.out_dir,
        repeats=args.repeats,
        seed=args.seed,
    )
    out_summary = args.out_dir / f"{args.family}_strengthening_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary["exp3_torch_compile_ablation"] = run_exp3_torch_compile_ablation(
        family=args.family,
        hw_class=args.hw_class,
        target_model=target_bf16,
        draft_model=draft_bf16,
        tok=tok,
        pad_id=int(pad_id),
        eos_ids=eos_ids,
        is_qwen3=is_qwen3,
        rankings_80q=rankings_80q,
        n_queries=args.compile_n,
        repeats=args.repeats,
        seed=args.seed,
    )
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    del target_bf16, draft_bf16
    gc.collect()
    torch.cuda.empty_cache()

    summary["exp2_fp32_8b_exactness"] = run_exp2_fp32_8b_exactness(
        family=args.family,
        hw_class=args.hw_class,
        target_id=args.target,
        draft_id=args.draft,
        tok=tok,
        pad_id=int(pad_id),
        is_qwen3=is_qwen3,
        rankings_80q=rankings_80q,
        n_queries=args.fp32_n,
    )
    summary["total_elapsed_s"] = round(time.perf_counter() - t0, 1)
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nALL GPU STRENGTHENING EXPERIMENTS DONE FOR {args.family} -> {out_summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
