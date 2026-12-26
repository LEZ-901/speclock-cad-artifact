"""Unified PyTorch/Transformers engine for SpecLock-CAD and all baselines.

All baselines (Standard, Standard+Spec, DoLa, Serial CAD/AdaCAD, Batched
CAD/AdaCAD, and SpecLock[CAD/AdaCAD]) execute on the exact same target model,
tokenizer, prompts, GPU kernels, and FP32 post-processing so speed and quality
comparisons are strictly apples-to-apples.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import inspect
import math
import time
from typing import Any, Literal, Sequence

from .cache_utils import (
    BranchGeometry,
    LockstepInvariantError,
    build_lockstep_prefill_tensors,
    build_lockstep_verify_tensors,
    crop_cache,
    get_cache_seq_len,
)
from .distributions import (
    ContrastiveConfig,
    apply_repetition_penalty_torch,
    compute_contrastive_probs_torch,
    compute_jsd_torch,
    residual_distribution_torch,
)
from .drafters import (
    DraftProposal,
    EvidenceSuffixDrafter,
    GroundedModelDrafter,
    HybridRAGDrafter,
    SharedDrafter,
)


@dataclass
class GenerationResult:
    """Output tokens plus full latency, faithfulness-weight, and lockstep telemetry."""

    method: str
    token_ids: list[int]
    num_tokens: int
    ttft_ms: float
    decode_ms: float
    total_ms: float
    tpot_ms: float
    tokens_per_sec: float
    draft_prefill_ms: float = 0.0
    draft_ms: float = 0.0
    verify_ms: float = 0.0
    ttft_ns: int = 0
    total_ns: int = 0
    draft_ns: int = 0
    verify_ns: int = 0
    macro_steps: int = 0
    drafted_tokens: int = 0
    accepted_tokens: int = 0
    mean_accept_len: float = 0.0
    acceptance_rate: float = 0.0
    pld_context_hits: int = 0
    pld_prompt_hits: int = 0
    draft_lm_steps: int = 0
    mean_alpha: float = 0.0
    terminated_on_eos: bool = False
    step_alphas: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sync_cuda(device: Any, sync: bool) -> None:
    if not sync:
        return
    import torch

    if getattr(device, "type", None) == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _model_device(model: Any) -> Any:
    try:
        return next(model.parameters()).device
    except Exception:
        return getattr(model, "device", None)


def _prefill_logits_kwarg(model: Any) -> dict[str, Any]:
    """Request only the last prefill logit when model.forward supports it (saves ~5 GiB in FP32)."""
    try:
        target = getattr(model, "_orig_mod", model)
        sig = inspect.signature(target.forward)
        if "logits_to_keep" in sig.parameters:
            return {"logits_to_keep": 1}
        if "num_logits_to_keep" in sig.parameters:
            return {"num_logits_to_keep": 1}
    except (TypeError, ValueError):
        pass
    return {}


def _validate_gen_params(
    *,
    temperature: float,
    repetition_penalty: float,
    draft_k: int | None = None,
) -> None:
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    if not math.isfinite(repetition_penalty) or repetition_penalty < 1.0:
        raise ValueError(
            f"repetition_penalty must be finite and >= 1.0, got {repetition_penalty}"
        )
    if draft_k is not None and (not isinstance(draft_k, int) or draft_k < 0):
        raise ValueError(f"draft_k must be a non-negative int, got {draft_k}")


def _validate_rng_for_device(rng: Any, device: Any) -> None:
    if rng is None:
        return
    import torch

    if not isinstance(rng, torch.Generator):
        raise TypeError(f"rng must be torch.Generator or None, got {type(rng)!r}")
    if device is not None and rng.device != torch.device(device):
        raise ValueError(
            f"torch.Generator device ({rng.device}) does not match tensor device ({device})"
        )


def _sample_or_argmax(
    probs: Any, *, do_sample: bool, rng: Any = None
) -> int:
    import torch

    if not do_sample:
        return int(torch.argmax(probs).item())
    _validate_rng_for_device(rng, probs.device)
    if rng is not None:
        return int(torch.multinomial(probs, num_samples=1, generator=rng).item())
    return int(torch.multinomial(probs, num_samples=1).item())


def _uniform_01(device: Any, rng: Any = None) -> float:
    import torch

    target_dev = torch.device(device) if device is not None else torch.device("cpu")
    _validate_rng_for_device(rng, target_dev)
    if rng is not None:
        return float(torch.rand((), device=target_dev, generator=rng).item())
    return float(torch.rand((), device=target_dev).item())


def _resolve_eos_set(eos_token_id: int | Sequence[int] | set[int] | None) -> set[int]:
    if eos_token_id is None:
        return set()
    if isinstance(eos_token_id, int):
        return {eos_token_id}
    return {int(x) for x in eos_token_id}


def _finalize_result(
    *,
    method: str,
    committed: list[int],
    t_start: float,
    t_first: float | None,
    t_end: float,
    draft_prefill_ms: float = 0.0,
    draft_ms: float = 0.0,
    verify_ms: float = 0.0,
    macro_steps: int = 0,
    drafted_tokens: int = 0,
    accepted_tokens: int = 0,
    pld_context_hits: int = 0,
    pld_prompt_hits: int = 0,
    draft_lm_steps: int = 0,
    step_alphas: list[float] | None = None,
    terminated_on_eos: bool = False,
) -> GenerationResult:
    n = len(committed)
    total_s = max(0.0, t_end - t_start)
    ttft_s = max(0.0, t_first - t_start) if t_first is not None else total_s
    decode_s = max(0.0, t_end - t_first) if t_first is not None else 0.0
    total_ms = total_s * 1000.0
    ttft_ms = ttft_s * 1000.0
    decode_ms = decode_s * 1000.0
    tpot_ms = decode_ms / max(1, n - 1) if n > 1 else 0.0
    tps = (n / total_s) if total_s > 0.0 else 0.0
    alphas = list(step_alphas or ())
    return GenerationResult(
        method=method,
        token_ids=list(committed),
        num_tokens=n,
        ttft_ms=round(ttft_ms, 3),
        decode_ms=round(decode_ms, 3),
        total_ms=round(total_ms, 3),
        tpot_ms=round(tpot_ms, 3),
        tokens_per_sec=round(tps, 2),
        draft_prefill_ms=round(draft_prefill_ms, 3),
        draft_ms=round(draft_ms, 3),
        verify_ms=round(verify_ms, 3),
        ttft_ns=int(round(ttft_s * 1e9)),
        total_ns=int(round(total_s * 1e9)),
        draft_ns=int(round(max(0.0, draft_ms) * 1e6)),
        verify_ns=int(round(max(0.0, verify_ms) * 1e6)),
        macro_steps=macro_steps,
        drafted_tokens=drafted_tokens,
        accepted_tokens=accepted_tokens,
        mean_accept_len=round(accepted_tokens / max(1, macro_steps), 4)
        if macro_steps > 0
        else 0.0,
        acceptance_rate=round(accepted_tokens / max(1, drafted_tokens), 4)
        if drafted_tokens > 0
        else 0.0,
        pld_context_hits=pld_context_hits,
        pld_prompt_hits=pld_prompt_hits,
        draft_lm_steps=draft_lm_steps,
        mean_alpha=round(sum(alphas) / max(1, len(alphas)), 5) if alphas else 0.0,
        terminated_on_eos=terminated_on_eos,
        step_alphas=alphas,
    )


# ---------------------------------------------------------------------------
# 1. Standard Single-Branch Grounded Baseline
# ---------------------------------------------------------------------------


def generate_standard(
    model: Any,
    grounded_ids: Sequence[int],
    *,
    max_new_tokens: int,
    eos_token_id: int | Sequence[int] | None = None,
    temperature: float = 1.0,
    do_sample: bool = False,
    repetition_penalty: float = 1.0,
    rng: Any = None,
    synchronize_gpu: bool = True,
) -> GenerationResult:
    """Single-branch standard grounded decoding."""
    import torch

    _validate_gen_params(temperature=temperature, repetition_penalty=repetition_penalty)
    eos_set = _resolve_eos_set(eos_token_id)
    device = _model_device(model)
    _validate_rng_for_device(rng, device)
    len_g = len(grounded_ids)
    if max_new_tokens <= 0:
        now = time.perf_counter()
        return _finalize_result(
            method="standard", committed=[], t_start=now, t_first=None, t_end=now
        )

    _sync_cuda(device, synchronize_gpu)
    t_start = time.perf_counter()

    seen: set[int] = set(int(x) for x in grounded_ids) if repetition_penalty != 1.0 else set()
    committed: list[int] = []
    terminated = False

    with torch.no_grad():
        inp = torch.tensor([list(grounded_ids)], dtype=torch.long, device=device)
        pos = torch.arange(len_g, dtype=torch.long, device=device).unsqueeze(0)
        mask = torch.ones((1, len_g), dtype=torch.long, device=device)
        out = model(
            input_ids=inp,
            attention_mask=mask,
            position_ids=pos,
            use_cache=True,
            return_dict=True,
            **_prefill_logits_kwarg(model),
        )
        kv = out.past_key_values
        logits = out.logits[0, -1, :].float() / temperature
        if repetition_penalty != 1.0:
            logits = apply_repetition_penalty_torch(logits, seen, repetition_penalty)
        probs = torch.softmax(logits, dim=-1)
        tok = _sample_or_argmax(probs, do_sample=do_sample, rng=rng)
        committed.append(tok)
        if repetition_penalty != 1.0:
            seen.add(tok)
        _sync_cuda(device, synchronize_gpu)
        t_first = time.perf_counter()

        if tok in eos_set:
            terminated = True

        for step in range(1, max_new_tokens):
            if terminated:
                break
            cur_len = len_g + step
            inp_step = torch.tensor([[committed[-1]]], dtype=torch.long, device=device)
            pos_step = torch.tensor([[cur_len - 1]], dtype=torch.long, device=device)
            mask_step = torch.ones((1, cur_len), dtype=torch.long, device=device)
            out = model(
                input_ids=inp_step,
                attention_mask=mask_step,
                position_ids=pos_step,
                past_key_values=kv,
                use_cache=True,
                return_dict=True,
            )
            kv = out.past_key_values
            logits = out.logits[0, -1, :].float() / temperature
            if repetition_penalty != 1.0:
                logits = apply_repetition_penalty_torch(logits, seen, repetition_penalty)
            probs = torch.softmax(logits, dim=-1)
            tok = _sample_or_argmax(probs, do_sample=do_sample, rng=rng)
            committed.append(tok)
            if repetition_penalty != 1.0:
                seen.add(tok)
            if tok in eos_set:
                terminated = True

    _sync_cuda(device, synchronize_gpu)
    t_end = time.perf_counter()
    return _finalize_result(
        method="standard",
        committed=committed,
        t_start=t_start,
        t_first=t_first,
        t_end=t_end,
        macro_steps=max(0, len(committed) - 1),
        terminated_on_eos=terminated,
    )


# ---------------------------------------------------------------------------
# 2. Standard Single-Branch Speculative Baseline (Same Drafter & K)
# ---------------------------------------------------------------------------


def generate_standard_speculative(
    model: Any,
    grounded_ids: Sequence[int],
    *,
    drafter: SharedDrafter,
    draft_k: int = 4,
    context_token_ids: Sequence[int] | None = None,
    max_new_tokens: int,
    eos_token_id: int | Sequence[int] | None = None,
    temperature: float = 1.0,
    do_sample: bool = False,
    repetition_penalty: float = 1.0,
    rng: Any = None,
    synchronize_gpu: bool = True,
) -> GenerationResult:
    """Single-branch speculative decoding baseline using the exact weak-invariant KV loop."""
    import torch

    _validate_gen_params(
        temperature=temperature, repetition_penalty=repetition_penalty, draft_k=draft_k
    )
    eos_set = _resolve_eos_set(eos_token_id)
    device = _model_device(model)
    _validate_rng_for_device(rng, device)
    len_g = len(grounded_ids)
    if max_new_tokens <= 0:
        now = time.perf_counter()
        return _finalize_result(
            method="standard_spec", committed=[], t_start=now, t_first=None, t_end=now
        )

    _sync_cuda(device, synchronize_gpu)
    t_start = time.perf_counter()

    seen: set[int] = set(int(x) for x in grounded_ids) if repetition_penalty != 1.0 else set()
    committed: list[int] = []
    terminated = False
    draft_prefill_ms = 0.0
    draft_ms = 0.0
    verify_ms = 0.0
    macro_steps = 0
    drafted_total = 0
    accepted_total = 0
    pld_ctx_hits = 0
    pld_prompt_hits = 0
    draft_lm_steps = 0

    with torch.no_grad():
        inp = torch.tensor([list(grounded_ids)], dtype=torch.long, device=device)
        pos = torch.arange(len_g, dtype=torch.long, device=device).unsqueeze(0)
        mask = torch.ones((1, len_g), dtype=torch.long, device=device)
        out = model(
            input_ids=inp,
            attention_mask=mask,
            position_ids=pos,
            use_cache=True,
            return_dict=True,
            **_prefill_logits_kwarg(model),
        )
        kv = out.past_key_values
        logits = out.logits[0, -1, :].float() / temperature
        if repetition_penalty != 1.0:
            logits = apply_repetition_penalty_torch(logits, seen, repetition_penalty)
        probs = torch.softmax(logits, dim=-1)
        y0 = _sample_or_argmax(probs, do_sample=do_sample, rng=rng)
        committed.append(y0)
        if repetition_penalty != 1.0:
            seen.add(y0)
        _sync_cuda(device, synchronize_gpu)
        t_first = time.perf_counter()

        if y0 in eos_set or len(committed) >= max_new_tokens:
            terminated = y0 in eos_set
        else:
            t_dp0 = time.perf_counter()
            drafter.reset(
                grounded_prompt_ids=grounded_ids,
                context_token_ids=context_token_ids,
                first_token=y0,
            )
            _sync_cuda(device, synchronize_gpu)
            draft_prefill_ms = (time.perf_counter() - t_dp0) * 1000.0

        while not terminated and len(committed) < max_new_tokens:
            t_cur = len(committed)
            k_eff = min(draft_k, max_new_tokens - t_cur)
            if get_cache_seq_len(kv) != len_g + t_cur - 1:
                raise LockstepInvariantError(
                    f"Standard+Spec KV mismatch: {get_cache_seq_len(kv)} != {len_g + t_cur - 1}"
                )

            t_d0 = time.perf_counter()
            proposal: DraftProposal = drafter.propose(
                committed, k_eff, seen_token_ids=seen if repetition_penalty != 1.0 else None
            )
            _sync_cuda(device, synchronize_gpu)
            draft_ms += (time.perf_counter() - t_d0) * 1000.0

            draft_tokens = proposal.tokens[:k_eff]
            draft_probs = proposal.probs[: len(draft_tokens)] if proposal.probs is not None else None
            k_prop = len(draft_tokens)
            if proposal.source == "context_pld":
                pld_ctx_hits += 1
            elif proposal.source == "prompt_pld":
                pld_prompt_hits += 1
            elif proposal.source == "draft_lm":
                draft_lm_steps += 1

            block = [committed[-1]] + draft_tokens
            block_len = len(block)

            t_v0 = time.perf_counter()
            inp_b = torch.tensor([block], dtype=torch.long, device=device)
            pos_b = torch.arange(
                len_g + t_cur - 1, len_g + t_cur - 1 + block_len, dtype=torch.long, device=device
            ).unsqueeze(0)
            mask_b = torch.ones((1, len_g + t_cur - 1 + block_len), dtype=torch.long, device=device)
            out = model(
                input_ids=inp_b,
                attention_mask=mask_b,
                position_ids=pos_b,
                past_key_values=kv,
                use_cache=True,
                return_dict=True,
            )
            kv = out.past_key_values
            _sync_cuda(device, synchronize_gpu)
            verify_ms += (time.perf_counter() - t_v0) * 1000.0

            macro_steps += 1
            drafted_total += k_prop
            m = 0
            newly_emitted: list[int] = []
            next_tok: int | None = None
            stopped_eos_in_draft = False

            for i in range(k_prop):
                l_i = out.logits[0, i, :].float() / temperature
                if repetition_penalty != 1.0:
                    l_i = apply_repetition_penalty_torch(l_i, seen, repetition_penalty)
                p_i = torch.softmax(l_i, dim=-1)
                cand = draft_tokens[i]

                if not do_sample:
                    accepted = cand == int(torch.argmax(p_i).item())
                else:
                    if draft_probs is None:
                        acc_prob = float(p_i[cand].item())
                    else:
                        q_val = float(draft_probs[i][cand].item())
                        acc_prob = 1.0 if q_val <= 0.0 else min(1.0, float(p_i[cand].item()) / q_val)
                    accepted = _uniform_01(device, rng) <= acc_prob

                if accepted:
                    m += 1
                    committed.append(cand)
                    newly_emitted.append(cand)
                    if repetition_penalty != 1.0:
                        seen.add(cand)
                    if cand in eos_set:
                        terminated = True
                        stopped_eos_in_draft = True
                        break
                else:
                    if not do_sample:
                        next_tok = int(torch.argmax(p_i).item())
                    else:
                        if draft_probs is None:
                            q_vec = torch.zeros_like(p_i)
                            q_vec[cand] = 1.0
                        else:
                            q_vec = draft_probs[i]
                        res = residual_distribution_torch(p_i, q_vec)
                        next_tok = _sample_or_argmax(res, do_sample=True, rng=rng)
                    committed.append(next_tok)
                    newly_emitted.append(next_tok)
                    if repetition_penalty != 1.0:
                        seen.add(next_tok)
                    if next_tok in eos_set:
                        terminated = True
                    break

            if not stopped_eos_in_draft and next_tok is None and len(committed) < max_new_tokens:
                # All k_prop drafts accepted (or k_prop == 0): emit bonus / normal token
                l_last = out.logits[0, k_prop, :].float() / temperature
                if repetition_penalty != 1.0:
                    l_last = apply_repetition_penalty_torch(l_last, seen, repetition_penalty)
                p_last = torch.softmax(l_last, dim=-1)
                next_tok = _sample_or_argmax(p_last, do_sample=do_sample, rng=rng)
                committed.append(next_tok)
                newly_emitted.append(next_tok)
                if repetition_penalty != 1.0:
                    seen.add(next_tok)
                if next_tok in eos_set:
                    terminated = True

            accepted_total += m

            # Atomic KV crop preserving weak invariant: len(KV) = L_g + len(committed) - 1
            if not terminated and len(committed) < max_new_tokens:
                target_kv_len = len_g + len(committed) - 1
                kv = crop_cache(kv, target_kv_len)
                drafter.commit_and_rewind(
                    accepted_count=m,
                    proposed_count=k_prop,
                    accepted_last_draft=draft_tokens[m - 1] if m > 0 else None,
                    next_token=next_tok,
                    new_committed_len=len(committed),
                    newly_committed=newly_emitted,
                )

    _sync_cuda(device, synchronize_gpu)
    t_end = time.perf_counter()
    return _finalize_result(
        method="standard_spec",
        committed=committed,
        t_start=t_start,
        t_first=t_first,
        t_end=t_end,
        draft_prefill_ms=draft_prefill_ms,
        draft_ms=draft_ms,
        verify_ms=verify_ms,
        macro_steps=macro_steps,
        drafted_tokens=drafted_total,
        accepted_tokens=accepted_total,
        pld_context_hits=pld_ctx_hits,
        pld_prompt_hits=pld_prompt_hits,
        draft_lm_steps=draft_lm_steps,
        terminated_on_eos=terminated,
    )


# ---------------------------------------------------------------------------
# 3. DoLa Baseline (Chuang et al., ICLR 2024 — Contrasting Mature vs Premature Layers)
# ---------------------------------------------------------------------------


def generate_dola(
    model: Any,
    grounded_ids: Sequence[int],
    *,
    max_new_tokens: int,
    eos_token_id: int | Sequence[int] | None = None,
    candidate_layers: Sequence[int] | None = None,
    plausibility_beta: float = 0.1,
    temperature: float = 1.0,
    do_sample: bool = False,
    repetition_penalty: float = 1.0,
    rng: Any = None,
    synchronize_gpu: bool = True,
) -> GenerationResult:
    """DoLa (ICLR 2024) single-branch layer-contrastive baseline (high-bucket layers)."""
    import torch

    _validate_gen_params(temperature=temperature, repetition_penalty=repetition_penalty)
    if plausibility_beta is not None and (
        not math.isfinite(plausibility_beta)
        or plausibility_beta < 0.0
        or plausibility_beta > 1.0
    ):
        raise ValueError(
            f"DoLa plausibility_beta must be in [0, 1] or None, got {plausibility_beta}"
        )
    eos_set = _resolve_eos_set(eos_token_id)
    device = _model_device(model)
    _validate_rng_for_device(rng, device)
    len_g = len(grounded_ids)
    if max_new_tokens <= 0:
        now = time.perf_counter()
        return _finalize_result(
            method="dola", committed=[], t_start=now, t_first=None, t_end=now
        )

    lm_head = model.get_output_embeddings()
    if lm_head is None:
        raise RuntimeError("Model has no get_output_embeddings() for DoLa projection")
    backbone = getattr(model, "model", None) or getattr(model, "transformer", None)
    final_norm = (
        getattr(backbone, "norm", None)
        or getattr(backbone, "final_layernorm", None)
        or getattr(backbone, "ln_f", None)
    )
    if final_norm is None:
        raise RuntimeError(
            "DoLa requires an identifiable final LayerNorm/RMSNorm on model.model.norm "
            "(refusing silent unnormalized hidden-state projection)"
        )

    def _dola_step_probs(out: Any, seen: set[int]) -> Any:
        hs = out.hidden_states  # tuple of (num_layers + 1) tensors [1, seq, hidden]
        num_layers = len(hs) - 1
        if candidate_layers is not None:
            cand_idx = [int(i) for i in candidate_layers if 0 < int(i) < num_layers]
            if not cand_idx:
                raise ValueError(
                    f"No valid DoLa candidate_layers in (0, {num_layers}): {candidate_layers!r}"
                )
        else:
            # High bucket: upper half even layers (Chuang et al., ICLR 2024)
            start = max(1, num_layers // 2)
            cand_idx = [i for i in range(start, num_layers, 2)]
            if not cand_idx:
                cand_idx = [max(1, num_layers - 1)]

        mature_logits = out.logits[0, -1, :].float() / temperature
        mature_logp = torch.log_softmax(mature_logits, dim=-1)

        best_jsd = -1.0
        best_prem_logp = None
        for layer_i in cand_idx:
            h_i = final_norm(hs[layer_i][0, -1, :])
            prem_logits = lm_head(h_i).float() / temperature
            prem_logp = torch.log_softmax(prem_logits, dim=-1)
            jsd_val = float(compute_jsd_torch(mature_logp, prem_logp, base="e").item())
            if jsd_val > best_jsd:
                best_jsd = jsd_val
                best_prem_logp = prem_logp

        assert best_prem_logp is not None
        scores = mature_logp - best_prem_logp
        if repetition_penalty != 1.0 and seen:
            scores = apply_repetition_penalty_torch(scores, seen, repetition_penalty)
        if plausibility_beta is not None and plausibility_beta > 0.0:
            floor = mature_logp.max() + math.log(plausibility_beta)
            scores = scores.masked_fill(mature_logp < floor, float("-inf"))
        return torch.softmax(scores, dim=-1)

    _sync_cuda(device, synchronize_gpu)
    t_start = time.perf_counter()
    seen: set[int] = set(int(x) for x in grounded_ids) if repetition_penalty != 1.0 else set()
    committed: list[int] = []
    terminated = False

    with torch.no_grad():
        inp = torch.tensor([list(grounded_ids)], dtype=torch.long, device=device)
        pos = torch.arange(len_g, dtype=torch.long, device=device).unsqueeze(0)
        mask = torch.ones((1, len_g), dtype=torch.long, device=device)
        out = model(
            input_ids=inp,
            attention_mask=mask,
            position_ids=pos,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
        )
        kv = out.past_key_values
        probs = _dola_step_probs(out, seen)
        tok = _sample_or_argmax(probs, do_sample=do_sample, rng=rng)
        committed.append(tok)
        if repetition_penalty != 1.0:
            seen.add(tok)
        _sync_cuda(device, synchronize_gpu)
        t_first = time.perf_counter()
        if tok in eos_set:
            terminated = True

        for step in range(1, max_new_tokens):
            if terminated:
                break
            cur_len = len_g + step
            out = model(
                input_ids=torch.tensor([[committed[-1]]], dtype=torch.long, device=device),
                attention_mask=torch.ones((1, cur_len), dtype=torch.long, device=device),
                position_ids=torch.tensor([[cur_len - 1]], dtype=torch.long, device=device),
                past_key_values=kv,
                use_cache=True,
                output_hidden_states=True,
                return_dict=True,
            )
            kv = out.past_key_values
            probs = _dola_step_probs(out, seen)
            tok = _sample_or_argmax(probs, do_sample=do_sample, rng=rng)
            committed.append(tok)
            if repetition_penalty != 1.0:
                seen.add(tok)
            if tok in eos_set:
                terminated = True

    _sync_cuda(device, synchronize_gpu)
    t_end = time.perf_counter()
    return _finalize_result(
        method="dola",
        committed=committed,
        t_start=t_start,
        t_first=t_first,
        t_end=t_end,
        macro_steps=max(0, len(committed) - 1),
        terminated_on_eos=terminated,
    )


# ---------------------------------------------------------------------------
# 4. Serial Dual-Branch Contrastive Reference (Ground Truth for Exactness)
# ---------------------------------------------------------------------------


def generate_serial_contrastive(
    model: Any,
    grounded_ids: Sequence[int],
    ungrounded_ids: Sequence[int],
    config: ContrastiveConfig,
    *,
    max_new_tokens: int,
    eos_token_id: int | Sequence[int] | None = None,
    do_sample: bool = False,
    rng: Any = None,
    synchronize_gpu: bool = True,
) -> GenerationResult:
    """Exact unbatched serial 2-branch contrastive decoding (CAD / AdaCAD reference)."""
    import torch

    eos_set = _resolve_eos_set(eos_token_id)
    device = _model_device(model)
    _validate_rng_for_device(rng, device)
    len_g = len(grounded_ids)
    len_u = len(ungrounded_ids)
    method = f"serial_{config.mode}"
    if max_new_tokens <= 0:
        now = time.perf_counter()
        return _finalize_result(
            method=method, committed=[], t_start=now, t_first=None, t_end=now
        )

    _sync_cuda(device, synchronize_gpu)
    t_start = time.perf_counter()

    seen: set[int] = (
        set(int(x) for x in grounded_ids) if config.repetition_penalty != 1.0 else set()
    )
    committed: list[int] = []
    alphas: list[float] = []
    terminated = False

    with torch.no_grad():
        out_g = model(
            input_ids=torch.tensor([list(grounded_ids)], dtype=torch.long, device=device),
            attention_mask=torch.ones((1, len_g), dtype=torch.long, device=device),
            position_ids=torch.arange(len_g, dtype=torch.long, device=device).unsqueeze(0),
            use_cache=True,
            return_dict=True,
            **_prefill_logits_kwarg(model),
        )
        out_u = model(
            input_ids=torch.tensor([list(ungrounded_ids)], dtype=torch.long, device=device),
            attention_mask=torch.ones((1, len_u), dtype=torch.long, device=device),
            position_ids=torch.arange(len_u, dtype=torch.long, device=device).unsqueeze(0),
            use_cache=True,
            return_dict=True,
            **_prefill_logits_kwarg(model),
        )
        kv_g = out_g.past_key_values
        kv_u = out_u.past_key_values

        probs, a0, _ = compute_contrastive_probs_torch(
            out_g.logits[0, -1, :],
            out_u.logits[0, -1, :],
            config,
            seen_token_ids=seen if config.repetition_penalty != 1.0 else None,
        )
        tok = _sample_or_argmax(probs, do_sample=do_sample, rng=rng)
        committed.append(tok)
        alphas.append(a0)
        if config.repetition_penalty != 1.0:
            seen.add(tok)
        _sync_cuda(device, synchronize_gpu)
        t_first = time.perf_counter()
        if tok in eos_set:
            terminated = True

        for step in range(1, max_new_tokens):
            if terminated:
                break
            prev = torch.tensor([[committed[-1]]], dtype=torch.long, device=device)
            out_g = model(
                input_ids=prev,
                attention_mask=torch.ones((1, len_g + step), dtype=torch.long, device=device),
                position_ids=torch.tensor([[len_g + step - 1]], dtype=torch.long, device=device),
                past_key_values=kv_g,
                use_cache=True,
                return_dict=True,
            )
            out_u = model(
                input_ids=prev,
                attention_mask=torch.ones((1, len_u + step), dtype=torch.long, device=device),
                position_ids=torch.tensor([[len_u + step - 1]], dtype=torch.long, device=device),
                past_key_values=kv_u,
                use_cache=True,
                return_dict=True,
            )
            kv_g = out_g.past_key_values
            kv_u = out_u.past_key_values

            probs, a_t, _ = compute_contrastive_probs_torch(
                out_g.logits[0, -1, :],
                out_u.logits[0, -1, :],
                config,
                seen_token_ids=seen if config.repetition_penalty != 1.0 else None,
            )
            tok = _sample_or_argmax(probs, do_sample=do_sample, rng=rng)
            committed.append(tok)
            alphas.append(a_t)
            if config.repetition_penalty != 1.0:
                seen.add(tok)
            if tok in eos_set:
                terminated = True

    _sync_cuda(device, synchronize_gpu)
    t_end = time.perf_counter()
    return _finalize_result(
        method=method,
        committed=committed,
        t_start=t_start,
        t_first=t_first,
        t_end=t_end,
        macro_steps=max(0, len(committed) - 1),
        step_alphas=alphas,
        terminated_on_eos=terminated,
    )


# ---------------------------------------------------------------------------
# 5. Batched Lockstep Contrastive Baseline (Primary Non-Speculative Baseline)
# ---------------------------------------------------------------------------


def generate_batched_contrastive(
    model: Any,
    grounded_ids: Sequence[int],
    ungrounded_ids: Sequence[int],
    config: ContrastiveConfig,
    *,
    pad_token_id: int = 0,
    max_new_tokens: int,
    eos_token_id: int | Sequence[int] | None = None,
    do_sample: bool = False,
    rng: Any = None,
    synchronize_gpu: bool = True,
) -> GenerationResult:
    """Lockstep batch=2 dual-branch contrastive decoding without speculation."""
    import torch

    eos_set = _resolve_eos_set(eos_token_id)
    device = _model_device(model)
    _validate_rng_for_device(rng, device)
    method = f"batched_{config.mode}"
    if max_new_tokens <= 0:
        now = time.perf_counter()
        return _finalize_result(
            method=method, committed=[], t_start=now, t_first=None, t_end=now
        )

    _sync_cuda(device, synchronize_gpu)
    t_start = time.perf_counter()

    seen: set[int] = (
        set(int(x) for x in grounded_ids) if config.repetition_penalty != 1.0 else set()
    )
    committed: list[int] = []
    alphas: list[float] = []
    terminated = False

    with torch.no_grad():
        inp_p, mask_p, pos_p, geom = build_lockstep_prefill_tensors(
            grounded_ids, ungrounded_ids, pad_token_id, device=device
        )
        out = model(
            input_ids=inp_p,
            attention_mask=mask_p,
            position_ids=pos_p,
            use_cache=True,
            return_dict=True,
            **_prefill_logits_kwarg(model),
        )
        kv = out.past_key_values
        probs, a0, _ = compute_contrastive_probs_torch(
            out.logits[0, -1, :],
            out.logits[1, -1, :],
            config,
            seen_token_ids=seen if config.repetition_penalty != 1.0 else None,
        )
        tok = _sample_or_argmax(probs, do_sample=do_sample, rng=rng)
        committed.append(tok)
        alphas.append(a0)
        if config.repetition_penalty != 1.0:
            seen.add(tok)
        _sync_cuda(device, synchronize_gpu)
        t_first = time.perf_counter()
        if tok in eos_set:
            terminated = True

        while not terminated and len(committed) < max_new_tokens:
            t_cur = len(committed)
            if get_cache_seq_len(kv) != geom.expected_padded_kv_len(t_cur):
                raise LockstepInvariantError("Batched lockstep KV length drift")
            inp_s, mask_s, pos_s = build_lockstep_verify_tensors(
                [committed[-1]], geom, t_cur, device=device
            )
            out = model(
                input_ids=inp_s,
                attention_mask=mask_s,
                position_ids=pos_s,
                past_key_values=kv,
                use_cache=True,
                return_dict=True,
            )
            kv = out.past_key_values
            probs, a_t, _ = compute_contrastive_probs_torch(
                out.logits[0, 0, :],
                out.logits[1, 0, :],
                config,
                seen_token_ids=seen if config.repetition_penalty != 1.0 else None,
            )
            tok = _sample_or_argmax(probs, do_sample=do_sample, rng=rng)
            committed.append(tok)
            alphas.append(a_t)
            if config.repetition_penalty != 1.0:
                seen.add(tok)
            if tok in eos_set:
                terminated = True

    _sync_cuda(device, synchronize_gpu)
    t_end = time.perf_counter()
    return _finalize_result(
        method=method,
        committed=committed,
        t_start=t_start,
        t_first=t_first,
        t_end=t_end,
        macro_steps=max(0, len(committed) - 1),
        step_alphas=alphas,
        terminated_on_eos=terminated,
    )


# ---------------------------------------------------------------------------
# 6. SpecLock-CAD / SpecLock-AdaCAD (Ours — Exact Lockstep Speculative Engine)
# ---------------------------------------------------------------------------


def generate_speclock_contrastive(
    model: Any,
    grounded_ids: Sequence[int],
    ungrounded_ids: Sequence[int],
    config: ContrastiveConfig,
    *,
    drafter: SharedDrafter,
    draft_k: int = 4,
    context_token_ids: Sequence[int] | None = None,
    pad_token_id: int = 0,
    max_new_tokens: int,
    eos_token_id: int | Sequence[int] | None = None,
    do_sample: bool = False,
    rng: Any = None,
    synchronize_gpu: bool = True,
    method_label: str | None = None,
) -> GenerationResult:
    """SpecLock-CAD: Exact Lockstep Speculative Dual-Branch Contrastive Decoding.

    Preserves the Delayed-Materialization Weak Invariant I_weak(t):
      * Committed prefix is y_{0:t} (length t >= 1)
      * Dual-branch KV cache has padded length M + t - 1 (logical lengths
        L_g + t - 1 and L_u + t - 1) covering prompts + y_{0:t-1}
      * Single unmaterialized token is pending_token = y_{t-1}
      * Each macro-step feeds [y_{t-1}, draft_1..draft_{K_eff}] in ONE batch=2
        forward, runs coupled exact verification with sequential history update
        and immediate EOS stop, and atomically crops BOTH branches' KV cache to
        M + t + m = M + t' - 1 with ZERO extra forward passes.
    """
    import torch

    _validate_gen_params(
        temperature=config.temperature,
        repetition_penalty=config.repetition_penalty,
        draft_k=draft_k,
    )
    eos_set = _resolve_eos_set(eos_token_id)
    device = _model_device(model)
    _validate_rng_for_device(rng, device)
    method = method_label or f"speclock_{config.mode}"
    if max_new_tokens <= 0:
        now = time.perf_counter()
        return _finalize_result(
            method=method, committed=[], t_start=now, t_first=None, t_end=now
        )

    _sync_cuda(device, synchronize_gpu)
    t_start = time.perf_counter()

    seen: set[int] = (
        set(int(x) for x in grounded_ids) if config.repetition_penalty != 1.0 else set()
    )
    committed: list[int] = []
    alphas: list[float] = []
    terminated = False

    draft_prefill_ms = 0.0
    draft_ms = 0.0
    verify_ms = 0.0
    macro_steps = 0
    drafted_total = 0
    accepted_total = 0
    pld_ctx_hits = 0
    pld_prompt_hits = 0
    draft_lm_steps = 0

    with torch.no_grad():
        # Step 0: Lockstep batch=2 prefill -> emit y_0, establishing I_weak(1).
        inp_p, mask_p, pos_p, geom = build_lockstep_prefill_tensors(
            grounded_ids, ungrounded_ids, pad_token_id, device=device
        )
        out = model(
            input_ids=inp_p,
            attention_mask=mask_p,
            position_ids=pos_p,
            use_cache=True,
            return_dict=True,
            **_prefill_logits_kwarg(model),
        )
        kv = out.past_key_values
        probs, a0, _ = compute_contrastive_probs_torch(
            out.logits[0, -1, :],
            out.logits[1, -1, :],
            config,
            seen_token_ids=seen if config.repetition_penalty != 1.0 else None,
        )
        y0 = _sample_or_argmax(probs, do_sample=do_sample, rng=rng)
        committed.append(y0)
        alphas.append(a0)
        if config.repetition_penalty != 1.0:
            seen.add(y0)
        _sync_cuda(device, synchronize_gpu)
        t_first = time.perf_counter()

        if y0 in eos_set or len(committed) >= max_new_tokens:
            terminated = y0 in eos_set
        else:
            t_dp0 = time.perf_counter()
            drafter.reset(
                grounded_prompt_ids=grounded_ids,
                context_token_ids=context_token_ids,
                first_token=y0,
            )
            _sync_cuda(device, synchronize_gpu)
            draft_prefill_ms = (time.perf_counter() - t_dp0) * 1000.0

        while not terminated and len(committed) < max_new_tokens:
            t_cur = len(committed)
            expected_kv = geom.expected_padded_kv_len(t_cur)
            actual_kv = get_cache_seq_len(kv)
            if actual_kv != expected_kv:
                raise LockstepInvariantError(
                    f"Pre-step lockstep KV invariant violated: actual={actual_kv} != expected={expected_kv}"
                )

            k_eff = min(draft_k, max_new_tokens - t_cur)

            # 1. Single shared draft proposal
            t_d0 = time.perf_counter()
            proposal: DraftProposal = drafter.propose(
                committed, k_eff, seen_token_ids=seen if config.repetition_penalty != 1.0 else None
            )
            _sync_cuda(device, synchronize_gpu)
            draft_ms += (time.perf_counter() - t_d0) * 1000.0

            draft_tokens = proposal.tokens[:k_eff]
            draft_probs = (
                proposal.probs[: len(draft_tokens)]
                if proposal.probs is not None
                else None
            )
            k_prop = len(draft_tokens)

            if proposal.source == "context_pld":
                pld_ctx_hits += 1
            elif proposal.source == "prompt_pld":
                pld_prompt_hits += 1
            elif proposal.source == "draft_lm":
                draft_lm_steps += 1

            # 2. Single lockstep batch=2 parallel verification forward
            block = [committed[-1]] + draft_tokens
            inp_v, mask_v, pos_v = build_lockstep_verify_tensors(
                block, geom, t_cur, device=device
            )

            t_v0 = time.perf_counter()
            out = model(
                input_ids=inp_v,
                attention_mask=mask_v,
                position_ids=pos_v,
                past_key_values=kv,
                use_cache=True,
                return_dict=True,
            )
            kv = out.past_key_values
            _sync_cuda(device, synchronize_gpu)
            verify_ms += (time.perf_counter() - t_v0) * 1000.0

            macro_steps += 1
            drafted_total += k_prop

            # 3. Coupled sequential verification with exact history updates & EOS guard
            m = 0
            newly_emitted: list[int] = []
            next_tok: int | None = None
            stopped_eos_in_draft = False

            for i in range(k_prop):
                p_i, a_i, _ = compute_contrastive_probs_torch(
                    out.logits[0, i, :],
                    out.logits[1, i, :],
                    config,
                    seen_token_ids=seen if config.repetition_penalty != 1.0 else None,
                )
                cand = draft_tokens[i]

                if not do_sample:
                    accepted = cand == int(torch.argmax(p_i).item())
                else:
                    if draft_probs is None:
                        acc_prob = float(p_i[cand].item())
                    else:
                        q_val = float(draft_probs[i][cand].item())
                        acc_prob = (
                            1.0
                            if q_val <= 0.0
                            else min(1.0, float(p_i[cand].item()) / q_val)
                        )
                    accepted = _uniform_01(device, rng) <= acc_prob

                if accepted:
                    m += 1
                    committed.append(cand)
                    newly_emitted.append(cand)
                    alphas.append(a_i)
                    if config.repetition_penalty != 1.0:
                        seen.add(cand)
                    if cand in eos_set:
                        terminated = True
                        stopped_eos_in_draft = True
                        break
                else:
                    if not do_sample:
                        next_tok = int(torch.argmax(p_i).item())
                    else:
                        if draft_probs is None:
                            q_vec = torch.zeros_like(p_i)
                            q_vec[cand] = 1.0
                        else:
                            q_vec = draft_probs[i]
                        res = residual_distribution_torch(p_i, q_vec)
                        next_tok = _sample_or_argmax(res, do_sample=True, rng=rng)
                    committed.append(next_tok)
                    newly_emitted.append(next_tok)
                    alphas.append(a_i)
                    if config.repetition_penalty != 1.0:
                        seen.add(next_tok)
                    if next_tok in eos_set:
                        terminated = True
                    break

            # Bonus (if all k_prop accepted) or normal 1-step token (if k_prop == 0)
            if (
                not stopped_eos_in_draft
                and next_tok is None
                and len(committed) < max_new_tokens
            ):
                p_last, a_last, _ = compute_contrastive_probs_torch(
                    out.logits[0, k_prop, :],
                    out.logits[1, k_prop, :],
                    config,
                    seen_token_ids=seen if config.repetition_penalty != 1.0 else None,
                )
                next_tok = _sample_or_argmax(p_last, do_sample=do_sample, rng=rng)
                committed.append(next_tok)
                newly_emitted.append(next_tok)
                alphas.append(a_last)
                if config.repetition_penalty != 1.0:
                    seen.add(next_tok)
                if next_tok in eos_set:
                    terminated = True

            accepted_total += m

            # 4. Atomic dual-branch KV crop restoring I_weak(t') with ZERO extra forward!
            if not terminated and len(committed) < max_new_tokens:
                new_t = len(committed)
                target_padded_kv = geom.expected_padded_kv_len(new_t)
                kv = crop_cache(kv, target_padded_kv)
                drafter.commit_and_rewind(
                    accepted_count=m,
                    proposed_count=k_prop,
                    accepted_last_draft=draft_tokens[m - 1] if m > 0 else None,
                    next_token=next_tok,
                    new_committed_len=new_t,
                    newly_committed=newly_emitted,
                )

    _sync_cuda(device, synchronize_gpu)
    t_end = time.perf_counter()
    return _finalize_result(
        method=method,
        committed=committed,
        t_start=t_start,
        t_first=t_first,
        t_end=t_end,
        draft_prefill_ms=draft_prefill_ms,
        draft_ms=draft_ms,
        verify_ms=verify_ms,
        macro_steps=macro_steps,
        drafted_tokens=drafted_total,
        accepted_tokens=accepted_total,
        pld_context_hits=pld_ctx_hits,
        pld_prompt_hits=pld_prompt_hits,
        draft_lm_steps=draft_lm_steps,
        step_alphas=alphas,
        terminated_on_eos=terminated,
    )


# ---------------------------------------------------------------------------
# 7. Motivating Failure Analysis: Uncoupled Speculative Branch Divergence (m_g != m_u)
# ---------------------------------------------------------------------------


def analyze_uncoupled_speculative_divergence(
    model: Any,
    grounded_ids: Sequence[int],
    ungrounded_ids: Sequence[int],
    config: ContrastiveConfig,
    *,
    drafter: SharedDrafter,
    draft_k: int = 4,
    context_token_ids: Sequence[int] | None = None,
    pad_token_id: int = 0,
    max_new_tokens: int = 32,
    eos_token_id: int | Sequence[int] | None = None,
) -> dict[str, Any]:
    """Empirical failure analysis (NOT a generation baseline): measures how often
    independent per-branch speculative verification accepts different prefix
    lengths (m_g != m_u) on the exact same draft sequence y_hat_{1:K} along
    an exact coupled contrastive trajectory.
    """
    import torch

    eos_set = _resolve_eos_set(eos_token_id)
    device = _model_device(model)
    _validate_gen_params(
        temperature=config.temperature,
        repetition_penalty=config.repetition_penalty,
        draft_k=draft_k,
    )
    total_macro_steps = 0
    divergent_steps = 0
    abs_diffs: list[int] = []
    mg_list: list[int] = []
    mu_list: list[int] = []
    mc_list: list[int] = []
    first_divergence_step: int | None = None
    seen: set[int] = (
        set(int(x) for x in grounded_ids) if config.repetition_penalty != 1.0 else set()
    )

    with torch.no_grad():
        inp_p, mask_p, pos_p, geom = build_lockstep_prefill_tensors(
            grounded_ids, ungrounded_ids, pad_token_id, device=device
        )
        out = model(
            input_ids=inp_p,
            attention_mask=mask_p,
            position_ids=pos_p,
            use_cache=True,
            return_dict=True,
            **_prefill_logits_kwarg(model),
        )
        kv = out.past_key_values
        probs, _, _ = compute_contrastive_probs_torch(
            out.logits[0, -1, :],
            out.logits[1, -1, :],
            config,
            seen_token_ids=seen if config.repetition_penalty != 1.0 else None,
        )
        y0 = int(torch.argmax(probs).item())
        committed = [y0]
        if config.repetition_penalty != 1.0:
            seen.add(y0)
        if y0 in eos_set or max_new_tokens <= 1:
            return {
                "macro_steps": 0,
                "divergent_steps": 0,
                "divergence_rate": 0.0,
                "any_divergence": False,
                "mean_abs_diff": 0.0,
                "first_divergence_step": None,
            }

        drafter.reset(
            grounded_prompt_ids=grounded_ids,
            context_token_ids=context_token_ids,
            first_token=y0,
        )
        terminated = False

        while not terminated and len(committed) < max_new_tokens:
            t_cur = len(committed)
            k_eff = min(draft_k, max_new_tokens - t_cur)
            proposal = drafter.propose(
                committed, k_eff, seen_token_ids=seen if config.repetition_penalty != 1.0 else None
            )
            draft_tokens = proposal.tokens[:k_eff]
            k_prop = len(draft_tokens)

            block = [committed[-1]] + draft_tokens
            inp_v, mask_v, pos_v = build_lockstep_verify_tensors(
                block, geom, t_cur, device=device
            )
            out = model(
                input_ids=inp_v,
                attention_mask=mask_v,
                position_ids=pos_v,
                past_key_values=kv,
                use_cache=True,
                return_dict=True,
            )
            kv = out.past_key_values

            if k_prop > 0:
                total_macro_steps += 1
                mg = 0
                seen_g = set(seen)
                for i in range(k_prop):
                    lg_i = out.logits[0, i, :].float() / config.temperature
                    if config.repetition_penalty != 1.0:
                        lg_i = apply_repetition_penalty_torch(lg_i, seen_g, config.repetition_penalty)
                    if draft_tokens[i] == int(torch.argmax(lg_i).item()):
                        mg += 1
                        if config.repetition_penalty != 1.0:
                            seen_g.add(draft_tokens[i])
                        if draft_tokens[i] in eos_set:
                            break
                    else:
                        break
                mu = 0
                seen_u = set(seen)
                for i in range(k_prop):
                    lu_i = out.logits[1, i, :].float() / config.temperature
                    if config.repetition_penalty != 1.0:
                        lu_i = apply_repetition_penalty_torch(lu_i, seen_u, config.repetition_penalty)
                    if draft_tokens[i] == int(torch.argmax(lu_i).item()):
                        mu += 1
                        if config.repetition_penalty != 1.0:
                            seen_u.add(draft_tokens[i])
                        if draft_tokens[i] in eos_set:
                            break
                    else:
                        break
                mg_list.append(mg)
                mu_list.append(mu)
                if mg != mu:
                    divergent_steps += 1
                    if first_divergence_step is None:
                        first_divergence_step = total_macro_steps
                abs_diffs.append(abs(mg - mu))

            m = 0
            newly: list[int] = []
            next_tok: int | None = None
            stopped_eos = False
            for i in range(k_prop):
                p_i, _, _ = compute_contrastive_probs_torch(
                    out.logits[0, i, :],
                    out.logits[1, i, :],
                    config,
                    seen_token_ids=seen if config.repetition_penalty != 1.0 else None,
                )
                arg = int(torch.argmax(p_i).item())
                if draft_tokens[i] == arg:
                    m += 1
                    committed.append(arg)
                    newly.append(arg)
                    if config.repetition_penalty != 1.0:
                        seen.add(arg)
                    if arg in eos_set:
                        terminated = True
                        stopped_eos = True
                        break
                else:
                    next_tok = arg
                    committed.append(next_tok)
                    newly.append(next_tok)
                    if config.repetition_penalty != 1.0:
                        seen.add(next_tok)
                    if next_tok in eos_set:
                        terminated = True
                    break
            if k_prop > 0:
                mc_list.append(m)
            if not stopped_eos and next_tok is None and len(committed) < max_new_tokens:
                p_last, _, _ = compute_contrastive_probs_torch(
                    out.logits[0, k_prop, :],
                    out.logits[1, k_prop, :],
                    config,
                    seen_token_ids=seen if config.repetition_penalty != 1.0 else None,
                )
                next_tok = int(torch.argmax(p_last).item())
                committed.append(next_tok)
                newly.append(next_tok)
                if config.repetition_penalty != 1.0:
                    seen.add(next_tok)
                if next_tok in eos_set:
                    terminated = True
            if not terminated and len(committed) < max_new_tokens:
                kv = crop_cache(kv, geom.expected_padded_kv_len(len(committed)))
                drafter.commit_and_rewind(
                    accepted_count=m,
                    proposed_count=k_prop,
                    accepted_last_draft=draft_tokens[m - 1] if m > 0 else None,
                    next_token=next_tok,
                    new_committed_len=len(committed),
                    newly_committed=newly,
                )

    return {
        "macro_steps": total_macro_steps,
        "divergent_steps": divergent_steps,
        "divergence_rate": round(divergent_steps / max(1, total_macro_steps), 4),
        "any_divergence": divergent_steps > 0,
        "mean_abs_diff": round(sum(abs_diffs) / max(1, len(abs_diffs)), 4),
        "mean_mg": round(sum(mg_list) / max(1, len(mg_list)), 4),
        "mean_mu": round(sum(mu_list) / max(1, len(mu_list)), 4),
        "mean_mc": round(sum(mc_list) / max(1, len(mc_list)), 4),
        "first_divergence_step": first_divergence_step,
    }
