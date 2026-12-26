"""Exact FP32/FP64 coupled contrastive target distributions (NumPy + PyTorch).

Implements unified single-temperature logit-space contrastive decoding matching:
  * Standard grounded decoding (alpha_t = 0)
  * Static Context-Aware Decoding (CAD; Shi et al., NAACL 2024)
  * Adaptive Context-Aware Decoding (AdaCAD; Wang et al., NAACL 2025)

Design invariants enforced here:
  1. Single temperature scaling: z_g = l_g / T, z_u = l_u / T, then softmax(s_t)
     with NO second division by T.
  2. Continuous zero-contrast identity (Theorem 2a): when alpha_t = 0 and
     repetition_penalty = 1.0 (with plausibility_beta = None), P_target == p_g
     identically and lim_{alpha -> 0+} P_alpha = p_g with zero discontinuity.
  3. Numerically stable log-domain JSD (logaddexp + zero-mass guard; zero NaNs).
  4. Explicit sign-aware repetition penalty applied BEFORE any optional
     plausibility mask so support containment holds unconditionally.
  5. Exact coupled rejection sampling residual p_res = norm([P - q]_+).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Literal, Sequence

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover - CPU NumPy-only environments
    torch = None  # type: ignore[assignment]


ContrastiveMode = Literal["standard", "cad", "adacad"]
JsdBase = Literal["e", "2"]


@dataclass(frozen=True)
class ContrastiveConfig:
    """Configuration for exact coupled target distribution P_target."""

    mode: ContrastiveMode = "adacad"
    alpha: float = 0.5
    temperature: float = 1.0
    repetition_penalty: float = 1.0
    plausibility_beta: float | None = None
    jsd_base: JsdBase = "e"
    adacad_alpha_floor: float = 0.0
    adacad_alpha_cap: float | None = None

    def __post_init__(self) -> None:
        if self.mode not in ("standard", "cad", "adacad"):
            raise ValueError(f"Unsupported contrastive mode: {self.mode!r}")
        if not math.isfinite(self.alpha) or self.alpha < 0.0:
            raise ValueError(f"alpha must be finite and >= 0, got {self.alpha}")
        if not math.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError(
                f"temperature must be finite and > 0, got {self.temperature}"
            )
        if not math.isfinite(self.repetition_penalty) or self.repetition_penalty < 1.0:
            raise ValueError(
                f"repetition_penalty must be finite and >= 1.0, got {self.repetition_penalty}"
            )
        if self.plausibility_beta is not None:
            if not math.isfinite(self.plausibility_beta) or not (
                0.0 < self.plausibility_beta <= 1.0
            ):
                raise ValueError(
                    f"plausibility_beta must be in (0, 1], got {self.plausibility_beta}"
                )
        if self.jsd_base not in ("e", "2"):
            raise ValueError(f"jsd_base must be 'e' or '2', got {self.jsd_base!r}")
        if not math.isfinite(self.adacad_alpha_floor) or self.adacad_alpha_floor < 0.0:
            raise ValueError("adacad_alpha_floor must be finite and >= 0")
        if self.adacad_alpha_cap is not None and (
            not math.isfinite(self.adacad_alpha_cap)
            or self.adacad_alpha_cap < self.adacad_alpha_floor
        ):
            raise ValueError("adacad_alpha_cap must be >= adacad_alpha_floor")


# ---------------------------------------------------------------------------
# NumPy exact FP64/FP32 reference implementation (used in local tests & audit)
# ---------------------------------------------------------------------------


def _log_softmax_np(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    m = np.max(x64, axis=-1, keepdims=True)
    shifted = x64 - m
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def _softmax_np(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    m = np.max(x64, axis=-1, keepdims=True)
    # Guard all -inf rows cleanly
    if not np.all(np.isfinite(m)):
        raise ValueError("All logits are non-finite")
    ex = np.exp(x64 - m)
    s = np.sum(ex, axis=-1, keepdims=True)
    return ex / s


def compute_jsd_np(
    log_p: np.ndarray, log_q: np.ndarray, *, base: JsdBase = "e"
) -> float:
    """Numerically stable log-domain Jensen-Shannon Divergence in FP64."""
    lp = np.asarray(log_p, dtype=np.float64)
    lq = np.asarray(log_q, dtype=np.float64)
    if lp.shape != lq.shape or lp.ndim != 1:
        raise ValueError("log_p and log_q must be 1D arrays of equal shape")
    ln2 = math.log(2.0)
    log_m = np.logaddexp(lp, lq) - ln2
    p = np.exp(lp)
    q = np.exp(lq)
    # Zero-mass guard: 0 * log(0 / m) := 0
    kl_p = float(np.sum(np.where(p > 0.0, p * (lp - log_m), 0.0)))
    kl_q = float(np.sum(np.where(q > 0.0, q * (lq - log_m), 0.0)))
    jsd = 0.5 * (kl_p + kl_q)
    jsd = min(max(jsd, 0.0), ln2)
    if base == "2":
        jsd = min(max(jsd / ln2, 0.0), 1.0)
    return float(jsd)


def apply_repetition_penalty_np(
    scores: np.ndarray,
    seen_token_ids: Iterable[int] | None,
    penalty: float,
) -> np.ndarray:
    """Explicit sign-aware repetition penalty (positive /= rho, negative *= rho, 0 -> 0)."""
    if penalty == 1.0 or seen_token_ids is None:
        return np.array(scores, dtype=np.float64, copy=True)
    out = np.array(scores, dtype=np.float64, copy=True)
    vocab = out.shape[-1]
    seen = {int(t) for t in seen_token_ids if 0 <= int(t) < vocab}
    if not seen:
        return out
    idx = np.fromiter(seen, dtype=np.int64)
    vals = out[idx]
    out[idx] = np.where(vals < 0.0, vals * penalty, np.where(vals > 0.0, vals / penalty, 0.0))
    return out


def compute_contrastive_probs_np(
    grounded_logits: np.ndarray,
    ungrounded_logits: np.ndarray,
    config: ContrastiveConfig,
    *,
    seen_token_ids: Iterable[int] | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Return (probs, alpha_t, scores) in FP64 with exact single-temp semantics."""
    lg = np.asarray(grounded_logits, dtype=np.float64)
    lu = np.asarray(ungrounded_logits, dtype=np.float64)
    if lg.shape != lu.shape or lg.ndim != 1:
        raise ValueError("grounded_logits and ungrounded_logits must be 1D with equal shape")
    if not (np.all(np.isfinite(lg)) and np.all(np.isfinite(lu))):
        raise ValueError("Non-finite logits passed to compute_contrastive_probs_np")

    # Single temperature scaling applied ONCE.
    zg = lg / config.temperature
    zu = lu / config.temperature
    log_pg = _log_softmax_np(zg)
    log_pu = _log_softmax_np(zu)

    if config.mode == "standard":
        alpha_t = 0.0
    elif config.mode == "cad":
        alpha_t = float(config.alpha)
    else:  # adacad
        alpha_t = compute_jsd_np(log_pg, log_pu, base=config.jsd_base)
        alpha_t = max(alpha_t, config.adacad_alpha_floor)
        if config.adacad_alpha_cap is not None:
            alpha_t = min(alpha_t, config.adacad_alpha_cap)

    # Exact logit-space contrast (additive log-partition constants cancel in softmax).
    scores = log_pg + alpha_t * (log_pg - log_pu)

    # Repetition penalty applied strictly BEFORE optional plausibility mask.
    if config.repetition_penalty != 1.0 and seen_token_ids is not None:
        scores = apply_repetition_penalty_np(
            scores, seen_token_ids, config.repetition_penalty
        )

    # Optional plausibility mask applied STRICTLY LAST so support containment holds.
    if config.plausibility_beta is not None:
        floor = float(np.max(log_pg)) + math.log(config.plausibility_beta)
        plausible = log_pg >= floor
        scores = np.where(plausible, scores, -np.inf)

    probs = _softmax_np(scores)
    return probs, float(alpha_t), scores


def residual_distribution_np(
    p_target: np.ndarray, q_draft: np.ndarray, *, eps: float = 1e-12
) -> np.ndarray:
    """Exact speculative rejection residual norm([P - q]_+) with numerical guard."""
    p = np.asarray(p_target, dtype=np.float64)
    q = np.asarray(q_draft, dtype=np.float64)
    if p.shape != q.shape or p.ndim != 1:
        raise ValueError("p_target and q_draft must be 1D arrays of equal shape")
    diff = np.maximum(0.0, p - q)
    denom = float(np.sum(diff))
    if denom <= eps or not math.isfinite(denom):
        s = float(np.sum(p))
        return p / s if s > 0.0 else np.full_like(p, 1.0 / p.shape[0])
    return diff / denom


# ---------------------------------------------------------------------------
# PyTorch FP32 exact GPU/CPU implementation (mirrors NumPy math 1-to-1)
# ---------------------------------------------------------------------------


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for torch distribution ops")


def compute_jsd_torch(
    log_p: "torch.Tensor", log_q: "torch.Tensor", *, base: JsdBase = "e"
) -> "torch.Tensor":
    """Numerically stable log-domain JSD in FP32 (supports 1D or batched [..., V])."""
    _require_torch()
    lp = log_p.float()
    lq = log_q.float()
    ln2 = math.log(2.0)
    log_m = torch.logaddexp(lp, lq) - ln2
    p = torch.exp(lp)
    q = torch.exp(lq)
    zero = torch.zeros_like(p)
    kl_p = torch.where(p > 0.0, p * (lp - log_m), zero).sum(dim=-1)
    kl_q = torch.where(q > 0.0, q * (lq - log_m), zero).sum(dim=-1)
    jsd = (0.5 * (kl_p + kl_q)).clamp(0.0, ln2)
    if base == "2":
        jsd = (jsd / ln2).clamp(0.0, 1.0)
    return jsd


def apply_repetition_penalty_torch(
    scores: "torch.Tensor",
    seen_token_ids: Sequence[int] | set[int] | None,
    penalty: float,
) -> "torch.Tensor":
    """Sign-aware repetition penalty on 1D FP32 score tensor."""
    _require_torch()
    if penalty == 1.0 or not seen_token_ids:
        return scores
    out = scores.clone()
    vocab = int(out.shape[-1])
    valid = [int(t) for t in set(seen_token_ids) if 0 <= int(t) < vocab]
    if not valid:
        return out
    idx = torch.tensor(valid, dtype=torch.long, device=out.device)
    vals = out.index_select(0, idx)
    penalized = torch.where(
        vals < 0.0,
        vals * penalty,
        torch.where(vals > 0.0, vals / penalty, torch.zeros_like(vals)),
    )
    out.index_copy_(0, idx, penalized)
    return out


def compute_contrastive_probs_torch(
    grounded_logits: "torch.Tensor",
    ungrounded_logits: "torch.Tensor",
    config: ContrastiveConfig,
    *,
    seen_token_ids: Sequence[int] | set[int] | None = None,
) -> tuple["torch.Tensor", float, "torch.Tensor"]:
    """Exact FP32 single-temperature coupled contrastive target distribution.

    Inputs must be 1D tensors of shape [V].
    Returns (probs_fp32 [V], alpha_t float, scores_fp32 [V]).
    """
    _require_torch()
    if grounded_logits.ndim != 1 or ungrounded_logits.ndim != 1:
        raise ValueError("grounded_logits and ungrounded_logits must be 1D [V]")
    if grounded_logits.shape != ungrounded_logits.shape:
        raise ValueError("grounded and ungrounded logits shape mismatch")

    zg = grounded_logits.float() / config.temperature
    zu = ungrounded_logits.float() / config.temperature
    log_pg = torch.log_softmax(zg, dim=-1)
    log_pu = torch.log_softmax(zu, dim=-1)

    if config.mode == "standard":
        alpha_t = 0.0
    elif config.mode == "cad":
        alpha_t = float(config.alpha)
    else:
        alpha_t = float(
            compute_jsd_torch(log_pg, log_pu, base=config.jsd_base).item()
        )
        alpha_t = max(alpha_t, config.adacad_alpha_floor)
        if config.adacad_alpha_cap is not None:
            alpha_t = min(alpha_t, config.adacad_alpha_cap)

    scores = log_pg + alpha_t * (log_pg - log_pu)

    if config.repetition_penalty != 1.0 and seen_token_ids:
        scores = apply_repetition_penalty_torch(
            scores, seen_token_ids, config.repetition_penalty
        )

    if config.plausibility_beta is not None:
        floor = log_pg.max() + math.log(config.plausibility_beta)
        plausible = log_pg >= floor
        scores = scores.masked_fill(~plausible, float("-inf"))

    probs = torch.softmax(scores, dim=-1)
    return probs, alpha_t, scores


def residual_distribution_torch(
    p_target: "torch.Tensor", q_draft: "torch.Tensor", *, eps: float = 1e-12
) -> "torch.Tensor":
    """Exact speculative rejection residual norm([P - q]_+) in FP32."""
    _require_torch()
    diff = (p_target.float() - q_draft.float()).clamp(min=0.0)
    denom = float(diff.sum().item())
    if denom <= eps or not math.isfinite(denom):
        p = p_target.float()
        s = float(p.sum().item())
        return p / s if s > 0.0 else torch.full_like(p, 1.0 / p.shape[-1])
    return diff / denom
