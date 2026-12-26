"""Unit tests for exact FP64 contrastive distributions & coupled rejection math."""

from __future__ import annotations

import math
import numpy as np
import pytest

from speclock_cad.distributions import (
    ContrastiveConfig,
    apply_repetition_penalty_np,
    compute_contrastive_probs_np,
    compute_jsd_np,
    residual_distribution_np,
)


def test_single_temperature_zero_contrast_identity() -> None:
    """M1 + M3: alpha=0, rho=1 recovers exact single-temperature softmax(l_g / T)."""
    rng = np.random.default_rng(101)
    for temp in (0.3, 0.7, 1.0, 1.5, 2.2):
        lg = rng.normal(0.0, 3.0, size=32)
        lu = rng.normal(0.0, 3.0, size=32)
        cfg = ContrastiveConfig(mode="cad", alpha=0.0, temperature=temp, repetition_penalty=1.0)
        probs, alpha_t, _ = compute_contrastive_probs_np(lg, lu, cfg)
        z = lg / temp
        expected = np.exp(z - np.max(z))
        expected = expected / np.sum(expected)
        assert alpha_t == 0.0
        assert np.max(np.abs(probs - expected)) < 1e-14


def test_continuity_as_alpha_approaches_zero() -> None:
    """M3: lim_{alpha -> 0+} P_alpha == p_g with zero jump discontinuity."""
    rng = np.random.default_rng(202)
    lg = rng.normal(0.0, 2.0, size=64)
    lu = rng.normal(0.0, 2.0, size=64)
    p0, _, _ = compute_contrastive_probs_np(
        lg, lu, ContrastiveConfig(mode="cad", alpha=0.0, temperature=0.8)
    )
    tvs = []
    for eps in (1e-2, 1e-4, 1e-6, 1e-9):
        pe, _, _ = compute_contrastive_probs_np(
            lg, lu, ContrastiveConfig(mode="cad", alpha=eps, temperature=0.8)
        )
        tvs.append(0.5 * float(np.sum(np.abs(pe - p0))))
    assert tvs[0] > tvs[1] > tvs[2] > tvs[3]
    assert tvs[-1] < 1e-7


def test_jsd_numerical_stability_extreme_logits() -> None:
    """M9: Extreme logits spanning [-1000, +1000] produce finite symmetric JSD in bounds."""
    lg = np.array([1000.0, -1000.0, 0.0, -500.0], dtype=np.float64)
    lu = np.array([-1000.0, 1000.0, -1000.0, 0.0], dtype=np.float64)
    lp = lg - np.max(lg) - np.log(np.sum(np.exp(lg - np.max(lg))))
    lq = lu - np.max(lu) - np.log(np.sum(np.exp(lu - np.max(lu))))

    jsd_e = compute_jsd_np(lp, lq, base="e")
    jsd_e_rev = compute_jsd_np(lq, lp, base="e")
    jsd_2 = compute_jsd_np(lp, lq, base="2")
    jsd_same = compute_jsd_np(lp, lp, base="e")

    assert math.isfinite(jsd_e) and abs(jsd_e - math.log(2.0)) < 1e-12
    assert abs(jsd_e - jsd_e_rev) < 1e-14
    assert abs(jsd_2 - 1.0) < 1e-12
    assert jsd_same == 0.0


def test_repetition_penalty_sign_aware_and_support_containment() -> None:
    """M2: Sign-aware penalty handles +, -, 0 explicitly and plausibility mask enforces 0 outside support."""
    scores = np.array([2.0, -2.0, 0.0, 4.0], dtype=np.float64)
    penalized = apply_repetition_penalty_np(scores, seen_token_ids=[0, 1, 2], penalty=2.0)
    assert np.allclose(penalized, np.array([1.0, -4.0, 0.0, 4.0]))

    # Even with strong repetition penalty on top plausible tokens, implausible tokens stay probability 0
    lg = np.array([10.0, 9.5, -10.0, -12.0], dtype=np.float64)
    lu = np.array([10.0, 9.5, -20.0, -20.0], dtype=np.float64)
    cfg = ContrastiveConfig(
        mode="cad", alpha=1.0, repetition_penalty=5.0, plausibility_beta=0.1
    )
    probs, _, _ = compute_contrastive_probs_np(lg, lu, cfg, seen_token_ids=[0, 1])
    assert probs[2] == 0.0 and probs[3] == 0.0
    assert abs(float(np.sum(probs)) - 1.0) < 1e-14


def test_coupled_rejection_sampling_analytical_exactness() -> None:
    """M8 / Theorem 1: Coupled rejection + residual reconstructs P_target identically to 1e-14."""
    rng = np.random.default_rng(777)
    for _ in range(500):
        lg = rng.normal(0.0, 2.0, size=12)
        lu = rng.normal(0.0, 2.0, size=12)
        qd = rng.normal(0.0, 2.0, size=12)
        q = np.exp(qd - np.max(qd))
        q = q / np.sum(q)

        p, _, _ = compute_contrastive_probs_np(
            lg, lu, ContrastiveConfig(mode="adacad", temperature=0.8)
        )
        # 1. Dense proposal q
        acc = np.minimum(1.0, p / np.maximum(q, 1e-300))
        accept_mass = float(np.sum(q * acc))
        res = residual_distribution_np(p, q)
        marginal = q * acc + (1.0 - accept_mass) * res
        assert np.max(np.abs(marginal - p)) < 1e-13

        # 2. Point-mass proposal q = delta_{k} (RAG-PLD stochastic mode!)
        k = int(rng.integers(0, 12))
        q_delta = np.zeros(12, dtype=np.float64)
        q_delta[k] = 1.0
        accept_mass_d = float(p[k])
        res_d = residual_distribution_np(p, q_delta)
        marginal_d = np.zeros(12, dtype=np.float64)
        marginal_d[k] = accept_mass_d
        marginal_d += (1.0 - accept_mass_d) * res_d
        assert np.max(np.abs(marginal_d - p)) < 1e-13


def test_config_validation_rejects_bad_params() -> None:
    with pytest.raises(ValueError):
        ContrastiveConfig(temperature=0.0)
    with pytest.raises(ValueError):
        ContrastiveConfig(alpha=-0.1)
    with pytest.raises(ValueError):
        ContrastiveConfig(repetition_penalty=0.9)
    with pytest.raises(ValueError):
        ContrastiveConfig(plausibility_beta=0.0)
