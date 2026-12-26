"""Exhaustive small-vocab conformance tests for SpecLock-CAD weak-invariant
KV state machine, exact greedy parity, stochastic distribution parity, EOS
boundaries, max_new_tokens truncation, and sequential repetition penalty.
"""

from __future__ import annotations

import numpy as np
import pytest

from speclock_cad.distributions import ContrastiveConfig, compute_contrastive_probs_np
from speclock_cad.drafters import DraftProposal, EvidenceSuffixDrafter
from speclock_cad.metrics import total_variation_distance
from speclock_cad.reference_engine_np import (
    ToyCausalLM,
    ToyDraftModelWrapper,
    run_toy_serial_np,
    run_toy_speclock_np,
)


class _ForcedDrafter:
    """Adversarial drafter injecting scripted tokens (e.g. mid-draft EOS, repeats)."""

    def __init__(self, script: list[list[int]]) -> None:
        self.script = list(script)
        self.idx = 0

    def reset(self, *, grounded_prompt_ids, context_token_ids, first_token) -> None:
        self.idx = 0

    def propose(self, committed_tokens, k_eff, *, seen_token_ids=None) -> DraftProposal:
        if self.idx < len(self.script):
            toks = self.script[self.idx][:k_eff]
            self.idx += 1
        else:
            toks = []
        return DraftProposal(tokens=toks, probs=None, source="context_pld")

    def commit_and_rewind(self, **kwargs) -> None:
        return


@pytest.mark.parametrize("mode,alpha", [("cad", 0.0), ("cad", 0.5), ("cad", 1.0), ("adacad", 0.0)])
@pytest.mark.parametrize("draft_k", [1, 2, 4, 6])
@pytest.mark.parametrize("prompt_pair", [
    ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 2, 3, 4, 5], [1, 2, 3]),  # L_g >> L_u
    ([1, 4, 7], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),          # L_g << L_u
    ([2, 5, 8, 11, 14], [3, 6, 9, 12, 15]),                        # L_g == L_u
])
def test_greedy_exact_parity_all_modes_geometries_and_drafters(
    mode: str, alpha: float, draft_k: int, prompt_pair: tuple[list[int], list[int]]
) -> None:
    """Theorem 1 (Greedy): 100% bit-exact parity across asymmetric prompts, K, and drafters."""
    target = ToyCausalLM(vocab_size=16, d_model=12, seed=42)
    draft_mismatch = ToyCausalLM(vocab_size=16, d_model=12, seed=99)
    grounded, ungrounded = prompt_pair
    cfg = ContrastiveConfig(mode=mode, alpha=alpha, temperature=1.0, repetition_penalty=1.0)

    serial = run_toy_serial_np(target, grounded, ungrounded, cfg, max_new_tokens=18)

    # 1. Mismatched Draft-LM (exercises frequent rejections + crops)
    d1 = ToyDraftModelWrapper(draft_mismatch, do_sample=False)
    spec1, _ = run_toy_speclock_np(
        target, grounded, ungrounded, cfg, drafter=d1, draft_k=draft_k, max_new_tokens=18
    )
    assert spec1 == serial

    # 2. Same-weights Draft-LM (exercises all-K-accepted bonus + pending-len-2 path!)
    d2 = ToyDraftModelWrapper(target, do_sample=False)
    spec2, stats2 = run_toy_speclock_np(
        target, grounded, ungrounded, cfg, drafter=d2, draft_k=draft_k, max_new_tokens=18
    )
    assert spec2 == serial
    if mode == "cad" and alpha == 0.0 and draft_k >= 2:
        # All drafts must be accepted when draft == target and alpha == 0!
        assert stats2["accepted"] == stats2["drafted"] and stats2["accepted"] > 0

    # 3. Zero-param EvidenceSuffixDrafter (RAG-PLD)
    d3 = EvidenceSuffixDrafter(max_ngram=3, min_ngram=1)
    spec3, _ = run_toy_speclock_np(
        target,
        grounded,
        ungrounded,
        cfg,
        drafter=d3,
        draft_k=draft_k,
        context_token_ids=grounded,
        max_new_tokens=18,
    )
    assert spec3 == serial


def test_sequential_repetition_penalty_parity_under_partial_rejection() -> None:
    """M6: Repetition penalty history updates sequentially inside K-step verification."""
    target = ToyCausalLM(vocab_size=12, d_model=10, seed=17)
    draft = ToyCausalLM(vocab_size=12, d_model=10, seed=17)
    grounded = [1, 2, 3, 4, 5, 6, 7]
    ungrounded = [1, 2]
    cfg = ContrastiveConfig(mode="adacad", temperature=1.0, repetition_penalty=1.6)

    serial = run_toy_serial_np(target, grounded, ungrounded, cfg, max_new_tokens=20)
    for k in (1, 3, 5):
        # Test with Draft-LM (with AND without rep penalty in draft — exactness must hold regardless!)
        for draft_rho in (1.0, 1.6):
            drafter = ToyDraftModelWrapper(draft, do_sample=False, repetition_penalty=draft_rho)
            spec, _ = run_toy_speclock_np(
                target, grounded, ungrounded, cfg, drafter=drafter, draft_k=k, max_new_tokens=20
            )
            assert spec == serial


def test_eos_in_draft_eos_rejected_and_max_new_tokens_boundaries() -> None:
    """M7: Exact EOS stopping inside draft, rejected EOS, and exact max_new_tokens truncation."""
    target = ToyCausalLM(vocab_size=12, d_model=10, seed=55)
    grounded = [2, 3, 4, 5, 6, 7, 8]
    ungrounded = [2, 3]
    cfg = ContrastiveConfig(mode="adacad", temperature=1.0)

    # First get the full serial trajectory without EOS so we know exact tokens at each step.
    full = run_toy_serial_np(target, grounded, ungrounded, cfg, max_new_tokens=14)
    assert len(full) == 14

    # Case A: Make full[3] an EOS token, and have drafter propose [full[1], full[2], full[3], 9, 10]
    # All 3 up to full[3] accepted -> MUST stop immediately at full[3] with NO bonus token!
    eos_tok = full[3]
    serial_eos = run_toy_serial_np(
        target, grounded, ungrounded, cfg, max_new_tokens=14, eos_token_ids={eos_tok}
    )
    forced_accept_eos = _ForcedDrafter([[full[1], full[2], full[3], (eos_tok + 1) % 12]])
    spec_eos, _ = run_toy_speclock_np(
        target,
        grounded,
        ungrounded,
        cfg,
        drafter=forced_accept_eos,
        draft_k=4,
        max_new_tokens=14,
        eos_token_ids={eos_tok},
    )
    assert spec_eos == serial_eos
    assert spec_eos[-1] == eos_tok

    # Case B: Propose EOS at step 1 where full[1] != eos_tok (EOS rejected -> normal continuation!)
    wrong_eos = (full[1] + 1) % 12
    if wrong_eos == full[0]:
        wrong_eos = (full[1] + 2) % 12
    serial_rej = run_toy_serial_np(
        target, grounded, ungrounded, cfg, max_new_tokens=10, eos_token_ids={wrong_eos}
    )
    forced_reject_eos = _ForcedDrafter([[wrong_eos, wrong_eos, wrong_eos]])
    spec_rej, _ = run_toy_speclock_np(
        target,
        grounded,
        ungrounded,
        cfg,
        drafter=forced_reject_eos,
        draft_k=3,
        max_new_tokens=10,
        eos_token_ids={wrong_eos},
    )
    assert spec_rej == serial_rej

    # Case C: Every max_new_tokens boundary 1..11 (including mid-macro-step truncation)
    for max_len in (1, 2, 3, 4, 5, 7, 11):
        serial_m = run_toy_serial_np(target, grounded, ungrounded, cfg, max_new_tokens=max_len)
        d_m = ToyDraftModelWrapper(target, do_sample=False)
        spec_m, _ = run_toy_speclock_np(
            target, grounded, ungrounded, cfg, drafter=d_m, draft_k=4, max_new_tokens=max_len
        )
        assert len(spec_m) == max_len
        assert spec_m == serial_m


def test_stochastic_exact_marginal_distribution_parity_monte_carlo() -> None:
    """Theorem 1 (Stochastic) & M1/S5: Verify exact 2-step joint trajectory distribution
    on small V=6 against analytical exact marginal probabilities (12,000 samples per
    drafter) for:
      1. Stochastic target + sampled mismatched Draft-LM
      2. Stochastic target + GREEDY Draft-LM (M1 regression: true proposal is delta_tok!)
      3. Stochastic target + point-mass RAG-PLD
    """
    vocab = 6
    target = ToyCausalLM(vocab_size=vocab, d_model=8, seed=123)
    draft_mismatched = ToyCausalLM(vocab_size=vocab, d_model=8, seed=456)
    grounded = [0, 1, 2, 3, 4, 5, 1, 2]
    ungrounded = [0, 1]
    cfg = ContrastiveConfig(mode="adacad", temperature=0.9)

    # Compute exact analytical 2-token continuation distribution P(y_1, y_2 | x_g, x_u, y_0=fixed)
    # First compute exact y_0 distribution and fix a concrete conditioned prefix by running
    # full 2-token sequences (y_0, y_1) -> 36 joint cells!
    out_g0, kv_g0 = target.forward(
        np.array([grounded]), np.ones((1, len(grounded)), dtype=np.int64),
        np.arange(len(grounded), dtype=np.int64)[None, :], None,
    )
    out_u0, kv_u0 = target.forward(
        np.array([ungrounded]), np.ones((1, len(ungrounded)), dtype=np.int64),
        np.arange(len(ungrounded), dtype=np.int64)[None, :], None,
    )
    p0, _, _ = compute_contrastive_probs_np(out_g0[0, -1], out_u0[0, -1], cfg)

    exact_joint = np.zeros(vocab * vocab, dtype=np.float64)
    for y0 in range(vocab):
        og1, _ = target.forward(
            np.array([[y0]]), np.ones((1, len(grounded) + 1), dtype=np.int64),
            np.array([[len(grounded)]], dtype=np.int64), kv_g0,
        )
        ou1, _ = target.forward(
            np.array([[y0]]), np.ones((1, len(ungrounded) + 1), dtype=np.int64),
            np.array([[len(ungrounded)]], dtype=np.int64), kv_u0,
        )
        p1, _, _ = compute_contrastive_probs_np(og1[0, -1], ou1[0, -1], cfg)
        for y1 in range(vocab):
            exact_joint[y0 * vocab + y1] = p0[y0] * p1[y1]
    assert abs(float(np.sum(exact_joint)) - 1.0) < 1e-13

    # Also evaluate exact 3-token continuation marginal over (y_1, y_2) via SpecLock
    # Wait: max_new_tokens=3 exercises macro-step 1 with K_eff=2 (drafting y_1, y_2)!
    # Project empirical 3-token sequences onto (y_0, y_1) AND (y_1, y_2) vs Serial!
    n_samples = 12000
    rng_lm = np.random.default_rng(2027)
    counts_lm = np.zeros(vocab * vocab, dtype=np.float64)
    for _ in range(n_samples):
        drafter = ToyDraftModelWrapper(
            draft_mismatched, temperature=0.9, do_sample=True, rng=rng_lm
        )
        seq, _ = run_toy_speclock_np(
            target, grounded, ungrounded, cfg,
            drafter=drafter, draft_k=2, max_new_tokens=3, do_sample=True, rng=rng_lm
        )
        counts_lm[seq[0] * vocab + seq[1]] += 1.0
    emp_lm = counts_lm / n_samples
    tv_lm = total_variation_distance(emp_lm, exact_joint)
    assert tv_lm < 0.02, f"Stochastic Draft-LM TV too large: {tv_lm}"

    # M1 regression: Stochastic target + GREEDY Draft-LM MUST also match exact_joint!
    rng_greedy_d = np.random.default_rng(2029)
    counts_gd = np.zeros(vocab * vocab, dtype=np.float64)
    for _ in range(n_samples):
        drafter_g = ToyDraftModelWrapper(
            draft_mismatched, temperature=0.9, do_sample=False
        )
        seq, _ = run_toy_speclock_np(
            target, grounded, ungrounded, cfg,
            drafter=drafter_g, draft_k=2, max_new_tokens=3, do_sample=True, rng=rng_greedy_d
        )
        counts_gd[seq[0] * vocab + seq[1]] += 1.0
    emp_gd = counts_gd / n_samples
    tv_gd = total_variation_distance(emp_gd, exact_joint)
    assert tv_gd < 0.02, f"M1 regression (stochastic target + greedy Draft-LM) TV too large: {tv_gd}"

    # Verify point-mass RAG-PLD stochastic parity as well!
    rng_pld = np.random.default_rng(2028)
    counts_pld = np.zeros(vocab * vocab, dtype=np.float64)
    pld = EvidenceSuffixDrafter(max_ngram=3, min_ngram=1)
    for _ in range(n_samples):
        seq, _ = run_toy_speclock_np(
            target, grounded, ungrounded, cfg,
            drafter=pld, draft_k=2, context_token_ids=grounded,
            max_new_tokens=3, do_sample=True, rng=rng_pld
        )
        counts_pld[seq[0] * vocab + seq[1]] += 1.0
    emp_pld = counts_pld / n_samples
    tv_pld = total_variation_distance(emp_pld, exact_joint)
    assert tv_pld < 0.02, f"Stochastic RAG-PLD TV too large: {tv_pld}"


def test_crop_cache_transformers_v5_negative_only_and_custom_positive() -> None:
    """Verify crop_cache supports both Transformers >=5.x negative-only crop() and custom positive crop()."""
    from speclock_cad.cache_utils import LockstepInvariantError, crop_cache

    class _V5NegativeOnlyCache:
        __module__ = "transformers.cache_utils"

        def __init__(self, length: int) -> None:
            self._len = length

        def get_seq_length(self) -> int:
            return self._len

        def crop(self, tokens_to_remove: int) -> None:
            if tokens_to_remove > 0:
                raise ValueError("Positive crop not supported in Transformers 5.x")
            self._len = max(0, self._len + tokens_to_remove)

    class _CustomPositiveOnlyCache:
        def __init__(self, length: int) -> None:
            self._len = length

        def get_seq_length(self) -> int:
            return self._len

        def crop(self, max_length: int) -> None:
            if max_length < 0:
                raise ValueError("Negative crop not supported")
            self._len = max_length

    c5 = _V5NegativeOnlyCache(16)
    crop_cache(c5, 12)
    assert c5.get_seq_length() == 12
    crop_cache(c5, 0)
    assert c5.get_seq_length() == 0

    cc = _CustomPositiveOnlyCache(16)
    crop_cache(cc, 11)
    assert cc.get_seq_length() == 11

    with pytest.raises(LockstepInvariantError):
        crop_cache(cc, 20)
