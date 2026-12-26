"""Pure-NumPy exact causal Toy Transformer & SpecLock state-machine oracle.

Used for exhaustive small-vocabulary conformance testing (exact arithmetic FP64)
of Theorem 1 (greedy bit-exactness & stochastic marginal distribution parity via
50,000+ Monte Carlo trajectories), KV-cache weak-invariant crop, left-padding
RoPE position_ids sensitivity, sequential repetition penalty, EOS-in-draft,
max_new_tokens truncation, and Hybrid PLD <-> Draft-LM transitions.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from .cache_utils import BranchGeometry, LockstepInvariantError
from .distributions import (
    ContrastiveConfig,
    apply_repetition_penalty_np,
    compute_contrastive_probs_np,
    residual_distribution_np,
)
from .drafters import DraftProposal, EvidenceSuffixDrafter


class ToyKVCache:
    """Explicit causal KV cache storing (keys, values) of shape [B, T, D]."""

    def __init__(self, keys: np.ndarray, values: np.ndarray) -> None:
        self.keys = keys
        self.values = values

    def get_seq_length(self) -> int:
        return int(self.keys.shape[1])

    def crop(self, max_length: int) -> None:
        if max_length < 0 or max_length > self.get_seq_length():
            raise LockstepInvariantError(
                f"Invalid ToyKVCache crop {max_length} from {self.get_seq_length()}"
            )
        self.keys = self.keys[:, :max_length, :].copy()
        self.values = self.values[:, :max_length, :].copy()


class ToyCausalLM:
    """Position-sensitive, left-padding-sensitive, causal self-attention LM in FP64.

    Because attention weights depend strictly on RoPE-rotated keys/queries using
    explicit `position_ids` AND mask out `attention_mask == 0` entries, ANY
    off-by-one position_id, wrong padding mask, or stale uncropped KV entry
    immediately produces a measurable logit mismatch!
    """

    def __init__(self, vocab_size: int = 16, d_model: int = 12, seed: int = 7) -> None:
        assert d_model % 2 == 0
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        rng = np.random.default_rng(seed)
        self.emb = rng.normal(0.0, 0.8, size=(vocab_size, d_model))
        self.wq = rng.normal(0.0, 0.5, size=(d_model, d_model))
        self.wk = rng.normal(0.0, 0.5, size=(d_model, d_model))
        self.wv = rng.normal(0.0, 0.5, size=(d_model, d_model))
        self.wo = rng.normal(0.0, 0.7, size=(d_model, vocab_size))
        self.bias = rng.normal(0.0, 0.2, size=(vocab_size,))

    def _apply_rope(self, x: np.ndarray, pos_ids: np.ndarray) -> np.ndarray:
        # x: [B, S, D], pos_ids: [B, S]
        half = self.d_model // 2
        freqs = 1.0 / (100.0 ** (np.arange(half, dtype=np.float64) / half))
        angles = pos_ids[:, :, None].astype(np.float64) * freqs[None, None, :]
        cos = np.cos(angles)
        sin = np.sin(angles)
        x1 = x[..., :half]
        x2 = x[..., half:]
        return np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)

    def forward(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        position_ids: np.ndarray,
        past_key_values: ToyKVCache | None = None,
    ) -> tuple[np.ndarray, ToyKVCache]:
        inp = np.asarray(input_ids, dtype=np.int64)
        mask = np.asarray(attention_mask, dtype=np.int64)
        pos = np.asarray(position_ids, dtype=np.int64)
        b, s = inp.shape

        x = self.emb[inp]  # [B, S, D]
        q = self._apply_rope(x @ self.wq, pos)
        k_new = self._apply_rope(x @ self.wk, pos)
        v_new = x @ self.wv

        if past_key_values is not None:
            k_all = np.concatenate([past_key_values.keys, k_new], axis=1)
            v_all = np.concatenate([past_key_values.values, v_new], axis=1)
            past_len = past_key_values.get_seq_length()
        else:
            k_all = k_new
            v_all = v_new
            past_len = 0

        total_len = k_all.shape[1]
        if mask.shape != (b, total_len):
            raise LockstepInvariantError(
                f"attention_mask shape {mask.shape} != expected {(b, total_len)}"
            )

        scale = 1.0 / math.sqrt(self.d_model)
        scores = np.einsum("bsd,btd->bst", q, k_all) * scale  # [B, S, T]

        # Causal mask: query offset past_len + i attends only to key j <= past_len + i
        q_idx = np.arange(past_len, past_len + s)[:, None]
        k_idx = np.arange(total_len)[None, :]
        causal = k_idx <= q_idx  # [S, T]
        valid = causal[None, :, :] & (mask[:, None, :] == 1)

        scores = np.where(valid, scores, -1e9)
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        attn = np.exp(scores)
        attn = attn / np.sum(attn, axis=-1, keepdims=True)
        ctx = np.einsum("bst,btd->bsd", attn, v_all)
        logits = (ctx + x) @ self.wo + self.bias
        return logits, ToyKVCache(k_all, v_all)


class ToyDraftModelWrapper:
    """Exact weak-invariant Draft-LM wrapper over ToyCausalLM (pure NumPy)."""

    def __init__(
        self,
        model: ToyCausalLM,
        *,
        temperature: float = 1.0,
        do_sample: bool = False,
        repetition_penalty: float = 1.0,
        eos_token_ids: set[int] | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.model = model
        self.temperature = float(temperature)
        self.do_sample = bool(do_sample)
        self.repetition_penalty = float(repetition_penalty)
        self.eos_token_ids = set(eos_token_ids or ())
        self.rng = rng or np.random.default_rng(123)
        self._len_g = 0
        self._kv: ToyKVCache | None = None
        self._pending: list[int] = []

    def reset(
        self,
        *,
        grounded_prompt_ids: Sequence[int],
        context_token_ids: Sequence[int] | None,
        first_token: int,
    ) -> None:
        self._len_g = len(grounded_prompt_ids)
        inp = np.array([list(grounded_prompt_ids)], dtype=np.int64)
        pos = np.arange(self._len_g, dtype=np.int64)[None, :]
        mask = np.ones((1, self._len_g), dtype=np.int64)
        _, self._kv = self.model.forward(inp, mask, pos, None)
        self._pending = [int(first_token)]
        self._assert_inv(1)

    def _assert_inv(self, committed_t: int) -> None:
        kv_len = self._kv.get_seq_length() if self._kv is not None else 0
        if kv_len + len(self._pending) != self._len_g + committed_t:
            raise LockstepInvariantError(
                f"ToyDraft inv violated: {kv_len} + {len(self._pending)} != {self._len_g + committed_t}"
            )

    def propose(
        self,
        committed_tokens: Sequence[int],
        k_eff: int,
        *,
        seen_token_ids: set[int] | None = None,
    ) -> DraftProposal:
        self._assert_inv(len(committed_tokens))
        if k_eff <= 0:
            return DraftProposal(tokens=[], probs=[], source="draft_lm")
        tokens: list[int] = []
        probs_list: list[np.ndarray] = []
        running_seen = set(seen_token_ids) if seen_token_ids is not None else set()
        cur_in = list(self._pending)
        self._pending = []

        for _ in range(k_eff):
            assert self._kv is not None
            kv_len = self._kv.get_seq_length()
            n_in = len(cur_in)
            inp = np.array([cur_in], dtype=np.int64)
            pos = np.arange(kv_len, kv_len + n_in, dtype=np.int64)[None, :]
            mask = np.ones((1, kv_len + n_in), dtype=np.int64)
            logits, self._kv = self.model.forward(inp, mask, pos, self._kv)
            z = logits[0, -1, :] / self.temperature
            if self.repetition_penalty != 1.0 and running_seen:
                z = apply_repetition_penalty_np(z, running_seen, self.repetition_penalty)
            z = z - np.max(z)
            q = np.exp(z) / np.sum(np.exp(z))
            if self.do_sample:
                tok = int(self.rng.choice(self.model.vocab_size, p=q))
                probs_list.append(q)
            else:
                # M1 fix: greedy proposal's true sampling distribution is point-mass delta_{tok}.
                tok = int(np.argmax(q))
                q_delta = np.zeros_like(q)
                q_delta[tok] = 1.0
                probs_list.append(q_delta)
            tokens.append(tok)
            running_seen.add(tok)
            cur_in = [tok]
            if tok in self.eos_token_ids:
                break

        return DraftProposal(tokens=tokens, probs=probs_list, source="draft_lm")

    def commit_and_rewind(
        self,
        *,
        accepted_count: int,
        proposed_count: int,
        accepted_last_draft: int | None,
        next_token: int | None,
        new_committed_len: int,
        newly_committed: Sequence[int] = (),
    ) -> None:
        assert self._kv is not None
        if proposed_count == 0:
            if next_token is not None:
                self._pending.append(int(next_token))
            self._assert_inv(new_committed_len)
            return
        if next_token is None:
            self._kv.crop(min(self._kv.get_seq_length(), self._len_g + new_committed_len))
            self._pending = []
            return
        target_kv_without_next = self._len_g + new_committed_len - 1
        if accepted_count < proposed_count:
            self._kv.crop(target_kv_without_next)
            self._pending = [int(next_token)]
        else:
            if self._kv.get_seq_length() != target_kv_without_next - 1:
                raise LockstepInvariantError("ToyDraft all-accepted KV length mismatch")
            assert accepted_last_draft is not None
            self._pending = [int(accepted_last_draft), int(next_token)]
        self._assert_inv(new_committed_len)


def run_toy_serial_np(
    model: ToyCausalLM,
    grounded_ids: Sequence[int],
    ungrounded_ids: Sequence[int],
    config: ContrastiveConfig,
    *,
    max_new_tokens: int,
    eos_token_ids: set[int] | None = None,
    do_sample: bool = False,
    rng: np.random.Generator | None = None,
) -> list[int]:
    """Exact serial FP64 oracle for ToyCausalLM."""
    eos_set = set(eos_token_ids or ())
    rng = rng or np.random.default_rng(0)
    if max_new_tokens <= 0:
        return []
    lg, lu = len(grounded_ids), len(ungrounded_ids)
    seen = set(int(x) for x in grounded_ids) if config.repetition_penalty != 1.0 else set()

    out_g, kv_g = model.forward(
        np.array([list(grounded_ids)]),
        np.ones((1, lg), dtype=np.int64),
        np.arange(lg, dtype=np.int64)[None, :],
        None,
    )
    out_u, kv_u = model.forward(
        np.array([list(ungrounded_ids)]),
        np.ones((1, lu), dtype=np.int64),
        np.arange(lu, dtype=np.int64)[None, :],
        None,
    )
    probs, _, _ = compute_contrastive_probs_np(
        out_g[0, -1],
        out_u[0, -1],
        config,
        seen_token_ids=seen if config.repetition_penalty != 1.0 else None,
    )
    y0 = int(rng.choice(model.vocab_size, p=probs)) if do_sample else int(np.argmax(probs))
    committed = [y0]
    if config.repetition_penalty != 1.0:
        seen.add(y0)
    if y0 in eos_set:
        return committed

    for step in range(1, max_new_tokens):
        prev = np.array([[committed[-1]]], dtype=np.int64)
        out_g, kv_g = model.forward(
            prev,
            np.ones((1, lg + step), dtype=np.int64),
            np.array([[lg + step - 1]], dtype=np.int64),
            kv_g,
        )
        out_u, kv_u = model.forward(
            prev,
            np.ones((1, lu + step), dtype=np.int64),
            np.array([[lu + step - 1]], dtype=np.int64),
            kv_u,
        )
        probs, _, _ = compute_contrastive_probs_np(
            out_g[0, -1],
            out_u[0, -1],
            config,
            seen_token_ids=seen if config.repetition_penalty != 1.0 else None,
        )
        tok = int(rng.choice(model.vocab_size, p=probs)) if do_sample else int(np.argmax(probs))
        committed.append(tok)
        if config.repetition_penalty != 1.0:
            seen.add(tok)
        if tok in eos_set:
            break
    return committed


def run_toy_speclock_np(
    model: ToyCausalLM,
    grounded_ids: Sequence[int],
    ungrounded_ids: Sequence[int],
    config: ContrastiveConfig,
    *,
    drafter: EvidenceSuffixDrafter | ToyDraftModelWrapper,
    draft_k: int = 4,
    context_token_ids: Sequence[int] | None = None,
    pad_token_id: int = 0,
    max_new_tokens: int = 16,
    eos_token_ids: set[int] | None = None,
    do_sample: bool = False,
    rng: np.random.Generator | None = None,
) -> tuple[list[int], dict[str, int]]:
    """Exact SpecLock weak-invariant state machine in pure NumPy (mirrors engine.py 1-to-1)."""
    eos_set = set(eos_token_ids or ())
    rng = rng or np.random.default_rng(0)
    if max_new_tokens <= 0:
        return [], {"macro_steps": 0, "accepted": 0, "drafted": 0}

    geom = BranchGeometry(len_g=len(grounded_ids), len_u=len(ungrounded_ids))
    max_p = geom.max_prompt
    inp_p = np.full((2, max_p), pad_token_id, dtype=np.int64)
    inp_p[0, geom.pad_g :] = np.array(grounded_ids, dtype=np.int64)
    inp_p[1, geom.pad_u :] = np.array(ungrounded_ids, dtype=np.int64)
    mask_p = np.zeros((2, max_p), dtype=np.int64)
    mask_p[0, geom.pad_g :] = 1
    mask_p[1, geom.pad_u :] = 1
    pos_p = np.zeros((2, max_p), dtype=np.int64)
    pos_p[0, geom.pad_g :] = np.arange(geom.len_g, dtype=np.int64)
    pos_p[1, geom.pad_u :] = np.arange(geom.len_u, dtype=np.int64)

    seen = set(int(x) for x in grounded_ids) if config.repetition_penalty != 1.0 else set()
    out, kv = model.forward(inp_p, mask_p, pos_p, None)
    probs, _, _ = compute_contrastive_probs_np(
        out[0, -1],
        out[1, -1],
        config,
        seen_token_ids=seen if config.repetition_penalty != 1.0 else None,
    )
    y0 = int(rng.choice(model.vocab_size, p=probs)) if do_sample else int(np.argmax(probs))
    committed = [y0]
    if config.repetition_penalty != 1.0:
        seen.add(y0)
    if y0 in eos_set or len(committed) >= max_new_tokens:
        return committed, {"macro_steps": 0, "accepted": 0, "drafted": 0}

    drafter.reset(
        grounded_prompt_ids=grounded_ids,
        context_token_ids=context_token_ids,
        first_token=y0,
    )
    terminated = False
    stats = {"macro_steps": 0, "accepted": 0, "drafted": 0}

    while not terminated and len(committed) < max_new_tokens:
        t_cur = len(committed)
        if kv.get_seq_length() != geom.expected_padded_kv_len(t_cur):
            raise LockstepInvariantError("Toy SpecLock pre-step KV length mismatch")

        k_eff = min(draft_k, max_new_tokens - t_cur)
        proposal = drafter.propose(
            committed, k_eff, seen_token_ids=seen if config.repetition_penalty != 1.0 else None
        )
        draft_tokens = proposal.tokens[:k_eff]
        draft_probs = (
            proposal.probs[: len(draft_tokens)] if proposal.probs is not None else None
        )
        k_prop = len(draft_tokens)

        block = [committed[-1]] + draft_tokens
        block_len = len(block)
        pos_g, pos_u = geom.next_positions(t_cur, block_len)
        inp_v = np.array([block, block], dtype=np.int64)
        total_padded = geom.expected_padded_kv_len(t_cur) + block_len
        mask_v = np.zeros((2, total_padded), dtype=np.int64)
        mask_v[0, geom.pad_g :] = 1
        mask_v[1, geom.pad_u :] = 1
        pos_v = np.array([pos_g, pos_u], dtype=np.int64)

        out, kv = model.forward(inp_v, mask_v, pos_v, kv)
        stats["macro_steps"] += 1
        stats["drafted"] += k_prop

        m = 0
        newly_emitted: list[int] = []
        next_tok: int | None = None
        stopped_eos = False

        for i in range(k_prop):
            p_i, _, _ = compute_contrastive_probs_np(
                out[0, i],
                out[1, i],
                config,
                seen_token_ids=seen if config.repetition_penalty != 1.0 else None,
            )
            cand = draft_tokens[i]
            if not do_sample:
                accepted = cand == int(np.argmax(p_i))
            else:
                if draft_probs is None:
                    acc_prob = float(p_i[cand])
                else:
                    q_val = float(draft_probs[i][cand])
                    acc_prob = 1.0 if q_val <= 0.0 else min(1.0, float(p_i[cand]) / q_val)
                accepted = float(rng.random()) <= acc_prob

            if accepted:
                m += 1
                committed.append(cand)
                newly_emitted.append(cand)
                if config.repetition_penalty != 1.0:
                    seen.add(cand)
                if cand in eos_set:
                    terminated = True
                    stopped_eos = True
                    break
            else:
                if not do_sample:
                    next_tok = int(np.argmax(p_i))
                else:
                    if draft_probs is None:
                        q_vec = np.zeros_like(p_i)
                        q_vec[cand] = 1.0
                    else:
                        q_vec = draft_probs[i]
                    res = residual_distribution_np(p_i, q_vec)
                    next_tok = int(rng.choice(model.vocab_size, p=res))
                committed.append(next_tok)
                newly_emitted.append(next_tok)
                if config.repetition_penalty != 1.0:
                    seen.add(next_tok)
                if next_tok in eos_set:
                    terminated = True
                break

        if not stopped_eos and next_tok is None and len(committed) < max_new_tokens:
            p_last, _, _ = compute_contrastive_probs_np(
                out[0, k_prop],
                out[1, k_prop],
                config,
                seen_token_ids=seen if config.repetition_penalty != 1.0 else None,
            )
            next_tok = int(rng.choice(model.vocab_size, p=p_last)) if do_sample else int(np.argmax(p_last))
            committed.append(next_tok)
            newly_emitted.append(next_tok)
            if config.repetition_penalty != 1.0:
                seen.add(next_tok)
            if next_tok in eos_set:
                terminated = True

        stats["accepted"] += m
        if not terminated and len(committed) < max_new_tokens:
            new_t = len(committed)
            kv.crop(geom.expected_padded_kv_len(new_t))
            drafter.commit_and_rewind(
                accepted_count=m,
                proposed_count=k_prop,
                accepted_last_draft=draft_tokens[m - 1] if m > 0 else None,
                next_token=next_tok,
                new_committed_len=new_t,
                newly_committed=newly_emitted,
            )

    return committed, stats
