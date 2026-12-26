"""Shared draft proposers for SpecLock-CAD (zero-param Evidence-Suffix RAG-PLD,
Grounded Small Draft-LM with weak-invariant KV management, and Hybrid).
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Any, Literal, Protocol, Sequence

import numpy as np

from .cache_utils import LockstepInvariantError, crop_cache, get_cache_seq_len
from .distributions import apply_repetition_penalty_np, apply_repetition_penalty_torch


DraftSource = Literal["context_pld", "prompt_pld", "draft_lm", "none"]


@dataclass
class DraftProposal:
    """Shared candidate continuation proposed for lockstep verification."""

    tokens: list[int]
    # None for deterministic point-mass proposals (q_i = delta_{tok_i}).
    # When present, probs[i] is the exact conditional distribution q_{i+1} over V.
    probs: list[Any] | None
    source: DraftSource


class SharedDrafter(Protocol):
    """Protocol implemented by all SpecLock shared drafters."""

    def reset(
        self,
        *,
        grounded_prompt_ids: Sequence[int],
        context_token_ids: Sequence[int] | None,
        first_token: int,
    ) -> None: ...

    def propose(
        self,
        committed_tokens: Sequence[int],
        k_eff: int,
        *,
        seen_token_ids: set[int] | None = None,
    ) -> DraftProposal: ...

    def commit_and_rewind(
        self,
        *,
        accepted_count: int,
        proposed_count: int,
        accepted_last_draft: int | None,
        next_token: int | None,
        new_committed_len: int,
        newly_committed: Sequence[int] = (),
    ) -> None: ...


class EvidenceSuffixDrafter:
    """Zero-parameter Evidence-First Suffix Lookup Drafter (RAG-PLD).

    Searches for the longest matching suffix (n_max down to n_min) of the
    current prefix inside the retrieved evidence span FIRST, then falls back
    to the full grounded prompt (excluding the final tail). Because RAG-PLD
    proposes a deterministic point-mass distribution q_i = delta_{y_hat_i},
    coupled rejection sampling accepts with probability P_target(y_hat_i) and
    samples the residual norm(P_target - delta) on rejection, which is
    provably distribution-exact for BOTH greedy (T=0) and stochastic (T>0) modes.
    """

    def __init__(
        self,
        *,
        max_ngram: int = 4,
        min_ngram: int = 1,
        search_prompt_fallback: bool = True,
    ) -> None:
        if min_ngram < 1 or max_ngram < min_ngram:
            raise ValueError("Require 1 <= min_ngram <= max_ngram")
        self.max_ngram = int(max_ngram)
        self.min_ngram = int(min_ngram)
        self.search_prompt_fallback = bool(search_prompt_fallback)
        self._context_ids: list[int] = []
        self._prompt_ids: list[int] = []
        self._ctx_index: dict[tuple[int, ...], list[int]] = {}
        self._prompt_index: dict[tuple[int, ...], list[int]] = {}

    def _build_index(self, seq: Sequence[int]) -> dict[tuple[int, ...], list[int]]:
        idx: dict[tuple[int, ...], list[int]] = {}
        n = len(seq)
        for length in range(self.min_ngram, self.max_ngram + 1):
            for start in range(0, n - length):
                key = tuple(int(x) for x in seq[start : start + length])
                idx.setdefault(key, []).append(start + length)
        return idx

    def reset(
        self,
        *,
        grounded_prompt_ids: Sequence[int],
        context_token_ids: Sequence[int] | None,
        first_token: int,
    ) -> None:
        self._prompt_ids = [int(x) for x in grounded_prompt_ids]
        self._context_ids = (
            [int(x) for x in context_token_ids]
            if context_token_ids is not None
            else list(self._prompt_ids)
        )
        self._ctx_index = self._build_index(self._context_ids)
        self._prompt_index = (
            self._build_index(self._prompt_ids) if self.search_prompt_fallback else {}
        )

    def _lookup(
        self,
        history_tail: Sequence[int],
        corpus: Sequence[int],
        index: dict[tuple[int, ...], list[int]],
        k_eff: int,
    ) -> list[int]:
        tail_len = len(history_tail)
        upper = min(self.max_ngram, tail_len)
        for n in range(upper, self.min_ngram - 1, -1):
            key = tuple(int(x) for x in history_tail[-n:])
            positions = index.get(key)
            if positions:
                # Prefer the earliest/highest-ranked retrieved passage match.
                pos = positions[0]
                span = [int(x) for x in corpus[pos : pos + k_eff]]
                if span:
                    return span
        return []

    def propose(
        self,
        committed_tokens: Sequence[int],
        k_eff: int,
        *,
        seen_token_ids: set[int] | None = None,
    ) -> DraftProposal:
        if k_eff <= 0 or not committed_tokens:
            return DraftProposal(tokens=[], probs=None, source="none")

        # Priority 1: Retrieved evidence passages
        cand = self._lookup(committed_tokens, self._context_ids, self._ctx_index, k_eff)
        if cand:
            return DraftProposal(tokens=cand, probs=None, source="context_pld")

        # Priority 2: Full grounded prompt (query + instructions)
        if self.search_prompt_fallback:
            cand = self._lookup(
                committed_tokens, self._prompt_ids, self._prompt_index, k_eff
            )
            if cand:
                return DraftProposal(tokens=cand, probs=None, source="prompt_pld")

        return DraftProposal(tokens=[], probs=None, source="none")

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
        return


class GroundedModelDrafter:
    """Grounded small-LM drafter maintaining exact weak-invariant KV cache.

    Invariant:
        get_cache_seq_len(kv_d) + len(draft_pending) == L_g + committed_t

    When all K_eff draft tokens are accepted AND a bonus token is emitted,
    draft_pending holds `[accepted_last_draft, bonus_token]` (length 2) so the
    next macro-step's first draft forward consumes both in one call with ZERO
    extra forward passes and ZERO redundant prefill!
    """

    def __init__(
        self,
        draft_model: Any,
        *,
        temperature: float = 1.0,
        do_sample: bool = False,
        repetition_penalty: float = 1.0,
        eos_token_ids: set[int] | None = None,
        rng: Any = None,
    ) -> None:
        import math

        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError(f"temperature must be finite and > 0, got {temperature}")
        if not math.isfinite(repetition_penalty) or repetition_penalty < 1.0:
            raise ValueError(
                f"repetition_penalty must be finite and >= 1.0, got {repetition_penalty}"
            )
        self.model = draft_model
        self.temperature = float(temperature)
        self.do_sample = bool(do_sample)
        self.repetition_penalty = float(repetition_penalty)
        self.eos_token_ids = set(eos_token_ids or ())
        self.rng = rng
        self._len_g: int = 0
        self._kv: Any = None
        self._pending: list[int] = []
        self._device: Any = None

    def _model_device(self) -> Any:
        try:
            return next(self.model.parameters()).device
        except Exception:
            return getattr(self.model, "device", None)

    def _last_logit_kwarg(self) -> dict[str, Any]:
        try:
            target = getattr(self.model, "_orig_mod", self.model)
            sig = inspect.signature(target.forward)
            if "logits_to_keep" in sig.parameters:
                return {"logits_to_keep": 1}
            if "num_logits_to_keep" in sig.parameters:
                return {"num_logits_to_keep": 1}
        except (TypeError, ValueError):
            pass
        return {}

    def reset(
        self,
        *,
        grounded_prompt_ids: Sequence[int],
        context_token_ids: Sequence[int] | None,
        first_token: int,
    ) -> None:
        import torch

        self._device = self._model_device()
        self._len_g = len(grounded_prompt_ids)
        input_ids = torch.tensor([list(grounded_prompt_ids)], dtype=torch.long, device=self._device)
        pos_ids = torch.arange(self._len_g, dtype=torch.long, device=self._device).unsqueeze(0)
        attn_mask = torch.ones((1, self._len_g), dtype=torch.long, device=self._device)
        with torch.no_grad():
            out = self.model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                use_cache=True,
                return_dict=True,
                **self._last_logit_kwarg(),
            )
        self._kv = out.past_key_values
        self._pending = [int(first_token)]
        self._assert_invariant(committed_t=1)

    def _assert_invariant(self, committed_t: int) -> None:
        kv_len = get_cache_seq_len(self._kv)
        expected = self._len_g + committed_t
        if kv_len + len(self._pending) != expected:
            raise LockstepInvariantError(
                f"Draft KV invariant violated: kv_len={kv_len} + pending={len(self._pending)} "
                f"!= L_g({self._len_g}) + t({committed_t}) = {expected}"
            )

    def propose(
        self,
        committed_tokens: Sequence[int],
        k_eff: int,
        *,
        seen_token_ids: set[int] | None = None,
    ) -> DraftProposal:
        import torch

        committed_t = len(committed_tokens)
        self._assert_invariant(committed_t)
        if k_eff <= 0:
            return DraftProposal(tokens=[], probs=[], source="draft_lm")

        tokens: list[int] = []
        probs_list: list[torch.Tensor] = []
        running_seen = set(seen_token_ids) if seen_token_ids is not None else set()

        cur_input_tokens = list(self._pending)
        self._pending = []

        with torch.no_grad():
            for step in range(k_eff):
                kv_len = get_cache_seq_len(self._kv)
                n_in = len(cur_input_tokens)
                inp = torch.tensor([cur_input_tokens], dtype=torch.long, device=self._device)
                pos = torch.arange(
                    kv_len, kv_len + n_in, dtype=torch.long, device=self._device
                ).unsqueeze(0)
                mask = torch.ones((1, kv_len + n_in), dtype=torch.long, device=self._device)
                out = self.model(
                    input_ids=inp,
                    attention_mask=mask,
                    position_ids=pos,
                    past_key_values=self._kv,
                    use_cache=True,
                    return_dict=True,
                    **self._last_logit_kwarg(),
                )
                self._kv = out.past_key_values
                logits = out.logits[0, -1, :].float() / self.temperature
                if self.repetition_penalty != 1.0 and running_seen:
                    logits = apply_repetition_penalty_torch(
                        logits, running_seen, self.repetition_penalty
                    )
                q_probs = torch.softmax(logits, dim=-1)
                if self.do_sample:
                    if self.rng is not None:
                        if not isinstance(self.rng, torch.Generator):
                            raise TypeError(
                                f"GroundedModelDrafter rng must be torch.Generator or None, got {type(self.rng)!r}"
                            )
                        if self.rng.device != q_probs.device:
                            raise ValueError(
                                f"Generator device {self.rng.device} != probs device {q_probs.device}"
                            )
                        tok = int(torch.multinomial(q_probs, num_samples=1, generator=self.rng).item())
                    else:
                        tok = int(torch.multinomial(q_probs, num_samples=1).item())
                    probs_list.append(q_probs)
                else:
                    # M1 fix: greedy proposal's true sampling distribution is point-mass delta_{tok}.
                    tok = int(torch.argmax(q_probs).item())
                    q_delta = torch.zeros_like(q_probs)
                    q_delta[tok] = 1.0
                    probs_list.append(q_delta)

                tokens.append(tok)
                running_seen.add(tok)
                cur_input_tokens = [tok]
                # Stop drafting early on EOS so we don't waste draft steps past EOS.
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
        if proposed_count == 0:
            if next_token is not None:
                self._pending.append(int(next_token))
            self._assert_invariant(new_committed_len)
            return

        # After proposing `proposed_count` tokens, kv_d holds L_g + t_old + proposed_count - 1.
        # Notice `accepted_last_draft` (the last proposed token) was NOT fed into kv_d yet.
        if next_token is None:
            # Stopped on accepted EOS or max_new_tokens right at accepted_count.
            target_kv = min(get_cache_seq_len(self._kv), self._len_g + new_committed_len)
            self._kv = crop_cache(self._kv, target_kv)
            self._pending = []
            return

        # Normal continuation: new_committed_len = t_old + accepted_count + 1.
        target_kv_without_next = self._len_g + new_committed_len - 1
        cur_kv = get_cache_seq_len(self._kv)
        if accepted_count < proposed_count:
            # All `accepted_count` tokens (plus t_old's pending) are already inside kv_d.
            self._kv = crop_cache(self._kv, target_kv_without_next)
            self._pending = [int(next_token)]
        else:
            # All `proposed_count` draft tokens accepted + bonus `next_token` emitted.
            # kv_d holds up through draft_{proposed_count - 1} (length = target_kv_without_next - 1).
            if cur_kv != target_kv_without_next - 1:
                raise LockstepInvariantError(
                    f"Unexpected draft KV length on all-accepted bonus: cur_kv={cur_kv}, "
                    f"expected={target_kv_without_next - 1}"
                )
            if accepted_last_draft is None:
                raise LockstepInvariantError("accepted_last_draft missing on all-accepted bonus")
            self._pending = [int(accepted_last_draft), int(next_token)]

        self._assert_invariant(new_committed_len)


class HybridRAGDrafter:
    """Evidence-first zero-cost RAG-PLD with seamless GroundedModelDrafter fallback."""

    def __init__(
        self,
        pld: EvidenceSuffixDrafter,
        model_drafter: GroundedModelDrafter,
    ) -> None:
        self.pld = pld
        self.model_drafter = model_drafter
        self._last_used_pld: bool = False

    def reset(
        self,
        *,
        grounded_prompt_ids: Sequence[int],
        context_token_ids: Sequence[int] | None,
        first_token: int,
    ) -> None:
        self.pld.reset(
            grounded_prompt_ids=grounded_prompt_ids,
            context_token_ids=context_token_ids,
            first_token=first_token,
        )
        self.model_drafter.reset(
            grounded_prompt_ids=grounded_prompt_ids,
            context_token_ids=context_token_ids,
            first_token=first_token,
        )
        self._last_used_pld = False

    def propose(
        self,
        committed_tokens: Sequence[int],
        k_eff: int,
        *,
        seen_token_ids: set[int] | None = None,
    ) -> DraftProposal:
        pld_prop = self.pld.propose(
            committed_tokens, k_eff, seen_token_ids=seen_token_ids
        )
        if pld_prop.tokens:
            self._last_used_pld = True
            return pld_prop
        self._last_used_pld = False
        return self.model_drafter.propose(
            committed_tokens, k_eff, seen_token_ids=seen_token_ids
        )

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
        if not self._last_used_pld:
            self.model_drafter.commit_and_rewind(
                accepted_count=accepted_count,
                proposed_count=proposed_count,
                accepted_last_draft=accepted_last_draft,
                next_token=next_token,
                new_committed_len=new_committed_len,
                newly_committed=newly_committed,
            )
            return

        # Atomic Hybrid contract: when PLD handled this macro-step, buffer all
        # newly committed tokens directly into model_drafter._pending so KV_d
        # catches up in one batched forward on the next Draft-LM fallback!
        if newly_committed:
            self.model_drafter._pending.extend(int(x) for x in newly_committed)
        self.model_drafter._assert_invariant(new_committed_len)
