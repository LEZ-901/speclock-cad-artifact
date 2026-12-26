"""Fail-closed KV-cache lockstep management & left-padded RoPE position builders.

Supports:
  * HuggingFace Transformers DynamicCache (both legacy `.key_cache/.value_cache`
    and Transformers >= 4.55 `.layers[i].keys/.values` APIs)
  * Legacy tuple-of-(key, value) caches
  * Custom dict/object caches implementing `.crop(max_length)` and `.get_seq_length()`

Every crop verifies post-crop sequence length and raises LockstepInvariantError
on any violation (strictly fail-closed; never silently falls back).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


class LockstepInvariantError(RuntimeError):
    """Raised when dual-branch lockstep KV/position invariants are violated."""


@dataclass(frozen=True)
class BranchGeometry:
    """Immutable prompt geometry for a paired (grounded, ungrounded) turn."""

    len_g: int
    len_u: int

    def __post_init__(self) -> None:
        if self.len_g <= 0 or self.len_u <= 0:
            raise LockstepInvariantError(
                f"Prompt lengths must be positive: len_g={self.len_g}, len_u={self.len_u}"
            )

    @property
    def max_prompt(self) -> int:
        return max(self.len_g, self.len_u)

    @property
    def pad_g(self) -> int:
        return self.max_prompt - self.len_g

    @property
    def pad_u(self) -> int:
        return self.max_prompt - self.len_u

    def expected_padded_kv_len(self, committed_t: int) -> int:
        """Weak invariant I_weak(t): KV holds prompts + y_{0:t-1} (t >= 1)."""
        if committed_t < 1:
            raise LockstepInvariantError(f"committed_t must be >= 1, got {committed_t}")
        return self.max_prompt + committed_t - 1

    def next_positions(self, committed_t: int, block_len: int) -> tuple[list[int], list[int]]:
        """Exact RoPE position_ids for feeding [y_{t-1}, draft_1..draft_{K}] of length block_len."""
        if committed_t < 1 or block_len < 1:
            raise LockstepInvariantError(
                f"Invalid committed_t={committed_t}, block_len={block_len}"
            )
        start_g = self.len_g + committed_t - 1
        start_u = self.len_u + committed_t - 1
        return (
            list(range(start_g, start_g + block_len)),
            list(range(start_u, start_u + block_len)),
        )


def get_cache_seq_len(cache: Any) -> int:
    """Return current sequence length stored in a HF DynamicCache, tuple, or custom cache."""
    if cache is None:
        return 0
    if hasattr(cache, "get_seq_length") and callable(cache.get_seq_length):
        return int(cache.get_seq_length())
    if hasattr(cache, "layers") and cache.layers:
        first_layer = cache.layers[0]
        if hasattr(first_layer, "keys") and first_layer.keys is not None:
            return int(first_layer.keys.shape[-2])
    if hasattr(cache, "key_cache") and cache.key_cache:
        return int(cache.key_cache[0].shape[-2])
    if isinstance(cache, (tuple, list)) and cache:
        first = cache[0]
        if isinstance(first, (tuple, list)) and len(first) >= 2:
            return int(first[0].shape[-2])
    raise LockstepInvariantError(f"Unsupported KV cache type: {type(cache)!r}")


def crop_cache(cache: Any, max_length: int) -> Any:
    """Atomically crop KV cache to exact `max_length` and assert post-condition."""
    if max_length < 0:
        raise LockstepInvariantError(f"max_length must be >= 0, got {max_length}")
    if cache is None:
        if max_length != 0:
            raise LockstepInvariantError("Cannot crop None cache to non-zero length")
        return None

    cur_len = get_cache_seq_len(cache)
    if max_length > cur_len:
        raise LockstepInvariantError(
            f"Cannot crop cache from length {cur_len} UP to {max_length}"
        )
    if max_length == cur_len:
        return cache

    if hasattr(cache, "crop") and callable(cache.crop):
        n_remove = cur_len - max_length
        is_hf_cache = (type(cache).__module__ or "").startswith("transformers")
        # Transformers >= 5.x requires a negative integer `tokens_to_remove`
        # (and Transformers 4.x also supports negative offsets), whereas custom
        # caches typically expect the absolute positive `max_length`.
        try:
            cache.crop(-n_remove if is_hf_cache else max_length)
        except ValueError:
            cache.crop(max_length if is_hf_cache else -n_remove)
        new_len = get_cache_seq_len(cache)
        if new_len != max_length:
            raise LockstepInvariantError(
                f"Cache.crop(target={max_length}, prev={cur_len}) resulted in length {new_len}"
            )
        return cache

    if hasattr(cache, "layers") and cache.layers:
        for layer in cache.layers:
            if getattr(layer, "keys", None) is not None:
                layer.keys = layer.keys[..., :max_length, :].contiguous()
            if getattr(layer, "values", None) is not None:
                layer.values = layer.values[..., :max_length, :].contiguous()
        new_len = get_cache_seq_len(cache)
        if new_len != max_length:
            raise LockstepInvariantError(
                f"Layer crop({max_length}) resulted in length {new_len}"
            )
        return cache

    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        for idx in range(len(cache.key_cache)):
            cache.key_cache[idx] = cache.key_cache[idx][..., :max_length, :].contiguous()
            cache.value_cache[idx] = cache.value_cache[idx][..., :max_length, :].contiguous()
        if hasattr(cache, "_seen_tokens"):
            cache._seen_tokens = max_length
        new_len = get_cache_seq_len(cache)
        if new_len != max_length:
            raise LockstepInvariantError(
                f"key_cache crop({max_length}) resulted in length {new_len}"
            )
        return cache

    if isinstance(cache, (tuple, list)):
        cropped_items = [
            (k[..., :max_length, :].contiguous(), v[..., :max_length, :].contiguous())
            for k, v in cache
        ]
        cropped = tuple(cropped_items) if isinstance(cache, tuple) else cropped_items
        new_len = get_cache_seq_len(cropped)
        if new_len != max_length:
            raise LockstepInvariantError(
                f"Sequence cache crop({max_length}) resulted in length {new_len}"
            )
        return cropped

    raise LockstepInvariantError(f"Unsupported KV cache type for crop: {type(cache)!r}")


def build_lockstep_prefill_tensors(
    grounded_ids: Sequence[int],
    ungrounded_ids: Sequence[int],
    pad_token_id: int,
    *,
    device: Any = None,
) -> tuple[Any, Any, Any, BranchGeometry]:
    """Build left-padded batch=2 (input_ids, attention_mask, position_ids, geometry)."""
    import torch

    geom = BranchGeometry(len_g=len(grounded_ids), len_u=len(ungrounded_ids))
    max_p = geom.max_prompt

    input_ids = torch.full((2, max_p), int(pad_token_id), dtype=torch.long, device=device)
    input_ids[0, geom.pad_g :] = torch.tensor(grounded_ids, dtype=torch.long, device=device)
    input_ids[1, geom.pad_u :] = torch.tensor(ungrounded_ids, dtype=torch.long, device=device)

    attn_mask = torch.zeros((2, max_p), dtype=torch.long, device=device)
    attn_mask[0, geom.pad_g :] = 1
    attn_mask[1, geom.pad_u :] = 1

    # Left-padded RoPE position_ids: real tokens strictly 0..L-1; pad tokens 0.
    pos_ids = torch.zeros((2, max_p), dtype=torch.long, device=device)
    pos_ids[0, geom.pad_g :] = torch.arange(geom.len_g, dtype=torch.long, device=device)
    pos_ids[1, geom.pad_u :] = torch.arange(geom.len_u, dtype=torch.long, device=device)

    return input_ids, attn_mask, pos_ids, geom


def build_lockstep_verify_tensors(
    block_tokens: Sequence[int],
    geom: BranchGeometry,
    committed_t: int,
    *,
    device: Any = None,
) -> tuple[Any, Any, Any]:
    """Build lockstep batch=2 (input_ids, full_attention_mask, position_ids) for verify block.

    `block_tokens` = [y_{t-1}, draft_1, ..., draft_{K_eff}] (length K_eff + 1 >= 1).
    Existing KV cache MUST have padded length `geom.max_prompt + committed_t - 1`.
    """
    import torch

    block_len = len(block_tokens)
    if block_len < 1:
        raise LockstepInvariantError("Verification block must contain at least pending token")

    pos_g, pos_u = geom.next_positions(committed_t, block_len)
    if (pos_g[0] - geom.len_g) != (pos_u[0] - geom.len_u):
        raise LockstepInvariantError("Branch step offset drift detected before verify forward")

    tok = torch.tensor(block_tokens, dtype=torch.long, device=device)
    input_ids = tok.unsqueeze(0).expand(2, block_len).contiguous()

    total_padded_len = geom.expected_padded_kv_len(committed_t) + block_len
    attn_mask = torch.zeros((2, total_padded_len), dtype=torch.long, device=device)
    attn_mask[0, geom.pad_g :] = 1
    attn_mask[1, geom.pad_u :] = 1

    pos_ids = torch.tensor([pos_g, pos_u], dtype=torch.long, device=device)
    return input_ids, attn_mask, pos_ids
