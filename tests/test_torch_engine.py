"""End-to-end PyTorch & HuggingFace DynamicCache joint tests (Step 5 Gate A-F).

Runs automatically whenever PyTorch is installed (e.g., on Colab A100 before
allocating large-model runs). Exercises the REAL src/speclock_cad/engine.py,
GroundedModelDrafter, HybridRAGDrafter, cache_utils.py, and generate_dola!
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from speclock_cad.cache_utils import crop_cache, get_cache_seq_len
from speclock_cad.distributions import ContrastiveConfig
from speclock_cad.drafters import (
    DraftProposal,
    EvidenceSuffixDrafter,
    GroundedModelDrafter,
    HybridRAGDrafter,
)
from speclock_cad.engine import (
    analyze_uncoupled_speculative_divergence,
    generate_batched_contrastive,
    generate_dola,
    generate_serial_contrastive,
    generate_speclock_contrastive,
    generate_standard,
    generate_standard_speculative,
)
from speclock_cad.metrics import total_variation_distance


class _TorchToyBackbone(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, num_layers: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.emb = nn.Embedding(vocab_size, d_model)
        self.wq = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(num_layers)])
        self.wk = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(num_layers)])
        self.wv = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)

    def _rope(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        half = self.d_model // 2
        freqs = 1.0 / (100.0 ** (torch.arange(half, device=x.device, dtype=torch.float32) / half))
        ang = pos.unsqueeze(-1).float() * freqs.view(1, 1, half)
        c, s = torch.cos(ang), torch.sin(ang)
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class TorchToyCausalLM(nn.Module):
    """Real PyTorch causal Transformer supporting HF DynamicCache & tuple caches."""

    def __init__(
        self,
        vocab_size: int = 16,
        d_model: int = 16,
        num_layers: int = 4,
        seed: int = 7,
        use_dynamic_cache: bool = True,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.vocab_size = vocab_size
        self.use_dynamic_cache = use_dynamic_cache
        self.model = _TorchToyBackbone(vocab_size, d_model, num_layers)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=True)

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: Any = None,
        use_cache: bool = True,
        output_hidden_states: bool = False,
        return_dict: bool = True,
    ) -> SimpleNamespace:
        b, s = input_ids.shape
        x = self.model.emb(input_ids)
        hidden_states = [x] if output_hidden_states else None

        past_len = get_cache_seq_len(past_key_values) if past_key_values is not None else 0
        if past_key_values is None and use_cache and self.use_dynamic_cache:
            try:
                from transformers.cache_utils import DynamicCache

                cache_out: Any = DynamicCache()
            except Exception:
                cache_out = []
        elif past_key_values is None and use_cache:
            cache_out = []
        else:
            cache_out = past_key_values

        new_tuple_layers = []
        for layer_idx in range(self.model.num_layers):
            q = self.model._rope(self.model.wq[layer_idx](x), position_ids)
            k = self.model._rope(self.model.wk[layer_idx](x), position_ids)
            v = self.model.wv[layer_idx](x)
            # Shape [B, 1, S, D] matching HF DynamicCache [B, H, T, D]
            k4, v4 = k.unsqueeze(1), v.unsqueeze(1)
            if use_cache and hasattr(cache_out, "update"):
                k_all4, v_all4 = cache_out.update(k4, v4, layer_idx)
                k_all, v_all = k_all4.squeeze(1), v_all4.squeeze(1)
            elif use_cache and isinstance(past_key_values, (tuple, list)) and past_key_values:
                pk, pv = past_key_values[layer_idx]
                k_all4 = torch.cat([pk, k4], dim=-2)
                v_all4 = torch.cat([pv, v4], dim=-2)
                new_tuple_layers.append((k_all4, v_all4))
                k_all, v_all = k_all4.squeeze(1), v_all4.squeeze(1)
            else:
                new_tuple_layers.append((k4, v4))
                k_all, v_all = k, v

            total_len = k_all.shape[1]
            assert attention_mask.shape == (b, total_len)
            scores = torch.einsum("bsd,btd->bst", q, k_all) / math.sqrt(self.model.d_model)
            q_idx = torch.arange(past_len, past_len + s, device=x.device).unsqueeze(1)
            k_idx = torch.arange(total_len, device=x.device).unsqueeze(0)
            valid = (k_idx <= q_idx).unsqueeze(0) & (attention_mask.unsqueeze(1) == 1)
            scores = scores.masked_fill(~valid, -1e9)
            attn = torch.softmax(scores, dim=-1)
            x = x + torch.einsum("bst,btd->bsd", attn, v_all)
            if hidden_states is not None:
                hidden_states.append(x)

        logits = self.lm_head(self.model.norm(x))
        if use_cache and not hasattr(cache_out, "update"):
            cache_out = tuple(new_tuple_layers)
        return SimpleNamespace(
            logits=logits,
            past_key_values=cache_out if use_cache else None,
            hidden_states=tuple(hidden_states) if hidden_states is not None else None,
        )


class _ScriptedPLD(EvidenceSuffixDrafter):
    """Alternates PLD hits and misses to force Hybrid PLD <-> Draft-LM switching."""

    def __init__(self, script: list[list[int]]) -> None:
        super().__init__(max_ngram=3, min_ngram=1)
        self._script = list(script)
        self._step = 0

    def reset(self, *, grounded_prompt_ids, context_token_ids, first_token) -> None:
        self._step = 0

    def propose(self, committed_tokens, k_eff, *, seen_token_ids=None) -> DraftProposal:
        toks = self._script[self._step][:k_eff] if self._step < len(self._script) else []
        self._step += 1
        return DraftProposal(tokens=toks, probs=None, source="context_pld" if toks else "none")


@pytest.mark.parametrize("use_dyn", [True, False])
def test_torch_engine_exact_parity_dynamic_and_tuple_cache(use_dyn: bool) -> None:
    target = TorchToyCausalLM(vocab_size=16, d_model=16, num_layers=4, seed=11, use_dynamic_cache=use_dyn).eval()
    draft = TorchToyCausalLM(vocab_size=16, d_model=16, num_layers=2, seed=22, use_dynamic_cache=use_dyn).eval()

    g_ids = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    u_ids = [1, 2, 3]
    for cfg in (
        ContrastiveConfig(mode="cad", alpha=0.5, repetition_penalty=1.0),
        ContrastiveConfig(mode="adacad", repetition_penalty=1.4),
    ):
        r_ser = generate_serial_contrastive(target, g_ids, u_ids, cfg, max_new_tokens=16, synchronize_gpu=False)
        r_bat = generate_batched_contrastive(target, g_ids, u_ids, cfg, pad_token_id=0, max_new_tokens=16, synchronize_gpu=False)
        assert r_bat.token_ids == r_ser.token_ids

        # Draft-LM (mismatched + identical weights for all-accepted pending-2!)
        for d_model in (draft, target):
            r_spec = generate_speclock_contrastive(
                target, g_ids, u_ids, cfg,
                drafter=GroundedModelDrafter(d_model, do_sample=False),
                draft_k=4, pad_token_id=0, max_new_tokens=16, synchronize_gpu=False,
            )
            assert r_spec.token_ids == r_ser.token_ids

        # Zero-param RAG-PLD (exercises k_prop == 0 misses + hits)
        r_pld = generate_speclock_contrastive(
            target, g_ids, u_ids, cfg,
            drafter=EvidenceSuffixDrafter(max_ngram=3, min_ngram=1),
            draft_k=4, context_token_ids=g_ids, pad_token_id=0, max_new_tokens=16, synchronize_gpu=False,
        )
        assert r_pld.token_ids == r_ser.token_ids

        # Hybrid PLD <-> Draft-LM forced alternating hits/misses/partial/all-accept!
        scripted_pld = _ScriptedPLD([
            r_ser.token_ids[1:5],  # all accepted + bonus via PLD!
            [],                    # miss -> Draft-LM consumes accumulated pending!
            [0, 0],                # rejected via PLD -> buffers correction into pending!
            [r_ser.token_ids[1]],  # partial/hit via PLD!
            [],                    # back to Draft-LM again!
        ])
        hyb = HybridRAGDrafter(scripted_pld, GroundedModelDrafter(draft, do_sample=False))
        r_hyb = generate_speclock_contrastive(
            target, g_ids, u_ids, cfg,
            drafter=hyb, draft_k=4, context_token_ids=g_ids, pad_token_id=0,
            max_new_tokens=16, synchronize_gpu=False,
        )
        assert r_hyb.token_ids == r_ser.token_ids
        assert r_hyb.pld_context_hits > 0 and r_hyb.draft_lm_steps > 0

        # Standard + Speculative parity against Standard
        r_std = generate_standard(target, g_ids, max_new_tokens=16, repetition_penalty=cfg.repetition_penalty, synchronize_gpu=False)
        r_std_s = generate_standard_speculative(
            target, g_ids,
            drafter=GroundedModelDrafter(draft, do_sample=False),
            draft_k=4, max_new_tokens=16, repetition_penalty=cfg.repetition_penalty, synchronize_gpu=False,
        )
        assert r_std_s.token_ids == r_std.token_ids


def test_torch_dola_validation_and_divergence_analysis() -> None:
    target = TorchToyCausalLM(vocab_size=12, d_model=16, num_layers=4, seed=31).eval()
    draft = TorchToyCausalLM(vocab_size=12, d_model=16, num_layers=2, seed=32).eval()
    g_ids = [1, 2, 3, 4, 5, 6]
    u_ids = [1, 2]

    r_dola = generate_dola(target, g_ids, max_new_tokens=8, synchronize_gpu=False)
    assert len(r_dola.token_ids) == 8

    # Invalid beta > 1 or invalid candidate layers must fail closed!
    with pytest.raises(ValueError):
        generate_dola(target, g_ids, max_new_tokens=4, plausibility_beta=1.5, synchronize_gpu=False)
    with pytest.raises(ValueError):
        generate_dola(target, g_ids, max_new_tokens=4, candidate_layers=[99], synchronize_gpu=False)

    # Uncoupled divergence honors repetition_penalty
    div = analyze_uncoupled_speculative_divergence(
        target, g_ids, u_ids,
        ContrastiveConfig(mode="adacad", repetition_penalty=1.3),
        drafter=GroundedModelDrafter(draft, do_sample=False),
        draft_k=3, max_new_tokens=10,
    )
    assert div["macro_steps"] > 0


def test_torch_m1_stochastic_target_with_greedy_drafter_exact() -> None:
    """M1 PyTorch joint regression: stochastic target + greedy Draft-LM."""
    vocab = 6
    target = TorchToyCausalLM(vocab_size=vocab, d_model=12, num_layers=2, seed=71, use_dynamic_cache=False).eval()
    draft = TorchToyCausalLM(vocab_size=vocab, d_model=12, num_layers=2, seed=72, use_dynamic_cache=False).eval()
    g_ids = [0, 1, 2, 3, 4, 5]
    u_ids = [0, 1]
    cfg = ContrastiveConfig(mode="adacad", temperature=0.9)

    n = 3000
    rng_s = torch.Generator(device="cpu").manual_seed(1)
    rng_l = torch.Generator(device="cpu").manual_seed(2)
    c_ser = [0] * vocab
    c_spec = [0] * vocab
    for _ in range(n):
        rs = generate_serial_contrastive(target, g_ids, u_ids, cfg, max_new_tokens=2, do_sample=True, rng=rng_s, synchronize_gpu=False)
        rl = generate_speclock_contrastive(
            target, g_ids, u_ids, cfg,
            drafter=GroundedModelDrafter(draft, do_sample=False),
            draft_k=2, max_new_tokens=2, do_sample=True, rng=rng_l, synchronize_gpu=False,
        )
        c_ser[rs.token_ids[1]] += 1
        c_spec[rl.token_ids[1]] += 1
    tv = total_variation_distance([x / n for x in c_ser], [x / n for x in c_spec])
    assert tv < 0.035, f"PyTorch M1 stochastic TV too high: {tv}"
