"""SpecLock-CAD: Exact Lockstep Speculative Decoding for Context-Faithful RAG."""

from .distributions import (
    ContrastiveConfig,
    compute_contrastive_probs_np,
    compute_jsd_np,
    residual_distribution_np,
)
from .metrics import (
    exact_match,
    paired_bootstrap_ci,
    substring_match,
    token_f1,
)
from .retrieval import (
    BM25Retriever,
    Passage,
    compute_retrieval_metrics,
)

__all__ = [
    "BM25Retriever",
    "ContrastiveConfig",
    "Passage",
    "compute_contrastive_probs_np",
    "compute_jsd_np",
    "compute_retrieval_metrics",
    "exact_match",
    "paired_bootstrap_ci",
    "residual_distribution_np",
    "substring_match",
    "token_f1",
]
