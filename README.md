# SpecLock-CAD: Exact Lockstep Speculative Decoding for Fast and Context-Faithful RAG

Anonymous reproduction artifact accompanying the SIGIR 2027 submission *"SpecLock-CAD: Exact Lockstep Speculative Decoding for Fast and Context-Faithful Retrieval-Augmented Generation"*.

## Repository Layout

- `src/speclock_cad/`:
  - `distributions.py`: Unified FP32/FP64 single-temperature coupled contrastive target (`standard`, `cad`, `adacad` log-domain JSD), sign-aware binary seen-token repetition penalty, and residual rejection-sampling kernel.
  - `cache_utils.py`: Fail-closed left-padded `BranchGeometry`, RoPE `position_ids`, and version-safe `crop_cache` supporting HuggingFace `DynamicCache` (Transformers 4.x and 5.x negative-offset cropping) and tuple caches.
  - `drafters.py`: Shared evidence-first drafters (`EvidenceSuffixDrafter` / `RAG-PLD`, weak-invariant `GroundedModelDrafter` / `Draft-LM`, and atomic `HybridRAGDrafter`).
  - `engine.py`: Unified PyTorch/Transformers SDPA engine implementing `Standard`, `Standard+Spec`, `DoLa`, `Serial`/`Batched` CAD & AdaCAD, `SpecLock-CAD` / `SpecLock-AdaCAD`, prefill `logits_to_keep=1` memory optimization, raw nanosecond timing telemetry, and branch acceptance-divergence diagnostics.
  - `retrieval.py`: Compact inverted-index Okapi BM25 retriever (exact float64 parity, deterministic `(-score, doc_id)` tie-breaking), RRF fusion, IR metrics (`Recall@k`, `MRR`, `nDCG@k`), and controlled gold-passage rank stress utilities.
  - `metrics.py`: Word-boundary substring match, exact match, token F1, abstention detection, citation F1, token agreement, total variation distance, and paired bootstrap 95% CIs.
  - `reference_engine_np.py`: Pure-NumPy FP64 causal RoPE reference Transformer oracle.
- `tests/`: **68 automated tests** (62 NumPy exact-arithmetic FP64 + inverted-index BM25 + offline bootstrap/Holm-Bonferroni fail-closed tests, plus 4 PyTorch/`DynamicCache` joint tests and 2 bootstrap/BM25 regression tests).
- `scripts/`:
  - `run_main_benchmark.py`: Multi-model RTX 5090 primary evaluation harness (`HotpotQA-RAG`, gold-rank stress, `NQ-Swap`, `FaithEval-CF/Unans`, `ConFiQA-MR`, $K$-sweep, Top-10 long-context, peak GiB VRAM, BF16 logit drift, stochastic $T=0.7$, and small-model FP32 audit).
  - `build_global_hotpot_corpus.py`: Full 66,581-passage deduplicated HotpotQA validation corpus + 7,405-query BM25 / Dense (`BAAI/bge-small-en-v1.5`, FP32) / 1000-deep Hybrid RRF evaluation with 10,000-resample paired bootstrap.
  - `run_sigir_strengthening_gpu.py`: Hardware-separated high-VRAM GPU strengthening suite (Global Hybrid-RRF Top-5 & Top-20-4k 5-repeat Latin-square CIs, full 8B IEEE-754 FP32 exactness audit, and counterbalanced `torch.compile` ablation).
  - `recompute_bootstrap.py`: Zero-PyTorch CPU-only deterministic bootstrap & global Holm-Bonferroni verifier reading raw `speclock.item.v1` JSONL + SHA-256 manifests.
  - `analyze_and_plot.py`: Mechanically generates primary RTX 5090 LaTeX tables and PDF figures from raw JSON summaries.
- `reports/`:
  - `qwen3_8b/summary.json`, `llama3_8b/summary.json`, `smoke_*.json`, `bootstrap_pld_hybrid.json`: Primary RTX 5090 (32GB nominal / 31.36 GiB PyTorch total; derived JSON summaries only, per-item RTX 5090 JSONLs were not archived).
  - `global_hotpot/`: Full 66,581-passage × 7,405-query HotpotQA IR evaluation (`corpus_stats.json`, `ir_eval_summary.json`, `top20_rankings_80q.json`, `manifest.json`).
  - `rtx_pro_5000_72gb/`: Hardware-separated RTX PRO 5000 72GB strengthening archives for `qwen3_8b` and `llama3_8b` (full per-item 5-repeat JSONL logs, SHA-256 manifests, offline bootstrap summaries, `15/15` full 8B FP32 audits, and counterbalanced `torch.compile` ablations).
- `paper/`: Self-contained LaTeX source (`main.tex`, `references.bib`, and generated `paper/generated/*.tex` + `*.pdf` figures) compiling cleanly with `pdflatex` + `bibtex`.

## Quick Reproduction

### Tested Software Stacks & Provenance Note
- Primary RTX 5090 runs: `PyTorch 2.14`, `Transformers 5.22`, SDPA, BF16 (`allow_tf32=False` for FP32 audits).
- Strengthening RTX PRO 5000 72GB runs: `PyTorch 2.16.0+cu132`, `Transformers 5.27.1`, `CUDA 13.2`, `cuDNN 92801`, `allow_tf32=False`.
- Note on offline cache hashes: Local offline HuggingFace cache runs recorded `commit_hash: null` / `target_commit: null` / `draft_commit: null` in JSON metadata; pass `--revision` / pinned local snapshot paths when reproducing exact checkpoints.

### 1. Run Automated Tests (64 CPU-Only / All 68 With PyTorch)
```bash
# CPU-only conformance + BM25 + offline bootstrap (64 tests; PyTorch tests skipped if torch unavailable)
pip install -e ".[dev]"
pytest -v tests/

# Full 68-test suite (including 4 PyTorch/DynamicCache joint tests) + plotting tools
pip install -e ".[dev,gpu,plot]"
pytest -v tests/
```

### 2. Independently Recompute Global-Corpus 5-Repeat CIs & Holm-Bonferroni $p$-Values on CPU (No GPU Required)
```bash
python scripts/recompute_bootstrap.py \
  --jsonl reports/rtx_pro_5000_72gb/qwen3_8b/qwen3_8b_global_hybrid_top5_5rep.jsonl \
  --manifest reports/rtx_pro_5000_72gb/qwen3_8b/qwen3_8b_top5_manifest.json \
  --out reports/recheck_qwen3_top5.json --seed 2027
```

### 3. Re-Run Global 66,581-Passage IR + High-VRAM Strengthening Benchmarks
```bash
# Step A: Full 66,581-passage HotpotQA IR across all 7,405 validation queries
python scripts/build_global_hotpot_corpus.py \
  --out-dir reports/global_hotpot --dense-model BAAI/bge-small-en-v1.5 \
  --rrf-depth 1000 --gen-limit 80 --seed 2027

# Step B: Global Top-5/Top-20-4k (5 repeats), Full 8B FP32 (requires >=45 GiB VRAM), torch.compile
python scripts/run_sigir_strengthening_gpu.py \
  --family qwen3_8b --target Qwen/Qwen3-8B --draft Qwen/Qwen3-0.6B \
  --rankings-json reports/global_hotpot/top20_rankings_80q.json \
  --out-dir reports/rtx_pro_5000_72gb/qwen3_8b --hw-class rtx_pro_5000_72gb

python scripts/run_sigir_strengthening_gpu.py \
  --family llama3_8b --target unsloth/Meta-Llama-3.1-8B-Instruct \
  --draft unsloth/Llama-3.2-1B-Instruct \
  --rankings-json reports/global_hotpot/top20_rankings_80q.json \
  --out-dir reports/rtx_pro_5000_72gb/llama3_8b --hw-class rtx_pro_5000_72gb
```
