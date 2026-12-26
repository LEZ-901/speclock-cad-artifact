#!/usr/bin/env python3
"""Standalone CPU-only offline statistical & quality recomputation from raw per-item JSONL.

Zero torch / transformers / datasets imports. Recomputes every QA quality metric,
conditional citation F1 (strictly on gold-present queries, deriving gold citation
indices from archived doc_ids and gold_doc_ids), repeat-collapsed query-cluster
latency/TPS CI, paired log-ratio speedup CI, and global family-wise Holm-Bonferroni
adjusted p-values from archived ``speclock.item.v1`` JSONL records.

Fails closed on:
  - Missing manifest entries or SHA-256 mismatch
  - Mixed hardware OR config fingerprints (GPU name, CUDA/PyTorch/Transformers, dtype, suite, top_k)
  - Duplicate keys, missing/non-1..R repeats, or missing queries
  - Boolean/non-finite/invalid timings (total_ns <= 0, ttft_ns > total_ns)
  - Greedy text drift across repeats or reference/retrieval inconsistency across methods
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from speclock_cad.metrics import (
    citation_precision_recall,
    exact_match,
    paired_bootstrap_ci,
    substring_match,
    token_f1,
)


class BootstrapValidationError(ValueError):
    """Raised when archived per-item JSONL violates integrity or pairing invariants."""


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _is_strict_int(val: Any) -> bool:
    return type(val) is int


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down family-wise error rate adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda kv: kv[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def bootstrap_1d_median(
    values: Sequence[float],
    *,
    n_resamples: int = 10000,
    ci: float = 0.95,
    seed: int = 2027,
) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise BootstrapValidationError("values must be non-empty finite 1D array")
    obs = float(np.median(arr))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boots = np.median(arr[idx], axis=1)
    alpha = (1.0 - ci) / 2.0
    return {
        "median": round(obs, 4),
        "mean": round(float(np.mean(arr)), 4),
        "ci_low": round(float(np.quantile(boots, alpha)), 4),
        "ci_high": round(float(np.quantile(boots, 1.0 - alpha)), 4),
    }


def paired_log_ratio_speedup_ci(
    baseline_lat_ns: Sequence[float],
    method_lat_ns: Sequence[float],
    *,
    n_resamples: int = 10000,
    ci: float = 0.95,
    seed: int = 2027,
) -> dict[str, float]:
    """Query-paired speedup = baseline_latency / method_latency via log-ratio bootstrap."""
    base = np.asarray(baseline_lat_ns, dtype=np.float64)
    meth = np.asarray(method_lat_ns, dtype=np.float64)
    if base.shape != meth.shape or base.ndim != 1 or base.size == 0:
        raise BootstrapValidationError("Paired latency arrays must be non-empty 1D of equal length")
    if not (np.all(np.isfinite(base)) and np.all(np.isfinite(meth))):
        raise BootstrapValidationError("Non-finite latency encountered")
    if np.any(base <= 0.0) or np.any(meth <= 0.0):
        raise BootstrapValidationError("Latency values must be strictly positive")

    log_ratios = np.log(base / meth)
    ratios = base / meth
    obs_geo = float(np.exp(np.mean(log_ratios)))
    obs_med = float(np.median(ratios))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, base.size, size=(n_resamples, base.size))
    boot_mean_lr = np.mean(log_ratios[idx], axis=1)
    boot_geo = np.exp(boot_mean_lr)
    boot_med = np.median(ratios[idx], axis=1)
    alpha = (1.0 - ci) / 2.0

    obs_lr = float(np.mean(log_ratios))
    centered = boot_mean_lr - obs_lr
    p_val = max(float(np.mean(np.abs(centered) >= abs(obs_lr))), 1.0 / (n_resamples + 1))

    return {
        "geo_mean_speedup": round(obs_geo, 4),
        "geo_ci_low": round(float(np.quantile(boot_geo, alpha)), 4),
        "geo_ci_high": round(float(np.quantile(boot_geo, 1.0 - alpha)), 4),
        "median_paired_speedup": round(obs_med, 4),
        "median_ci_low": round(float(np.quantile(boot_med, alpha)), 4),
        "median_ci_high": round(float(np.quantile(boot_med, 1.0 - alpha)), 4),
        "p_value": round(p_val, 6),
    }


def load_and_validate_items(
    jsonl_paths: Sequence[Path],
    *,
    manifest_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Load raw per-item JSONL files and fail closed on any schema/hardware/manifest violation."""
    if manifest_path is not None:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_hashes = manifest.get("files")
        if not isinstance(expected_hashes, dict):
            raise BootstrapValidationError("Manifest missing 'files' dict")
        for p in jsonl_paths:
            if p.name not in expected_hashes:
                raise BootstrapValidationError(
                    f"Input file {p.name!r} absent from manifest {manifest_path.name}"
                )
            actual = _sha256_file(p)
            if actual != expected_hashes[p.name]:
                raise BootstrapValidationError(
                    f"SHA-256 mismatch for {p.name}: expected {expected_hashes[p.name]}, got {actual}"
                )

    records: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, int]] = set()
    hw_fingerprints: set[str] = set()
    cfg_fingerprints: set[str] = set()

    for path in jsonl_paths:
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError as exc:
                raise BootstrapValidationError(f"Malformed JSON at {path}:{line_no}: {exc}") from exc
            if rec.get("schema") != "speclock.item.v1":
                raise BootstrapValidationError(
                    f"Unsupported schema at {path}:{line_no}: {rec.get('schema')!r}"
                )
            hw = rec.get("hardware")
            if not isinstance(hw, dict) or not str(hw.get("class") or "").strip():
                raise BootstrapValidationError(f"Missing hardware metadata at {path}:{line_no}")
            hw_fingerprints.add(_canonical_json(hw))

            cfg = rec.get("config")
            if not isinstance(cfg, dict):
                raise BootstrapValidationError(f"Missing config metadata at {path}:{line_no}")
            cfg_fingerprints.add(_canonical_json(cfg))

            qid = str(rec.get("query_id") or "").strip()
            method = str(rec.get("method") or "").strip()
            repeat = rec.get("repeat")
            if not qid or not method or not _is_strict_int(repeat) or repeat < 1:
                raise BootstrapValidationError(f"Invalid key fields at {path}:{line_no}")

            key = (qid, method, repeat)
            if key in seen_keys:
                raise BootstrapValidationError(f"Duplicate record key {key} at {path}:{line_no}")
            seen_keys.add(key)

            refs = rec.get("references")
            if not isinstance(refs, list) or not refs:
                raise BootstrapValidationError(f"Missing references at {path}:{line_no}")

            gen = rec.get("generation") or {}
            total_ns = gen.get("total_ns")
            ttft_ns = gen.get("ttft_ns")
            num_tokens = gen.get("num_tokens")
            mean_acc = gen.get("mean_accept_len", 0.0)
            if (
                not _is_real_number(total_ns)
                or float(total_ns) <= 0.0
                or not _is_real_number(ttft_ns)
                or float(ttft_ns) < 0.0
                or float(ttft_ns) > float(total_ns)
                or not _is_strict_int(num_tokens)
                or num_tokens < 0
                or not _is_real_number(mean_acc)
            ):
                raise BootstrapValidationError(f"Invalid timing/token fields at {path}:{line_no}")

            records.append(rec)

    if not records:
        raise BootstrapValidationError("No valid speclock.item.v1 records found")
    if len(hw_fingerprints) > 1:
        raise BootstrapValidationError(
            f"Mixed hardware/environment metadata forbidden in a single analysis: {len(hw_fingerprints)} distinct fingerprints"
        )
    if len(cfg_fingerprints) > 1:
        raise BootstrapValidationError(
            f"Mixed experiment config metadata forbidden in a single analysis: {len(cfg_fingerprints)} distinct configs"
        )
    return records


def _derive_gold_cite_indices(rec: dict[str, Any]) -> list[int] | None:
    """Recompute 1-indexed gold citation slots from doc_ids and gold_doc_ids, validating archived field."""
    ret = rec.get("retrieval") or {}
    doc_ids = ret.get("doc_ids")
    gold_doc_ids = ret.get("gold_doc_ids")
    archived = ret.get("gold_cite_indices")
    if isinstance(doc_ids, list) and isinstance(gold_doc_ids, list):
        gold_set = set(gold_doc_ids)
        derived = [pos for pos, d in enumerate(doc_ids, start=1) if d in gold_set]
        if archived is not None and list(archived) != derived:
            raise BootstrapValidationError(
                f"gold_cite_indices mismatch for {rec.get('query_id')}: archived={archived} vs derived={derived}"
            )
        return derived
    if archived is not None:
        raise BootstrapValidationError(
            f"Archived gold_cite_indices present without doc_ids/gold_doc_ids for {rec.get('query_id')}"
        )
    return None


def analyze_items(
    records: Sequence[dict[str, Any]],
    *,
    baseline_methods: Sequence[str] = ("batched_adacad", "batched_cad", "standard"),
    n_resamples: int = 10000,
    seed: int = 2027,
    check_greedy_repeat_determinism: bool = True,
) -> dict[str, Any]:
    """Recompute all quality, query-cluster latency, and globally Holm-adjusted CIs from raw records."""
    by_method_query: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    hw_info = records[0]["hardware"]
    cfg_info = records[0]["config"]

    for rec in records:
        by_method_query[rec["method"]][rec["query_id"]].append(rec)

    methods = sorted(by_method_query.keys())
    query_sets = {m: set(by_method_query[m].keys()) for m in methods}
    common_queries = sorted(set.intersection(*query_sets.values()))
    for m, qset in query_sets.items():
        if qset != set(common_queries):
            missing = sorted(set(common_queries) ^ qset)
            raise BootstrapValidationError(f"Incomplete query coverage for {m}: diff={missing[:5]}")

    expected_repeats: list[int] | None = None
    for m in methods:
        for qid in common_queries:
            reps = sorted(r["repeat"] for r in by_method_query[m][qid])
            if reps != list(range(1, len(reps) + 1)):
                raise BootstrapValidationError(
                    f"Repeat IDs for ({m}, {qid}) must be exactly 1..R, got {reps}"
                )
            if expected_repeats is None:
                expected_repeats = reps
            elif reps != expected_repeats:
                raise BootstrapValidationError(
                    f"Mismatched repeat count for ({m}, {qid}): {reps} vs {expected_repeats}"
                )
    assert expected_repeats is not None
    n_repeats = len(expected_repeats)

    # Cross-method / cross-repeat invariance for references & retrieval context per query
    query_gold_cites: dict[str, list[int] | None] = {}
    for qid in common_queries:
        ref_fp: str | None = None
        ret_fp: str | None = None
        for m in methods:
            runs = sorted(by_method_query[m][qid], key=lambda r: r["repeat"])
            texts = [str(r["generation"].get("text", "")) for r in runs]
            if check_greedy_repeat_determinism and len(set(texts)) > 1:
                raise BootstrapValidationError(
                    f"Greedy output drifted across repeats for ({m}, {qid})"
                )
            for r in runs:
                rf = _canonical_json(r["references"])
                gc = _derive_gold_cite_indices(r)
                rtf = _canonical_json(
                    {
                        "doc_ids": (r.get("retrieval") or {}).get("doc_ids"),
                        "gold_doc_ids": (r.get("retrieval") or {}).get("gold_doc_ids"),
                    }
                )
                if ref_fp is None:
                    ref_fp = rf
                    ret_fp = rtf
                    query_gold_cites[qid] = gc
                else:
                    if rf != ref_fp:
                        raise BootstrapValidationError(f"Inconsistent references across runs for {qid}")
                    if rtf != ret_fp:
                        raise BootstrapValidationError(f"Inconsistent retrieval context across runs for {qid}")

    gold_present_queries = [
        qid for qid in common_queries if query_gold_cites.get(qid)
    ]

    method_summaries: dict[str, dict[str, Any]] = {}
    per_query_lat_ns: dict[str, list[float]] = {}
    per_query_tps: dict[str, list[float]] = {}
    per_query_sub: dict[str, list[float]] = {}
    per_query_cite_f1_gold: dict[str, list[float]] = {}

    for m in methods:
        q_lats: list[float] = []
        q_ttfts: list[float] = []
        q_tps: list[float] = []
        q_subs: list[float] = []
        q_ems: list[float] = []
        q_f1s: list[float] = []
        q_cf1_gold: list[float] = []
        q_accepts: list[float] = []
        rep_medians_ns: dict[int, list[float]] = defaultdict(list)

        for qid in common_queries:
            runs = sorted(by_method_query[m][qid], key=lambda r: r["repeat"])
            lats = [float(r["generation"]["total_ns"]) for r in runs]
            ttfts = [float(r["generation"]["ttft_ns"]) for r in runs]
            tpss = [
                (r["generation"]["num_tokens"] / (float(r["generation"]["total_ns"]) / 1e9))
                for r in runs
            ]
            for r in runs:
                rep_medians_ns[r["repeat"]].append(float(r["generation"]["total_ns"]))

            q_lats.append(float(np.median(lats)))
            q_ttfts.append(float(np.median(ttfts)))
            q_tps.append(float(np.median(tpss)))
            q_accepts.append(
                float(np.median([float(r["generation"].get("mean_accept_len", 0.0)) for r in runs]))
            )

            rep0 = runs[0]
            text = str(rep0["generation"].get("text", ""))
            refs = [str(x) for x in rep0["references"]]
            q_subs.append(substring_match(text, refs))
            q_ems.append(exact_match(text, refs))
            q_f1s.append(token_f1(text, refs))
            gc = query_gold_cites.get(qid)
            if gc:
                _, _, cf1 = citation_precision_recall(text, gc)
                q_cf1_gold.append(cf1)

        per_query_lat_ns[m] = q_lats
        per_query_tps[m] = q_tps
        per_query_sub[m] = q_subs
        per_query_cite_f1_gold[m] = q_cf1_gold

        rep_med_vals = [float(np.median(rep_medians_ns[r])) for r in sorted(rep_medians_ns)]
        drift_ratio = (max(rep_med_vals) / min(rep_med_vals)) if min(rep_med_vals) > 0 else 1.0

        method_summaries[m] = {
            "n_queries": len(common_queries),
            "n_repeats": n_repeats,
            "gold_in_top_k_queries": len(gold_present_queries),
            "gold_in_top_k_rate": round(len(gold_present_queries) / max(1, len(common_queries)), 4),
            "sub_acc": round(float(np.mean(q_subs)), 4),
            "exact_match": round(float(np.mean(q_ems)), 4),
            "token_f1": round(float(np.mean(q_f1s)), 4),
            "cite_f1_gold_present": round(float(np.mean(q_cf1_gold)), 4) if q_cf1_gold else None,
            "mean_accept_len": round(float(np.mean(q_accepts)), 4),
            "latency_ms": bootstrap_1d_median(
                [x / 1e6 for x in q_lats], n_resamples=n_resamples, seed=seed
            ),
            "ttft_ms": bootstrap_1d_median(
                [x / 1e6 for x in q_ttfts], n_resamples=n_resamples, seed=seed + 1
            ),
            "tps": bootstrap_1d_median(q_tps, n_resamples=n_resamples, seed=seed + 2),
            "repeat_median_drift_ratio": round(drift_ratio, 4),
        }

    # Build UNIQUE unordered-pair comparison list (eliminating duplicate reverse baseline pairs!)
    # and apply Holm-Bonferroni ONCE per global outcome family (speedup, sub_acc, cite_f1_gold_present).
    paired_comparisons: dict[str, dict[str, Any]] = {}
    unique_pairs: list[tuple[str, str]] = []  # (baseline, method)
    seen_unordered: set[frozenset[str]] = set()
    for base in baseline_methods:
        if base not in by_method_query:
            continue
        for m in methods:
            if m == base:
                continue
            pair_key = frozenset((base, m))
            if pair_key in seen_unordered:
                continue
            seen_unordered.add(pair_key)
            unique_pairs.append((base, m))

    speed_pvals: list[float] = []
    sub_pvals: list[float] = []
    cf1_pvals: list[float] = []
    cf1_pair_indices: list[int] = []

    for idx_p, (base, m) in enumerate(unique_pairs):
        sp = paired_log_ratio_speedup_ci(
            per_query_lat_ns[base], per_query_lat_ns[m], n_resamples=n_resamples, seed=seed
        )
        sub_ci = paired_bootstrap_ci(
            per_query_sub[m], per_query_sub[base], n_resamples=n_resamples, seed=seed
        )
        entry: dict[str, Any] = {
            "speedup_vs_baseline": sp,
            "sub_acc_diff_vs_baseline": {k: round(float(v), 6) for k, v in sub_ci.items()},
        }
        speed_pvals.append(sp["p_value"])
        sub_pvals.append(float(sub_ci["p_value"]))
        if gold_present_queries:
            cf1_ci = paired_bootstrap_ci(
                per_query_cite_f1_gold[m],
                per_query_cite_f1_gold[base],
                n_resamples=n_resamples,
                seed=seed,
            )
            entry["cite_f1_gold_present_diff_vs_baseline"] = {
                k: round(float(v), 6) for k, v in cf1_ci.items()
            }
            cf1_pvals.append(float(cf1_ci["p_value"]))
            cf1_pair_indices.append(idx_p)
        paired_comparisons.setdefault(f"vs_{base}", {})[m] = entry

    adj_speed = holm_bonferroni(speed_pvals)
    adj_sub = holm_bonferroni(sub_pvals)
    adj_cf1 = holm_bonferroni(cf1_pvals)

    for idx_p, (base, m) in enumerate(unique_pairs):
        paired_comparisons[f"vs_{base}"][m]["speedup_vs_baseline"]["p_value_holm"] = round(
            adj_speed[idx_p], 6
        )
        paired_comparisons[f"vs_{base}"][m]["sub_acc_diff_vs_baseline"]["p_value_holm"] = round(
            adj_sub[idx_p], 6
        )
    for local_j, idx_p in enumerate(cf1_pair_indices):
        base, m = unique_pairs[idx_p]
        paired_comparisons[f"vs_{base}"][m]["cite_f1_gold_present_diff_vs_baseline"][
            "p_value_holm"
        ] = round(adj_cf1[local_j], 6)

    return {
        "hardware": hw_info,
        "config": cfg_info,
        "n_queries": len(common_queries),
        "n_repeats": n_repeats,
        "gold_in_top_k_queries": len(gold_present_queries),
        "n_resamples": n_resamples,
        "seed": seed,
        "fwer_family_definition": f"global Holm-Bonferroni per outcome across {len(unique_pairs)} unique paired method contrasts",
        "methods": method_summaries,
        "paired_comparisons": paired_comparisons,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Offline CPU-only bootstrap & quality recomputation from speclock.item.v1 JSONL."
    )
    parser.add_argument("--jsonl", type=Path, nargs="+", required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--n-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records = load_and_validate_items(args.jsonl, manifest_path=args.manifest)
    report = analyze_items(records, n_resamples=args.n_resamples, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
