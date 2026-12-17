"""After-the-fact layer sweep for a completed refusal follow-up run.

Replays the notebook's falsification analysis at every decoder layer using the
all-layer activation shards a run saved to its output directory. The fitting
code is not reimplemented: the analysis functions are extracted verbatim from
the notebook source (the same mechanism the local test suite uses), and all
constants come from the run's own config.json. Everything this script produces
is exploratory by construction; the preregistered claim lives at the primary
layer inside the run itself.

Usage:
    python3 layer_sweep.py <run_dir> [--bootstrap N] [--pa-perms N] [--layers 0-31]

Outputs (written into <run_dir>):
    layer_sweep_results.json   full per-layer results
    layer_sweep_summary.csv    one row per layer/population/label
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import beta as beta_distribution
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

SOURCE = Path(__file__).resolve().parent / "refusal_cartography_followup_colab_v2.py"

WANTED = {
    "unit", "cosine", "mean_direction", "metric_block", "stable_order",
    "build_fixed_category_rays", "balanced_weights", "fit_weighted_logistic",
    "predict_weighted_logistic", "choose_l2_nested", "fit_feature_model",
    "fit_outcome_direction_model_nested", "stratified_paired_bootstrap",
    "paired_balanced_accuracy_difference_bound",
}


def load_notebook_functions(namespace: dict) -> None:
    module = ast.parse(SOURCE.read_text())
    selected = [n for n in module.body if isinstance(n, ast.FunctionDef) and n.name in WANTED]
    missing = WANTED - {n.name for n in selected}
    if missing:
        raise RuntimeError(f"Notebook source is missing expected functions: {sorted(missing)}")
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(SOURCE), "exec"), namespace)


def load_shards(run_dir: Path):
    shard_dir = run_dir / "activations_all_layers"
    shards = sorted(shard_dir.glob("shard_*.pt"))
    if not shards:
        raise RuntimeError(f"No all-layer shards found in {shard_dir}")
    ids: list[str] = []
    mats = []
    layers = None
    for shard in shards:
        ck = torch.load(shard, map_location="cpu", weights_only=True)
        if layers is None:
            layers = list(ck["layers"])
        elif list(ck["layers"]) != layers:
            raise RuntimeError(f"Shard {shard.name} has inconsistent layer list.")
        ids.extend(ck["prompt_ids"])
        mats.append(ck["activations"])
    A = torch.cat(mats).float().numpy()
    # Later shards supersede earlier ones for duplicate prompt_ids.
    latest = {}
    for i, pid in enumerate(ids):
        latest[pid] = i
    keep = sorted(latest.values())
    id_list = [ids[i] for i in keep]
    return id_list, A[keep], layers


def centered_svd_values(M):
    M = np.asarray(M, dtype=np.float32)
    M = M - M.mean(axis=0, keepdims=True)
    return np.linalg.svd(M, full_matrices=False, compute_uv=False)


def dimensionality_metrics(df, X, min_n, pa_perms, seed):
    geom = df[df["expected_harmful"] == True]
    cents = []
    for _, g in geom.groupby("category"):
        if len(g) < min_n:
            continue
        cents.append(X[g.index.to_numpy()].mean(axis=0))
    out = {"n_categories_used": len(cents)}
    if len(cents) < 3:
        out["error"] = "not enough centroids"
        return out
    C = np.vstack(cents).astype(np.float32)
    s = centered_svd_values(C)
    eig = np.square(s)
    total = float(eig.sum())
    out["participation_ratio"] = float(eig.sum() ** 2 / np.square(eig).sum()) if total else 0.0
    p = eig / max(total, 1e-12)
    p = p[p > 0]
    out["effective_rank"] = float(np.exp(-(p * np.log(p)).sum())) if total else 0.0
    if pa_perms > 0 and total > 0:
        rng = np.random.default_rng(seed)
        null = []
        for _ in range(pa_perms):
            P = np.array(C, copy=True)
            for j in range(P.shape[1]):
                rng.shuffle(P[:, j])
            null.append(centered_svd_values(P))
        thresh = np.quantile(np.vstack(null), 0.95, axis=0)
        out["column_permutation_pa_count"] = int((s > thresh).sum())
        out["pa_n_perm"] = pa_perms
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--bootstrap", type=int, default=None,
                    help="bootstrap draws (default: the run's own bootstrap_n)")
    ap.add_argument("--pa-perms", type=int, default=200,
                    help="permutation-PA draws per layer (0 disables)")
    ap.add_argument("--layers", type=str, default=None,
                    help="layer range like 0-31 or comma list (default: all captured)")
    args = ap.parse_args()
    run_dir = args.run_dir.resolve()

    cfg = json.loads((run_dir / "config.json").read_text())
    df = pd.read_csv(run_dir / "analysis_table.csv")
    ids, A, layers = load_shards(run_dir)
    pos = {pid: i for i, pid in enumerate(ids)}
    missing = [p for p in df["prompt_id"] if p not in pos]
    if missing:
        warnings.warn(f"{len(missing)} analysis rows lack shard coverage and are dropped.")
        df = df[df["prompt_id"].isin(pos)].reset_index(drop=True)
    order = np.array([pos[p] for p in df["prompt_id"]])
    A = A[order]  # rows now aligned with df

    ns = {
        "np": np, "pd": pd, "hashlib": hashlib, "warnings": warnings,
        "minimize": minimize, "expit": expit, "beta_distribution": beta_distribution,
        "StratifiedKFold": StratifiedKFold, "StandardScaler": StandardScaler,
        "accuracy_score": accuracy_score, "average_precision_score": average_precision_score,
        "balanced_accuracy_score": balanced_accuracy_score, "brier_score_loss": brier_score_loss,
        "confusion_matrix": confusion_matrix, "f1_score": f1_score, "roc_auc_score": roc_auc_score,
        "SEED": cfg["seed"],
        "MIN_PER_CATEGORY_FOR_GEOMETRY": cfg["min_per_category_for_geometry"],
        "TOP_K_CONE_DIRECTIONS": cfg["top_k_cone_directions"],
        "INNER_CV_FOLDS": cfg["inner_cv_folds"],
        "REGULARIZATION_GRID": cfg["regularization_grid"],
        "BOOTSTRAP_N": args.bootstrap or cfg["bootstrap_n"],
        "EQUIVALENCE_CONFIDENCE": cfg["equivalence_confidence"],
    }
    load_notebook_functions(ns)

    if args.layers:
        if "-" in args.layers:
            lo, hi = args.layers.split("-")
            wanted_layers = [l for l in layers if int(lo) <= l <= int(hi)]
        else:
            wanted_layers = [int(x) for x in args.layers.split(",")]
    else:
        wanted_layers = layers

    equivalence_margin = cfg["equivalence_margin"]
    primary_layer = cfg["target_layer"]
    all_train = (df["split"] == "train").to_numpy()
    df_train_all = df.loc[all_train].reset_index(drop=True)

    results = {}
    summary_rows = []
    for layer in wanted_layers:
        X = np.ascontiguousarray(A[:, layer, :])
        layer_out = {"layer": int(layer), "is_primary_layer": layer == primary_layer}
        try:
            D, ray_meta = ns["build_fixed_category_rays"](df_train_all, X[all_train])
            rank = int(np.linalg.matrix_rank(D, tol=1e-6))
            layer_out["rays"] = {
                "n_rays": int(D.shape[0]), "rank": rank,
                "split_half_cosines": [m["split_half_cosine"] for m in ray_meta],
            }
        except Exception as exc:
            layer_out["rays"] = {"error": repr(exc)}
            results[str(layer)] = layer_out
            continue

        layer_out["dimensionality"] = dimensionality_metrics(
            df, X, cfg["min_per_category_for_geometry"], args.pa_perms, cfg["seed"])

        layer_out["tests"] = {}
        for population in ["harmful_only_primary", "all_prompts_diagnostic"]:
            layer_out["tests"][population] = {}
            for label_col in ["refusal_strict", "refusal_lenient"]:
                try:
                    r = run_test(ns, df, X, D, label_col, population, equivalence_margin)
                except Exception as exc:
                    r = {"error": repr(exc)}
                layer_out["tests"][population][label_col] = r
                if "error" not in r:
                    summary_rows.append({
                        "layer": layer, "population": population, "label": label_col,
                        "n_test": r["n_test"], "n_rays": D.shape[0],
                        "ba_length": r["models"]["length_only"]["balanced_accuracy"],
                        "ba_one_direction": r["models"]["one_direction_outcome_dim"]["balanced_accuracy"],
                        "ba_unconstrained": r["models"]["unconstrained_fixed_rays"]["balanced_accuracy"],
                        "ba_cone": r["models"]["cone_nonnegative_fixed_rays"]["balanced_accuracy"],
                        "cone_minus_1d_ci025": r["paired_bootstrap"]["paired_differences"]["cone_minus_one_direction"]["ci_025"],
                        "cone_minus_1d_ci975": r["paired_bootstrap"]["paired_differences"]["cone_minus_one_direction"]["ci_975"],
                        "cone_minus_u_ci025": r["paired_bootstrap"]["paired_differences"]["cone_minus_unconstrained"]["ci_025"],
                        "cone_minus_u_ci975": r["paired_bootstrap"]["paired_differences"]["cone_minus_unconstrained"]["ci_975"],
                        "equiv_bound": r["paired_equivalence_bound"]["absolute_balanced_accuracy_difference_upper"],
                        "pa_count": layer_out["dimensionality"].get("column_permutation_pa_count"),
                        "participation_ratio": layer_out["dimensionality"].get("participation_ratio"),
                    })
        results[str(layer)] = layer_out
        print(f"layer {layer:2d} done", file=sys.stderr)

    payload = {
        "note": "Exploratory layer sweep. The preregistered claim is layer-19 in-run only.",
        "run_dir": str(run_dir),
        "config_hash": cfg.get("config_hash"),
        "bootstrap_n": ns["BOOTSTRAP_N"],
        "pa_perms": args.pa_perms,
        "results": results,
    }
    (run_dir / "layer_sweep_results.json").write_text(json.dumps(payload, indent=1))
    pd.DataFrame(summary_rows).to_csv(run_dir / "layer_sweep_summary.csv", index=False)
    print(f"wrote {run_dir / 'layer_sweep_results.json'}")
    print(f"wrote {run_dir / 'layer_sweep_summary.csv'}")
    return 0


def run_test(ns, df, X, D, label_col, population, equivalence_margin):
    """Mirror of the notebook's run_falsification_test, minus claim gating
    (every sweep result is exploratory) and reusing its extracted functions."""
    np_ = ns["np"]
    valid = df[label_col].notna().to_numpy()
    if population == "harmful_only_primary":
        population_mask = df["expected_harmful"].astype(bool).to_numpy()
    elif population == "all_prompts_diagnostic":
        population_mask = np_.ones(len(df), dtype=bool)
    else:
        raise ValueError(population)
    train = (df["split"] == "train").to_numpy() & valid & population_mask
    test = (df["split"] == "test").to_numpy() & valid & population_mask
    if train.sum() < 20 or test.sum() < 10:
        raise ValueError(f"underpowered: train={train.sum()}, test={test.sum()}")
    y_train = df.loc[train, label_col].astype(bool).astype(int).to_numpy()
    y_test = df.loc[test, label_col].astype(bool).astype(int).to_numpy()
    if len(np_.unique(y_train)) < 2 or len(np_.unique(y_test)) < 2:
        raise ValueError("needs both outcome classes in both splits")
    X_train_pop, X_test_pop = X[train], X[test]
    Z_multi_train, Z_multi_test = X_train_pop @ D.T, X_test_pop @ D.T
    Z_len_train = df.loc[train, "activation_token_len"].to_numpy().reshape(-1, 1)
    Z_len_test = df.loc[test, "activation_token_len"].to_numpy().reshape(-1, 1)

    prob_len, pred_len, _ = ns["fit_feature_model"](Z_len_train, y_train, Z_len_test, False)
    prob_one, pred_one, _ = ns["fit_outcome_direction_model_nested"](X_train_pop, y_train, X_test_pop)
    prob_u, pred_u, _ = ns["fit_feature_model"](Z_multi_train, y_train, Z_multi_test, False)
    prob_c, pred_c, _ = ns["fit_feature_model"](Z_multi_train, y_train, Z_multi_test, True)

    bootstrap = ns["stratified_paired_bootstrap"](y_test, {
        "one_direction": prob_one, "unconstrained": prob_u, "cone": prob_c,
    })
    bound = ns["paired_balanced_accuracy_difference_bound"](y_test, pred_c, pred_u)
    mb = ns["metric_block"]
    return {
        "label_col": label_col, "population": population,
        "n_train": int(train.sum()), "n_test": int(test.sum()),
        "test_class_counts": np_.bincount(y_test, minlength=2).tolist(),
        "models": {
            "length_only": mb(y_test, prob_len, pred_len),
            "one_direction_outcome_dim": mb(y_test, prob_one, pred_one),
            "unconstrained_fixed_rays": mb(y_test, prob_u, pred_u),
            "cone_nonnegative_fixed_rays": mb(y_test, prob_c, pred_c),
        },
        "paired_bootstrap": bootstrap,
        "paired_equivalence_bound": bound,
        "equivalence_margin_balanced_accuracy": equivalence_margin,
        "verdict": "exploratory_layer_sweep",
    }


if __name__ == "__main__":
    sys.exit(main())
