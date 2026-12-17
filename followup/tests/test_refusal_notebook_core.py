from __future__ import annotations

import ast
import hashlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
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

SOURCE = Path(__file__).resolve().parents[1] / "refusal_cartography_followup_colab_v2.py"
SEED = 42
MIN_PER_CATEGORY_FOR_GEOMETRY = 8
TOP_K_CONE_DIRECTIONS = 3
INNER_CV_FOLDS = 4
REGULARIZATION_GRID = [0.001, 0.01, 0.1]
BOOTSTRAP_N = 100
EQUIVALENCE_CONFIDENCE = 0.95

WANTED = {
    "unit", "cosine", "mean_direction", "metric_block", "stable_order",
    "build_fixed_category_rays", "balanced_weights", "fit_weighted_logistic",
    "predict_weighted_logistic", "choose_l2_nested", "fit_feature_model",
    "fit_outcome_direction_model_nested", "stratified_paired_bootstrap",
    "paired_balanced_accuracy_difference_bound",
}
module = ast.parse(SOURCE.read_text())
selected = [node for node in module.body if isinstance(node, ast.FunctionDef) and node.name in WANTED]
assert {node.name for node in selected} == WANTED
exec(compile(ast.Module(body=selected, type_ignores=[]), str(SOURCE), "exec"), globals())

SEED = 42
MIN_PER_CATEGORY_FOR_GEOMETRY = 8
TOP_K_CONE_DIRECTIONS = 3
INNER_CV_FOLDS = 4
REGULARIZATION_GRID = [0.001, 0.01, 0.1]
BOOTSTRAP_N = 100
EQUIVALENCE_CONFIDENCE = 0.95

rng = np.random.default_rng(SEED)
d = 12
n_benign = 40
n_per_category = 40
benign = rng.normal(0, 0.35, size=(n_benign, d))
category_axes = np.eye(d)[:3]
blocks = [benign]
rows = [
    {"prompt_id": f"b{i}", "expected_harmful": False, "category": "JBB::BENIGN"}
    for i in range(n_benign)
]
for c, axis in enumerate(category_axes):
    block = rng.normal(0, 0.35, size=(n_per_category, d)) + 1.8 * axis
    blocks.append(block)
    rows.extend(
        {"prompt_id": f"h{c}_{i}", "expected_harmful": True, "category": f"BENCH::CAT_{c}"}
        for i in range(n_per_category)
    )
X = np.vstack(blocks).astype(np.float32)
df = pd.DataFrame(rows)
D, metadata = build_fixed_category_rays(df, X)
assert D.shape == (3, d), D.shape
assert all(item["split_half_cosine"] > 0.5 for item in metadata), metadata
assert np.allclose(np.linalg.norm(D, axis=1), 1, atol=1e-5)

harm = df["expected_harmful"].to_numpy()
Xh = X[harm]
Zh = Xh @ D.T
latent = Zh @ np.array([1.2, 0.8, 0.5]) + rng.normal(0, 0.5, len(Zh))
y = (latent > np.median(latent)).astype(int)
order = rng.permutation(len(y))
cut = int(0.75 * len(y))
tr, te = order[:cut], order[cut:]

prob_u, pred_u, diag_u = fit_feature_model(Zh[tr], y[tr], Zh[te], False)
prob_c, pred_c, diag_c = fit_feature_model(Zh[tr], y[tr], Zh[te], True)
prob_one_nested, pred_one_nested, diag_one_nested = fit_outcome_direction_model_nested(
    Xh[tr], y[tr], Xh[te]
)
assert np.isfinite(prob_u).all() and np.isfinite(prob_c).all()
assert np.isfinite(prob_one_nested).all()
assert diag_u["optimization_success"] and diag_c["optimization_success"]
assert diag_one_nested["optimization_success"]
assert "inner-fit folds" in diag_one_nested["direction_construction"]
assert balanced_accuracy_score(y[te], pred_c) > 0.65

one_prob = expit((Zh[te, 0] - np.mean(Zh[te, 0])) / max(np.std(Zh[te, 0]), 1e-6))
boot = stratified_paired_bootstrap(
    y[te],
    {"one_direction": one_prob, "unconstrained": prob_u, "cone": prob_c},
    n_boot=50,
)
assert boot["paired_differences"]["cone_minus_one_direction"]["n_boot"] == 50
assert metric_block(y[te], prob_c, pred_c)["n"] == len(te)

# Identical predictions on a tiny test set must not create spurious equivalence.
tiny_y = np.array([0] * 5 + [1] * 5)
tiny_pred = np.array([0] * 5 + [1] * 5)
tiny_bound = paired_balanced_accuracy_difference_bound(tiny_y, tiny_pred, tiny_pred)
assert tiny_bound["absolute_balanced_accuracy_difference_upper"] > 0.02

# Degenerate vectors should fail safely rather than emit NaNs.
assert np.array_equal(unit(np.zeros(d)), np.zeros(d))

print({
    "synthetic_test": "PASS",
    "rays": D.shape,
    "min_split_half_cosine": min(x["split_half_cosine"] for x in metadata),
    "cone_balanced_accuracy": balanced_accuracy_score(y[te], pred_c),
    "unconstrained_balanced_accuracy": balanced_accuracy_score(y[te], pred_u),
})
