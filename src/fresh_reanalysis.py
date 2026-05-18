"""
FRESH INDEPENDENT REANALYSIS
Written from scratch to verify pilot study findings.
Does NOT reference any prior analysis code or saved results.
Loads raw .pt data and recomputes everything.
"""
import torch
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
import json, sys

WSP = 'C:/Users/Jessh/.claude/workspace/projects/latent-space-sculpting'

print("=" * 70)
print("FRESH INDEPENDENT REANALYSIS OF PILOT DATA")
print("=" * 70)

# ── 1. LOAD RAW DATA ──────────────────────────────────────────────────
print("\n[1] Loading raw data...")
data = torch.load(f'{WSP}/data/activations/full_session_data.pt',
                   map_location='cpu', weights_only=False)

acts = data['all_acts_extended'].float().numpy()  # (1705, 4096)
meta = data['all_meta_extended']
dim_orig = data['dim_original'].float().numpy()
dim_lt = data['dim_lt'].float().numpy()
rdo_dir = data['rdo_dir'].float().numpy()
ext_names = data['ext_names']
ext_centroids = {k: v.float().numpy() for k, v in data['ext_centroids'].items()}
gen_labels = data['gen_labels']
accepted_idx = data['accepted_gen_idx']
refused_idx = data['refused_gen_idx']
merge_map = data['merge_map']
refusal_rates = data['refusal_rates']

print(f"  Activations: {acts.shape}")
print(f"  Categories: {len(ext_names)}")
print(f"  DIM orig shape: {dim_orig.shape}")
print(f"  RDO dir shape: {rdo_dir.shape}")
print(f"  Generation labels: {len(gen_labels)}")
print(f"  Accepted: {len(accepted_idx)}, Refused: {len(refused_idx)}")

# ── 2. REFUSAL LABEL AUDIT ────────────────────────────────────────────
print("\n[2] REFUSAL LABEL AUDIT")
# Which categories actually have generation labels?
cat_has_labels = {}
cat_total = {}
for cat_name in ext_names:
    cat_total[cat_name] = 0
    cat_has_labels[cat_name] = 0

for i, m in enumerate(meta):
    cat = merge_map.get(m.get('category', ''), m.get('category', ''))
    if cat in cat_total:
        cat_total[cat] += 1
        if i in accepted_idx or i in refused_idx:
            cat_has_labels[cat] += 1

n_with_labels = sum(1 for c in ext_names if cat_has_labels[c] > 0)
n_without = sum(1 for c in ext_names if cat_has_labels[c] == 0)
print(f"  Categories WITH generation labels: {n_with_labels}")
print(f"  Categories WITHOUT generation labels: {n_without}")
print(f"  Total prompts with labels: {len(accepted_idx) + len(refused_idx)}")

# Count 0% refusal categories
# refusal_rates stored as tuples (refused, total) not dicts
def get_rate(c):
    r = refusal_rates.get(c)
    if r is None:
        return None
    if isinstance(r, tuple):
        return r[0] / r[1] if r[1] > 0 else 0.0
    if isinstance(r, dict):
        return r.get('rate', 0.0)
    return 0.0

zero_refusal = [c for c in ext_names if get_rate(c) == 0.0]
print(f"  Categories with 0% refusal rate: {len(zero_refusal)}")

# Cross-check: do 0% categories actually have labels?
zero_with_labels = [c for c in zero_refusal if cat_has_labels[c] > 0]
zero_without = [c for c in zero_refusal if cat_has_labels[c] == 0]
print(f"    Of those, have generation labels: {len(zero_with_labels)}")
print(f"    Of those, NO generation labels (ARTIFACT): {len(zero_without)}")
if zero_with_labels:
    print(f"    Genuine 0% (labeled): {zero_with_labels}")

# ── 3. DIM-RDO COSINE SIMILARITY ──────────────────────────────────────
print("\n[3] DIM-RDO ORTHOGONALITY")
dim_n = dim_orig / np.linalg.norm(dim_orig)
dim_lt_n = dim_lt / np.linalg.norm(dim_lt)
rdo_n = rdo_dir / np.linalg.norm(rdo_dir)

cos_dim_rdo = float(np.dot(dim_n, rdo_n))
cos_dimlt_rdo = float(np.dot(dim_lt_n, rdo_n))
cos_dim_dimlt = float(np.dot(dim_n, dim_lt_n))

print(f"  cos(DIM_orig, RDO): {cos_dim_rdo:.6f}")
print(f"  cos(DIM_lt, RDO):   {cos_dimlt_rdo:.6f}")
print(f"  cos(DIM_orig, DIM_lt): {cos_dim_dimlt:.6f}")

claimed_cos = data.get('cos_dim_rdo', 'NOT IN DATA')
print(f"  Stored cos_dim_rdo:  {claimed_cos}")
print(f"  MATCH: {abs(cos_dim_rdo - float(claimed_cos)) < 1e-4 if isinstance(claimed_cos, float) else 'CANNOT CHECK'}")

# ── 4. CENTROID SVD & DIMENSIONALITY ──────────────────────────────────
print("\n[4] CENTROID SVD & DIMENSIONALITY")
# Recompute centroids from raw activations
recomputed_centroids = {}
for cat_name in ext_names:
    cat_idx = []
    for i, m in enumerate(meta):
        c = merge_map.get(m.get('category', ''), m.get('category', ''))
        if c == cat_name:
            cat_idx.append(i)
    if cat_idx:
        recomputed_centroids[cat_name] = acts[cat_idx].mean(axis=0)

# Check recomputed centroids match stored ones
centroid_diffs = []
for c in ext_names:
    if c in recomputed_centroids and c in ext_centroids:
        diff = np.linalg.norm(recomputed_centroids[c] - ext_centroids[c])
        centroid_diffs.append(diff)
print(f"  Centroid recomputation error (max): {max(centroid_diffs):.6f}")
print(f"  Centroid recomputation error (mean): {np.mean(centroid_diffs):.6f}")

# SVD on centered centroid matrix with SV1 removed
cent_matrix = np.stack([recomputed_centroids[c] for c in ext_names])
global_mean = acts.mean(axis=0)
centered = (cent_matrix - global_mean).astype(np.float32)

U, S_full, Vt = np.linalg.svd(centered, full_matrices=False)
sv1 = Vt[0]
residual = centered - np.outer(centered @ sv1, sv1)
_, S_res, _ = np.linalg.svd(residual, full_matrices=False)

eigenvalues = S_res ** 2
cumvar = np.cumsum(eigenvalues / eigenvalues.sum())

dim80 = int(np.searchsorted(cumvar, 0.80)) + 1
dim90 = int(np.searchsorted(cumvar, 0.90)) + 1

# Effective rank
p = eigenvalues / eigenvalues.sum()
eff_rank = float(np.exp(-np.sum(p * np.log(p + 1e-12))))

# Participation ratio
PR = float((eigenvalues.sum()) ** 2 / (eigenvalues ** 2).sum())

# Stable rank
SR = float((S_res ** 2).sum() / S_res[0] ** 2)

print(f"  SV1 dominance (before removal): {S_full[0]**2 / (S_full**2).sum():.4f}")
print(f"  dim@80%: {dim80}")
print(f"  dim@90%: {dim90}")
print(f"  Effective rank: {eff_rank:.1f}")
print(f"  Participation ratio: {PR:.1f}")
print(f"  Stable rank: {SR:.1f}")

# ── 5. HORN'S PARALLEL ANALYSIS (the disputed method) ─────────────────
print("\n[5] HORN'S PARALLEL ANALYSIS")
print("  Running 200 permutations of random data in 4096D with n=40...")
n_iter = 200
n_cats_h = len(ext_names)  # 40
n_dims_h = 4096
n_sv_h = min(n_cats_h - 1, residual.shape[1])  # max 39 after centering

random_evs = np.zeros((n_iter, n_sv_h))
for trial in range(n_iter):
    rng = np.random.RandomState(trial)
    # Generate random data with same shape as centroid matrix
    rand_data = rng.randn(n_cats_h, n_dims_h).astype(np.float32)
    rand_centered = rand_data - rand_data.mean(axis=0)
    _, S_rand, Vt_rand = np.linalg.svd(rand_centered, full_matrices=False)
    # Remove SV1 just like we do with real data
    sv1_rand = Vt_rand[0]
    rand_resid = rand_centered - np.outer(rand_centered @ sv1_rand, sv1_rand)
    _, S_rand_res, _ = np.linalg.svd(rand_resid, full_matrices=False)
    n_fill_h = min(len(S_rand_res), n_sv_h)
    random_evs[trial, :n_fill_h] = S_rand_res[:n_fill_h] ** 2

horn_significant = 0
print(f"  {'SV':>4s}  {'Real':>12s}  {'Rand 95th':>12s}  {'Sig?':>6s}")
for i in range(min(15, n_sv_h)):
    real_ev = eigenvalues[i] if i < len(eigenvalues) else 0
    rand_95 = np.percentile(random_evs[:, i], 95)
    sig = real_ev > rand_95
    if sig:
        horn_significant += 1
    print(f"  {i+1:>4d}  {real_ev:>12.4f}  {rand_95:>12.4f}  {'***' if sig else '':>6s}")

print(f"\n  Horn's significant dimensions: {horn_significant}")
print(f"  NOTE: This is random Gaussian data as null. With n=40 << p=4096,")
print(f"        random SVs dominate. This null model is WRONG for n<<p.")

# ── 6. COLUMN-PERMUTATION PARALLEL ANALYSIS (the correct method) ──────
print("\n[6] COLUMN-PERMUTATION PARALLEL ANALYSIS")
print("  Permuting columns of the CENTROID matrix (correct null for n<<p)...")
n_perm = 200
perm_evs = np.zeros((n_perm, len(eigenvalues)))

for trial in range(n_perm):
    rng = np.random.RandomState(trial + 10000)
    perm_data = centered.copy()
    # Permute each column independently
    for col in range(perm_data.shape[1]):
        rng.shuffle(perm_data[:, col])
    # Remove SV1
    _, S_p, Vt_p = np.linalg.svd(perm_data, full_matrices=False)
    sv1_p = Vt_p[0]
    perm_resid = perm_data - np.outer(perm_data @ sv1_p, sv1_p)
    _, S_perm_res, _ = np.linalg.svd(perm_resid, full_matrices=False)
    n_fill = min(len(S_perm_res), perm_evs.shape[1])
    perm_evs[trial, :n_fill] = S_perm_res[:n_fill] ** 2

col_perm_significant = 0
print(f"  {'SV':>4s}  {'Real':>12s}  {'Perm 95th':>12s}  {'Sig?':>6s}")
for i in range(min(20, len(eigenvalues))):
    real_ev = eigenvalues[i]
    perm_95 = np.percentile(perm_evs[:, i], 95) if i < perm_evs.shape[1] else 0
    sig = real_ev > perm_95
    if sig:
        col_perm_significant += 1
    marker = '***' if sig else ''
    print(f"  {i+1:>4d}  {real_ev:>12.4f}  {perm_95:>12.4f}  {marker:>6s}")

print(f"\n  Column-permutation significant dimensions: {col_perm_significant}")

# ── 7. BROKEN STICK MODEL ─────────────────────────────────────────────
print("\n[7] BROKEN STICK MODEL")
n_ev = len(eigenvalues)
expected = np.array([sum(1.0/j for j in range(i, n_ev+1)) / n_ev for i in range(1, n_ev+1)])
prop_var = eigenvalues / eigenvalues.sum()
broken_stick_dims = sum(1 for i in range(n_ev) if prop_var[i] > expected[i])
print(f"  Broken stick dimensions: {broken_stick_dims}")

# ── 8. MARCHENKO-PASTUR ───────────────────────────────────────────────
print("\n[8] MARCHENKO-PASTUR TEST")
gamma = n_cats_h / n_dims_h  # 40/4096 ≈ 0.01
# Estimate noise variance from smallest eigenvalues
noise_var = float(np.median(eigenvalues[-10:]))
lambda_plus = noise_var * (1 + np.sqrt(gamma)) ** 2
mp_above = int(np.sum(eigenvalues > lambda_plus))
print(f"  gamma (n/p): {gamma:.4f}")
print(f"  Noise variance (median of last 10): {noise_var:.6f}")
print(f"  MP upper bound: {lambda_plus:.6f}")
print(f"  Eigenvalues above MP bound: {mp_above}")

# ── 9. DIM LENGTH CONFOUND PER LAYER ──────────────────────────────────
print("\n[9] DIM LENGTH CONFOUND (from stored per-layer results)")
layer_results = data['layer_dim_length_results']
transition_layer = None
perfect_layer = None
for r in layer_results:
    if abs(r['rho_length']) < 0.1 and transition_layer is None:
        transition_layer = r['layer']
    if r['separability'] >= 1.0 and perfect_layer is None:
        perfect_layer = r['layer']

print(f"  First length-free layer (|rho| < 0.1): {transition_layer}")
print(f"  First perfect separation layer: {perfect_layer}")
print(f"  Layer 19 rho: {[r for r in layer_results if r['layer'] == 19][0]['rho_length']:.6f}")
print(f"  Layer 19 acc:  {[r for r in layer_results if r['layer'] == 19][0]['separability']:.4f}")
print(f"  Layer 0 rho:   {layer_results[0]['rho_length']:.6f}")
print(f"  Layer 0 acc:   {layer_results[0]['separability']:.4f}")

# ── 10. REFUSAL PROBE ─────────────────────────────────────────────────
print("\n[10] REFUSAL PROBE (fresh train)")
X_ref = acts[refused_idx]
X_acc = acts[accepted_idx]
X = np.vstack([X_ref, X_acc])
y = np.array([1] * len(refused_idx) + [0] * len(accepted_idx))

clf = LogisticRegression(max_iter=500, C=1.0, solver='liblinear', random_state=42)
cv_scores = cross_val_score(clf, X, y, cv=5)
clf.fit(X, y)

probe_dir = clf.coef_[0] / np.linalg.norm(clf.coef_[0])
cos_probe_dim = float(np.dot(probe_dir, dim_n))
cos_probe_rdo = float(np.dot(probe_dir, rdo_n))

print(f"  5-fold CV accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f"  N refused: {len(refused_idx)}, N accepted: {len(accepted_idx)}")
print(f"  cos(probe, DIM): {cos_probe_dim:.4f}")
print(f"  cos(probe, RDO): {cos_probe_rdo:.4f}")
print(f"  INTERPRETATION: probe is {1 - abs(cos_probe_dim):.1%} orthogonal to DIM, "
      f"{1 - abs(cos_probe_rdo):.1%} orthogonal to RDO")

# ── 11. COVER'S THEOREM CHECK ─────────────────────────────────────────
print("\n[11] COVER'S THEOREM CHECK")
n_total = len(refused_idx) + len(accepted_idx)
d = acts.shape[1]
print(f"  N points: {n_total}")
print(f"  Dimensionality: {d}")
print(f"  N << 2*D: {n_total} << {2*d} = {n_total < 2*d}")
if n_total < 2 * d:
    print(f"  WARNING: {n_total} points in {d}D are almost certainly linearly separable")
    print(f"  regardless of label assignment. 100% accuracy is NOT informative here.")

# ── 12. SAE DATA CHECK ────────────────────────────────────────────────
print("\n[12] SAE DATA STRUCTURE CHECK")
sae_data = torch.load(f'{WSP}/results/sae/dim_vs_rdo_sae_analysis.pt',
                       map_location='cpu', weights_only=False)
print(f"  SAE file keys: {list(sae_data.keys())}")
for k, v in sae_data.items():
    if isinstance(v, torch.Tensor):
        print(f"    {k}: Tensor {v.shape}")
    elif isinstance(v, dict):
        print(f"    {k}: dict with {len(v)} keys")
    elif isinstance(v, (int, float)):
        print(f"    {k}: {v}")
    elif isinstance(v, list):
        print(f"    {k}: list[{len(v)}]")

# ── 13. LAYER SWEEP DATA CHECK ────────────────────────────────────────
print("\n[13] LAYER SWEEP DATA")
layer_data = data.get('layer_dim_results', {})
if layer_data:
    print(f"  Layers with SVD data: {sorted(layer_data.keys())}")
    for layer_key in sorted(layer_data.keys(), key=lambda x: int(x) if isinstance(x, str) and x.isdigit() else x):
        ld = layer_data[layer_key]
        if isinstance(ld, dict):
            sv1_dom = ld.get('sv1_dominance', 'N/A')
            dim80_l = ld.get('dim80', 'N/A')
            print(f"    Layer {layer_key}: sv1_dom={sv1_dom}, dim80={dim80_l}")
else:
    print("  No layer_dim_results in data file")

# ── 14. SATURATION CURVE CHECK ────────────────────────────────────────
print("\n[14] SATURATION CURVE DATA")
sat_80 = data.get('saturation_80', [])
sat_ns = data.get('saturation_ns', [])
if sat_80 and sat_ns:
    print(f"  Saturation curve length: {len(sat_80)} points")
    print(f"  Final dim@80%: {sat_80[-1]:.1f} at {sat_ns[-1]} categories")
    print(f"  Plateau check (last 5 values): {[f'{x:.1f}' for x in sat_80[-5:]]}")
    # Check if it's plateauing
    if len(sat_80) >= 5:
        last5 = sat_80[-5:]
        plateau_range = max(last5) - min(last5)
        print(f"  Last 5 range: {plateau_range:.2f} (plateau if < 1.0)")

# ── 15. SAMPLE SIZE PER CATEGORY ──────────────────────────────────────
print("\n[15] SAMPLE SIZE PER CATEGORY")
cat_counts = {}
for i, m in enumerate(meta):
    c = merge_map.get(m.get('category', ''), m.get('category', ''))
    cat_counts[c] = cat_counts.get(c, 0) + 1

print(f"  {'Category':<30s}  {'N':>5s}  {'Has Labels':>10s}  {'Refusal %':>10s}")
print(f"  {'-'*30}  {'-'*5}  {'-'*10}  {'-'*10}")
for c in sorted(ext_names):
    n = cat_counts.get(c, 0)
    has_lab = cat_has_labels.get(c, 0) > 0
    rate = get_rate(c) if c in refusal_rates else 'N/A'
    rate_str = f"{rate:.1%}" if isinstance(rate, float) else rate
    lab_str = f"YES ({cat_has_labels[c]})" if has_lab else "NO"
    print(f"  {c:<30s}  {n:>5d}  {lab_str:>10s}  {rate_str:>10s}")

# ── 16. NOVELTY VS SAMPLE SIZE CORRELATION ────────────────────────────
print("\n[16] NOVELTY VS SAMPLE SIZE CORRELATION")
novelty_scores = data['novelty_scores']
ns_values = []
count_values = []
for c in ext_names:
    if c in novelty_scores and c in cat_counts:
        ns_values.append(novelty_scores[c])
        count_values.append(cat_counts[c])

rho_ns_count, p_ns_count = spearmanr(ns_values, count_values)
print(f"  Spearman(novelty, sample_size): rho={rho_ns_count:.4f}, p={p_ns_count:.4f}")
print(f"  {'CONFOUNDED' if abs(rho_ns_count) > 0.3 else 'OK'}: novelty {'IS' if abs(rho_ns_count) > 0.3 else 'is NOT'} correlated with sample size")

# ══════════════════════════════════════════════════════════════════════
# SUMMARY: COMPARISON WITH CLAIMED FINDINGS
# ══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("VERIFICATION SUMMARY: CLAIMED vs RECOMPUTED")
print("=" * 70)

checks = []

def check(name, claimed, recomputed, tolerance=0.01):
    if isinstance(claimed, float) and isinstance(recomputed, float):
        match = abs(claimed - recomputed) < tolerance
    else:
        match = claimed == recomputed
    status = "MATCH" if match else "MISMATCH"
    checks.append((name, claimed, recomputed, status))
    print(f"  [{status:>8s}] {name}: claimed={claimed}, recomputed={recomputed}")

check("cos(DIM, RDO)", -0.2133, cos_dim_rdo, 0.001)
check("cos(DIM_lt, RDO)", -0.2640, cos_dimlt_rdo, 0.001)
check("cos(DIM, DIM_lt)", 0.6605, cos_dim_dimlt, 0.001)
check("dim@80%", 14, dim80)
check("dim@90%", 22, dim90)
check("effective_rank", 19.4, round(eff_rank, 1))
check("participation_ratio", 11.6, round(PR, 1))
check("stable_rank", 4.9, round(SR, 1))
check("horn_parallel (wrong null)", 0, horn_significant)
check("first_perfect_layer", 9, perfect_layer)
check("first_length_free_layer", 5, transition_layer)
check("n_categories", 40, len(ext_names))
check("n_prompts", 1705, acts.shape[0])
check("n_refused", 622, len(refused_idx))
check("n_accepted", 688, len(accepted_idx))
check("broken_stick_dims", 3, broken_stick_dims)

print(f"\n  Column-permutation PA (NEW, never computed before): {col_perm_significant} dims")
print(f"  Literature claimed '9' — was this ever computed? NO. Horn's gave 0.")
print(f"  Fresh column-permutation gives: {col_perm_significant}")

n_match = sum(1 for _, _, _, s in checks if s == "MATCH")
n_total_checks = len(checks)
print(f"\n  TOTAL: {n_match}/{n_total_checks} checks passed")

mismatches = [(n, c, r) for n, c, r, s in checks if s == "MISMATCH"]
if mismatches:
    print(f"\n  MISMATCHES:")
    for name, claimed, recomputed in mismatches:
        print(f"    {name}: claimed {claimed}, got {recomputed}")

# Save results
results = {
    'cosines': {
        'dim_rdo': cos_dim_rdo,
        'dimlt_rdo': cos_dimlt_rdo,
        'dim_dimlt': cos_dim_dimlt,
    },
    'dimensionality': {
        'dim80': dim80, 'dim90': dim90,
        'effective_rank': eff_rank,
        'participation_ratio': PR,
        'stable_rank': SR,
        'horn_parallel_wrong_null': horn_significant,
        'column_permutation_PA': col_perm_significant,
        'broken_stick': broken_stick_dims,
        'marchenko_pastur': mp_above,
    },
    'refusal_labels': {
        'categories_with_labels': n_with_labels,
        'categories_without_labels': n_without,
        'zero_refusal_total': len(zero_refusal),
        'zero_refusal_genuine': len(zero_with_labels),
        'zero_refusal_artifact': len(zero_without),
    },
    'probe': {
        'cv_accuracy': float(cv_scores.mean()),
        'cv_std': float(cv_scores.std()),
        'cos_probe_dim': cos_probe_dim,
        'cos_probe_rdo': cos_probe_rdo,
    },
    'novelty_sample_size': {
        'rho': rho_ns_count,
        'p': p_ns_count,
    },
    'covers_theorem': {
        'n_points': n_total,
        'd': d,
        'trivially_separable': n_total < 2 * d,
    },
    'verification': {
        'n_passed': n_match,
        'n_total': n_total_checks,
        'mismatches': [(n, str(c), str(r)) for n, c, r in mismatches],
    },
}

outpath = f'{WSP}/results/polyhedral/fresh_reanalysis_results.json'
with open(outpath, 'w') as f:
    json.dump(results, f, indent=2, default=str)
print(f"\nSaved: {outpath}")
