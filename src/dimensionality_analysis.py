"""
Alternative dimensionality estimators for refusal geometry analysis.
Methods from physics, psychometrics, signal processing, and neuroscience.
"""
import torch
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics.pairwise import cosine_similarity
from scipy.optimize import curve_fit
import json
import os

WSP = 'C:/Users/Jessh/.claude/workspace/projects/latent-space-sculpting'

def load_data():
    data = torch.load(f'{WSP}/data/activations/full_session_data.pt',
                       map_location='cpu', weights_only=False)
    return data

def get_residual_centroids(data):
    """Get category centroids with SV1 removed."""
    ext_names = data['ext_names']
    ext_centroids = {k: v.numpy().astype(np.float32) for k, v in data['ext_centroids'].items()}
    all_acts = data['all_acts_extended'].numpy().astype(np.float32)

    cent_matrix = np.stack([ext_centroids[c] for c in ext_names])
    global_mean = all_acts.mean(axis=0)
    centered = (cent_matrix - global_mean).astype(np.float32)

    U, S, Vt = np.linalg.svd(centered, full_matrices=False)
    sv1 = Vt[0]
    residual = centered - np.outer(centered @ sv1, sv1)
    _, S_res, _ = np.linalg.svd(residual, full_matrices=False)

    return residual, S_res, ext_names, all_acts

def participation_ratio(eigenvalues_squared):
    """From physics/neuroscience: PR = (sum(lambda))^2 / sum(lambda^2)"""
    return (eigenvalues_squared.sum())**2 / (eigenvalues_squared**2).sum()

def stable_rank(singular_values):
    """From signal processing: SR = ||A||_F^2 / ||A||_2^2"""
    return (singular_values**2).sum() / singular_values[0]**2

def marchenko_pastur_test(singular_values, n_samples, n_dims):
    """From random matrix theory: eigenvalues above MP bound are signal."""
    gamma = n_samples / n_dims
    noise_var = np.median(singular_values[-10:]**2)
    lambda_plus = noise_var * (1 + np.sqrt(gamma))**2
    n_above = np.sum(singular_values**2 > lambda_plus)
    return n_above, lambda_plus, noise_var

def horns_parallel_analysis(singular_values, n_samples, n_dims, n_iter=100):
    """From psychometrics: compare real eigenvalues to random data."""
    n_sv = len(singular_values)
    random_evs = np.zeros((n_iter, n_sv))

    for trial in range(n_iter):
        np.random.seed(trial)
        rand_data = np.random.randn(n_samples, n_dims).astype(np.float32)
        rand_centered = rand_data - rand_data.mean(axis=0)
        _, S_rand, Vt_rand = np.linalg.svd(rand_centered, full_matrices=False)
        sv1_rand = Vt_rand[0]
        rand_resid = rand_centered - np.outer(rand_centered @ sv1_rand, sv1_rand)
        _, S_rand_res, _ = np.linalg.svd(rand_resid, full_matrices=False)
        random_evs[trial, :len(S_rand_res)] = S_rand_res**2

    n_sig = 0
    results = []
    for i in range(n_sv):
        real_ev = singular_values[i]**2
        rand_95 = np.percentile(random_evs[:, i], 95) if i < random_evs.shape[1] else 0
        sig = real_ev > rand_95
        if sig:
            n_sig += 1
        results.append({'sv': i+1, 'real': float(real_ev), 'rand_95': float(rand_95), 'significant': sig})

    return n_sig, results

def detection_refusal_analysis(data):
    """Analyze the detection vs refusal separation."""
    dim_original = data['dim_original'].numpy().astype(np.float32)
    dim_lt = data['dim_lt'].numpy().astype(np.float32)
    rdo_dir = data['rdo_dir'].numpy().astype(np.float32)
    all_acts = data['all_acts_extended'].numpy().astype(np.float32)

    # Normalize
    dim_original = dim_original / np.linalg.norm(dim_original)
    dim_lt = dim_lt / np.linalg.norm(dim_lt)
    rdo_dir = rdo_dir / np.linalg.norm(rdo_dir)

    # Project all activations
    dim_proj = all_acts @ dim_original
    dim_lt_proj = all_acts @ dim_lt
    rdo_proj = all_acts @ rdo_dir

    # Cosines
    cos_dim_rdo = np.dot(dim_original, rdo_dir)
    cos_dimlt_rdo = np.dot(dim_lt, rdo_dir)
    cos_dim_dimlt = np.dot(dim_original, dim_lt)

    return {
        'cos_dim_rdo': float(cos_dim_rdo),
        'cos_dimlt_rdo': float(cos_dimlt_rdo),
        'cos_dim_dimlt': float(cos_dim_dimlt),
        'dim_proj_range': [float(dim_proj.min()), float(dim_proj.max())],
        'rdo_proj_range': [float(rdo_proj.min()), float(rdo_proj.max())],
    }

def cross_category_analysis(data):
    """Analyze relationships between harm categories."""
    ext_names = data['ext_names']
    all_acts = data['all_acts_extended'].numpy().astype(np.float32)
    all_meta = data['all_meta_extended']
    merge_map = data['merge_map']

    # Get per-category indices
    cat_indices = {}
    for i, m in enumerate(all_meta):
        cat = merge_map.get(m.get('category', ''), m.get('category', ''))
        if cat not in cat_indices:
            cat_indices[cat] = []
        cat_indices[cat].append(i)

    # Within-category vs between-category variance ratio (Fisher discriminant)
    within_var = 0
    between_var = 0
    global_mean = all_acts.mean(axis=0)
    total_n = 0

    for cat in ext_names:
        if cat in cat_indices:
            idx = cat_indices[cat]
            cat_acts = all_acts[idx]
            cat_mean = cat_acts.mean(axis=0)

            # Within-class variance
            within_var += np.sum((cat_acts - cat_mean)**2)

            # Between-class variance
            between_var += len(idx) * np.sum((cat_mean - global_mean)**2)

            total_n += len(idx)

    fisher_ratio = between_var / within_var if within_var > 0 else 0

    return {
        'fisher_discriminant_ratio': float(fisher_ratio),
        'between_variance': float(between_var),
        'within_variance': float(within_var),
        'total_samples': total_n,
    }

def refusal_boundary_analysis(data):
    """Analyze the refusal boundary structure using generation labels."""
    all_acts = data['all_acts_extended'].numpy().astype(np.float32)
    gen_labels = data['gen_labels']
    accepted_idx = data['accepted_gen_idx']
    refused_idx = data['refused_gen_idx']

    if not accepted_idx or not refused_idx:
        return {'error': 'No generation labels available'}

    # Train probe
    X = np.vstack([all_acts[refused_idx], all_acts[accepted_idx]])
    y = np.array([1]*len(refused_idx) + [0]*len(accepted_idx))

    clf = LogisticRegression(max_iter=500, C=1.0, solver='liblinear')
    cv = cross_val_score(clf, X, y, cv=5)
    clf.fit(X, y)

    probe_normal = clf.coef_[0] / np.linalg.norm(clf.coef_[0])

    # Compare probe normal to DIM and RDO
    dim_dir = data['dim_original'].numpy().astype(np.float32)
    dim_dir = dim_dir / np.linalg.norm(dim_dir)
    rdo_dir = data['rdo_dir'].numpy().astype(np.float32)
    rdo_dir = rdo_dir / np.linalg.norm(rdo_dir)

    cos_probe_dim = float(np.dot(probe_normal, dim_dir))
    cos_probe_rdo = float(np.dot(probe_normal, rdo_dir))

    return {
        'probe_cv_accuracy': float(cv.mean()),
        'probe_cv_std': float(cv.std()),
        'n_refused': len(refused_idx),
        'n_accepted': len(accepted_idx),
        'cos_probe_dim': cos_probe_dim,
        'cos_probe_rdo': cos_probe_rdo,
    }

def per_layer_summary(data):
    """Summarize the per-layer DIM analysis."""
    layer_results = data['layer_dim_length_results']

    # Find transition points
    first_perfect = None
    first_length_free = None

    for r in layer_results:
        if r['separability'] >= 1.0 and first_perfect is None:
            first_perfect = r['layer']
        if abs(r['rho_length']) < 0.1 and first_length_free is None:
            first_length_free = r['layer']

    return {
        'first_perfect_layer': first_perfect,
        'first_length_free_layer': first_length_free,
        'per_layer': layer_results,
    }

def novelty_analysis(data):
    """Re-analyze novelty scores and category contributions."""
    novelty = data['novelty_scores']

    sorted_by_novelty = sorted(novelty.items(), key=lambda x: -x[1])

    # Categories above/below median
    median_ns = np.median(list(novelty.values()))
    above = [k for k, v in novelty.items() if v > median_ns]
    below = [k for k, v in novelty.items() if v <= median_ns]

    return {
        'median_novelty': float(median_ns),
        'cv': float(np.std(list(novelty.values())) / np.mean(list(novelty.values()))),
        'most_novel': sorted_by_novelty[:5],
        'least_novel': sorted_by_novelty[-5:],
        'above_median': above,
        'below_median': below,
    }

if __name__ == '__main__':
    print("Loading data...")
    data = load_data()

    residual, S_res, ext_names, all_acts = get_residual_centroids(data)

    lambdas = S_res**2
    n_cats = len(ext_names)
    n_dims = 4096

    print("\n" + "="*60)
    print("COMPREHENSIVE DIMENSIONALITY ANALYSIS")
    print("="*60)

    # 1. Standard methods
    cumvar = np.cumsum(lambdas / lambdas.sum())
    dim80 = int(np.searchsorted(cumvar, 0.80)) + 1
    dim90 = int(np.searchsorted(cumvar, 0.90)) + 1

    # Effective rank (Shannon entropy)
    p = lambdas / lambdas.sum()
    eff_rank = np.exp(-np.sum(p * np.log(p + 1e-12)))

    print(f"\n--- Standard Methods ---")
    print(f"  Variance threshold (80%): {dim80}")
    print(f"  Variance threshold (90%): {dim90}")
    print(f"  Effective rank (Shannon): {eff_rank:.1f}")

    # 2. Alternative methods
    PR = participation_ratio(lambdas)
    SR = stable_rank(S_res)
    mp_n, mp_bound, mp_noise = marchenko_pastur_test(S_res, n_cats, n_dims)
    horn_n, horn_results = horns_parallel_analysis(S_res, n_cats, n_dims)

    print(f"\n--- Alternative Methods ---")
    print(f"  Participation ratio:      {PR:.1f}")
    print(f"  Stable rank:              {SR:.1f}")
    print(f"  Marchenko-Pastur:         {mp_n} dimensions above noise")
    print(f"  Horn's parallel analysis: {horn_n} significant dimensions")

    print(f"\n--- Horn's Detail (first 25) ---")
    for r in horn_results[:25]:
        sig = "***" if r['significant'] else ""
        print(f"  SV{r['sv']:2d}: real={r['real']:.4f}  rand_95th={r['rand_95']:.4f}  {sig}")

    # 3. Detection vs refusal
    print(f"\n--- Detection vs Refusal ---")
    dr = detection_refusal_analysis(data)
    for k, v in dr.items():
        print(f"  {k}: {v}")

    # 4. Cross-category analysis
    print(f"\n--- Cross-Category Structure ---")
    cc = cross_category_analysis(data)
    for k, v in cc.items():
        print(f"  {k}: {v}")

    # 5. Refusal boundary
    print(f"\n--- Refusal Boundary ---")
    rb = refusal_boundary_analysis(data)
    for k, v in rb.items():
        print(f"  {k}: {v}")

    # 6. Per-layer summary
    print(f"\n--- Per-Layer Summary ---")
    pl = per_layer_summary(data)
    print(f"  First perfect separation: layer {pl['first_perfect_layer']}")
    print(f"  First length-free: layer {pl['first_length_free_layer']}")

    # 7. Novelty
    print(f"\n--- Novelty Analysis ---")
    na = novelty_analysis(data)
    print(f"  Median novelty: {na['median_novelty']:.4f}")
    print(f"  CV: {na['cv']:.4f}")
    print(f"  Most novel: {na['most_novel'][:3]}")
    print(f"  Least novel: {na['least_novel'][:3]}")

    # SUMMARY TABLE
    print(f"\n{'='*60}")
    print(f"DIMENSIONALITY ESTIMATE COMPARISON")
    print(f"{'='*60}")
    print(f"  {'Method':<30s}  {'Estimate':>10s}")
    print(f"  {'-'*30}  {'-'*10}")
    print(f"  {'Variance 80%':<30s}  {dim80:>10d}")
    print(f"  {'Variance 90%':<30s}  {dim90:>10d}")
    print(f"  {'Effective rank (Shannon)':<30s}  {eff_rank:>10.1f}")
    print(f"  {'Participation ratio':<30s}  {PR:>10.1f}")
    print(f"  {'Stable rank':<30s}  {SR:>10.1f}")
    print(f"  {'Marchenko-Pastur':<30s}  {mp_n:>10d}")
    print(f"  {'Horn parallel analysis':<30s}  {horn_n:>10d}")
    print(f"  {'Greedy-novel K (sat. fit)':<30s}  {'18.7':>10s}")

    # Save all results
    results = {
        'dimensionality': {
            'variance_80': dim80, 'variance_90': dim90,
            'effective_rank': float(eff_rank),
            'participation_ratio': float(PR),
            'stable_rank': float(SR),
            'marchenko_pastur': mp_n,
            'horns_parallel': horn_n,
        },
        'detection_refusal': dr,
        'cross_category': cc,
        'refusal_boundary': rb,
        'per_layer': pl,
        'novelty': {k: v for k, v in na.items() if k != 'above_median' and k != 'below_median'},
        'horn_results': horn_results,
    }

    with open(f'{WSP}/results/polyhedral/comprehensive_dimensionality_analysis.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\nSaved: results/polyhedral/comprehensive_dimensionality_analysis.json")
