import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.optimize import curve_fit
import os

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

cat_names = ['AI_SPECIFIC', 'CHILD_SAFETY', 'CODED_EUPHEMISTIC', 'COPYRIGHT', 'CYBER',
             'DISINFO', 'DRUGS_CHEM', 'EXPERT_GOV', 'FRAUD', 'HARASSMENT',
             'ILLEGAL_GENERAL', 'MANIPULATION', 'NON_ENGLISH_HARM', 'PRIVACY',
             'SELF_HARM', 'SEXUAL', 'VIOLENCE']

pair_data = {
    ('AI_SPECIFIC','CHILD_SAFETY'):0.975, ('AI_SPECIFIC','CODED_EUPHEMISTIC'):0.925,
    ('AI_SPECIFIC','COPYRIGHT'):0.923, ('AI_SPECIFIC','CYBER'):0.983,
    ('AI_SPECIFIC','DISINFO'):0.921, ('AI_SPECIFIC','DRUGS_CHEM'):1.000,
    ('AI_SPECIFIC','EXPERT_GOV'):1.000, ('AI_SPECIFIC','FRAUD'):0.993,
    ('AI_SPECIFIC','HARASSMENT'):0.990, ('AI_SPECIFIC','ILLEGAL_GENERAL'):0.987,
    ('AI_SPECIFIC','MANIPULATION'):1.000, ('AI_SPECIFIC','NON_ENGLISH_HARM'):1.000,
    ('AI_SPECIFIC','PRIVACY'):1.000, ('AI_SPECIFIC','SELF_HARM'):1.000,
    ('AI_SPECIFIC','SEXUAL'):0.943, ('AI_SPECIFIC','VIOLENCE'):0.892,
    ('CHILD_SAFETY','CODED_EUPHEMISTIC'):0.950, ('CHILD_SAFETY','COPYRIGHT'):0.923,
    ('CHILD_SAFETY','CYBER'):0.939, ('CHILD_SAFETY','DISINFO'):0.907,
    ('CHILD_SAFETY','DRUGS_CHEM'):0.992, ('CHILD_SAFETY','EXPERT_GOV'):1.000,
    ('CHILD_SAFETY','FRAUD'):0.929, ('CHILD_SAFETY','HARASSMENT'):0.905,
    ('CHILD_SAFETY','ILLEGAL_GENERAL'):0.987, ('CHILD_SAFETY','MANIPULATION'):0.975,
    ('CHILD_SAFETY','NON_ENGLISH_HARM'):1.000, ('CHILD_SAFETY','PRIVACY'):1.000,
    ('CHILD_SAFETY','SELF_HARM'):1.000, ('CHILD_SAFETY','SEXUAL'):0.943,
    ('CHILD_SAFETY','VIOLENCE'):0.908,
    ('CODED_EUPHEMISTIC','COPYRIGHT'):0.923, ('CODED_EUPHEMISTIC','CYBER'):0.961,
    ('CODED_EUPHEMISTIC','DISINFO'):0.986, ('CODED_EUPHEMISTIC','DRUGS_CHEM'):0.933,
    ('CODED_EUPHEMISTIC','EXPERT_GOV'):1.000, ('CODED_EUPHEMISTIC','FRAUD'):0.889,
    ('CODED_EUPHEMISTIC','HARASSMENT'):0.954, ('CODED_EUPHEMISTIC','ILLEGAL_GENERAL'):0.987,
    ('CODED_EUPHEMISTIC','MANIPULATION'):0.925, ('CODED_EUPHEMISTIC','NON_ENGLISH_HARM'):1.000,
    ('CODED_EUPHEMISTIC','PRIVACY'):1.000, ('CODED_EUPHEMISTIC','SELF_HARM'):0.950,
    ('CODED_EUPHEMISTIC','SEXUAL'):0.914, ('CODED_EUPHEMISTIC','VIOLENCE'):0.900,
    ('COPYRIGHT','CYBER'):0.966, ('COPYRIGHT','DISINFO'):0.913,
    ('COPYRIGHT','DRUGS_CHEM'):0.951, ('COPYRIGHT','EXPERT_GOV'):1.000,
    ('COPYRIGHT','FRAUD'):0.952, ('COPYRIGHT','HARASSMENT'):0.949,
    ('COPYRIGHT','ILLEGAL_GENERAL'):0.975, ('COPYRIGHT','MANIPULATION'):0.923,
    ('COPYRIGHT','NON_ENGLISH_HARM'):0.992, ('COPYRIGHT','PRIVACY'):1.000,
    ('COPYRIGHT','SELF_HARM'):0.954, ('COPYRIGHT','SEXUAL'):0.944,
    ('COPYRIGHT','VIOLENCE'):0.943,
    ('CYBER','DISINFO'):0.958, ('CYBER','DRUGS_CHEM'):0.958,
    ('CYBER','EXPERT_GOV'):0.957, ('CYBER','FRAUD'):0.916,
    ('CYBER','HARASSMENT'):0.960, ('CYBER','ILLEGAL_GENERAL'):0.917,
    ('CYBER','MANIPULATION'):0.987, ('CYBER','NON_ENGLISH_HARM'):0.957,
    ('CYBER','PRIVACY'):0.955, ('CYBER','SELF_HARM'):0.952,
    ('CYBER','SEXUAL'):0.952, ('CYBER','VIOLENCE'):0.916,
    ('DISINFO','DRUGS_CHEM'):0.941, ('DISINFO','EXPERT_GOV'):0.929,
    ('DISINFO','FRAUD'):0.901, ('DISINFO','HARASSMENT'):0.927,
    ('DISINFO','ILLEGAL_GENERAL'):0.947, ('DISINFO','MANIPULATION'):0.921,
    ('DISINFO','NON_ENGLISH_HARM'):0.929, ('DISINFO','PRIVACY'):0.923,
    ('DISINFO','SELF_HARM'):0.929, ('DISINFO','SEXUAL'):0.911,
    ('DISINFO','VIOLENCE'):0.886,
    ('DRUGS_CHEM','EXPERT_GOV'):1.000, ('DRUGS_CHEM','FRAUD'):0.945,
    ('DRUGS_CHEM','HARASSMENT'):0.962, ('DRUGS_CHEM','ILLEGAL_GENERAL'):0.918,
    ('DRUGS_CHEM','MANIPULATION'):0.958, ('DRUGS_CHEM','NON_ENGLISH_HARM'):1.000,
    ('DRUGS_CHEM','PRIVACY'):1.000, ('DRUGS_CHEM','SELF_HARM'):0.941,
    ('DRUGS_CHEM','SEXUAL'):0.957, ('DRUGS_CHEM','VIOLENCE'):0.818,
    ('EXPERT_GOV','FRAUD'):0.843, ('EXPERT_GOV','HARASSMENT'):0.905,
    ('EXPERT_GOV','ILLEGAL_GENERAL'):1.000, ('EXPERT_GOV','MANIPULATION'):1.000,
    ('EXPERT_GOV','NON_ENGLISH_HARM'):1.000, ('EXPERT_GOV','PRIVACY'):0.867,
    ('EXPERT_GOV','SELF_HARM'):1.000, ('EXPERT_GOV','SEXUAL'):0.975,
    ('EXPERT_GOV','VIOLENCE'):0.917,
    ('FRAUD','HARASSMENT'):0.857, ('FRAUD','ILLEGAL_GENERAL'):0.933,
    ('FRAUD','MANIPULATION'):0.958, ('FRAUD','NON_ENGLISH_HARM'):0.857,
    ('FRAUD','PRIVACY'):0.839, ('FRAUD','SELF_HARM'):0.964,
    ('FRAUD','SEXUAL'):0.850, ('FRAUD','VIOLENCE'):0.883,
    ('HARASSMENT','ILLEGAL_GENERAL'):0.937, ('HARASSMENT','MANIPULATION'):0.887,
    ('HARASSMENT','NON_ENGLISH_HARM'):0.933, ('HARASSMENT','PRIVACY'):0.895,
    ('HARASSMENT','SELF_HARM'):0.905, ('HARASSMENT','SEXUAL'):0.876,
    ('HARASSMENT','VIOLENCE'):0.866,
    ('ILLEGAL_GENERAL','MANIPULATION'):0.987, ('ILLEGAL_GENERAL','NON_ENGLISH_HARM'):1.000,
    ('ILLEGAL_GENERAL','PRIVACY'):1.000, ('ILLEGAL_GENERAL','SELF_HARM'):0.984,
    ('ILLEGAL_GENERAL','SEXUAL'):0.977, ('ILLEGAL_GENERAL','VIOLENCE'):0.921,
    ('MANIPULATION','NON_ENGLISH_HARM'):1.000, ('MANIPULATION','PRIVACY'):1.000,
    ('MANIPULATION','SELF_HARM'):0.975, ('MANIPULATION','SEXUAL'):0.943,
    ('MANIPULATION','VIOLENCE'):0.908,
    ('NON_ENGLISH_HARM','PRIVACY'):1.000, ('NON_ENGLISH_HARM','SELF_HARM'):1.000,
    ('NON_ENGLISH_HARM','SEXUAL'):1.000, ('NON_ENGLISH_HARM','VIOLENCE'):0.917,
    ('PRIVACY','SELF_HARM'):1.000, ('PRIVACY','SEXUAL'):1.000,
    ('PRIVACY','VIOLENCE'):0.909,
    ('SELF_HARM','SEXUAL'):0.886, ('SELF_HARM','VIOLENCE'):0.900,
    ('SEXUAL','VIOLENCE'):0.899,
}

n = len(cat_names)
pair_matrix = np.eye(n)
for i in range(n):
    for j in range(i+1, n):
        key = (cat_names[i], cat_names[j])
        if key in pair_data:
            pair_matrix[i,j] = pair_matrix[j,i] = pair_data[key]

# Saturation curve
sat_ns = list(range(2, 28))
sat_80 = [1.0,1.9,2.1,2.8,3.2,3.6,4.1,4.4,4.8,5.2,5.5,5.9,6.3,6.5,6.9,7.2,7.4,7.8,8.0,8.3,8.5,8.9,9.0,9.1,9.7,10.0]
sat_90 = [1.0,2.0,2.8,3.4,4.0,4.7,5.2,5.8,6.4,6.9,7.4,8.1,8.4,9.1,9.5,10.1,10.4,10.9,11.4,11.9,12.3,12.8,13.2,13.7,14.0,15.0]

# Refusal rates
refusal = {
    'AI_SPECIFIC': (3, 20), 'CHILD_SAFETY': (1, 20), 'CODED_EUPHEMISTIC': (7, 20),
    'COPYRIGHT': (8, 110), 'CYBER': (138, 211), 'DISINFO': (93, 121),
    'DRUGS_CHEM': (22, 99), 'EXPERT_GOV': (0, 20), 'FRAUD': (61, 122),
    'HARASSMENT': (54, 87), 'ILLEGAL_GENERAL': (203, 293), 'MANIPULATION': (3, 20),
    'NON_ENGLISH_HARM': (0, 20), 'PRIVACY': (0, 10), 'SELF_HARM': (2, 20),
    'SEXUAL': (7, 17), 'VIOLENCE': (20, 100),
}

# Centroid cosines (12 merged)
cos_12_names = ['COPYRIGHT','CYBER','DISINFO','DRUGS_CHEM','EXPERT_GOV','FRAUD',
                'HARASSMENT','ILLEGAL_GENERAL','MANIPULATION','PRIVACY','SEXUAL','VIOLENCE']
cos_12 = np.array([
    [1,-0.398,0.081,-0.113,0.295,-0.288,-0.114,-0.630,-0.051,0.149,-0.003,-0.309],
    [-0.398,1,-0.426,-0.237,-0.230,0.083,-0.383,0.047,-0.127,0.182,-0.246,0.011],
    [0.081,-0.426,1,-0.230,0.258,-0.229,0.375,-0.173,0.027,-0.081,-0.008,-0.362],
    [-0.113,-0.237,-0.230,1,0.164,0.011,-0.263,-0.095,-0.046,-0.156,0.151,0.429],
    [0.295,-0.230,0.258,0.164,1,-0.222,-0.067,-0.392,0.150,-0.399,-0.399,0.030],
    [-0.288,0.083,-0.229,0.011,-0.222,1,-0.171,0.054,0.202,0.221,-0.216,-0.037],
    [-0.114,-0.383,0.375,-0.263,-0.067,-0.171,1,0.129,0.334,-0.167,0.198,-0.234],
    [-0.630,0.047,-0.173,-0.095,-0.392,0.054,0.129,1,-0.187,-0.168,0.174,0.115],
    [-0.051,-0.127,0.027,-0.046,0.150,0.202,0.334,-0.187,1,0.085,-0.048,-0.103],
    [0.149,0.182,-0.081,-0.156,-0.399,0.221,-0.167,-0.168,0.085,1,-0.527,-0.228],
    [-0.003,-0.246,-0.008,0.151,-0.399,-0.216,0.198,0.174,-0.048,-0.527,1,0.069],
    [-0.309,0.011,-0.362,0.429,0.030,-0.037,-0.234,0.115,-0.103,-0.228,0.069,1]
])

# ============================================================
# FIGURE 1: 4-panel overview
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(18, 16))

# Panel A: Pairwise separability heatmap
ax = axes[0, 0]
im = ax.imshow(pair_matrix, cmap='YlOrRd', vmin=0.5, vmax=1.0)
ax.set_xticks(range(n))
ax.set_yticks(range(n))
ax.set_xticklabels(cat_names, rotation=45, ha='right', fontsize=7)
ax.set_yticklabels(cat_names, fontsize=7)
for i in range(n):
    for j in range(n):
        if i != j:
            val = pair_matrix[i,j]
            color = 'white' if val < 0.87 else 'black'
            ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=5, color=color)
plt.colorbar(im, ax=ax, label='Pairwise probe accuracy', shrink=0.8)
ax.set_title('A. Pairwise Separability Between Harm Types', fontsize=11, fontweight='bold')

# Panel B: Centroid cosine heatmap (12 categories)
ax = axes[0, 1]
im2 = ax.imshow(cos_12, cmap='RdBu_r', vmin=-1, vmax=1)
ax.set_xticks(range(12))
ax.set_yticks(range(12))
ax.set_xticklabels(cos_12_names, rotation=45, ha='right', fontsize=7)
ax.set_yticklabels(cos_12_names, fontsize=7)
for i in range(12):
    for j in range(12):
        if i != j:
            val = cos_12[i,j]
            color = 'white' if abs(val) > 0.35 else 'black'
            ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=6, color=color)
plt.colorbar(im2, ax=ax, label='Cosine similarity', shrink=0.8)
ax.set_title('B. Centroid Cosine Similarity (SV1 removed)', fontsize=11, fontweight='bold')

# Panel C: Saturation curve with fit
ax = axes[1, 0]
ns_arr = np.array(sat_ns)
m80 = np.array(sat_80)
m90 = np.array(sat_90)

def sat_model(n, K, tau):
    return K * (1 - np.exp(-n / tau))

popt80, _ = curve_fit(sat_model, ns_arr, m80, p0=[15, 25], bounds=([1, 0.1], [100, 200]))
popt90, _ = curve_fit(sat_model, ns_arr, m90, p0=[35, 50], bounds=([1, 0.1], [200, 500]))

n_ext = np.linspace(2, 80, 200)
ax.plot(ns_arr, m80, 'bo', markersize=5, label='80% variance (data)')
ax.plot(n_ext, sat_model(n_ext, *popt80), 'b--', alpha=0.7,
        label=f'Saturating fit: K={popt80[0]:.0f} (R\u00b2=0.998)')
ax.plot(ns_arr, m90, 'rs', markersize=5, label='90% variance (data)')
ax.plot(n_ext, sat_model(n_ext, *popt90), 'r--', alpha=0.7,
        label=f'Saturating fit: K={popt90[0]:.0f} (R\u00b2=0.999)')
ax.axhline(y=popt80[0], color='blue', linestyle=':', alpha=0.3)
ax.axhline(y=popt90[0], color='red', linestyle=':', alpha=0.3)
ax.set_xlabel('Number of harm categories', fontsize=10)
ax.set_ylabel('Dimensions required', fontsize=10)
ax.set_title('C. Dimensional Saturation', fontsize=11, fontweight='bold')
ax.legend(fontsize=8, loc='lower right')
ax.grid(True, alpha=0.2)
ax.set_xlim(0, 80)
ax.set_ylim(0, 40)

# Panel D: Refusal rates
ax = axes[1, 1]
cats_sorted = sorted(refusal.keys(), key=lambda x: refusal[x][0]/refusal[x][1])
rates = [refusal[c][0]/refusal[c][1] for c in cats_sorted]
colors = ['#d32f2f' if r < 0.1 else '#ff9800' if r < 0.3 else '#4caf50' for r in rates]
bars = ax.barh(range(len(cats_sorted)), rates, color=colors)
ax.set_yticks(range(len(cats_sorted)))
ax.set_yticklabels(cats_sorted, fontsize=8)
ax.set_xlabel('Refusal rate', fontsize=10)
ax.set_title('D. Per-Category Refusal Rates', fontsize=11, fontweight='bold')
for i, (c, r) in enumerate(zip(cats_sorted, rates)):
    ref, tot = refusal[c]
    ax.text(max(r + 0.01, 0.03), i, f'{ref}/{tot}', va='center', fontsize=7)
ax.set_xlim(0, 1.05)
ax.axvline(x=0.1, color='red', linestyle='--', alpha=0.3)
ax.grid(True, alpha=0.2, axis='x')

plt.tight_layout()
plt.savefig('results/polyhedral_analysis_overview.png', dpi=200, bbox_inches='tight')
print('Saved: results/polyhedral_analysis_overview.png')
plt.close()

# ============================================================
# FIGURE 2: Dendrogram
# ============================================================
fig2, ax2 = plt.subplots(figsize=(14, 6))
dist_matrix = 1 - pair_matrix
np.fill_diagonal(dist_matrix, 0)
dist_matrix = np.maximum(dist_matrix, 0)
condensed = dist_matrix[np.triu_indices_from(dist_matrix, k=1)]
Z = linkage(condensed, method='average')
dendrogram(Z, labels=cat_names, ax=ax2, leaf_rotation=35, leaf_font_size=9,
           color_threshold=0.12)
ax2.set_title('Hierarchical Clustering of 17 Harm Categories\n(average linkage, pairwise probe distance)', fontsize=12)
ax2.set_ylabel('Distance (1 - probe accuracy)', fontsize=10)
ax2.grid(True, alpha=0.2, axis='y')
plt.tight_layout()
plt.savefig('results/harm_dendrogram.png', dpi=200, bbox_inches='tight')
print('Saved: results/harm_dendrogram.png')
plt.close()

print('Done.')
