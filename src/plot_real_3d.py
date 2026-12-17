import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from os import environ
OUT = environ['RC_PLOT_DIR']
data = torch.load(f'{OUT}/real_cycle_data_8b.pt', map_location='cpu', weights_only=False)

key_acts = data['key_acts'].numpy()
month_acts = data['month_acts'].numpy()
day_acts = data['day_acts'].numpy()
concept_acts = data['concept_acts'].numpy()
zodiac_acts = data['zodiac_acts'].numpy()

key_labels = data['labels']['keys']
month_labels = data['labels']['months']
day_labels = data['labels']['days']
concept_labels = ['Hard\nTimes', 'Strong\nMen', 'Good\nTimes', 'Weak\nMen']
zodiac_labels = data['labels']['zodiac']

fig = plt.figure(figsize=(20, 12))

plots = [
    (key_acts, key_labels, 'Circle of Fifths (rho=-0.42***)',
     plt.cm.hsv(np.linspace(0, 1, 12, endpoint=False))),
    (month_acts, month_labels, 'Months (rho=-0.30*)',
     plt.cm.coolwarm(np.linspace(0, 1, 12))),
    (day_acts, day_labels, 'Days of Week (ns)',
     ['#3498db']*5 + ['#e74c3c']*2),
    (concept_acts, concept_labels, 'Four Turnings (anti-circular)',
     ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']),
]

for idx, (acts, labels, title, colors) in enumerate(plots):
    ax = fig.add_subplot(2, 4, idx + 1)
    pca2 = PCA(n_components=2)
    proj2 = pca2.fit_transform(acts)
    var2 = pca2.explained_variance_ratio_
    ax.scatter(proj2[:, 0], proj2[:, 1], c=colors, s=200, zorder=5,
              edgecolors='black', linewidth=1.5)
    for i, label in enumerate(labels):
        ax.annotate(label, (proj2[i, 0], proj2[i, 1]), fontsize=8, fontweight='bold',
                   ha='center', va='bottom', xytext=(0, 8), textcoords='offset points')
    ax.set_title(f'{title}\n2D: {var2[0]:.0%}+{var2[1]:.0%}', fontsize=10, fontweight='bold')
    ax.grid(True, alpha=0.15)
    ax.tick_params(labelbottom=False, labelleft=False)

    ax3 = fig.add_subplot(2, 4, idx + 5, projection='3d')
    pca3 = PCA(n_components=3)
    proj3 = pca3.fit_transform(acts)
    var3 = pca3.explained_variance_ratio_
    ax3.scatter(proj3[:, 0], proj3[:, 1], proj3[:, 2], c=colors, s=120,
               edgecolors='black', linewidth=0.8)
    for i, label in enumerate(labels):
        ax3.text(proj3[i, 0], proj3[i, 1], proj3[i, 2], label, fontsize=7, fontweight='bold')
    ax3.set_title(f'3D: PC3={var3[2]:.0%}', fontsize=10, fontweight='bold')

plt.suptitle('Real 8B Activations: 2D and 3D PCA\nNo approximation, no guide lines',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/real_3d_cycles_8b.png', dpi=200, bbox_inches='tight', facecolor='white')
print("Saved: real_3d_cycles_8b.png")
plt.close()

# Months without May
fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

month_colors = plt.cm.coolwarm(np.linspace(0, 1, 12))
pca2 = PCA(n_components=2)
proj = pca2.fit_transform(month_acts)
ax1.scatter(proj[:, 0], proj[:, 1], c=month_colors, s=250, zorder=5,
           edgecolors='black', linewidth=1.5)
for i, m in enumerate(month_labels):
    ax1.annotate(m, (proj[i, 0], proj[i, 1]), fontsize=11, fontweight='bold',
                ha='center', va='bottom', xytext=(0, 10), textcoords='offset points')
ax1.set_title('"May" is also a common English word', fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.15)
ax1.tick_params(labelbottom=False, labelleft=False)

no_may_idx = [i for i in range(12) if i != 4]
no_may_acts = month_acts[no_may_idx]
no_may_labels = [month_labels[i] for i in no_may_idx]
no_may_colors = [month_colors[i] for i in no_may_idx]

pca2b = PCA(n_components=2)
proj_nm = pca2b.fit_transform(no_may_acts)
ax2.scatter(proj_nm[:, 0], proj_nm[:, 1], c=no_may_colors, s=250, zorder=5,
           edgecolors='black', linewidth=1.5)
for i, m in enumerate(no_may_labels):
    ax2.annotate(m, (proj_nm[i, 0], proj_nm[i, 1]), fontsize=11, fontweight='bold',
                ha='center', va='bottom', xytext=(0, 10), textcoords='offset points')
ax2.set_title('Without May: does the circle emerge?', fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.15)
ax2.tick_params(labelbottom=False, labelleft=False)

plt.suptitle('The "May" Problem: Polysemy Breaks the Circle', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/months_without_may.png', dpi=200, bbox_inches='tight', facecolor='white')
print("Saved: months_without_may.png")
plt.close()

print("Done!")
