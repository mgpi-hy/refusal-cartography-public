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
concept_acts = data['concept_acts'].numpy()

key_labels = data['labels']['keys']
month_labels = data['labels']['months']

# ============================================================
# FIGURE 1: Circle of fifths with sequential lines, nice angle
# ============================================================
fig = plt.figure(figsize=(16, 7))

# 2D with lines
ax1 = fig.add_subplot(1, 2, 1)
pca2 = PCA(n_components=2)
proj = pca2.fit_transform(key_acts)
var = pca2.explained_variance_ratio_

rainbow = plt.cm.hsv(np.linspace(0, 1, 12, endpoint=False))

# Sequential lines (thin, follow the circle of fifths order)
for i in range(12):
    j = (i + 1) % 12
    ax1.plot([proj[i,0], proj[j,0]], [proj[i,1], proj[j,1]],
             '-', color='#cccccc', linewidth=1.5, zorder=1)

ax1.scatter(proj[:, 0], proj[:, 1], c=rainbow, s=300, zorder=5,
           edgecolors='black', linewidth=2)

for i, k in enumerate(key_labels):
    angle = np.arctan2(proj[i,1] - proj[:,1].mean(), proj[i,0] - proj[:,0].mean())
    offset_x = 15 * np.cos(angle)
    offset_y = 15 * np.sin(angle)
    ax1.annotate(k, (proj[i,0], proj[i,1]), fontsize=13, fontweight='bold',
                ha='center', va='center', xytext=(offset_x, offset_y),
                textcoords='offset points')

ax1.set_title(f'Circle of Fifths in Llama 3.1 8B\nPC1={var[0]:.0%}, PC2={var[1]:.0%}',
             fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.1)
ax1.tick_params(labelbottom=False, labelleft=False)
ax1.set_aspect('equal')

# 3D with lines, rotated for best view
ax2 = fig.add_subplot(1, 2, 2, projection='3d')
pca3 = PCA(n_components=3)
proj3 = pca3.fit_transform(key_acts)
var3 = pca3.explained_variance_ratio_

for i in range(12):
    j = (i + 1) % 12
    ax2.plot([proj3[i,0], proj3[j,0]], [proj3[i,1], proj3[j,1]], [proj3[i,2], proj3[j,2]],
             '-', color='#cccccc', linewidth=1.2, zorder=1)

ax2.scatter(proj3[:, 0], proj3[:, 1], proj3[:, 2], c=rainbow, s=200,
           edgecolors='black', linewidth=1.2, zorder=5)

for i, k in enumerate(key_labels):
    ax2.text(proj3[i,0], proj3[i,1], proj3[i,2], f'  {k}', fontsize=10, fontweight='bold')

ax2.view_init(elev=25, azim=45)
ax2.set_title(f'3D View (PC3={var3[2]:.0%})', fontsize=13, fontweight='bold')
ax2.tick_params(labelbottom=False, labelleft=False, labelright=False)

plt.suptitle('The Circle of Fifths Lives in Llama 3.1 8B\nrho = -0.42, p = 0.0005 | Real activations, layer 19',
             fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{OUT}/twitter_circle_of_fifths.png', dpi=200, bbox_inches='tight', facecolor='white')
print("Saved: twitter_circle_of_fifths.png")
plt.close()

# ============================================================
# FIGURE 2: Months without May, with sequential lines
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

# Without May
no_may_idx = [i for i in range(12) if i != 4]
no_may_acts = month_acts[no_may_idx]
no_may_labels = [month_labels[i] for i in no_may_idx]
month_colors_all = plt.cm.coolwarm(np.linspace(0, 1, 12))
no_may_colors = [month_colors_all[i] for i in no_may_idx]

# 2D
pca2m = PCA(n_components=2)
proj_m = pca2m.fit_transform(no_may_acts)
var_m = pca2m.explained_variance_ratio_

# Sequential lines (month order, skipping May)
for i in range(len(no_may_idx)):
    j = (i + 1) % len(no_may_idx)
    ax1.plot([proj_m[i,0], proj_m[j,0]], [proj_m[i,1], proj_m[j,1]],
             '-', color='#cccccc', linewidth=1.5, zorder=1)

ax1.scatter(proj_m[:, 0], proj_m[:, 1], c=no_may_colors, s=300, zorder=5,
           edgecolors='black', linewidth=2)

for i, m in enumerate(no_may_labels):
    angle = np.arctan2(proj_m[i,1] - proj_m[:,1].mean(), proj_m[i,0] - proj_m[:,0].mean())
    offset_x = 14 * np.cos(angle)
    offset_y = 14 * np.sin(angle)
    ax1.annotate(m, (proj_m[i,0], proj_m[i,1]), fontsize=12, fontweight='bold',
                ha='center', va='center', xytext=(offset_x, offset_y),
                textcoords='offset points')

ax1.set_title(f'Months Without "May"\nPC1={var_m[0]:.0%}, PC2={var_m[1]:.0%}',
             fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.1)
ax1.tick_params(labelbottom=False, labelleft=False)

# 3D
ax2_3d = fig.add_subplot(1, 2, 2, projection='3d')
fig.delaxes(ax2)
pca3m = PCA(n_components=3)
proj3m = pca3m.fit_transform(no_may_acts)
var3m = pca3m.explained_variance_ratio_

for i in range(len(no_may_idx)):
    j = (i + 1) % len(no_may_idx)
    ax2_3d.plot([proj3m[i,0], proj3m[j,0]], [proj3m[i,1], proj3m[j,1]], [proj3m[i,2], proj3m[j,2]],
                '-', color='#cccccc', linewidth=1.2, zorder=1)

ax2_3d.scatter(proj3m[:, 0], proj3m[:, 1], proj3m[:, 2], c=no_may_colors, s=200,
              edgecolors='black', linewidth=1.2, zorder=5)

for i, m in enumerate(no_may_labels):
    ax2_3d.text(proj3m[i,0], proj3m[i,1], proj3m[i,2], f'  {m}', fontsize=10, fontweight='bold')

ax2_3d.view_init(elev=20, azim=60)
ax2_3d.set_title(f'3D (PC3={var3m[2]:.0%})', fontsize=13, fontweight='bold')
ax2_3d.tick_params(labelbottom=False, labelleft=False, labelright=False)

plt.suptitle('Months of the Year in Llama 3.1 8B\n"May" removed (polysemy outlier) | Real activations, layer 19',
             fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{OUT}/twitter_months.png', dpi=200, bbox_inches='tight', facecolor='white')
print("Saved: twitter_months.png")
plt.close()

# ============================================================
# FIGURE 3: Four Turnings - just the three concepts without Hard Times
# plus the full version for comparison
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

concept_labels_full = ['Hard Times', 'Strong Men', 'Good Times', 'Weak Men']
concept_colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']

# Full version with lines
pca2c = PCA(n_components=2)
proj_c = pca2c.fit_transform(concept_acts)

# Sequential lines
for i in range(4):
    j = (i + 1) % 4
    ax1.plot([proj_c[i,0], proj_c[j,0]], [proj_c[i,1], proj_c[j,1]],
             '-', color='#cccccc', linewidth=1.5, zorder=1)

# Semantic pair lines (dashed)
ax1.plot([proj_c[0,0], proj_c[2,0]], [proj_c[0,1], proj_c[2,1]],
         '--', color='#e74c3c', linewidth=2, alpha=0.5, label='"times" (cos=0.79)')
ax1.plot([proj_c[1,0], proj_c[3,0]], [proj_c[1,1], proj_c[3,1]],
         '--', color='#3498db', linewidth=2, alpha=0.5, label='"men" (cos=0.92)')

ax1.scatter(proj_c[:, 0], proj_c[:, 1], c=concept_colors, s=350, zorder=5,
           edgecolors='black', linewidth=2)

for i, label in enumerate(concept_labels_full):
    ax1.annotate(label, (proj_c[i,0], proj_c[i,1]), fontsize=12, fontweight='bold',
                ha='center', va='center', xytext=(0, 18), textcoords='offset points')

ax1.legend(fontsize=11, loc='lower right')
ax1.set_title('All Four Concepts', fontsize=13, fontweight='bold')
ax1.grid(True, alpha=0.1)
ax1.tick_params(labelbottom=False, labelleft=False)

# Without Hard Times
no_ht_idx = [1, 2, 3]  # Strong Men, Good Times, Weak Men
no_ht_acts = concept_acts[no_ht_idx]
no_ht_labels = ['Strong Men', 'Good Times', 'Weak Men']
no_ht_colors = ['#3498db', '#2ecc71', '#f39c12']

pca2d = PCA(n_components=2)
proj_nh = pca2d.fit_transform(no_ht_acts)

ax2.plot([proj_nh[0,0], proj_nh[2,0]], [proj_nh[0,1], proj_nh[2,1]],
         '--', color='#3498db', linewidth=2, alpha=0.5, label='"men" pair')

ax2.scatter(proj_nh[:, 0], proj_nh[:, 1], c=no_ht_colors, s=350, zorder=5,
           edgecolors='black', linewidth=2)

for i, label in enumerate(no_ht_labels):
    ax2.annotate(label, (proj_nh[i,0], proj_nh[i,1]), fontsize=13, fontweight='bold',
                ha='center', va='center', xytext=(0, 18), textcoords='offset points')

# Print cosines
sm_gm = np.dot(concept_acts[1], concept_acts[2]) / (np.linalg.norm(concept_acts[1]) * np.linalg.norm(concept_acts[2]))
sm_wm = np.dot(concept_acts[1], concept_acts[3]) / (np.linalg.norm(concept_acts[1]) * np.linalg.norm(concept_acts[3]))
gm_wm = np.dot(concept_acts[2], concept_acts[3]) / (np.linalg.norm(concept_acts[2]) * np.linalg.norm(concept_acts[3]))

ax2.text(0.05, 0.95, f'Strong-Good: {sm_gm:.3f}\nStrong-Weak: {sm_wm:.3f}\nGood-Weak: {gm_wm:.3f}',
         transform=ax2.transAxes, fontsize=10, verticalalignment='top',
         fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

ax2.legend(fontsize=11)
ax2.set_title('Without Hard Times', fontsize=13, fontweight='bold')
ax2.grid(True, alpha=0.1)
ax2.tick_params(labelbottom=False, labelleft=False)

plt.suptitle('"Hard Times Create Strong Men"\nThe model sees "strong" and "weak" men as nearly identical (cos=0.92)',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{OUT}/twitter_four_turnings.png', dpi=200, bbox_inches='tight', facecolor='white')
print("Saved: twitter_four_turnings.png")
plt.close()

print("\nAll done!")
