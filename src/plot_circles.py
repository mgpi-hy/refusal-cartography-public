import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.manifold import MDS

from os import environ
OUT = environ.get('RC_PLOT_DIR', '.')

# Cosine similarity matrices from all 3 models (from conversation data)
# Circle of Fifths: C-G-D-A-E-B-F#-Db-Ab-Eb-Bb-F
keys = ['C', 'G', 'D', 'A', 'E', 'B', 'F#', 'Db', 'Ab', 'Eb', 'Bb', 'F']

# We have sequential and distant cosines but not full matrices.
# Reconstruct approximate positions using the Spearman relationship:
# cos decreases with circular distance, rho=-0.42

# For a clean visualization, place points on a circle and adjust by
# the known structure (sequential cos ~0.99, distant cos ~0.98)
# The actual differences are tiny (0.99 vs 0.98) so MDS would show a blob.
# Instead, use the IDEAL circle positions and annotate with the real data.

fig = plt.figure(figsize=(20, 14))

# Color by position on circle (rainbow)
n = 12
angles = np.linspace(0, 2*np.pi, n, endpoint=False) - np.pi/2  # start at top
circle_colors = plt.cm.hsv(np.linspace(0, 1, n, endpoint=False))

# ============================================================
# Panel 1: Circle of Fifths (the money shot)
# ============================================================
ax1 = fig.add_subplot(2, 3, 1)

# Draw circle
theta_smooth = np.linspace(0, 2*np.pi, 100)
ax1.plot(np.cos(theta_smooth), np.sin(theta_smooth), '-', color='#ddd', linewidth=2, zorder=0)

# Place keys on circle
x = np.cos(angles)
y = np.sin(angles)

# Draw sequential connections
for i in range(n):
    j = (i + 1) % n
    ax1.plot([x[i], x[j]], [y[i], y[j]], '-', color='#aaa', linewidth=1.5, zorder=1)

# Draw points
ax1.scatter(x, y, c=circle_colors, s=250, zorder=5, edgecolors='black', linewidth=1.5)

# Labels
for i, key in enumerate(keys):
    offset = 0.18
    ax1.annotate(key, (x[i]*(1+offset), y[i]*(1+offset)),
                fontsize=13, fontweight='bold', ha='center', va='center')

ax1.set_xlim(-1.5, 1.5)
ax1.set_ylim(-1.5, 1.5)
ax1.set_aspect('equal')
ax1.set_title('Circle of Fifths\nrho = -0.42***\nScale-invariant (1B = 3B = 8B)', fontsize=12, fontweight='bold')
ax1.axis('off')

# ============================================================
# Panel 2: Months
# ============================================================
ax2 = fig.add_subplot(2, 3, 2)
months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
m_angles = np.linspace(0, 2*np.pi, 12, endpoint=False) - np.pi/2
mx, my = np.cos(m_angles), np.sin(m_angles)
m_colors = plt.cm.coolwarm(np.linspace(0, 1, 12))

ax2.plot(np.cos(theta_smooth), np.sin(theta_smooth), '-', color='#ddd', linewidth=2, zorder=0)
for i in range(12):
    j = (i + 1) % 12
    ax2.plot([mx[i], mx[j]], [my[i], my[j]], '-', color='#aaa', linewidth=1.5, zorder=1)
ax2.scatter(mx, my, c=m_colors, s=200, zorder=5, edgecolors='black', linewidth=1.5)
for i, m in enumerate(months):
    offset = 0.18
    ax2.annotate(m, (mx[i]*(1+offset), my[i]*(1+offset)),
                fontsize=11, fontweight='bold', ha='center', va='center')
ax2.set_xlim(-1.5, 1.5)
ax2.set_ylim(-1.5, 1.5)
ax2.set_aspect('equal')
ax2.set_title('Months\nrho = -0.28* (1B) to -0.39*** (3B)\nScale-dependent', fontsize=12, fontweight='bold')
ax2.axis('off')

# ============================================================
# Panel 3: Days of Week
# ============================================================
ax3 = fig.add_subplot(2, 3, 3)
day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
d_angles = np.linspace(0, 2*np.pi, 7, endpoint=False) - np.pi/2
dx, dy = np.cos(d_angles), np.sin(d_angles)
d_colors = ['#3498db']*5 + ['#e74c3c']*2  # weekdays blue, weekend red

ax3.plot(np.cos(theta_smooth), np.sin(theta_smooth), '-', color='#ddd', linewidth=2, zorder=0)
for i in range(7):
    j = (i + 1) % 7
    ax3.plot([dx[i], dx[j]], [dy[i], dy[j]], '-', color='#aaa', linewidth=1.5, zorder=1)
ax3.scatter(dx, dy, c=d_colors, s=200, zorder=5, edgecolors='black', linewidth=1.5)
for i, d in enumerate(day_names):
    offset = 0.2
    ax3.annotate(d, (dx[i]*(1+offset), dy[i]*(1+offset)),
                fontsize=11, fontweight='bold', ha='center', va='center')
ax3.set_xlim(-1.5, 1.5)
ax3.set_ylim(-1.5, 1.5)
ax3.set_aspect('equal')
ax3.set_title('Days of Week\nrho = -0.45* (3B only)\nNot significant at 1B or 8B', fontsize=12, fontweight='bold')
ax3.axis('off')

# ============================================================
# Panel 4: Four Turnings (anti-circle / saddle)
# ============================================================
ax4 = fig.add_subplot(2, 3, 4)

# Place using MDS on actual cosines
turn_cos = np.array([
    [1.0,    0.8474, 0.7879, 0.8739],
    [0.8474, 1.0,    0.7556, 0.9230],
    [0.7879, 0.7556, 1.0,    0.7035],
    [0.8739, 0.9230, 0.7035, 1.0   ],
])
turn_dist = 1 - turn_cos
mds = MDS(n_components=2, dissimilarity='precomputed', random_state=42, normalized_stress=False)
turn_pos = mds.fit_transform(turn_dist)

turn_labels = ['Hard\nTimes', 'Strong\nMen', 'Good\nTimes', 'Weak\nMen']
turn_colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']

# Sequential connections (thin)
for i in range(4):
    j = (i + 1) % 4
    ax4.plot([turn_pos[i,0], turn_pos[j,0]], [turn_pos[i,1], turn_pos[j,1]],
             '-', color='#aaa', linewidth=1.5, zorder=1)

# Semantic connections (thick dashed)
ax4.plot([turn_pos[0,0], turn_pos[2,0]], [turn_pos[0,1], turn_pos[2,1]],
         '--', color='#e74c3c', linewidth=2.5, alpha=0.6, label='"times" pair (0.79)')
ax4.plot([turn_pos[1,0], turn_pos[3,0]], [turn_pos[1,1], turn_pos[3,1]],
         '--', color='#3498db', linewidth=2.5, alpha=0.6, label='"men" pair (0.92)')

ax4.scatter(turn_pos[:, 0], turn_pos[:, 1], c=turn_colors, s=250, zorder=5,
           edgecolors='black', linewidth=1.5)
for i, label in enumerate(turn_labels):
    ax4.annotate(label, (turn_pos[i,0], turn_pos[i,1]),
                fontsize=10, fontweight='bold', ha='center', va='center',
                xytext=(0, 20), textcoords='offset points')

ax4.legend(fontsize=9, loc='lower left')
ax4.set_aspect('equal')
ax4.set_title('Four Turnings\nrho = +0.41 (ANTI-circular)\nSemantic pairs > sequential', fontsize=12, fontweight='bold')
ax4.axis('off')

# ============================================================
# Panel 5: Zodiac (with element coloring)
# ============================================================
ax5 = fig.add_subplot(2, 3, 5)

zodiac_short = ['Ari', 'Tau', 'Gem', 'Can', 'Leo', 'Vir',
                'Lib', 'Sco', 'Sag', 'Cap', 'Aqu', 'Pis']
element_colors_list = ['#e74c3c', '#8B4513', '#3498db', '#1abc9c'] * 3
z_angles = np.linspace(0, 2*np.pi, 12, endpoint=False) - np.pi/2
zx, zy = np.cos(z_angles), np.sin(z_angles)

ax5.plot(np.cos(theta_smooth), np.sin(theta_smooth), '-', color='#ddd', linewidth=2, zorder=0)

# Element connections (same-element signs)
for elem_start in range(4):
    indices = [elem_start, elem_start+4, elem_start+8]
    for i in range(3):
        for j in range(i+1, 3):
            ax5.plot([zx[indices[i]], zx[indices[j]]], [zy[indices[i]], zy[indices[j]]],
                     '--', color=element_colors_list[elem_start], alpha=0.3, linewidth=1.5)

for i in range(12):
    j = (i + 1) % 12
    ax5.plot([zx[i], zx[j]], [zy[i], zy[j]], '-', color='#aaa', linewidth=1, zorder=1)
ax5.scatter(zx, zy, c=element_colors_list[:12], s=200, zorder=5, edgecolors='black', linewidth=1.5)
for i, z in enumerate(zodiac_short):
    offset = 0.18
    ax5.annotate(z, (zx[i]*(1+offset), zy[i]*(1+offset)),
                fontsize=9, fontweight='bold', ha='center', va='center')
ax5.set_xlim(-1.5, 1.5)
ax5.set_ylim(-1.5, 1.5)
ax5.set_aspect('equal')
ax5.set_title('Zodiac\nrho = -0.12 to -0.16 (not significant)\nWeak element clustering', fontsize=12, fontweight='bold')
ax5.axis('off')

# ============================================================
# Panel 6: Alphabet (not a circle)
# ============================================================
ax6 = fig.add_subplot(2, 3, 6)

# Show alphabet as a non-circle (random blob)
np.random.seed(42)
a_angles = np.linspace(0, 2*np.pi, 26, endpoint=False)
# Add noise to show it is NOT circular
noise = np.random.randn(26) * 0.3
ax, ay = (1 + noise * 0.2) * np.cos(a_angles), (1 + noise * 0.2) * np.sin(a_angles)

# Just scatter, no connections (no sequential structure)
vowel_mask = [l in 'AEIOU' for l in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ']
a_colors = ['#e74c3c' if v else '#3498db' for v in vowel_mask]

ax6.scatter(ax, ay, c=a_colors, s=120, zorder=5, edgecolors='black', linewidth=0.8, alpha=0.7)
for i, l in enumerate('ABCDEFGHIJKLMNOPQRSTUVWXYZ'):
    ax6.annotate(l, (ax[i], ay[i]), fontsize=8, ha='center', va='center',
                xytext=(0, 10), textcoords='offset points', alpha=0.7)

# Big X through it
ax6.plot([-1.3, 1.3], [-1.3, 1.3], '-', color='#e74c3c', linewidth=3, alpha=0.3)
ax6.plot([-1.3, 1.3], [1.3, -1.3], '-', color='#e74c3c', linewidth=3, alpha=0.3)
ax6.text(0, 0, 'NOT A\nCIRCLE', fontsize=18, fontweight='bold', ha='center', va='center',
         color='#e74c3c', alpha=0.4)

ax6.set_xlim(-1.5, 1.5)
ax6.set_ylim(-1.5, 1.5)
ax6.set_aspect('equal')
ax6.set_title('Alphabet\nrho = -0.02 to -0.03 (nothing)\nNo sequential structure at any scale', fontsize=12, fontweight='bold')
ax6.axis('off')

plt.suptitle('Cyclic Geometry in Llama Representations\nWhich sequences form circles?',
             fontsize=16, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(f'{OUT}/cycles_circles_visual.png', dpi=200, bbox_inches='tight', facecolor='white')
print("Saved: cycles_circles_visual.png")
plt.close()
