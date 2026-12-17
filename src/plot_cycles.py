import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json, os

from os import environ
OUT = environ.get('RC_PLOT_DIR', '.')

# Data from all three models (from conversation output)
data = {
    '1B': {
        'tests': {
            'Circle of Fifths': (-0.4169, 0.0005),
            'Months': (-0.2797, 0.0229),
            'Days of Week': (-0.3275, 0.1473),
            'Zodiac': (-0.1566, 0.2093),
            'Alphabet': (-0.0260, 0.6402),
            'Four Turnings': (0.4140, 0.4144),
        },
        'turnings': {'seq': 0.8603, 'ht_gt': 0.8789, 'sm_wm': 0.9363},
        'bare_key': [0.7069, 0.6828, 0.6867, 0.7210, 0.7070, 0.7092],
    },
    '3B': {
        'tests': {
            'Circle of Fifths': (-0.4175, 0.0005),
            'Months': (-0.3889, 0.0013),
            'Days of Week': (-0.4527, 0.0393),
            'Zodiac': (-0.1212, 0.3322),
            'Alphabet': (-0.0291, 0.6017),
            'Four Turnings': (0.4140, 0.4144),
        },
        'turnings': {'seq': 0.7274, 'ht_gt': 0.7339, 'sm_wm': 0.9003},
        'bare_key': [0.4591, 0.4556, 0.4247, 0.4467, 0.4890, 0.4349],
    },
    '8B': {
        'tests': {
            'Circle of Fifths': (-0.4152, 0.0005),
            'Months': (-0.2969, 0.0155),
            'Days of Week': (-0.2119, 0.3565),
            'Zodiac': (-0.1184, 0.3436),
            'Alphabet': (-0.0217, 0.6963),
            'Four Turnings': (0.4140, 0.4144),
        },
        'turnings': {'seq': 0.7951, 'ht_gt': 0.7879, 'sm_wm': 0.9232},
        'bare_key': [0.4528, 0.4890, 0.4291, 0.4062, 0.4449, 0.4533],
    },
}

model_names = ['1B', '3B', '8B']
model_colors = ['#3498db', '#e67e22', '#e74c3c']
test_names = ['Circle of Fifths', 'Months', 'Days of Week', 'Zodiac', 'Alphabet', 'Four Turnings']

# ============================================================
# FIGURE 1: Which Cycles Do LLMs Learn?
# ============================================================
fig, ax = plt.subplots(figsize=(14, 7))

x = np.arange(len(test_names))

for j, (mname, color) in enumerate(zip(model_names, model_colors)):
    rhos = []
    sigs = []
    for t in test_names:
        rho, p = data[mname]['tests'][t]
        rhos.append(-rho)  # negate so higher = more circular
        sigs.append(p < 0.05)

    bars = ax.bar(x + (j-1)*0.25, rhos, 0.25, label=mname, color=color,
                  edgecolor='black', linewidth=0.5, alpha=0.85)

    for i, (rho, sig) in enumerate(zip(rhos, sigs)):
        if sig:
            y_pos = max(rho + 0.02, 0.02)
            ax.text(x[i] + (j-1)*0.25, y_pos, '*', ha='center', fontsize=16, fontweight='bold', color=color)

ax.axhline(y=0, color='black', linewidth=1)
ax.set_xticks(x)
ax.set_xticklabels(['Circle of\nFifths', 'Months', 'Days of\nWeek', 'Zodiac', 'Alphabet', 'Four\nTurnings'], fontsize=11)
ax.set_ylabel('Sequential structure strength\n(negative Spearman rho)', fontsize=12)
ax.set_title('Which Cycles Do Language Models Learn?\nLlama at Three Scales', fontsize=15, fontweight='bold')
ax.legend(fontsize=12, title='Model Size', title_fontsize=13)
ax.grid(True, alpha=0.15, axis='y')
ax.set_ylim(-0.5, 0.55)
ax.annotate('Anti-circular:\nsemantic pairs\ncloser than\nsequential',
            xy=(5, -0.41), xytext=(4.3, -0.3),
            fontsize=9, fontstyle='italic', ha='center',
            arrowprops=dict(arrowstyle='->', color='gray', lw=1.5))

plt.tight_layout()
plt.savefig(f'{OUT}/cycles_which_learned.png', dpi=200, bbox_inches='tight', facecolor='white')
print("Saved: cycles_which_learned.png")
plt.close()

# ============================================================
# FIGURE 2: Four Turnings Saddle Pressure
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))

for idx, (mname, color) in enumerate(zip(model_names, model_colors)):
    ax = axes[idx]
    ft = data[mname]['turnings']

    cats = ['Sequential\nneighbors', 'Hard times\n<-> Good times', 'Strong men\n<-> Weak men']
    vals = [ft['seq'], ft['ht_gt'], ft['sm_wm']]
    bar_colors = ['#95a5a6', '#e74c3c', '#3498db']

    bars = ax.bar(cats, vals, color=bar_colors, edgecolor='black', linewidth=1.2, alpha=0.85)
    ax.set_ylim(0.55, 1.0)
    ax.set_ylabel('Cosine similarity' if idx == 0 else '', fontsize=11)
    ax.set_title(f'Llama {mname}', fontsize=14, fontweight='bold', color=color)
    ax.grid(True, alpha=0.15, axis='y')

    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.008, f'{val:.3f}',
                ha='center', fontsize=11, fontweight='bold')

    # Saddle pressure indicator
    sem_avg = (ft['ht_gt'] + ft['sm_wm']) / 2
    if sem_avg > ft['seq']:
        ax.text(0.5, 0.02, 'SADDLE PRESSURE', transform=ax.transAxes, ha='center',
                fontsize=10, fontweight='bold', color='purple', alpha=0.7,
                bbox=dict(boxstyle='round', facecolor='purple', alpha=0.1))

plt.suptitle('"Hard Times Create Strong Men"\nSemantic Pairs vs Sequential Neighbors Across Scales',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/saddle_across_scales.png', dpi=200, bbox_inches='tight', facecolor='white')
print("Saved: saddle_across_scales.png")
plt.close()

# ============================================================
# FIGURE 3: Letter vs Musical Key Divergence
# ============================================================
fig, ax = plt.subplots(figsize=(11, 6))

keys_short = ['C', 'G', 'D', 'A', 'E', 'B']
x = np.arange(len(keys_short))
width = 0.25

for j, (mname, color) in enumerate(zip(model_names, model_colors)):
    vals = data[mname]['bare_key']
    ax.bar(x + (j-1)*width, vals, width, label=mname, color=color, edgecolor='black', linewidth=0.5)

ax.set_xticks(x)
ax.set_xticklabels([f'"{k}" vs\n"{k} major"' for k in keys_short], fontsize=11)
ax.set_ylabel('Cosine similarity', fontsize=12)
ax.set_title('How Different Is "C" From "C Major"?\nLarger Models Separate Letter From Musical Key',
             fontsize=14, fontweight='bold')
ax.legend(fontsize=12, title='Model Size', title_fontsize=12)
ax.grid(True, alpha=0.15, axis='y')
ax.set_ylim(0, 0.85)

# Add mean annotations
for mname, color in zip(model_names, model_colors):
    mean_val = np.mean(data[mname]['bare_key'])
    ax.axhline(y=mean_val, color=color, linestyle=':', alpha=0.4, linewidth=1.5)
    ax.text(5.6, mean_val, f'{mname}: {mean_val:.2f}', fontsize=9, color=color, va='center')

plt.tight_layout()
plt.savefig(f'{OUT}/letter_vs_key.png', dpi=200, bbox_inches='tight', facecolor='white')
print("Saved: letter_vs_key.png")
plt.close()

# ============================================================
# FIGURE 4: Summary dot plot
# ============================================================
fig, ax = plt.subplots(figsize=(12, 7))

for j, (mname, color) in enumerate(zip(model_names, model_colors)):
    rhos = [-data[mname]['tests'][t][0] for t in test_names]
    offset = (j - 1) * 0.1
    ax.scatter(np.arange(len(test_names)) + offset, rhos, s=180, c=color,
              edgecolors='black', linewidth=1.2, label=mname, zorder=5)
    ax.plot(np.arange(len(test_names)) + offset, rhos, '-', color=color, alpha=0.3, linewidth=2)

ax.axhline(y=0, color='black', linewidth=1)
ax.axhspan(-0.05, 0.05, color='gray', alpha=0.08)
ax.set_xticks(range(len(test_names)))
ax.set_xticklabels(['Circle of\nFifths', 'Months', 'Days of\nWeek', 'Zodiac', 'Alphabet', 'Four\nTurnings'], fontsize=11)
ax.set_ylabel('Circular embedding strength\n(negative Spearman rho)', fontsize=12)
ax.set_title('Cyclic Structure in Llama Representations\nAcross Three Model Scales', fontsize=14, fontweight='bold')
ax.legend(fontsize=12, title='Scale', title_fontsize=13, loc='upper right')
ax.grid(True, alpha=0.15)

ax.annotate('Music theory:\nstrongest, scale-invariant', xy=(0, 0.42), xytext=(1.5, 0.50),
           fontsize=10, fontstyle='italic', ha='center',
           arrowprops=dict(arrowstyle='->', color='#555', lw=1.5),
           bbox=dict(boxstyle='round,pad=0.3', facecolor='#ecf0f1', alpha=0.8))

ax.annotate('Calendar:\nscale-dependent', xy=(1, 0.39), xytext=(2.5, 0.45),
           fontsize=10, fontstyle='italic', ha='center',
           arrowprops=dict(arrowstyle='->', color='#555', lw=1.5),
           bbox=dict(boxstyle='round,pad=0.3', facecolor='#ecf0f1', alpha=0.8))

plt.tight_layout()
plt.savefig(f'{OUT}/cycles_dotplot.png', dpi=200, bbox_inches='tight', facecolor='white')
print("Saved: cycles_dotplot.png")
plt.close()

print("\nAll 4 figures done!")
