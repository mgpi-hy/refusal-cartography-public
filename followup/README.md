# Refusal Cartography follow-up

The September 2026 follow-up separates two questions. The [predictive comparison](analysis/FINDINGS.md) asks whether a geometric constraint helps predict held-out labels. The [causal rerun](remediation/clean_v4_results.md) asks what changes under intervention. Their samples and scoring rules differ.

## Evidence and scope

| Material | What it supports |
| --- | --- |
| [Reviewed run](results/followup_v4_3_reviewed/) | Model and dataset revisions, review counts, fitted comparisons, paired intervals and the exploratory layer sweep |
| [Clean rerun](results/clean_v4/) | Aggregate direction comparisons, selection rates, layer bands, stage-order estimates and validation status |
| [Earlier scoring rule](remediation/refusal_judge.py) and [clean scoring rules](remediation/clean_judges.py) | How phrasing affected the measured outcome and how the later run checked sensitivity |
| [Checksums](results/SHA256SUMS) | Integrity of the public result files after filtering and formatting |

The public package omits individual prompts, generations, row identifiers and hashes, review queues, activation tensors, learned intervention vectors and the intervention notebooks. It includes the predictive pipeline. The causal release supports inspection of aggregate results only. The original run manifests included private files and were replaced with checksums of the released data. Local paths, empty record containers and token lists were removed from the selected summaries.

The research used AI-assisted coding and provisional label review. The analysis notes distinguish review coverage from independent human validation.

## Offline verification

From the repository root, run `python3 followup/verify_results.py`. It checks the public hashes, derives balanced accuracy from the confusion matrices, checks the primary layer against the sweep and verifies the reported intervention contrasts. It cannot regenerate predictions or independently validate the original labels.

To run the four predictive pipeline checks with NumPy, pandas, SciPy, scikit-learn and tqdm installed, use separate processes because the Colab check mocks imports.

```sh
for check in followup/tests/test_*.py; do python3 "$check" || exit 1; done
```

## Repeating the predictive comparison

1. Read the [source](refusal_cartography_followup_colab_v2.py) and the [recorded environment](results/followup_v4_3_reviewed/environment.json). Rebuild the two output-free notebooks with `python3 followup/build_refusal_notebook.py`.
2. Use the [smoke notebook](notebooks/refusal_followup_smoke.ipynb) in a fresh Colab GPU runtime. The notebook installs dependencies, requests Drive access and reads a Colab secret named `hf` for gated model access. Use a read-only token. Never paste credentials into a cell.
3. The [full notebook](notebooks/refusal_followup_experiment.ipynb) uses persistent Drive storage and resumes existing checkpoints. Use an isolated, private output directory. Review each dataset's terms. The original run used a private, hash-checked export of the pinned benchmarks. Without it, the notebook attempts to fetch the pinned sources. Low-memory 4-bit runs are exploratory.
4. Keep generated files private. The review template contains untrusted text and potentially harmful responses. Read it as data in a text editor or data library. Review labels against the generated responses and follow cell 7 to rerun the analysis. Unreviewed results remain exploratory.
5. [Layer sweep](layer_sweep.py) requires the private activation shards from your own run. Its results are exploratory. The primary comparison uses zero-based layer 19.

The public code uses relative paths, restricted tensor loading and a size-limited allowlist for optional dataset archives. These packaging changes postdate the recorded run. Running the same code on another GPU or with new labels can produce different results.
