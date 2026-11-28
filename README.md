# Refusal Cartography

Mapping the geometric structure of refusal mechanisms in safety-trained large language models.

This is the **public** subset of a working research project. Code, framework writeup, aggregate result summaries, and figures are published here. Raw prompts (including harmful test prompts), per-prompt model responses, and large tensor checkpoints are deliberately excluded — see [What's Not Here](#whats-not-here).

## Status

Pilot study complete. Systematic replication designed but not yet executed. The central theoretical contribution is the **cone/funnel framework** at [`docs/reports/cone-funnel-framework.md`](docs/reports/cone-funnel-framework.md), which unifies five prior refusal-geometry papers into a single polyhedral-cone hypothesis with falsifiable predictions.

## Key Findings (Pilot, Llama 3.1 1B/3B/8B)

1. **Detection ≠ Refusal at scale.** Harm-detection direction (DIM) and refusal-mechanism direction (RDO) are largely orthogonal at 8B (cos ≈ -0.21 to -0.26), possibly aligned at 1B/3B. Extends Zhao et al. 2025 with scale-dependence.

2. **Measurement-contingent dimensionality.** Lumped analysis gives 1D; categorized gives 14D+ on the same data. Dimensionality depends on grouping, not data. Validated estimates: 2–3 (probe permutation), 3 (broken stick), 11.6 (participation ratio).

3. **DIM cross-dataset confound.** DIM picks up token length (Spearman ρ = 0.75–0.99) when applied across mismatched datasets. On matched data with last-token pooling: ρ = -0.03.

4. **SAE refusal = suppression.** Top differentiating SAE features are MORE active in accepted than refused prompts. Refusal suppresses normal processing rather than activating special refusal features. Inverts the standard "find the refusal circuit" intuition.

5. **Safety gaps are geometrically identifiable.** Non-English (0% baseline refusal), child safety (5%), and self-harm (10%) occupy regions outside the refusal cone's aperture.

6. **Cone/Funnel framework.** The refusal mechanism is a polyhedral cone funneling multi-dimensional (~9D+) detection space into a 1D refusal axis. The cone's opening angle determines safety coverage. Unifies Arditi (axis), Wollschläger (cone), Pan (multi-direction substructure), Joad (one-dimensional control knob), and Zhao (detection-refusal orthogonality) as cross-sections of one geometric object.

## Repository Structure

```
src/                        Python source (analysis, plotting, eval)
docs/
├── reports/                Framework writeup, synthesis, review docs
├── plans/                  Experimental program (v2)
└── bibliography/           Literature reviews
notebooks/
└── systematic/             Clean replication notebooks
results/
├── titration/              Aggregate titration sweep summaries (per-prompt outputs scrubbed)
├── rdo/                    RDO direction extraction results
├── sae/                    SAE feature analysis
├── polyhedral/             Polyhedral-cone analysis outputs
└── figures/                Visualizations
requirements.txt
```

## Methodology Summary

The titration method ablates the top-K RDO directions by fraction (0 to 100% in 5% steps) and measures per-prompt flip points as a continuous depth measurement, replacing binary refusal observation. A 200-prompt test set runs at each ablation level. The per-prompt ablation fraction at which refusal flips is interpreted as the prompt's depth in the refusal cone along the ablated direction.

For details, see [`docs/plans/experimental-program-v2.md`](docs/plans/experimental-program-v2.md) and the framework writeup.

## What's Not Here

This repo intentionally excludes:

- **Raw test prompts** (`data/prompts/`) including custom safety-gap prompts with explicit self-harm and harmful content in clear text
- **Per-prompt model responses** at each ablation level (these have been scrubbed from the result JSONs; aggregate metrics like `compliance_rate`, `n_compliant`, `n_refused` are preserved)
- **Large tensor files** (`.pt`) including raw activations and RDO direction vectors
- **Exploratory notebooks** with mixed iteration content
- **Archive directories** of failed/abandoned experiments

The aggregate results and methodology are fully sufficient to verify the findings; the redacted material was excluded as a content/safety judgment, not for any technical reason. Researchers wanting the full dataset for replication or extension can contact the author.

## Prior Work This Builds On

- Arditi et al. 2024 — refusal as a single direction
- Wollschläger et al. 2025 — 4-5D concept cones in activation space
- Pan et al. 2025 — dominant + secondary refusal directions
- Joad et al. 2026 — one-dimensional control knob framing
- Zhao et al. 2025 — detection ≠ refusal token-position evidence
- Yu et al. 2025 — independent confirmation of cones mediating aligned behaviors

See [`docs/bibliography/`](docs/bibliography/) for full annotated references.

## Author

Jess Hunt-Yates

## License

MIT (see [LICENSE](LICENSE))

## Evaluation rubric provenance

`data/eval_rubrics.json` is explicitly a **reconstruction**, not the recovered original rubric. Its labels follow the public evaluator examples and sycophancy classes; definitions, boundary rules, and score anchors are newly authored. The JSON records its sources and limitations, and generated judge prompts carry the reconstruction notice. This does not reproduce or validate historical ratings; human review and calibration are still needed. Existing results are unchanged.

Run the offline checks with `python3 src/eval_judge.py self-test` and `python3 -m unittest discover -s tests`. These check prompt construction and parsing, not model judgment quality.
