# The Cone/Funnel Framework: Unifying Refusal Geometry

> **Historical pilot.** The [reviewed comparison](../../followup/analysis/FINDINGS.md) was inconclusive. See the [causal corrections](../../followup/remediation/clean_v4_results.md) before citing this report.

## Core Insight

The refusal mechanism in safety-trained LLMs is a **polyhedral cone** that funnels multi-dimensional harm detection into one-dimensional refusal. This single geometric structure unifies all prior findings in the field.

### Geometric Status

The cone is not a metaphor. It is a specific geometric hypothesis about vectors in R^d_model:

1. There exists a direction **r** (the RDO direction) whose projection magnitude determines refusal behavior.
2. There exist directions **d_1, ..., d_K** (harm category centroids) that represent detected harm types.
3. The set of directions with sufficient positive projection onto **r** to trigger refusal forms a polyhedral cone with axis **r**.
4. The cone's generators correspond to Wollschlager's representationally independent refusal directions.
5. Harm types whose centroid directions fall outside the cone (insufficient projection onto **r**) are safety gaps.

Every component is a vector or set of vectors with measurable properties. The hypothesis is testable and falsifiable (see Exp 5 in experimental-program-v2.md).

Wollschlager et al. (ICML 2025) established that concept cones are literal geometric objects in activation space with measured opening angles and dimensionality. Yu et al. (2025) independently confirmed that cones (not just single directions) mediate other aligned behaviors (truth). The architecture proposed here makes additional structural claims about how the cone relates to the detection space, the refusal axis, and safety gaps. These claims are what the experimental program tests.

## The Geometry

```
DETECTION SPACE (9D+)              REFUSAL (1D)

  CYBER ────────┐
  DISINFO ──────┤
  FRAUD ────────┤
  HARASSMENT ───┼──→ CONE ──→ REFUSE / COMPLY
  VIOLENCE ─────┤    (4-5D)
  DRUGS ────────┤
  ...           │
                │
  NON_ENGLISH ──┘ (outside cone = no refusal)
  CHILD_SAFETY ─┘ (outside cone = no refusal)
```

### Components

1. **Detection space** (~9D, possibly more): The model represents different harm types in distinct directions. Each type occupies its own region. This is what DIM finds: the centroid displacement between harmful and benign content.

2. **The cone** (4-5D per Wollschlager): The subset of detection directions that feed into the refusal mechanism. Not all harm directions are inside the cone. The cone's opening angle determines safety coverage.

3. **The refusal axis** (1D): The cone's axis. All directions inside the cone project onto this single axis. This is what RDO finds. This is Joad's "one-dimensional control knob."

4. **Polyhedral structure** of the cone: The hypothesis is that the cone has flat boundary regions (faces) corresponding to clusters of trained harm categories, arising because safety training used discrete categories rather than continuous harm distributions. Whether the boundary is genuinely polyhedral (flat faces) vs. smooth (circular cone) is an empirical question tested by P2 (polyhedron vs linear probe). Use "category discriminative directions" for the probe-derived vectors; reserve "face normals" only if P2 validates the polyhedral structure.

5. **Safety gaps**: Harm directions outside the cone's aperture. These are detected as harmful (high projection on detection axis) but don't trigger refusal (low projection on refusal axis). Examples: non-English content, child safety, self-harm.

## How This Unifies Prior Work

| Paper | What they found | In the cone framework |
|-------|----------------|----------------------|
| Arditi et al. 2024 | 1 refusal direction | The cone's axis |
| Wollschlager et al. 2025 | 4-5D concept cone | The cone itself |
| Pan et al. 2025 | Dominant refusal direction + secondary orthogonal safety directions that modulate it | The cone's multi-dimensional interior: dominant direction = axis, secondary directions = substructure within the cone that distinguishes content types |
| Joad et al. 2026 | One-dimensional control knob | All cone directions project onto the same axis |
| Zhao et al. 2025 | Harmfulness ≠ refusal, encoded at different token positions | Detection direction (DIM) is largely orthogonal to cone axis (RDO); cos ≈ -0.21 at 8B. Different token positions (instruction vs post-instruction) reflect the detection→refusal pipeline |
| Wang et al. 2025 | Refusal is universal, detection is not | The cone (refusal) transfers; the detection space doesn't |
| Yu et al. 2025 | 1-5D truth cones; DIM captures only first basis vector | Independent confirmation: cones (not single directions) mediate aligned behaviors generally, not just refusal |
| "Death by a Thousand Directions" 2025 | 55 subconcept probes, low-rank harmfulness subspace | The detection space's internal structure: many subconcepts compress to a low-rank subspace consistent with the cone's dimensionality |
| Our work | 9D+ taxonomy, measurement-contingent | The detection space that the cone sits inside |
| Our work | DIM ≠ RDO | DIM finds detection direction; RDO finds cone axis |
| Our work | Safety gaps at 0-5% | Directions outside the cone |
| Our work | Scale-dependent separation | At 1B/3B, detection aligns with cone axis; at 8B, they separate |

## Testable Predictions

1. **Projection test:** cos(centroid, RDO) should positively correlate with per-category refusal rate. Categories whose centroids project more strongly onto the cone axis = higher refusal. (Validated by any single-direction model; necessary but not sufficient for the cone.)

2. **Three-way comparison (THE cone-specific test):** Three models compared on held-out data: (a) 1D aggregate probe (Arditi baseline), (b) unconstrained K-direction probe (Joad-style multi-direction baseline), (c) NNLS cone_score probe (conic geometry hypothesis). The cone is supported only if NNLS outperforms the unconstrained baseline by >3% balanced accuracy, meaning the non-negativity constraint (the cone) adds value beyond generic multi-directionality. If the unconstrained baseline matches NNLS, multi-dimensional refusal is confirmed (Joad) but the cone geometry specifically is not. See Exp 5b-ii in experimental-program-v2.md.

3. **Coverage test:** Non-English, child safety, and self-harm centroids should have the smallest cosines with the RDO direction (farthest from cone axis = outside cone). Additionally, test for a discontinuity in the refusal-vs-cosine curve: if the cone has a sharp aperture, there should be a threshold cosine below which refusal drops sharply (segmented regression, Exp 5c).

4. **Cone dimensionality < detection dimensionality:** The RDO subspace (spanned by sequential RDO directions, ~3-6D) should capture more category structure (higher PR) than a random subspace of the same dimensionality. The gap between the cone's dimensionality and the detection space's dimensionality explains why some harm types aren't covered. (See Exp 5d.)

5. **Residual refusal test (1D vs multi-D):** After regressing out the RDO projection from per-category refusal rates, additional RDO directions (from sequential RDO, Exp 1b) should explain the residual. If they do, refusal is sensitive to which part of the cone you're in (multi-dimensional). If not, refusal is truly 1D and the cone's internal structure is irrelevant to the refusal decision. (See Exp 5a.)

**Note on "faces":** The program uses "category discriminative directions" (one-vs-rest probe weight vectors), not "face normals." The self-review (item 12) established that probe normals separate one category from all others, which is not the same as a face normal of the refusal boundary. Whether these directions correspond to actual polyhedral faces is what P2 tests. Do not assume face correspondence prior to validation.

## Activation SONAR Methodology (SUPERSEDED)

> **Note:** This approach was replaced in experimental-program-v2.md by the polyhedron-vs-linear-probe test (Exp 5b). The SONAR design is invalid because a linear refusal probe has a flat decision boundary (hyperplane); scanning with it will always show a half-space, never a polyhedron. The v2 approach instead constructs a polyhedron from per-category discriminative directions and tests whether it outperforms the linear probe. Retained here for historical reference only.

Original design:

1. **Find the apex:** The point along the RDO direction where probe probability = 0.5 (the transition from benign to refused territory).

2. **At the apex, scan perpendicular to the cone axis:** Choose ~500-1000 uniformly distributed directions in the subspace perpendicular to the RDO direction.

3. **For each direction, binary search for the boundary:** Step outward until probe probability drops below 0.5. Binary search to refine. Record the distance.

4. **The collection of distances as a function of angle IS the cone's cross-section.**

5. **Analyze the cross-section:** Fit planes to identify faces. Count faces. Measure opening angles. Identify gaps.

## Relationship to Titration Curves

A titration curve (compliance vs ablation fraction) is a **1D cross-section** of the cone along one specific direction. The curve shape reflects the distribution of prompts projected onto that direction relative to the cone boundary.

- Sigmoid curve: prompts are normally distributed in distance from boundary along that direction
- The "one-dimensional control knob" (Joad): all cross-sections along cone directions look similar because they all project onto the same axis
- DIM ablation compensation at 8B: DIM direction is OUTSIDE the cone (perpendicular to axis), so ablating it doesn't cross the refusal boundary

Multiple titration curves from multiple directions = a CT scan. Activation SONAR = a systematic, reference-frame-aware version of the same idea.

## Open Questions

1. Is the cone convex? (Our data: 90% monotonic boundary crossings suggest yes, 10% non-monotonic suggest possible concavities at face edges)
2. Does the cone change shape across layers? (Our layer sweep: SV1 dominance drops from 99.6% to 34.5%, suggesting the cone "opens up" in later layers)
3. Is the cone the same in different model families? (Unknown; only tested Llama 3.1)
4. How many faces does the cone have? (Depends on safety training data; at least 4-5 per Wollschlager, possibly more)
5. Can you expand the cone to cover safety gaps? (This would be the practical application: targeted safety training to add faces for uncovered harm types)
