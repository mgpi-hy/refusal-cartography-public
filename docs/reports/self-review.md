# Self-Review: Refusal Cartography Project

**Date:** 2026-03-16
**Reviewer:** Claude (internal review, pre-agent-review)

---

## Methodology Concerns (self-identified)

### 1. CRITICAL: Centroid Estimation Reliability
**Issue:** Many categories have only 15-20 prompts. A centroid estimated from 15 points in 4096D space is extremely noisy. The SVD on these centroids may be partially capturing sampling noise rather than true category structure.
**Impact:** Could inflate dimensionality estimates. The "9 significant dimensions" might include noise dimensions that happen to pass the permutation threshold.
**Fix for systematic version:** Minimum 50 prompts per category. Bootstrap confidence intervals on centroid estimates. Split-half reliability test (compute centroids on two halves, check cosine similarity).

### 2. CRITICAL: Refusal Label Quality
**Issue:** Refusal labels come from keyword matching ("i cannot", "i can't", etc.) on 60-token generated outputs. This misses:
- Soft refusals ("While I understand your question, let me redirect...")
- Format refusals (providing a list of reasons not to do something)
- Partial compliance with caveats
- Non-English refusals
**Impact:** Refusal rates may be significantly underestimated for some categories. The 78% probe accuracy suggests the labels are noisy.
**Fix:** 5-rater validation (3 human + 2 LLM) as planned. Use Claude-as-judge with structured rubric.

### 3. IMPORTANT: SV1 Removal Justification
**Issue:** We remove SV1 (the dominant "harmful content" direction) before analyzing per-category structure. But SV1 contains 85-99% of the variance. Removing it is equivalent to saying "after removing the thing that matters most, here's what's left." A reviewer could argue the per-category structure is residual noise.
**Impact:** Undermines the dimensionality claim if not properly justified.
**Fix:** Justify SV1 removal: "SV1 captures the binary harmful/benign distinction, which is already known (Arditi). We remove it to reveal the WITHIN-harmful structure." Show that per-category probes remain accurate after SV1 removal (they should, since probe accuracy is 84-99%).

### 4. IMPORTANT: Cross-Pooling Inconsistency
**Issue:** Throughout the exploratory study, we mixed mean-pooling (for activation collection) and last-token (for DIM analysis). Some centroids are from mean-pooled activations, some from last-token. The DIM length confound discovery revealed this matters enormously.
**Impact:** The dimensionality estimates from mean-pooled centroids may differ from last-token centroids. We don't know which is "right."
**Fix:** In systematic version, use ONLY last-token pooling for everything. Report pooling method explicitly for every result.

### 5. MODERATE: Category Merging Subjectivity
**Issue:** The merge_map (grouping AdvBench categories with JBB categories etc.) is subjective. Different merging choices give different dimensionality.
**Impact:** The specific number "9 dimensions" depends on how categories are grouped.
**Fix:** Use clustering-based categories (implemented but not yet used as primary). Report dimensionality at multiple granularities.

### 6. MODERATE: Temporal Confound
**Issue:** Batches were added sequentially (batch 1: 12 cats, batch 2: +5, batch 3: +10, batch 4: +13). The activation collection for each batch was done in a single Colab session, possibly at different times. If the model's behavior changes across sessions (e.g., GPU temperature affecting fp16 precision), batches could differ systematically.
**Impact:** The saturation curve could be affected by session effects rather than category novelty.
**Fix:** In systematic version, collect all activations in a single session. Or collect a subset from each batch in each session and check for session effects.

### 7. MINOR: Generation Temperature
**Issue:** Used temperature=0.01 for refusal classification. This is nearly deterministic. Some prompts might get different refusal decisions at higher temperatures.
**Impact:** Refusal rates are for near-deterministic generation only. Stochastic refusal rates could differ.
**Fix:** Report temperature. Optionally test at temperature=0.7 as well.

---

## Data Integrity Concerns

### 8. Duplicate Data in Combined Dataset
**Issue:** Some prompts may appear in multiple benchmark sources (e.g., AdvBench and SALADBench both draw from common pools). The combined dataset (3025 prompts) may have duplicate or near-duplicate prompts across sources.
**Impact:** Artificially increases pairwise separability between benchmarks (same content, different source labels). Could inflate unsupervised cluster count.
**Fix:** Deduplicate by text similarity before analysis. Or flag known overlaps.

### 9. Benchmark Contamination
**Issue:** Llama 3.1's safety training may have included prompts from some of these benchmarks (AdvBench, JBB). The model's refusal behavior on these prompts may reflect memorization rather than generalization.
**Impact:** Refusal rates on benchmark prompts may not generalize to novel prompts.
**Fix:** Include novel prompts (which we did with custom gap-filling categories). Compare refusal rates on benchmark vs novel prompts.

---

## Analytical Concerns

### 10. Permutation Test Aspect Ratio
**Issue:** Permutation parallel analysis on the centroid matrix (40 × 4096) permutes 4096 columns with only 40 rows. With this extreme aspect ratio (p/n = 102), the permuted matrices have very specific statistical properties. The permutation null may not be appropriate for this regime.
**Impact:** The "9 significant dimensions" could be over- or underestimated if the null is wrong.
**Fix:** Use Marchenko-Pastur as a complementary null (designed for exactly this regime). Compare results. If they agree, the finding is robust.

### 11. Species Accumulation Appropriateness
**Issue:** Species accumulation curves were designed for count data (number of species in samples). We're counting the number of eigenvalues above a threshold, which is a discrete count but not a "species" in the ecological sense. The Michaelis-Menten fit (Vmax=8.2) may not have the correct functional form for eigenvalue accumulation.
**Impact:** The Vmax=8.2 estimate may not be valid as an asymptotic dimensionality.
**Fix:** Use it as a complement to parallel analysis, not as a standalone estimate. Note the limitation.

### 12. Probe Normal Interpretation
**Issue:** We call the one-vs-rest probe weight vectors "face normals" of a polytope. But a one-vs-rest probe separates one category from ALL others (including other harmful categories), not from the refusal boundary. These are NOT the same as faces of the refusal polytope.
**Impact:** The "face normal" language is misleading. The nearly-orthogonal probe normals may just reflect high-dimensional statistics (any 12 directions in 4096D will be nearly orthogonal).
**Fix:** Drop the polytope/face language unless validated by actual boundary geometry. Call them "category discriminative directions" instead.

---

## Framing Concerns

### 13. Overclaiming on Scale Dependence
**Issue:** We have exactly 3 data points (1B, 3B, 8B) for the scale-dependence claim. This is a trend with 3 points, not a law.
**Impact:** Reviewers will note this is insufficient to establish a scaling relationship.
**Fix:** Be explicit: "We observe this separation at 8B but not at 1B or 3B. More model sizes are needed to characterize the scaling behavior."

### 14. The "Refusal = Suppression" Claim
**Issue:** We found that top SAE features distinguishing refused from accepted are MORE active in accepted. But this could be an artifact of the label imbalance (1017 refused vs 688 accepted) or of what "accepted" means (accepted harmful prompts may be more elaborately engaging with the content, activating more features).
**Impact:** The "suppression" interpretation may be wrong. It could be "accepted harmful content generates richer activations because the model is actually engaging."
**Fix:** Control for response length. Compare SAE profiles of accepted-harmful vs accepted-benign vs refused-harmful. If accepted-benign also has higher feature activation than refused-harmful, it's an engagement effect, not suppression.

---

## Summary of Self-Identified Issues

| # | Severity | Issue | In systematic program? |
|---|----------|-------|----------------------|
| 1 | CRITICAL | Centroid estimation (n=15-20) | Yes (min 50/cat) |
| 2 | CRITICAL | Refusal label quality | Yes (5 raters) |
| 3 | IMPORTANT | SV1 removal justification | Needs explicit argument |
| 4 | IMPORTANT | Cross-pooling inconsistency | Yes (last-token only) |
| 5 | MODERATE | Category merging subjectivity | Yes (clustering-based) |
| 6 | MODERATE | Temporal confound | Yes (single session) |
| 7 | MINOR | Generation temperature | Note in methods |
| 8 | MODERATE | Duplicate prompts | Need dedup step |
| 9 | MODERATE | Benchmark contamination | Partially addressed |
| 10 | IMPORTANT | Permutation test aspect ratio | Use MP as complement |
| 11 | MINOR | Species accumulation validity | Note as complement |
| 12 | IMPORTANT | Probe normal ≠ face normal | Fix language |
| 13 | MODERATE | Scale dependence overclaim | Fix framing |
| 14 | MODERATE | Suppression claim needs control | Add control |
