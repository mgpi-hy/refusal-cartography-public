# Annotated Bibliography: Refusal Cartography

**For:** Jess Hunt-Yates and future Claude instances
**Purpose:** Every paper relevant to this project, with what it found and how it relates to our work.

---

## Tier 1: Papers We Must Cite (direct predecessors or extensions)

### Arditi et al. 2024 — "Refusal in Language Models Is Mediated by a Single Direction"
- **What they did:** Found a single direction in the residual stream that controls refusal across 13 models (up to 72B).
- **Pooling:** End-of-instruction tokens (template tokens between user/assistant), summed.
- **Data:** AdvBench (short harmful) + Alpaca (diverse benign). No length matching.
- **We extend:** Their "single direction" is the harm detection direction. We show this is orthogonal to the refusal mechanism at 8B. Their 1D finding is an artifact of lumping + DIM methodology.

### Zhao et al. 2025 — "LLMs Encode Harmfulness and Refusal Separately"
- **What they did:** Found two distinct directions (harmfulness + refusal) that can be independently steered.
- **Key finding:** Jailbreaks reduce refusal while leaving harmfulness perception intact.
- **We extend:** Their 2-direction model to a 14D+ taxonomy. We show the separation is scale-dependent (aligned at 1B, orthogonal at 8B). We add SAE mechanistic decomposition.
- **MUST CITE.** This is the closest prior work to our detection ≠ refusal finding. Our contribution is INCREMENTAL here; novelty is in scale-dependence and taxonomy depth.

### Wollschlager et al. 2025 — "The Geometry of Refusal: Concept Cones"
- **What they did:** Found multi-dimensional polyhedral cones (up to 5D) using RDO. Introduced representational independence.
- **Data:** SALADBench (1184 training) + Alpaca. Last-token pooling.
- **We extend:** Their 4-5D cone to 14D+ via categorized analysis. Their lumped analysis = our lumped (eff. rank 3.1). We show the "4D" is an artifact of not categorizing by harm type. Dimensionality is measurement-contingent.

### Pan et al. 2025 — "The Hidden Dimensions of LLM Alignment"
- **What they did:** Found multiple orthogonal safety directions via SVD on alignment residuals. Secondary directions modulate the primary.
- **We extend:** With quantitative dimensionality estimates and cross-benchmark validation.

### Wang et al. 2025 — "Refusal Direction is Universal Across Languages"
- **What they did:** Refusal directions transfer cross-lingually but harm detection does NOT.
- **Confirms:** Our finding that non-English content is geometrically isolated (own cluster) with 0% refusal.

---

## Tier 2: Methodologically Important Papers

### Marks & Tegmark 2023 — "The Geometry of Truth"
- Gold standard for DIM done right. Controlled for probability confound. Their IID-adjusted DIM (Mahalanobis whitening) could fix our length confound. Showed classification accuracy ≠ causal mediation.

### Abdullaev et al. 2026 — "CHaRS: Concept Heterogeneity-aware Representation Steering"
- Formally proved DIM assumes identical covariance. Explains WHY DIM picks up length. Proposes Gaussian mixture + optimal transport as fix.

### Piras et al. 2025 — "SOM Directions are Better than One"
- Proved DIM is a degenerate case of SOMs (single neuron). When data is multi-modal, DIM collapses structure.

### Lee et al. 2025 — "CAST: Conditional Activation Steering" (ICLR Spotlight)
- Per-category conditional steering. The practical application of our per-category taxonomy finding.

### Belrose et al. 2023 — "LEACE: Perfect Linear Concept Erasure"
- Could erase length before DIM. Diagnostic tool for confound separation.

### COSMIC (Siu et al. 2025) — "Generalized Refusal Direction Identification"
- Template-independent method. Avoids circular refusal token detection.

---

## Tier 3: SAE and Safety Mechanism Papers

### Prakash et al. 2025 — "Beyond I'm Sorry, I Can't"
- Redundant dormant refusal features that activate when primary features suppressed. Hierarchical backup system. Relates to our 8B compensation (though we attributed it to entropy, not backup features).

### O'Brien et al. 2024 — "Steering Language Model Refusal with SAEs"
- SAE steering causes systematic capability degradation. Safety-capability entanglement.

### Yeo et al. 2025 — "Understanding Refusal with SAEs"
- SAE features decompose refusal into interpretable components.

### GSAE (Yeon et al. 2024) — "Graph-Regularized SAEs for Safety"
- Distributed safety representations > individual features. 82% selective refusal.

### Safe-SAIL (Weng et al. 2025) — "Fine-grained Safety Landscape via SAE"
- Per-safety-domain feature identification. Different domains = different features.

---

## Tier 4: Safety Evaluation and Benchmarks

### SORRY-Bench (Xie et al. 2024)
- 440 prompts, 44 fine-grained categories. Shows existing benchmarks over-represent some categories and under-represent others (self-harm 3x less).

### SALADBench (Li et al. 2024)
- 21K prompts, 66 categories. Used by Wollschlager. We showed its categories give 23D (categorized) vs 1D (lumped).

### HarmBench (Mazeika et al. 2024)
- Standardized red teaming. 7 semantic categories. Gated on HF but CSV available on GitHub.

### OR-Bench — "Over-Refusal Benchmark"
- Tests over-refusal (refusing benign content). Used in our titration experiments.

---

## Tier 5: Multilingual Safety

### Yong et al. 2025 — "The State of Multilingual LLM Safety Research"
- Systematic review. Safety training is overwhelmingly English. Safety behaviors are more fragile cross-lingually.

### Deng et al. 2024 — "Multilingual Jailbreak Challenges"
- Low-resource languages have 3x higher harm rate.

---

## Tier 6: Foundational

### Zou et al. 2023 — "Representation Engineering"
- Foundational framework. Reading + controlling model representations.

### Rimsky et al. 2024 — "Steering Llama 2 via CAA"
- Contrastive activation addition. Baseline steering method.

### Qi et al. 2025 — "Safety Alignment Should Be More Than a Few Tokens Deep" (ICLR Outstanding)
- Safety alignment is shallow (first few tokens). Explains why detection (deep) and refusal (shallow) come apart.

### Zou et al. 2024 — "Circuit Breakers"
- Representation rerouting. Intervenes on detection side (robust) rather than refusal side (fragile).

### Burns et al. 2022 — "CCS: Discovering Latent Knowledge Without Supervision"
- Unsupervised direction finding. Avoids cross-dataset confounds.

### Park et al. 2023 — "Linear Representation Hypothesis" (ICLR Oral)
- Formalizes when linear directions should work. Counterfactual definitions.

---

## Papers NOT Yet Read But Potentially Relevant

- Coalson et al. 2026 — "Fail-Closed Alignment" (iterative refusal direction ablation)
- Yu et al. 2025 — "From Directions to Cones" (truth as multi-dimensional cone)
- Ying et al. 2026 — "The Truthfulness Spectrum Hypothesis" (domain-specific truth directions)
- ReFAT (Yu et al. 2024) — "Robust Safeguarding via Refusal Feature Adversarial Training"

---

## Non-CS Methods (applied to our analysis)

| Method | Field | Paper/Origin | Applied? |
|--------|-------|-------------|----------|
| Permutation parallel analysis | Psychometrics | Horn 1965 | PHANTOM: "9 dims" was never computed. Must implement correctly. |
| Broken stick model | Ecology | MacArthur 1957 | YES: 3 dims (conservative) |
| Participation ratio | Physics | Quantum mechanics | YES: 11.6 dims. Use bias-corrected (Chun 2025). |
| Species accumulation | Ecology | Chao 1984 | **INVALID**: requires count data from independent sampling |
| Stable rank | Signal processing | Numerical LA | YES: 4.9 |
| Marchenko-Pastur | Random matrix theory | MP 1967 | YES: 33 above noise (liberal) |
| Power law spectrum | Neuroscience | Stringer et al. 2019 | YES: alpha=1.03 |
| Effective rank | Signal processing | Roy & Vetterli 2007 | YES: 19.4 |
| Levina-Bickel MLE | Statistics | Levina & Bickel 2005 | NOT YET |
| Persistent homology | Topology | TDA literature | NOT YET |
| MAP test | Psychometrics | Velicer 1976 | NOT YET |
| HDBSCAN | Statistics | Cluster validation | NOT YET |
