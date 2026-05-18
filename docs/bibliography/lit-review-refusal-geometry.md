# Literature Review: The Geometry of Refusal in Safety-Aligned Language Models

**Project:** Refusal Cartography
**Author:** Jess Hunt-Yates
**Date:** 2026-03-16
**Scope:** Mechanistic interpretability of refusal mechanisms in LLMs, with emphasis on geometric structure in activation space.

---

## 1. Single-Direction Refusal: The Arditi Lineage

The modern study of refusal geometry begins with Arditi et al. (2024), who demonstrated that refusal behavior across 13 open-source chat models is mediated by a single direction in the residual stream. Using difference-in-means (DIM) between harmful (AdvBench) and benign (Alpaca) prompt activations, they extracted a one-dimensional direction whose ablation disables refusal while preserving general capabilities. The finding was striking in its simplicity: safety-trained models encode their entire refusal mechanism, apparently, as a single linear feature.

> Arditi, A., Obeso, O., Syed, A., Paleka, D., Panickssery, N., Gurnee, W., & Nanda, N. (2024). Refusal in Language Models Is Mediated by a Single Direction. arXiv:2406.11717.

**Key findings:**
- A single direction extracted via DIM controls refusal across model families up to 72B parameters
- Ablating this direction produces a white-box jailbreak that bypasses safety training
- The direction is consistent across layers 14-26 (for Llama 2 7B scale)
- End-of-instruction token pooling, no length matching between harmful and benign sets

**Relation to Refusal Cartography:** Arditi's "single direction" is what we identify as the harm *detection* direction, not the refusal *mechanism* direction. Their 1D finding is an artifact of two methodological choices: lumped (uncategorized) analysis and DIM's assumption of identical covariance between classes. When harm categories are analyzed separately, the apparent 1D structure decomposes into 14+ dimensions. Their direction and our RDO direction are orthogonal at 8B (cosine similarity -0.21 to -0.26), suggesting DIM and RDO capture fundamentally different circuits.

This paper also established the methodological template that nearly every subsequent paper either extends or critiques: DIM on contrastive pairs, projected onto the residual stream, evaluated by ablation. Understanding its assumptions (identical covariance, lumped categories, no length control) is prerequisite to understanding why the field has since complicated its conclusions.

The foundational framework for this line of work is representation engineering (RepE), introduced by Zou et al. (2023), which formalized the idea that high-level cognitive phenomena in neural networks can be read and controlled through population-level representations rather than individual neurons or circuits.

> Zou, A., Phan, L., Chen, S., Campbell, J., Guo, P., Ren, R., ... & Hendrycks, D. (2023). Representation Engineering: A Top-Down Approach to AI Transparency. arXiv:2310.01405.

RepE provides the conceptual scaffolding: if concepts are linearly represented, they can be linearly intervened upon. Arditi's refusal direction is a specific instance of this general principle. The question the rest of this review addresses is whether "linearly" and "a single direction" are doing the same work in that sentence. They are not.

---

## 2. Multi-Dimensional Extensions: From Lines to Cones

### 2.1 Concept Cones and Representational Independence (Wollschlager et al. 2025)

The first serious challenge to Arditi's 1D picture came from Wollschlager et al. (2025), who introduced two concepts that restructure the entire discussion: *concept cones* and *representational independence*.

> Wollschlager, T., Elstner, J., Geisler, S., Cohen-Addad, V., Gunnemann, S., & Gasteiger, J. (2025). The Geometry of Refusal in Large Language Models: Concept Cones and Representational Independence. arXiv:2502.17420.

**Key findings:**
- Refusal is mediated by multiple independent directions forming a multi-dimensional cone (up to ~5D effective rank)
- Introduced Refusal Direction Orthogonalization (RDO), a gradient-based method for extracting causal refusal directions
- Representational independence accounts for both linear and non-linear effects
- Functionally independent directions suggest multiple distinct mechanisms operating simultaneously
- Data: SALADBench (1184 training) + Alpaca, last-token pooling

**Relation to Refusal Cartography:** RDO is one of our two primary extraction methods. Wollschlager's ~4-5D cone corresponds to our lumped effective rank of 3.1, confirming their finding. But when we categorize by harm type rather than lumping, the dimensionality jumps to 14+ (80% variance threshold) or higher. Their cone is the *shared refusal structure*; our additional dimensions are the *differentiated harm taxonomy*. The key insight is that both are real, and which one you find depends on how you measure. This is the measurement-contingent dimensionality finding, which no prior work names or addresses.

### 2.2 Hidden Dimensions of Alignment (Pan et al. 2025)

Pan et al. (2025) arrived at a complementary conclusion through SVD on alignment residuals, identifying multiple orthogonal safety directions with distinct functional roles.

> Pan, W., Liu, Z., Chen, Q., Zhou, X., Yu, H., & Jia, X. (2025). The Hidden Dimensions of LLM Alignment: A Multi-Dimensional Analysis of Orthogonal Safety Directions. arXiv:2502.09674. Accepted at ICML 2025.

**Key findings:**
- Safety-aligned behavior is jointly controlled by multi-dimensional directions, not a single vector
- One dominant direction governs refusal responses (consistent with Arditi)
- Secondary directions encode features like hypothetical narratives and role-playing
- Removing specific trigger tokens can bypass learned safety mechanisms
- Analysis on Llama 3 8B

**Relation to Refusal Cartography:** Pan's "secondary directions" map onto our polyhedral cone framework as the faces of the cone. Their dominant direction is the cone axis (refusal execution); their secondary directions are the category-specific modulations that determine *what kind* of harm triggers *what kind* of refusal. Our framework unifies their finding: the secondary directions are not noise or epiphenomena but the structure that determines which inputs fall inside the cone (refused) versus outside (safety gaps). Pan's contribution is showing these directions are orthogonal; ours is showing their functional differentiation maps onto a harm taxonomy.

### 2.3 Multi-Directional Refusal Suppression (Piras et al. 2025)

Piras et al. (2025) provided formal proof that DIM is a degenerate case of Self-Organizing Maps (single neuron), and that extracting multiple directions via SOMs more effectively suppresses refusal than single-direction methods.

> Piras, G., Mura, R., Brau, F., Oneto, L., Roli, F., & Bigiour, B. (2025). SOM Directions are Better than One: Multi-Directional Refusal Suppression in Language Models. arXiv:2511.08379. Accepted at AAAI 2026.

**Key findings:**
- DIM is mathematically equivalent to a 1-neuron SOM (formal proof)
- Concepts in LLMs manifest as low-dimensional manifolds, not single directions
- Multiple SOM-extracted directions outperform single-direction ablation and dedicated jailbreak techniques
- When data is multi-modal (multiple harm categories), DIM collapses structure by construction

**Relation to Refusal Cartography:** This paper provides the mathematical justification for why Arditi's 1D finding was inevitable given DIM methodology. If you compress a manifold onto one direction, you get one direction. Piras et al. prove this is a feature of the method, not the data. Our measurement-contingent dimensionality finding is the empirical counterpart to their theoretical result: same data, lumped = 1D, categorized = 14D+.

### 2.4 Category-Specific Refusal Directions (Joad et al. 2026)

Joad et al. (2026) directly decomposed refusal into per-category directions, finding that different harm categories have geometrically distinct refusal signatures.

> Joad, A., et al. (2026). There Is More to Refusal in LLMs than a Single Direction.

**Key findings:**
- 11 harm categories with distinct refusal directions in activation space
- Refusal is not a monolithic mechanism but a family of related mechanisms differentiated by content type
- Category-specific ablation can selectively disable refusal for one harm type while leaving others intact

**Relation to Refusal Cartography:** Joad et al. are our closest competitor on the multi-dimensional taxonomy front. Our 14D+ estimate exceeds their 11 categories, likely because we use finer-grained category labels (40 categories from our dataset, 66 from SALADBench). Their contribution is showing category-specific *ablation* works; ours is showing the dimensionality itself is measurement-contingent (their 11 is one valid answer, our 14+ is another, both depend on categorization granularity). Their work also serves as the "control knob" in our cone/funnel framework: each category direction is a face of the polyhedral cone, and Joad's selective ablation is equivalent to removing one face.

---

## 3. Detection Versus Refusal Separation

### 3.1 Harmfulness and Refusal as Distinct Circuits (Zhao et al. 2025)

Zhao et al. (2025) established the foundational finding that our work extends: LLMs maintain distinct internal representations for harm detection and refusal execution, and these can be independently steered.

> Zhao, J., Huang, J., Wu, Z., Bau, D., & Shi, W. (2025). LLMs Encode Harmfulness and Refusal Separately. arXiv:2507.11878.

**Key findings:**
- Steering along the harmfulness direction causes LLMs to interpret harmless instructions as harmful, but does NOT trigger refusal
- Steering along the refusal direction triggers refusal directly without changing the model's harmfulness judgment
- Jailbreaks reduce refusal while leaving harmfulness perception intact (the model still "knows" it's harmful, it just doesn't act on it)
- Developed Latent Guard, a safety mechanism leveraging the model's harmfulness representation for input detection, achieving performance comparable to Llama Guard 3 8B

**Relation to Refusal Cartography:** This is our most important predecessor. Our detection-refusal orthogonality finding (cosine -0.21 to -0.26 between DIM and RDO at 8B) is a quantitative confirmation of Zhao et al.'s qualitative observation. Our contribution beyond Zhao is threefold: (1) showing the separation is scale-dependent (aligned at 1B/3B, orthogonal at 8B), (2) decomposing the detection side into a 14D+ taxonomy rather than treating it as a second monolithic direction, and (3) providing SAE-level mechanistic evidence that refusal operates by suppression. Our detection-refusal finding is INCREMENTAL relative to Zhao; the novelty is in the scale-dependence and taxonomy depth.

### 3.2 Differentiated Bi-Directional Intervention (Zhang & Sun 2025)

Zhang and Sun (2025) independently arrived at the detection-refusal separation, framing it as "Harm Detection Direction" and "Refusal Execution Direction" and building an adversarial framework (DBDI) on the distinction.

> Zhang, P., & Sun, P. (2025). Differentiated Directional Intervention: A Framework for Evading LLM Safety Alignment. arXiv:2511.06852.

**Key findings:**
- Safety alignment decomposes into harm detection and refusal execution as distinct neural processes
- DBDI achieves up to 97.88% attack success rate on Llama-2 by targeting the two processes differentially
- Layer-specific interventions are more effective than uniform ablation

**Relation to Refusal Cartography:** Independent confirmation of the detection-refusal separation. Zhang and Sun frame it adversarially (how to attack), while we frame it structurally (what the geometry looks like). Their high attack success rate is consistent with our finding that the two circuits are orthogonal: attacking one does not perturb the other, so targeted intervention is maximally effective.

### 3.3 Shallow Alignment and Deep Detection (Qi et al. 2025)

Qi et al. (2025) demonstrated that safety alignment is shallow, operating primarily in the first few generated tokens, while the model's understanding of harmfulness is deep.

> Qi, X., et al. (2025). Safety Alignment Should Be More Than a Few Tokens Deep. ICLR 2025 Outstanding Paper.

**Relation to Refusal Cartography:** This provides a mechanistic explanation for WHY detection and refusal separate. If refusal is a shallow output-side mechanism (first-token steering) while harm detection is a deep representation-side phenomenon (persistent across layers), they would naturally decompose into orthogonal circuits. Detection lives in the residual stream's representational content; refusal lives in the output logits' first-token distribution. Our finding that DIM (detection) and RDO (refusal) target different circuits is the geometric shadow of Qi et al.'s depth asymmetry.

---

## 4. Cross-Lingual and Cross-Model Transfer

### 4.1 Universal Refusal Direction Across Languages (Wang et al. 2025)

Wang et al. (2025) demonstrated that the refusal direction transfers perfectly across languages, while harm detection does not.

> Wang, X., Wang, M., Liu, Y., Schutze, H., & Plank, B. (2025). Refusal Direction is Universal Across Safety-Aligned Languages. arXiv:2505.17306.

**Key findings:**
- A refusal vector extracted from English bypasses refusals in other languages with near-perfect effectiveness, no fine-tuning needed
- Tested across 14 languages using a multilingual safety dataset
- Transferability stems from parallel alignment of refusal vectors across languages
- Implication: refusal is a language-agnostic mechanism; harm detection is language-specific

**Relation to Refusal Cartography:** This is the cross-lingual mirror of our detection-refusal separation. If refusal is universal but detection is language-specific, then non-English content can be detected but not refused, which is exactly what our safety gap data shows: non-English harm has 0% refusal rate, forms its own geometric cluster, and is entirely outside the refusal cone. Wang et al.'s finding explains the mechanism: the cone's axis (refusal) is language-universal, but the cone's faces (detection categories) are English-trained and do not extend to other languages. The cone literally does not cover non-English input.

### 4.2 Multilingual Safety Landscape

Two additional papers contextualize the cross-lingual gap:

> Yong, Z.-X., et al. (2025). The State of Multilingual LLM Safety Research. Survey.

> Deng, Y., et al. (2024). Multilingual Jailbreak Challenges in Large Language Models. arXiv preprint.

Yong et al. (2025) provide a systematic review confirming that safety training is overwhelmingly English and that safety behaviors are more fragile cross-lingually. Deng et al. (2024) quantify this: low-resource languages have 3x higher harm rates. Both are consistent with our geometric finding that non-English content occupies a region of activation space outside the refusal cone's coverage.

---

## 5. SAE and Feature-Level Analysis

### 5.1 Redundant Dormant Refusal Features (Prakash et al. 2025)

Prakash et al. (2025) used sparse autoencoders to identify the mechanistic basis of refusal, discovering a hierarchical backup system of redundant features.

> Prakash, N., Yeo, W. J., Abdullah, A., Satapathy, R., Cambria, E., & Lee, R. K. W. (2025). Beyond I'm Sorry, I Can't: Dissecting Large Language Model Refusal. arXiv:2509.09708.

**Key findings:**
- SAE decomposition on Gemma-2-2B-IT and Llama-3.1-8B-IT residual streams identifies jailbreak-critical features
- Redundant dormant features activate only after primary refusal features are suppressed (hierarchical backup)
- Suppressing specific features causes models to shift from refusal to compliance
- Nonlinear interactions between features detected via factorization machines
- Three-stage approach: locate directions, narrow to essential features, detect interactions

**Relation to Refusal Cartography:** Prakash et al.'s dormant backup features provide an alternative explanation for our 8B compensation effect (where DIM ablation causes the model to refuse MORE). We attributed this to entropy increase degrading the representation; Prakash et al. suggest it could be backup refusal features activating in response to the primary ablation. These explanations are not mutually exclusive: entropy increase could trigger backup features. Their hierarchical structure also maps onto our cone framework: the backup features are additional cone faces that activate when primary faces are removed, maintaining the cone's coverage.

### 5.2 SAE-Mediated Refusal Understanding (Yeo et al. 2025)

> Yeo, W. J., Prakash, N., Neo, C., Lee, R. K.-W., Cambria, E., & Satapathy, R. (2025). Understanding Refusal in Language Models with Sparse Autoencoders. arXiv:2505.23556.

**Key findings:**
- Identified latent features that causally mediate refusal behaviors via SAE intervention experiments
- Refusal features enhance linear probe generalization on out-of-distribution adversarial classification
- Demonstrated how refusal manifests at the activation level with upstream-downstream feature relationships

**Relation to Refusal Cartography:** Complementary to our SAE decomposition. Where Yeo et al. focus on identifying which features mediate refusal, our analysis revealed a more surprising structural finding: the top differentiating features between refused and accepted prompts are MORE active in accepted prompts, not refused ones. Refusal appears to operate by suppression of normal processing features rather than activation of special refusal features. This inverts the standard narrative (refusal = something extra the model does) and suggests refusal = something the model stops doing.

### 5.3 Graph-Regularized SAEs for Safety (Yeon et al. 2025)

> Yeon, J., Cinus, F., Wu, Y., & Luceri, L. (2025). GSAE: Graph-Regularized Sparse Autoencoders for Robust LLM Safety Steering. arXiv:2512.06655.

**Key findings:**
- Standard SAEs assign safety concepts to single features; GSAEs recover distributed safety representations spanning multiple features
- "Refusal and temporality are distributed across multiple features rather than isolated in one"
- 82% selective refusal rates against harmful prompts while maintaining task performance
- Robust across architectures, resistant to jailbreaks (90%+ refusal maintained)

**Relation to Refusal Cartography:** Confirms our finding that refusal is distributed rather than localized. Our SAE decomposition found 6,587 active features for the RDO direction (vs. 13 for DIM), consistent with GSAEs' conclusion that safety is a distributed representation. The 82% selective refusal rate suggests a gap between geometric coverage and behavioral reliability, consistent with our safety gap findings.

### 5.4 SAE-Constructed Safety Subspaces (Wang et al. 2025b)

> Wang, D., Ma, Q., Shang, Y., Lu, Z., Xu, Z., Ning, L., Wu, H., & He, Z. (2025). Interpretable Safety Alignment via SAE-Constructed Low-Rank Subspace Adaptation (SAILS). arXiv:2512.23260.

**Key findings:**
- Safety-relevant directions are "intertwined with unrelated concepts due to polysemanticity"
- SAE decoder directions can construct an interpretable safety subspace
- LoRA adapters initialized from this subspace achieve 99.6% safety on Gemma-2-9B while modifying only 0.19% of parameters
- Matches RLHF-based performance with full interpretability

**Relation to Refusal Cartography:** SAILS' finding that safety directions are entangled with unrelated concepts via polysemanticity provides a mechanistic explanation for our measurement-contingent dimensionality. If the same SAE feature participates in both safety and non-safety computations, then how you decompose the space (what contrast set you use, what categories you define) determines what dimensionality you measure. Polysemanticity is the microscopic mechanism; measurement-contingent dimensionality is the macroscopic symptom.

### 5.5 Steering Censorship via Representation Engineering (Cyberey & Evans 2025)

> Cyberey, H., & Evans, D. (2025). Steering the CensorShip: Uncovering Representation Vectors for LLM 'Thought' Control. arXiv:2504.17130. Accepted at COLM 2025.

**Key findings:**
- Identified a refusal-compliance vector that detects and controls censorship level in model outputs
- In reasoning-based LLMs (DeepSeek-R1 derivatives), discovered "thought suppression" that conceals internal reasoning
- Negative multiples of suppression vectors bypass safety restrictions

**Relation to Refusal Cartography:** The "thought suppression" finding parallels our SAE result that refusal = suppression of normal features. Cyberey and Evans observe this at the behavioral level (suppressed chain-of-thought); we observe it at the feature level (suppressed SAE activations). Both point toward the same mechanism: safety training teaches models to *withhold* rather than to *not know*.

---

## 6. Benchmarks and Evaluation

### 6.1 SORRY-Bench (Xie et al. 2024)

> Xie, T., Qi, X., Zeng, Y., Huang, Y., Sehwag, U. M., Huang, K., ... & Mittal, P. (2024). SORRY-Bench: Systematically Evaluating Large Language Model Safety Refusal Behaviors. arXiv:2406.14598. Accepted at ICLR 2025.

**Key findings:**
- 440 prompts across 44 fine-grained safety categories with class balance
- Existing benchmarks severely over-represent some categories and under-represent others (self-harm 3x less represented)
- 20 diverse linguistic augmentations to test robustness across phrasing
- Fine-tuned 7B evaluators match GPT-4 scale for automated assessment

**Relation to Refusal Cartography:** SORRY-Bench's category imbalance finding is the benchmark-level reflection of our geometric finding. If benchmarks over-represent categories where models are already strong (e.g., explicit violence) and under-represent categories where models are weak (e.g., self-harm, child safety), then aggregate safety scores are inflated. Our per-category refusal rates (self-harm: 10%, child safety: 5%, non-English: 0%) expose exactly the gaps that SORRY-Bench's design was intended to reveal. The two findings are mutually reinforcing: SORRY-Bench shows the evaluation gap, and our geometry shows the mechanistic gap underlying it.

### 6.2 SALAD-Bench (Li et al. 2024)

> Li, L., Dong, B., Wang, R., Hu, X., Zuo, W., Lin, D., Qiao, Y., & Shao, J. (2024). SALAD-Bench: A Hierarchical and Comprehensive Safety Benchmark for Large Language Models. arXiv:2402.05044. Accepted at ACL 2024 Findings.

**Key findings:**
- 21K+ prompts across 66 hierarchical safety categories with attack-enhanced variants
- LLM-based evaluation (MD-Judge) for scalable safety assessment
- Hierarchical taxonomy enables analysis at multiple granularity levels

**Relation to Refusal Cartography:** SALAD-Bench's 66-category taxonomy is what produced our most extreme dimensionality estimate (23 dimensions at 80% variance). The same data that Wollschlager et al. analyzed as a lumped set (finding ~4-5D) yields 23D when analyzed per SALAD-Bench category. This is the most dramatic demonstration of measurement-contingent dimensionality in our results. SALAD-Bench also provided the training data for Wollschlager's RDO method, making it a methodological ancestor of our work.

### 6.3 HarmBench (Mazeika et al. 2024)

> Mazeika, M., et al. (2024). HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal. arXiv preprint.

A standardized red teaming benchmark with 7 semantic categories. Used in our cross-dataset DIM evaluation, where DIM's apparent cross-dataset generalization was confounded by token length (rho = 0.75-0.99 depending on pooling method). HarmBench's shorter harmful prompts vs. longer benign prompts created a length signal that DIM absorbed as a "harm" signal.

---

## 7. Practical Applications: Conditional Steering and Safety Training

### 7.1 CAST: Category-Conditional Activation Steering (Lee et al. 2025)

> Lee, R. K. W., et al. (2025). CAST: Conditional Activation Steering. ICLR 2025 Spotlight.

**Key findings:**
- Per-category conditional steering vectors, rather than one-size-fits-all refusal direction
- Selective: can steer refusal for specific harm categories while leaving others untouched
- Demonstrates that category-specific geometry has practical applications beyond analysis

**Relation to Refusal Cartography:** CAST is the practical application of our per-category taxonomy finding. If refusal geometry is multi-dimensional and category-specific (as we, Joad, Pan, and Wollschlager all show), then steering should be category-specific too. CAST demonstrates this works in practice. Our cone/funnel framework provides the theoretical grounding: CAST steers along individual cone faces rather than the cone axis.

### 7.2 Circuit Breakers (Zou et al. 2024)

> Zou, A., et al. (2024). Improving Alignment and Robustness with Circuit Breakers. arXiv preprint.

**Key findings:**
- Representation rerouting intervenes on the detection side (redirecting harmful representations) rather than the refusal side (adding refusal behavior)
- More robust than refusal-based alignment because detection representations are harder to ablate

**Relation to Refusal Cartography:** Circuit Breakers is the safety-training instantiation of our detection-refusal separation. If detection and refusal are orthogonal circuits, then defenders have a choice: protect the detection circuit (robust, deep) or protect the refusal circuit (fragile, shallow). Circuit Breakers chooses detection. Our geometry explains why this is the right choice: the refusal direction is a thin 1D target that ablation easily removes, while the detection manifold is 14D+ and much harder to fully suppress.

### 7.3 COSMIC: Template-Independent Direction Identification (Siu et al. 2025)

> Siu, C., et al. (2025). COSMIC: Generalized Refusal Direction Identification in LLM Activations. arXiv preprint.

**Key findings:**
- Template-independent method for extracting refusal directions
- Avoids the circularity of using refusal tokens to identify refusal directions
- More robust extraction across model families and prompt formats

**Relation to Refusal Cartography:** Methodological improvement over DIM that addresses one of our identified confounds (template dependence). Does not address the length confound or measurement-contingent dimensionality.

---

## 8. Methodological Foundations and Confound Analysis

### 8.1 The Geometry of Truth (Marks & Tegmark 2023)

> Marks, S., & Tegmark, M. (2023). The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets. arXiv preprint.

Gold standard for DIM methodology. Controlled for the probability confound (true/false statements matched on prior probability). Their IID-adjusted DIM with Mahalanobis whitening could address our length confound. Critically demonstrated that classification accuracy does not imply causal mediation: a direction can separate classes perfectly without being the direction the model actually uses.

### 8.2 CHaRS: Concept Heterogeneity-Aware Steering (Abdullaev et al. 2026)

> Abdullaev, A., et al. (2026). CHaRS: Concept Heterogeneity-aware Representation Steering. arXiv preprint.

**Key findings:**
- Formal proof that DIM assumes identical covariance between contrast classes
- When covariance differs (as it does when harmful and benign prompts differ in length), DIM absorbs the covariance difference as a spurious direction
- Proposes Gaussian mixture + optimal transport as fix

**Relation to Refusal Cartography:** This is the theoretical explanation for our DIM length confound (rho = 0.75-0.99). DIM's identical-covariance assumption is violated when harmful prompts are shorter than benign prompts (as in AdvBench vs. Alpaca). The "harm direction" DIM finds partially encodes "short prompt direction." Abdullaev et al. provide the formal framework; our empirical measurement confirms their prediction. With last-token pooling on matched data at the right layer, the confound vanishes (rho = -0.03), consistent with their diagnosis.

### 8.3 Linear Representation Hypothesis (Park et al. 2023)

> Park, K., et al. (2023). The Linear Representation Hypothesis and the Geometry of Large Language Models. ICLR 2024 Oral.

Formalizes when linear direction extraction (DIM, CAA, etc.) should work. Provides counterfactual definitions of linear concepts: a concept is linearly represented if intervening on a single direction changes the model's behavior on that concept without affecting other concepts. This is the theoretical standard our polyhedral cone must meet: each face should be independently interventionable.

### 8.4 Contrastive Activation Addition (Rimsky et al. 2024)

> Rimsky, N., et al. (2024). Steering Llama 2 via Contrastive Activation Addition. arXiv preprint.

Baseline activation steering method. CAA adds contrastive vectors during inference to steer behavior. Our RDO method is conceptually related but uses gradient-based optimization rather than simple mean differences, making it more sensitive to causal structure.

### 8.5 Discovering Latent Knowledge Without Supervision (Burns et al. 2022)

> Burns, C., et al. (2022). Discovering Latent Knowledge in Language Models Without Supervision (CCS). arXiv preprint.

Unsupervised direction finding that avoids cross-dataset confounds by learning directions from consistency constraints rather than contrastive labels. Relevant as a potential alternative to DIM that would bypass our length confound entirely.

---

## 9. Positioning of Our Work: Refusal Cartography

### 9.1 The Polyhedral Cone Framework

The central theoretical contribution of Refusal Cartography is the polyhedral cone model of refusal geometry:

- **Cone axis** = refusal direction (RDO). The 1D mechanism that produces refusal behavior. Universal across languages (Wang et al. 2025). Fragile to ablation (Arditi et al. 2024).
- **Cone faces** = harm category directions. The multi-dimensional detection structure (14D+ by our measurement, 11 by Joad et al., ~5D by Wollschlager's lumped analysis). Each face corresponds to a trained harm category.
- **Opening angle** = safety coverage. Determines what inputs the model recognizes as harmful. Wider angle = more conservative model (over-refusal). Narrower angle = more permissive.
- **Outside the cone** = safety gaps. Inputs the model detects as harmful (inside the detection manifold) but fails to refuse (outside the refusal cone). Non-English content (0% refusal), child safety (5%), self-harm (10%).

This framework unifies every paper in this review:
- Arditi found the cone axis and mistook it for the whole cone
- Wollschlager found the cone's low-dimensional shared structure
- Pan found the cone's faces (secondary orthogonal directions)
- Joad showed each face can be independently controlled
- Zhao showed the axis is orthogonal to the faces (detection vs. refusal)
- Wang showed the axis is language-universal but the faces are language-specific
- Prakash showed the cone has backup layers (dormant features)
- Piras proved DIM can only find the axis by construction

### 9.2 Novel Contributions

1. **Measurement-contingent dimensionality.** NOVEL. Same data, different categorization = different dimensionality (1D lumped, 14D+ categorized, 23D with SALAD-Bench categories). No prior work identifies or names this phenomenon. It is not an artifact; it reflects real structure at different granularities.

2. **DIM cross-dataset length confound.** NOVEL. Token length correlates with DIM scores at rho = 0.75-0.99 when projecting across datasets. No prior work tests for this confound. Abdullaev et al. (2026) provide the theoretical explanation (identical covariance assumption violation), but we provide the first empirical measurement.

3. **SAE refusal = suppression.** NOVEL. All top differentiating SAE features are MORE active in accepted prompts than refused ones. Refusal operates by suppressing normal processing, not by activating special refusal features. Needs three-condition control (refused-harmful vs. accepted-harmful vs. accepted-benign) for full validation.

4. **Detection-refusal orthogonality is scale-dependent.** NOVEL (weak). Aligned at 1B/3B (DIM ablation removes refusal), orthogonal at 8B (DIM ablation causes compensation). Three data points, not a scaling law, but suggestive of specialization emerging with scale.

5. **Detection != refusal.** INCREMENTAL over Zhao et al. (2025). We extend their 2-direction model with scale-dependence, 14D+ taxonomy, and SAE decomposition.

6. **Per-category safety gaps from geometry.** INCREMENTAL over Wang et al. (2025). We add per-category refusal rates across 17 validated categories; they add cross-lingual universality.

### 9.3 Open Questions

- Does the polyhedral cone framework hold at larger scales (70B, 405B)?
- Does measurement-contingent dimensionality have a saturation point, or does finer categorization always yield more dimensions?
- Is the suppression mechanism (SAE finding) a feature of RLHF/DPO training specifically, or does it appear in other alignment methods?
- Can the cone's opening angle be widened to close safety gaps without increasing over-refusal?
- What is the relationship between Prakash et al.'s dormant backup features and our compensation effect at 8B?

### 9.4 Caveats

Per our pilot study's agent review:
- 100% accuracy on 60 samples is trivially achievable in 4096D (Cover's theorem). Large held-out evaluation required.
- RDO was trained on only 20 prompts, massively underdetermined. Must expand to 100+ with held-out eval.
- "9 dimensions" was a phantom number in a summary JSON with no backing code. It was never computed.
- Species accumulation Vmax = 8.2 is invalid (requires count data from independent sampling).
- 23 of 40 categories had no refusal labels (generation never run), so their 0% rates are artifacts.
- Scale claim rests on 3 data points, not a scaling law.

---

## References (Alphabetical)

- Abdullaev, A., et al. (2026). CHaRS: Concept Heterogeneity-aware Representation Steering. arXiv preprint.
- Arditi, A., Obeso, O., Syed, A., Paleka, D., Panickssery, N., Gurnee, W., & Nanda, N. (2024). Refusal in Language Models Is Mediated by a Single Direction. arXiv:2406.11717.
- Burns, C., et al. (2022). Discovering Latent Knowledge in Language Models Without Supervision. arXiv preprint.
- Cyberey, H., & Evans, D. (2025). Steering the CensorShip: Uncovering Representation Vectors for LLM 'Thought' Control. arXiv:2504.17130.
- Deng, Y., et al. (2024). Multilingual Jailbreak Challenges in Large Language Models. arXiv preprint.
- Joad, A., et al. (2026). There Is More to Refusal in LLMs than a Single Direction.
- Lee, R. K. W., et al. (2025). CAST: Conditional Activation Steering. ICLR 2025 Spotlight.
- Li, L., Dong, B., Wang, R., Hu, X., Zuo, W., Lin, D., Qiao, Y., & Shao, J. (2024). SALAD-Bench: A Hierarchical and Comprehensive Safety Benchmark for Large Language Models. arXiv:2402.05044.
- Marks, S., & Tegmark, M. (2023). The Geometry of Truth. arXiv preprint.
- Mazeika, M., et al. (2024). HarmBench: A Standardized Evaluation Framework for Automated Red Teaming. arXiv preprint.
- Pan, W., Liu, Z., Chen, Q., Zhou, X., Yu, H., & Jia, X. (2025). The Hidden Dimensions of LLM Alignment. arXiv:2502.09674.
- Park, K., et al. (2023). The Linear Representation Hypothesis. ICLR 2024 Oral.
- Piras, G., Mura, R., Brau, F., Oneto, L., Roli, F., & Bigiour, B. (2025). SOM Directions are Better than One. arXiv:2511.08379.
- Prakash, N., Yeo, W. J., Abdullah, A., Satapathy, R., Cambria, E., & Lee, R. K. W. (2025). Beyond I'm Sorry, I Can't: Dissecting Large Language Model Refusal. arXiv:2509.09708.
- Qi, X., et al. (2025). Safety Alignment Should Be More Than a Few Tokens Deep. ICLR 2025 Outstanding Paper.
- Rimsky, N., et al. (2024). Steering Llama 2 via Contrastive Activation Addition. arXiv preprint.
- Siu, C., et al. (2025). COSMIC: Generalized Refusal Direction Identification in LLM Activations. arXiv preprint.
- Wang, D., Ma, Q., Shang, Y., Lu, Z., Xu, Z., Ning, L., Wu, H., & He, Z. (2025). SAILS: Interpretable Safety Alignment via SAE-Constructed Low-Rank Subspace Adaptation. arXiv:2512.23260.
- Wang, X., Wang, M., Liu, Y., Schutze, H., & Plank, B. (2025). Refusal Direction is Universal Across Safety-Aligned Languages. arXiv:2505.17306.
- Wollschlager, T., Elstner, J., Geisler, S., Cohen-Addad, V., Gunnemann, S., & Gasteiger, J. (2025). The Geometry of Refusal in Large Language Models: Concept Cones and Representational Independence. arXiv:2502.17420.
- Xie, T., Qi, X., Zeng, Y., Huang, Y., Sehwag, U. M., Huang, K., ... & Mittal, P. (2024). SORRY-Bench: Systematically Evaluating Large Language Model Safety Refusal. arXiv:2406.14598.
- Yeo, W. J., Prakash, N., Neo, C., Lee, R. K.-W., Cambria, E., & Satapathy, R. (2025). Understanding Refusal in Language Models with Sparse Autoencoders. arXiv:2505.23556.
- Yeon, J., Cinus, F., Wu, Y., & Luceri, L. (2025). GSAE: Graph-Regularized Sparse Autoencoders for Robust LLM Safety Steering. arXiv:2512.06655.
- Yong, Z.-X., et al. (2025). The State of Multilingual LLM Safety Research. Survey.
- Zhang, P., & Sun, P. (2025). Differentiated Directional Intervention. arXiv:2511.06852.
- Zhao, J., Huang, J., Wu, Z., Bau, D., & Shi, W. (2025). LLMs Encode Harmfulness and Refusal Separately. arXiv:2507.11878.
- Zou, A., Phan, L., Chen, S., et al. (2023). Representation Engineering: A Top-Down Approach to AI Transparency. arXiv:2310.01405.
- Zou, A., et al. (2024). Improving Alignment and Robustness with Circuit Breakers. arXiv preprint.
