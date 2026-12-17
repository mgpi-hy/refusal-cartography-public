# What survived the September 4 causal rerun?

**Two earlier interpretations are withdrawn.** The follow-up did not establish that the intervention targets first-person speech or that harm detection influences refusal through a single intermediate direction.

The earlier experiment optimized a direction using the probability of a first-person opening. Its scoring rule also favored first-person wording. A response could still decline a request after losing that opening. The clean rerun removed the first-token objective and used [three scoring rules](clean_judges.py) that recognize impersonal refusals.

## Prediction and intervention

The main comparison used the same 120 previously refused test prompts in every condition. The table shows the fraction of responses judged to be refusals. This selected sample has a much higher baseline than the full predictive test set.

| Condition | Refusal rate | 95% interval |
| --- | ---: | ---: |
| No intervention | 99.2% | 97.5–100% |
| Remove the learned outcome direction | 98.3% | 95.8–100% |
| Remove the category axis | 95.8% | 91.7–99.2% |
| Remove the independently optimized direction | 16.7% | 10.0–23.3% |
| Random direction | 99.2% | 97.5–100% |
| Variance-matched random direction | 99.2% | 97.5–100% |

[Direction comparison](../results/clean_v4/direction_comparison.json) · [Seed selection](../results/clean_v4/clean_mediator_geometry.json)

A direction useful for predicting labels had little effect when removed. A separately optimized direction had a large effect on measured refusal. The coherence check passed in all these conditions, but it does not measure general ability or establish whether the model answered a request correctly.

## Why the interpretation changed

**First-person speech.** The newly selected direction changed refusal rates without the distinctive first-person signature of the original direction. The earlier objective rewarded that signature, so the old observation cannot independently identify a speech mechanism.

**Order of operations.** In the 80-prompt [stage-order check](../results/clean_v4/clean_stage_order.json), the response to changes along the category axis retained 96.2% of its original slope after the intervention. Random and variance-matched controls retained 94.2% and 96.2%. This comparison provides little evidence for a required intermediate step.

**Depth.** On the [80-prompt layer comparison](../results/clean_v4/clean_dose_and_depth.json), measured refusal was 97.5%, 43.8% and 86.3% for early, middle and late interventions, respectively, versus 16.3% across all sites. The middle band had the largest individual effect. None reproduced the effect across all sites.

## Limits

- Only one of six optimization seeds passed both efficacy and coherence checks. The intervals describe variability across prompts for a selected direction. They do not include seed uncertainty.
- [Blind human validation](../results/clean_v4/judge_validation.json) was still pending. The three automated scoring rules share patterns and can make correlated errors.
- The [source-specific runs](../results/clean_v4/clean_subspace_and_transfer.json) failed their own effectiveness checks, so they do not resolve transfer between sources.
- The study cannot establish a unique mechanism, generalization to other models, or the absence of a refusal decision from changes in wording alone.
