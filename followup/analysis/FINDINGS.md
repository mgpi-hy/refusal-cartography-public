# Does a nonnegative cone improve refusal prediction?

**The primary test was inconclusive.** On September 2, 2026, the reviewed comparison found a small advantage for a model that could use both positive and negative coefficients. The proposed nonnegative model captured part of that gain, but its advantage over a single direction remained uncertain.

## Design

The study used Llama 3.1 8B Instruct in float16. Across JailbreakBench, Salad-Data and HarmBench, the run retained 3,742 prompts. The primary comparison used only the 3,692 harmful prompts, split into 2,953 training and 739 test cases. Of the test cases, 423 were labeled refused and 316 were labeled otherwise. Including benign prompts could reward a model for recognizing harmfulness alone.

All models used the same held-out examples. The length baseline used input token count. The single-direction model used the difference between mean activations for refused and non-refused training cases. The other two models projected final prompt-token activations at decoder layer 19 (zero-based) onto 40 category directions. Each direction compared a harmful category with the benign reference. Selection used split-half stability without refusal labels. Both models fit logistic regression to the projections. Only the cone model constrained the coefficients to be nonnegative.

The primary outcome was balanced accuracy, the average of the two class-specific recall rates. The protocol specified the endpoint and a 0.02 equivalence margin in the notebook before the comparison. The [source](../refusal_cartography_followup_colab_v2.py) records the decision rule. No external registration is claimed.

## Held-out results

| Predictor | Balanced accuracy | ROC AUC |
| --- | ---: | ---: |
| Token count | 0.529 | 0.536 |
| One direction | 0.905 | 0.969 |
| 40 directions, unconstrained | 0.923 | 0.979 |
| 40 directions, nonnegative | 0.912 | 0.969 |

| Paired difference | Bootstrap mean | 95% interval |
| --- | ---: | ---: |
| Cone minus one direction | +0.007 | −0.002 to +0.016 |
| Unconstrained minus one direction | +0.018 | +0.005 to +0.032 |
| Cone minus unconstrained | −0.011 | −0.024 to +0.002 |

The paired bootstrap resampled test rows within each outcome class 1,000 times. The cone needed both a positive lower confidence limit against one direction and evidence of equivalence to the unconstrained predictor. The first interval crossed zero. The third extended below −0.02, and the conservative upper bound on the absolute difference was 0.053. Failure to establish equivalence leaves open how large the difference really is.

[Full comparison and confusion matrices](../results/followup_v4_3_reviewed/falsification_test_results.json) · [Run configuration](../results/followup_v4_3_reviewed/config.json) · [Layer sweep](../results/followup_v4_3_reviewed/layer_sweep_summary.csv)

## What the audit changed

The initial rubric missed some refusal phrasings and treated some numbered safety redirects as partial compliance. The label review used AI assistance for ambiguous cases and spot checks for other categories. The final file assigned a label to all 3,742 records. The [audit status](../results/followup_v4_3_reviewed/label_audit_status.json) counts accepted automatic labels as reviewed. It does not establish independent human adjudication of every response. Correcting labels reduced the apparent benefit of multiple directions.

The 32-layer sweep was exploratory. It reused the test set, so selecting a layer after seeing the sweep would give an optimistic estimate. These observations apply to the tested model, data and scoring protocol. They cannot establish a particular causal pathway. See the [separate intervention results](../remediation/clean_v4_results.md).
