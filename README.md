# Refusal Cartography

**Can we predict when a language model will refuse a request? Do the same internal signals control the answer?**

In Llama 3.1 8B Instruct, a single direction predicted refusal with 90.5% balanced accuracy on 739 held-out harmful prompts. Allowing 40 directions with positive and negative weights raised that to 92.3%. The nonnegative cone proposed in the pilot reached 91.2% and failed to clear its prespecified evidence thresholds. **The cone test was inconclusive.**

[Read the study](https://synestheizure.net/research/refusal-cartography/testing-the-cone.md) · [Inspect the comparison](followup/analysis/FINDINGS.md) · [Read the causal corrections](followup/remediation/clean_v4_results.md)

## What changed after the pilot

| Question | What the follow-up found |
| --- | --- |
| Does the cone improve prediction? | Its estimated gain over one direction was 0.7 percentage points. The paired 95% interval included zero. |
| Does an accurate predictor control refusal? | In a separate intervention on 120 previously refused prompts, removing the predictive direction left 98.3% refused. Removing a separately optimized direction left 16.7% refused. |
| Did the earlier causal explanation replicate? | Two claims were withdrawn. The first-person signature depended on the objective, and the rerun did not establish the proposed order of detection and refusal. |

The intervention results are **provisional**. Only one of six optimization runs met the selection criteria, and the automated judge still needs independent human validation. Lower measured refusal alone cannot establish what the model understood or whether it gave a substantive answer.

## Check the evidence

Run these commands from the repository root with Python 3. No GPU, model access, or network connection is needed.

```sh
python3 followup/verify_results.py
python3 src/eval_judge.py self-test
python3 -m unittest discover -s tests
```

The [follow-up guide](followup/README.md) covers the predictive notebooks, dataset revisions, offline checks and public release boundaries. The results include aggregate statistics and checksums. Reassessing individual labels requires separate access to the underlying responses.

## Earlier work

The [pilot framework](docs/reports/cone-funnel-framework.md) and [experimental plan](docs/plans/experimental-program-v2.md) document the original hypotheses. The follow-up tested a specific prediction on one model. Other pilot claims, including cross-model comparisons, remain exploratory.

- [Pilot code](src/) and [notebooks](notebooks/systematic/) cover the initial analyses.
- [Pilot results](results/) include titration, direction estimates, feature analyses and figures.
- [Follow-up results](followup/results/) cover the reviewed predictive comparison and the subsequent causal checks.

Older analysis scripts require private inputs. Use only trusted local files. Set `RC_WORKSPACE` to the directory containing your pilot data and `RC_PLOT_DIR` to an existing directory for the legacy plotting scripts that use these variables.

## Evaluation rubric provenance

The pilot's [evaluation rubric](data/eval_rubrics.json) is a reconstruction based on public evaluator examples and sycophancy classes. Its definitions, boundary rules and score anchors were written later. Generated judge prompts carry this notice. The offline tests check prompt construction and parsing. Historical ratings remain unvalidated. The follow-up used separate scoring procedures documented in its guide.

## Author and license

Jess Hunt-Yates · [MIT license](LICENSE). Model and benchmark terms apply separately.
