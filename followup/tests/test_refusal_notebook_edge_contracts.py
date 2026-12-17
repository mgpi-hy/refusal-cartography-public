from __future__ import annotations

import ast
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "refusal_cartography_followup_colab_v2.py"
text = SOURCE.read_text(encoding="utf-8")
tree = ast.parse(text)

direct_activation_saves = []
for node in ast.walk(tree):
    if not isinstance(node, ast.Call) or len(node.args) < 2:
        continue
    if (
        isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "torch"
        and node.func.attr == "save"
        and isinstance(node.args[1], ast.Name)
        and node.args[1].id == "ACT_PATH"
    ):
        direct_activation_saves.append(node.lineno)

assert not direct_activation_saves, (
    "activation checkpoints are written directly to the final path at lines "
    f"{direct_activation_saves}"
)
assert '"response_sha256"' in text, "reviewed labels are not bound to the reviewed response"
assert "PRIMARY_LABEL" in text, "the notebook does not declare a primary label endpoint"
assert "FINAL_CLAIM_STATUS" in text, "claim status is not recomputed after primary-analysis execution"
assert 'and population == "harmful_only_primary"' in text, "diagnostic populations can emit claim verdicts"
assert "fit_outcome_direction_model_nested" in text, "outcome-direction regularization CV leaks inner-fold labels"
print("edge-contract tests: PASS")
