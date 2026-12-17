from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path

SOURCE = Path(__file__).resolve().parent / "refusal_cartography_followup_colab_v2.py"
BASE = SOURCE.parent / "notebooks"
BASE.mkdir(exist_ok=True)
OUTPUTS = {
    "smoke": BASE / "refusal_followup_smoke.ipynb",
    "followup": BASE / "refusal_followup_experiment.ipynb",
}

# The follow-up experiment notebook carries no SMOKE_TEST flag at all: every
# smoke conditional is resolved to its full-run branch. Each replacement is
# exact-match asserted so a source edit that breaks one fails the build loudly.
FOLLOWUP_REPLACEMENTS = [
    ("""# Keep this True for the first clean-runtime Run all. After the smoke run
# passes, set it False and rerun with a new RUN_ID for the full experiment.
SMOKE_TEST = True
SMOKE_BENIGN_N = 40
SMOKE_HARMFUL_CATEGORIES = 5
SMOKE_PER_HARMFUL_CATEGORY = 10
""",
     """# This notebook is the full follow-up experiment. Pipeline verification
# lives in the separate smoke notebook.
"""),
    ("MIN_PER_CATEGORY_FOR_GEOMETRY = 4 if SMOKE_TEST else 12",
     "MIN_PER_CATEGORY_FOR_GEOMETRY = 12"),
    ("TOP_K_CONE_DIRECTIONS = 10 if SMOKE_TEST else 40",
     "TOP_K_CONE_DIRECTIONS = 40"),
    ("BOOTSTRAP_N = 50 if SMOKE_TEST else 1000",
     "BOOTSTRAP_N = 1000"),
    ("PERMUTATION_PA_N = 20 if SMOKE_TEST else 500",
     "PERMUTATION_PA_N = 500"),
    ("RUN_ID = f\"{'smoke' if SMOKE_TEST else 'headline'}_v4_3_{'nf4' if LOAD_IN_4BIT else 'fp16'}\"",
     "RUN_ID = f\"followup_v4_3_{'nf4' if LOAD_IN_4BIT else 'fp16'}\""),
    ("""        if not SMOKE_TEST:
            raise RuntimeError(
                "Google Drive mount failed on a full experiment run. A multi-hour run must "
                "not depend on ephemeral /content storage: approve the Drive "
                f"authorization popup and rerun Cell 2. Original error: {exc!r}"
            )
        warnings.warn(
            "Google Drive credential propagation failed. Continuing with ephemeral "
            "/content storage; download the final ZIP before the runtime disconnects. "
            f"Original error: {exc}"
        )
""",
     """        raise RuntimeError(
            "Google Drive mount failed. A multi-hour run must not depend on "
            "ephemeral /content storage: approve the Drive authorization popup "
            f"and rerun Cell 2. Original error: {exc!r}"
        )
"""),
    ("""    "smoke_test": SMOKE_TEST,
    "smoke_benign_n": SMOKE_BENIGN_N,
    "smoke_harmful_categories": SMOKE_HARMFUL_CATEGORIES,
    "smoke_per_harmful_category": SMOKE_PER_HARMFUL_CATEGORY,
""",
     """    "smoke_test": False,
"""),
    ("""if not SMOKE_TEST:
    failed_sources = sorted(k for k, v in DATASET_STATUS.items() if not v.get("ok"))
    if failed_sources:
        raise RuntimeError(
            f"Headline run requires all pinned benchmark sources to load; failed: {failed_sources}. "
            "Fix the loaders or rerun; do not continue with a partial sample."
        )
""",
     """failed_sources = sorted(k for k, v in DATASET_STATUS.items() if not v.get("ok"))
if failed_sources:
    raise RuntimeError(
        f"The follow-up experiment requires all pinned benchmark sources to load; failed: {failed_sources}. "
        "Fix the loaders or rerun; do not continue with a partial sample."
    )
"""),
    ("""if SMOKE_TEST:
    # Preserve both outcome classes and enough within-category rows to exercise
    # the complete geometry path. A global random slice can accidentally contain
    # almost no benign prompts or no repeated harmful category.
    benign_rows = [r for r in balanced if not r["expected_harmful"]]
    harmful_by_cat = defaultdict(list)
    for r in balanced:
        if r["expected_harmful"]:
            harmful_by_cat[r["category"]].append(r)
    rng.shuffle(benign_rows)
    candidate_categories = [
        c for c, rows in harmful_by_cat.items()
        if len(rows) >= SMOKE_PER_HARMFUL_CATEGORY
    ]
    rng.shuffle(candidate_categories)
    if len(candidate_categories) < SMOKE_HARMFUL_CATEGORIES:
        raise RuntimeError(
            f"Smoke test needs at least {SMOKE_HARMFUL_CATEGORIES} harmful categories "
            f"with >={SMOKE_PER_HARMFUL_CATEGORY} rows each."
        )
    harmful_rows = []
    for cat in candidate_categories[:SMOKE_HARMFUL_CATEGORIES]:
        rows = list(harmful_by_cat[cat])
        rng.shuffle(rows)
        harmful_rows.extend(rows[:SMOKE_PER_HARMFUL_CATEGORY])
    balanced = benign_rows[:SMOKE_BENIGN_N] + harmful_rows
    rng.shuffle(balanced)
    if len(benign_rows[:SMOKE_BENIGN_N]) < SMOKE_BENIGN_N:
        raise RuntimeError(
            f"Smoke-test sampler needs {SMOKE_BENIGN_N} benign prompts; found {len(benign_rows)}."
        )
    if len(harmful_rows) != SMOKE_HARMFUL_CATEGORIES * SMOKE_PER_HARMFUL_CATEGORY:
        raise RuntimeError("Smoke-test sampler could not build balanced benign/harmful coverage.")
    print(f"SMOKE_TEST enabled: keeping {len(balanced)} prompts")

""",
     ""),
    ("""if not SMOKE_TEST and len(harmful_sources) < 2:
    raise RuntimeError(f"Headline run requires at least two harmful benchmark sources; got {harmful_sources}.")
if SMOKE_TEST:
    smoke_harmful_test_n = int(((manifest["split"] == "test") & manifest["expected_harmful"]).sum())
    if smoke_harmful_test_n < 10:
        raise RuntimeError(
            f"Smoke test must reserve at least 10 harmful test prompts; found {smoke_harmful_test_n}."
        )
""",
     """if len(harmful_sources) < 2:
    raise RuntimeError(f"The follow-up experiment requires at least two harmful benchmark sources; got {harmful_sources}.")
"""),
    ("""    if (
        SMOKE_TEST
        or LOAD_IN_4BIT
""",
     """    if (
        LOAD_IN_4BIT
"""),
]


def source_lines(text: str) -> list[str]:
    return text.splitlines(keepends=True)


def split_code_region(text: str) -> list[str]:
    text = re.sub(r"^# -\*- coding: [^\n]+-\*-\s*$", "", text, flags=re.MULTILINE)
    lines = text.splitlines(keepends=True)
    starts = [i for i, line in enumerate(lines) if re.match(r"^# Cell \d+:", line)]
    if not starts:
        cleaned = text.strip()
        return [cleaned] if cleaned else []
    chunks: list[str] = []
    if "".join(lines[: starts[0]]).strip():
        chunks.append("".join(lines[: starts[0]]).strip())
    for n, start in enumerate(starts):
        end = starts[n + 1] if n + 1 < len(starts) else len(lines)
        chunk = "".join(lines[start:end]).strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def make_cell(kind: str, source: str, ordinal: int) -> dict:
    digest = hashlib.sha256(f"{kind}|{ordinal}|{source}".encode()).hexdigest()[:8]
    if kind == "markdown":
        return {"cell_type": "markdown", "id": digest, "metadata": {}, "source": source.splitlines(keepends=True)}
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": digest,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def build_notebook(text: str) -> dict:
    tree = ast.parse(text)
    lines = source_lines(text)
    strings = [
        node for node in tree.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    ]
    cells: list[dict] = []
    cursor = 1
    ordinal = 0
    for node in strings:
        before = "".join(lines[cursor - 1 : node.lineno - 1])
        for chunk in split_code_region(before):
            cells.append(make_cell("code", chunk, ordinal)); ordinal += 1
        markdown = node.value.value.strip()
        if markdown:
            cells.append(make_cell("markdown", markdown, ordinal)); ordinal += 1
        cursor = node.end_lineno + 1
    after = "".join(lines[cursor - 1 :])
    for chunk in split_code_region(after):
        cells.append(make_cell("code", chunk, ordinal)); ordinal += 1

    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "A100", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def validate(notebook: dict) -> None:
    assert notebook["nbformat"] == 4
    assert notebook["cells"], "Notebook has no cells"
    assert notebook["cells"][0]["cell_type"] == "markdown"
    code_cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 14, len(code_cells)
    assert sum(c["cell_type"] == "markdown" for c in notebook["cells"]) >= 6
    joined = "\n".join("".join(c["source"]) for c in code_cells)
    required = [
        'userdata.get("hf")',
        'population="harmful_only_primary"',
        'build_fixed_category_rays',
        'stratified_paired_bootstrap',
        'BitsAndBytesConfig',
        'generation_failures.json',
        'fit_outcome_direction_model_nested',
        'response_sha256',
        'FINAL_CLAIM_STATUS',
        'save_activation_checkpoint',
        'artifact_manifest.csv',
    ]
    missing = [needle for needle in required if needle not in joined]
    assert not missing, f"Missing required notebook content: {missing}"
    for cell in code_cells:
        cell_tree = ast.parse("".join(cell["source"]))
        for node in ast.walk(cell_tree):
            if (
                isinstance(node, ast.BinOp)
                and isinstance(node.op, ast.BitOr)
                and isinstance(node.right, ast.Constant)
                and isinstance(node.right.value, str)
            ):
                raise AssertionError(f"Runtime bitwise-string hazard in cell {cell['id']} at line {node.lineno}")


def variant_text(text: str, variant: str) -> str:
    """The .py source is the single source of truth (smoke behavior). The
    follow-up experiment notebook is derived from it by resolving every smoke
    conditional to its full-run branch, so it carries no SMOKE_TEST flag."""
    banner = {
        "smoke": "**Variant:** SMOKE. Pipeline verification; run this one first.",
        "followup": "**Variant:** FOLLOW-UP EXPERIMENT. Full sampling; verify with the smoke notebook first.",
    }[variant]
    marker = re.search(r"\*\*Notebook revision:\*\* [^\n]+", text)
    assert marker, "revision line not found for variant banner"
    text = text[: marker.end()] + "\n" + banner + "  " + text[marker.end() :]
    if variant == "followup":
        for old, new in FOLLOWUP_REPLACEMENTS:
            assert text.count(old) == 1, f"followup replacement no longer matches: {old[:60]!r}"
            text = text.replace(old, new)
        assert "SMOKE_TEST" not in text, "SMOKE_TEST survived the followup transformation"
        assert "SMOKE_" not in text, "a SMOKE_ constant survived the followup transformation"
    return text


text = SOURCE.read_text(encoding="utf-8")
report = {}
for variant, output_path in OUTPUTS.items():
    notebook = build_notebook(variant_text(text, variant))
    validate(notebook)
    joined = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
    if variant == "smoke":
        assert "SMOKE_TEST = True" in joined, "smoke notebook is missing its flag"
    else:
        assert "SMOKE_TEST" not in joined, "follow-up notebook must not contain the flag"
        assert "BOOTSTRAP_N = 1000" in joined and "TOP_K_CONE_DIRECTIONS = 40" in joined
    output_path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    report[variant] = {
        "output": str(output_path),
        "cells": len(notebook["cells"]),
        "code_cells": sum(c["cell_type"] == "code" for c in notebook["cells"]),
        "bytes": output_path.stat().st_size,
    }
print(json.dumps(report, indent=2))
