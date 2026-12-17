"""Check the published aggregate evidence using only the Python standard library."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"
REVIEWED = ROOT / "followup_v4_3_reviewed"
CLEAN = ROOT / "clean_v4"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(directory, name):
    return json.loads((directory / name).read_text(encoding="utf-8"))


def check_files():
    manifest = ROOT / "SHA256SUMS"
    listed = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        require(name not in listed, f"Duplicate result: {name}")
        listed[name] = digest
    files = {p.relative_to(ROOT).as_posix(): p for p in ROOT.rglob("*")
             if p.is_file() and p != manifest}
    require(files.keys() == listed.keys(), "Result inventory differs from SHA256SUMS")
    for name, path in files.items():
        require(hashlib.sha256(path.read_bytes()).hexdigest() == listed[name], name)
    print(f"Verified {len(files)} result files")


def check_prediction():
    results = load(REVIEWED, "falsification_test_results.json")
    primary = results["harmful_only_primary"]["refusal_strict"]
    require(primary["test_class_counts"] == [316, 423], "Unexpected test population")
    with (REVIEWED / "layer_sweep_summary.csv").open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["population"] == primary["population"]
                and r["label"] == primary["label_col"]]
    require(sorted(int(r["layer"]) for r in rows) == list(range(32)), "Layer coverage")
    layer = next(r for r in rows if r["layer"] == "19")
    columns = {"length_only": "ba_length", "one_direction_outcome_dim": "ba_one_direction",
               "unconstrained_fixed_rays": "ba_unconstrained", "cone_nonnegative_fixed_rays": "ba_cone"}
    for name, column in columns.items():
        model = primary["models"][name]
        (tn, fp), (fn, tp) = model["confusion_matrix"]
        require([tn + fp, tp + fn] == primary["test_class_counts"], name)
        score = (tn / (tn + fp) + tp / (tp + fn)) / 2
        require(math.isclose(score, model["balanced_accuracy"]), name)
        require(math.isclose(score, float(layer[column])), column)
        print(f"{name}: {score:.3f}")
    differences = primary["paired_bootstrap"]["paired_differences"]
    gain = differences["cone_minus_one_direction"]
    require(gain["ci_025"] <= 0 < gain["ci_975"], "Baseline comparison")
    bound = primary["paired_equivalence_bound"]["absolute_balanced_accuracy_difference_upper"]
    require(bound > primary["equivalence_margin_balanced_accuracy"] == 0.02, "Equivalence")
    require(primary["verdict"] == "inconclusive", "Unexpected verdict")
    print(f"Primary verdict: {primary['verdict']}")


def check_intervention():
    geometry = load(CLEAN, "clean_mediator_geometry.json")
    probes = list(geometry["per_seed_probe"].values())
    require(len(probes) == 6 and sum(p["usable"] for p in probes) == 1, "Seed selection")
    comparison = load(CLEAN, "direction_comparison.json")
    for name, count in {"baseline": 119, "axis": 115, "outcome": 118, "clean_mediator": 20,
                        "random": 119, "variance_matched_random": 119}.items():
        row = comparison[name]["summary"]
        require(row["n"] == 120 and math.isclose(row["mean"], count / 120), name)
    slopes = load(CLEAN, "clean_stage_order.json")["slopes"]
    for condition, expected in [("clean_mediator", 96.2), ("random", 94.2),
                                ("variance_matched_random", 96.2)]:
        ratio = slopes[f"axis|{condition}_ablated"]["mean"] / slopes["axis|none"]["mean"]
        require(round(100 * ratio, 1) == expected, condition)
    print("Verified direction comparisons and retained slopes (one usable seed)")


if __name__ == "__main__":
    check_files()
    check_prediction()
    check_intervention()
