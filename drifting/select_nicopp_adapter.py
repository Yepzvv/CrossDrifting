"""Select a validation-safe checkpoint and per-class route to frozen weights."""

import argparse
import json
from pathlib import Path


def read_report(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    generation = json.loads((path.parent / "generation.json").read_text(encoding="utf-8"))
    if generation["manifest_sha256"] != report["manifest_sha256"]:
        raise ValueError(f"Generation and evaluation manifests differ: {path}")
    return report, generation


def select(baseline, candidate):
    for key in ("manifest_sha256", "classes", "images", "groups", "clip_model"):
        if baseline[key] != candidate[key]:
            raise ValueError(f"Mismatched evaluation setup: {key}")
    active = []
    details = {}
    for name in baseline["classes"]:
        old = baseline["per_class"][name]
        new = candidate["per_class"][name]
        if (old["real_count"], old["generated_count"]) != (
                new["real_count"], new["generated_count"]):
            raise ValueError(f"Class counts differ: {name}")
        fid_change = new["fid"] - old["fid"]
        class_change = new["clip_class_top1"] - old["clip_class_top1"]
        scene_change = new["clip_scene_top1"] - old["clip_scene_top1"]
        use_adapter = fid_change <= 0 and class_change >= 0 and scene_change > 0
        if use_adapter:
            active.append(name)
        details[name] = {"use_adapter": use_adapter, "fid_change": fid_change,
                         "clip_class_change": class_change,
                         "clip_scene_change": scene_change}
    count = len(baseline["classes"])
    fid_gain = sum(details[name]["fid_change"] for name in active) / count
    scene_gain = sum(details[name]["clip_scene_change"] for name in active) / count
    class_gain = sum(details[name]["clip_class_change"] for name in active) / count
    return {"active_classes": active,
            "disabled_classes": [name for name in baseline["classes"] if name not in active],
            "fid_class_macro_change": fid_gain,
            "clip_class_macro_change": class_gain,
            "clip_scene_macro_change": scene_gain,
            "per_class": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline, baseline_generation = read_report(args.baseline)
    results = []
    for path in args.candidates:
        candidate, generation = read_report(path)
        if (generation["seed"], generation["batch_size"], generation["generated_count"]) != (
                baseline_generation["seed"], baseline_generation["batch_size"],
                baseline_generation["generated_count"]):
            raise ValueError(f"Generation setup differs: {path}")
        result = select(baseline, candidate)
        result["candidate_metrics"] = str(path.resolve())
        result["adapter"] = generation["adapter"]
        results.append(result)
    best = max(results, key=lambda row: (row["clip_scene_macro_change"],
                                         -row["fid_class_macro_change"]))
    if best["clip_scene_macro_change"] <= 0:
        raise ValueError("No candidate improves validated scene accuracy without category degradation.")
    output = {"selection_basis": "official seen-scene test manifest only",
              "manifest_sha256": baseline["manifest_sha256"],
              "baseline_metrics": str(args.baseline.resolve()),
              "rule": "per class: FID no higher, CLIP class top-1 no lower, CLIP scene top-1 higher",
              "candidates": results,
              "selected_adapter": best["adapter"],
              "selected_active_classes": best["active_classes"],
              "selected_disabled_classes": best["disabled_classes"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for row in results:
        print(Path(row["adapter"]).name, "active", len(row["active_classes"]),
              "fid_delta", round(row["fid_class_macro_change"], 3),
              "class_delta", round(row["clip_class_macro_change"], 4),
              "scene_delta", round(row["clip_scene_macro_change"], 4))
    print("selected", best["adapter"], best["active_classes"])


if __name__ == "__main__":
    main()
