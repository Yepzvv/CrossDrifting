"""Gate adapter checkpoints against paired, fixed-seed original category samples."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--min-per-class", type=int, default=8)
    args = parser.parse_args()
    report_path = args.run_dir / "clip_semantics.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    rows = report["checkpoints"]
    if not rows or rows[0]["step"] != 0:
        raise ValueError("CLIP evaluation must include the original step-0 baseline.")
    baseline = rows[0]
    classes = baseline["class_per_class"]
    scene = report["held_out"]
    def sample_names(step):
        checkpoint = args.run_dir / "checkpoints" / f"step_{step:04d}"
        directory = checkpoint / "held_out_samples_all"
        if directory.is_dir():
            return {path.name for path in directory.glob("*.png")}
        directory = checkpoint / "samples"
        return {path.name for path in directory.glob(f"{scene}_*.png")
                if path.name != f"{scene}_grid.png"}

    baseline_names = sample_names(0)
    if len(baseline_names) != baseline["images"]:
        raise ValueError("Step-0 sample files do not match CLIP evaluation image count.")
    if any(value["images"] < args.min_per_class for value in classes.values()):
        raise ValueError("Too few fixed-seed images per class for the category gate.")
    decisions = []
    for row in rows:
        if set(row["class_per_class"]) != set(classes):
            raise ValueError(f"Class set changed at step {row['step']}.")
        if sample_names(row["step"]) != baseline_names:
            raise ValueError(f"Fixed-seed sample names differ at step {row['step']}.")
        declines = {}
        for name, reference in classes.items():
            current = row["class_per_class"][name]
            if current["images"] != reference["images"]:
                raise ValueError(f"Image count changed for {name} at step {row['step']}.")
            if current["top1"] < reference["top1"]:
                declines[name] = {"baseline": reference["top1"], "checkpoint": current["top1"]}
            if ("target_over_prototype_margin" in reference
                    and current["target_over_prototype_margin"] < reference["target_over_prototype_margin"]):
                declines.setdefault(name, {})["target_over_prototype_margin"] = {
                    "baseline": reference["target_over_prototype_margin"],
                    "checkpoint": current["target_over_prototype_margin"]}
        margin = row["by_scene"][scene]["target_over_prototype_margin"]
        baseline_margin = baseline["by_scene"][scene]["target_over_prototype_margin"]
        passed = (not declines
                  and row["class_top1_macro"] >= baseline["class_top1_macro"]
                  and margin >= baseline_margin)
        decisions.append({"step": row["step"], "category_gate_pass": passed,
                          "class_top1_macro": row["class_top1_macro"],
                          "baseline_class_top1_macro": baseline["class_top1_macro"],
                          "target_over_prototype_margin": margin,
                          "baseline_target_over_prototype_margin": baseline_margin,
                          "declining_classes": declines})
    result = {"run_dir": str(args.run_dir.resolve()), "held_out": report["held_out"],
              "comparison": "same class counts and fixed sampling seeds as step 0",
              "decisions": decisions}
    output = args.run_dir / "category_preservation_gate.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for row in decisions:
        print(f"step={row['step']} category_gate_pass={row['category_gate_pass']} "
              f"class_top1={row['class_top1_macro']:.4f} declines={list(row['declining_classes'])}")


if __name__ == "__main__":
    main()
