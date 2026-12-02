"""Compare a candidate NICO++ generation report with the original generator."""

import argparse
import json
from pathlib import Path


def compare(baseline, candidate, clip_tolerance, per_class_clip_tolerance,
            per_class_fid_tolerance):
    for key in ("manifest_sha256", "images", "groups", "classes", "clip_model"):
        if baseline[key] != candidate[key]:
            raise ValueError(f"Mismatched evaluation setup: {key}")
    if set(baseline["per_class"]) != set(candidate["per_class"]):
        raise ValueError("Class sets differ.")

    classes = {}
    for name, original in baseline["per_class"].items():
        current = candidate["per_class"][name]
        if (original["real_count"], original["generated_count"]) != (
                current["real_count"], current["generated_count"]):
            raise ValueError(f"Image counts differ for {name}.")
        classes[name] = {
            "fid_original": original["fid"],
            "fid_candidate": current["fid"],
            "fid_change": current["fid"] - original["fid"],
            "clip_class_original": original["clip_class_top1"],
            "clip_class_candidate": current["clip_class_top1"],
            "clip_class_change": current["clip_class_top1"] - original["clip_class_top1"],
            "clip_scene_change": current["clip_scene_top1"] - original["clip_scene_top1"],
        }

    def macro(report, metric):
        return sum(row[metric] for row in report["per_class"].values()) / len(report["per_class"])

    fid_change = candidate["fid_class_macro"] - baseline["fid_class_macro"]
    baseline_class = macro(baseline, "clip_class_top1")
    candidate_class = macro(candidate, "clip_class_top1")
    baseline_scene = macro(baseline, "clip_scene_top1")
    candidate_scene = macro(candidate, "clip_scene_top1")
    class_change = candidate_class - baseline_class
    scene_change = candidate_scene - baseline_scene
    checks = {
        "class_macro_fid_not_worse": fid_change <= 0,
        "class_macro_clip_preserved": class_change >= -clip_tolerance,
        "scene_clip_improved": scene_change > 0,
        "per_class_clip_preserved": all(
            row["clip_class_change"] >= -per_class_clip_tolerance
            for row in classes.values()),
        "per_class_fid_preserved": all(
            row["fid_change"] <= per_class_fid_tolerance
            for row in classes.values()),
    }
    return {
        "baseline": baseline["generated_dir"],
        "candidate": candidate["generated_dir"],
        "manifest_sha256": baseline["manifest_sha256"],
        "clip_tolerance": clip_tolerance,
        "per_class_clip_tolerance": per_class_clip_tolerance,
        "per_class_fid_tolerance": per_class_fid_tolerance,
        "fid_class_macro_original": baseline["fid_class_macro"],
        "fid_class_macro_candidate": candidate["fid_class_macro"],
        "fid_class_macro_change": fid_change,
        "clip_class_macro_original": baseline_class,
        "clip_class_macro_candidate": candidate_class,
        "clip_class_macro_change": class_change,
        "clip_scene_macro_original": baseline_scene,
        "clip_scene_macro_candidate": candidate_scene,
        "clip_scene_macro_change": scene_change,
        "checks": checks,
        "accepted": all(checks.values()),
        "per_class": classes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--clip-tolerance", type=float, default=0.02)
    parser.add_argument("--per-class-clip-tolerance", type=float, default=0.02)
    parser.add_argument("--per-class-fid-tolerance", type=float, default=5.0)
    args = parser.parse_args()
    if (not 0 <= args.clip_tolerance <= 1
            or not 0 <= args.per_class_clip_tolerance <= 1
            or args.per_class_fid_tolerance < 0):
        parser.error("Tolerances must be nonnegative; CLIP tolerances must be at most 1.")
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    result = compare(baseline, candidate, args.clip_tolerance,
                     args.per_class_clip_tolerance, args.per_class_fid_tolerance)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "fid_class_macro_change", "clip_class_macro_change", "clip_scene_macro_change",
        "checks", "accepted")}, indent=2))


if __name__ == "__main__":
    main()
