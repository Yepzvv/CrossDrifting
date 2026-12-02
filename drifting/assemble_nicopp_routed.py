"""Assemble paired NICO++ samples with exact original images for fallback classes."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--active-classes", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a new output directory: {args.output}")
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    classes = {int(row["class_id"]): row["class_name"] for row in rows}
    if sorted(classes) != list(range(len(classes))) or len(classes) != 20:
        raise ValueError("Expected 20 contiguous classes in the manifest.")
    if (len(args.active_classes) != len(set(args.active_classes))
            or not set(args.active_classes) <= set(classes.values())):
        parser.error("Active classes must be unique NICO class names.")
    expected = len(rows)
    for root in (args.baseline, args.candidate):
        files = list(root.glob("*.png"))
        if len(files) != expected:
            raise ValueError(f"Expected {expected} source PNGs in {root}, found {len(files)}")
    args.output.mkdir(parents=True)
    active = set(args.active_classes)
    counts = {}
    for label, name in classes.items():
        baseline_names = {path.name for path in args.baseline.glob(f"{label:02d}_*.png")}
        candidate_names = {path.name for path in args.candidate.glob(f"{label:02d}_*.png")}
        if baseline_names != candidate_names:
            raise ValueError(f"Paired file names differ for {name}.")
        source = args.candidate if name in active else args.baseline
        files = sorted(source.glob(f"{label:02d}_*.png"))
        count = sum(int(row["class_id"]) == label for row in rows)
        if len(files) != count:
            raise ValueError(f"Expected {count} images for {name} in {source}, found {len(files)}")
        for path in files:
            (args.output / path.name).hardlink_to(path)
        counts[name] = {"source": "adapter" if name in active else "original", "images": count}
    if len(list(args.output.glob("*.png"))) != expected:
        raise AssertionError("Routed image count differs from manifest.")
    report = {"manifest": str(args.manifest.resolve()), "baseline": str(args.baseline.resolve()),
              "candidate": str(args.candidate.resolve()), "active_classes": args.active_classes,
              "counts": counts, "generated_count": expected}
    (args.output.parent / "route.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print({"images": expected, "active_classes": len(active), "fallback_classes": 20 - len(active)})


if __name__ == "__main__":
    main()
