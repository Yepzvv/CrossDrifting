"""Package a category-preserving NICO++ adapter after independent final evaluation."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--route", type=Path, required=True)
    parser.add_argument("--baseline-generation", type=Path, required=True)
    parser.add_argument("--baseline-metrics", type=Path, required=True)
    parser.add_argument("--candidate-metrics", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a new output directory: {args.output}")
    metadata = json.loads((args.adapter / "adapter_metadata.json").read_text(encoding="utf-8"))
    route = json.loads(args.route.read_text(encoding="utf-8"))
    baseline_generation = json.loads(args.baseline_generation.read_text(encoding="utf-8"))
    baseline = json.loads(args.baseline_metrics.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate_metrics.read_text(encoding="utf-8"))
    comparison = json.loads(args.comparison.read_text(encoding="utf-8"))
    source = args.generator / "ema_params.msgpack"
    source_hash = sha256(source)
    active = route["active_classes"]
    classes = metadata["classes"]
    if (not comparison["accepted"] or metadata["step"] != 100
            or metadata["adapter_type"] != "class_latent_residual"
            or metadata["source_generator"] != str(args.generator.resolve())
            or source_hash != baseline_generation["source_sha256"]
            or len(classes) != 20 or len(active) != len(set(active))
            or not set(active) <= set(classes)
            or baseline["manifest_sha256"] != candidate["manifest_sha256"]
            or candidate["images"] != route["generated_count"]
            or str((args.route.parent / "images").resolve()) != candidate["generated_dir"]
            or route["baseline"] != baseline["generated_dir"]):
        raise ValueError("Final artifact provenance or quality gate failed.")
    weights = args.adapter / "adapter_ema.msgpack"
    args.output.mkdir(parents=True)
    shutil.copy2(weights, args.output / weights.name)
    shutil.copy2(args.adapter / "adapter_metadata.json", args.output / "adapter_metadata.json")
    report = {"source_generator": str(args.generator.resolve()),
              "source_generator_sha256": source_hash,
              "adapter_sha256": sha256(args.output / weights.name),
              "selected_step": metadata["step"], "scene_strength": metadata["scene_strength"],
              "active_classes": active,
              "disabled_classes": [name for name in classes if name not in active],
              "selection_basis": "seen-scene validation and disjoint grass development split",
              "final_test": "official grass_train, never used in model or teacher training",
              "final_reference_manifest_sha256": baseline["manifest_sha256"],
              "final_images": candidate["images"],
              "final_fid_class_macro_original": baseline["fid_class_macro"],
              "final_fid_class_macro_candidate": candidate["fid_class_macro"],
              "final_clip_class_macro_change": comparison["clip_class_macro_change"],
              "final_clip_scene_macro_change": comparison["clip_scene_macro_change"],
              "final_gate": comparison["checks"],
              "baseline_metrics": str(args.baseline_metrics.resolve()),
              "candidate_metrics": str(args.candidate_metrics.resolve()),
              "comparison": str(args.comparison.resolve())}
    (args.output / "deployment.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({"output": str(args.output.resolve()), "step": metadata["step"],
           "active_classes": len(active), "final_gate_passed": True})


if __name__ == "__main__":
    main()
