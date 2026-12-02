"""Select scene candidates from the frozen generator without degrading paired class scores."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from torchvision.models import ResNet50_Weights
from transformers import CLIPModel, CLIPProcessor

from dataset.nicopp import SCENES
from evaluate_checkpoint_semantics import SCENE_PROMPTS, encode_images, encode_texts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--prototypes", type=Path, required=True)
    parser.add_argument("--teacher-logits", type=Path, required=True,
                        help="Per-image logits from the frozen NICO MAE teacher.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", choices=SCENES, default="grass")
    parser.add_argument("--baseline-count", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.output.exists() or args.baseline_count < 1:
        parser.error("Choose a new output directory and positive baseline count.")
    prototypes = json.loads(args.prototypes.read_text(encoding="utf-8"))
    names = list(prototypes)
    if len(names) != 20:
        raise ValueError("Expected all 20 NICO classes.")
    ids = [int(prototypes[name][0]["imagenet_id"]) for name in names]
    paths_by_class = {}
    for name in names:
        paths = sorted((args.candidates / name).glob("*.png"))
        if len(paths) <= args.baseline_count:
            raise ValueError(f"Not enough candidates for {name}.")
        paths_by_class[name] = paths

    torch.set_num_threads(8)
    model_id = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
    processor = CLIPProcessor.from_pretrained(model_id, use_fast=False)
    clip = CLIPModel.from_pretrained(model_id, use_safetensors=True).eval()
    class_text = encode_texts(clip, processor, [f"a photo of a {name}." for name in names])
    imagenet_names = ResNet50_Weights.DEFAULT.meta["categories"]
    prototype_text = encode_texts(clip, processor,
                                  [f"a photo of a {imagenet_names[index]}." for index in ids])
    scene_text = encode_texts(clip, processor,
                              [SCENE_PROMPTS[scene].format(name=name)
                               for name in names for scene in SCENES]).reshape(20, len(SCENES), -1)
    scene_id = SCENES.index(args.scene)
    with np.load(args.teacher_logits, allow_pickle=False) as record:
        teacher_by_path = {path: (int(label), logits)
                           for path, label, logits in zip(record["paths"],
                                                          record["labels"], record["logits"])}
    args.output.mkdir(parents=True)
    results = {}
    for label, name in enumerate(names):
        paths = paths_by_class[name]
        features = encode_images(clip, processor, paths, args.batch_size)
        class_scores = features @ class_text.T
        other_class = class_scores.copy()
        other_class[:, label] = -np.inf
        class_margin = class_scores[:, label] - other_class.max(axis=1)
        class_correct = class_scores.argmax(axis=1) == label
        target_margin = features @ (class_text[label] - prototype_text[label])
        scene_scores = features @ scene_text[label].T
        other_scene = scene_scores.copy()
        other_scene[:, scene_id] = -np.inf
        scene_margin = scene_scores[:, scene_id] - other_scene.max(axis=1)
        teacher_rows = [teacher_by_path.get(str(path.resolve())) for path in paths]
        if any(row is None or row[0] != label for row in teacher_rows):
            raise ValueError(f"Teacher logits are missing or mislabeled for {name}.")
        teacher_scores = np.stack([row[1] for row in teacher_rows])
        teacher_correct = teacher_scores.argmax(axis=1) == label
        teacher_other = teacher_scores.copy()
        teacher_other[:, label] = -np.inf
        teacher_margin = teacher_scores[:, label] - teacher_other.max(axis=1)
        selected = list(range(args.baseline_count))
        unused = set(range(args.baseline_count, len(paths)))
        for position in range(args.baseline_count):
            eligible = [index for index in unused
                        if class_correct[index]
                        and (not teacher_correct[position] or teacher_correct[index])
                        and teacher_margin[index] >= teacher_margin[position]
                        and class_margin[index] >= class_margin[position]
                        and target_margin[index] >= target_margin[position]
                        and scene_margin[index] > scene_margin[position]]
            if eligible:
                best = max(eligible, key=lambda index: scene_margin[index])
                selected[position] = best
                unused.remove(best)

        selected_dir = args.output / name
        selected_dir.mkdir()
        for position, index in enumerate(selected):
            shutil.copy2(paths[index], selected_dir / f"{position:03d}.png")
        baseline = np.arange(args.baseline_count)
        chosen = np.asarray(selected)
        result = {
            "baseline_class_top1": float(class_correct[baseline].mean()),
            "selected_class_top1": float(class_correct[chosen].mean()),
            "baseline_scene_top1": float((scene_scores[baseline].argmax(axis=1) == scene_id).mean()),
            "selected_scene_top1": float((scene_scores[chosen].argmax(axis=1) == scene_id).mean()),
            "baseline_teacher_top1": float(teacher_correct[baseline].mean()),
            "selected_teacher_top1": float(teacher_correct[chosen].mean()),
            "baseline_teacher_margin": float(teacher_margin[baseline].mean()),
            "selected_teacher_margin": float(teacher_margin[chosen].mean()),
            "baseline_class_margin": float(class_margin[baseline].mean()),
            "selected_class_margin": float(class_margin[chosen].mean()),
            "baseline_target_over_prototype_margin": float(target_margin[baseline].mean()),
            "selected_target_over_prototype_margin": float(target_margin[chosen].mean()),
            "replaced": int(np.sum(chosen != baseline)),
            "selected_indices": selected,
        }
        if (result["selected_class_top1"] < result["baseline_class_top1"]
                or result["selected_teacher_top1"] < result["baseline_teacher_top1"]
                or result["selected_teacher_margin"] < result["baseline_teacher_margin"] - 1e-6
                or result["selected_class_margin"] < result["baseline_class_margin"] - 1e-6
                or result["selected_target_over_prototype_margin"] <
                    result["baseline_target_over_prototype_margin"] - 1e-6):
            raise AssertionError(f"Category preservation failed for {name}.")
        results[name] = result
        print(f"{name}: replaced={result['replaced']} class="
              f"{result['baseline_class_top1']:.3f}->{result['selected_class_top1']:.3f} "
              f"teacher={result['baseline_teacher_top1']:.3f}->{result['selected_teacher_top1']:.3f} "
              f"scene={result['baseline_scene_top1']:.3f}->{result['selected_scene_top1']:.3f}", flush=True)
    report = {"model": model_id, "scene": args.scene,
              "baseline_count": args.baseline_count, "candidate_count": len(paths_by_class[names[0]]),
              "per_class": results,
              "macro_class_top1_baseline": float(np.mean([r["baseline_class_top1"] for r in results.values()])),
              "macro_class_top1_selected": float(np.mean([r["selected_class_top1"] for r in results.values()])),
              "macro_teacher_top1_baseline": float(np.mean([r["baseline_teacher_top1"] for r in results.values()])),
              "macro_teacher_top1_selected": float(np.mean([r["selected_teacher_top1"] for r in results.values()])),
              "macro_scene_top1_baseline": float(np.mean([r["baseline_scene_top1"] for r in results.values()])),
              "macro_scene_top1_selected": float(np.mean([r["selected_scene_top1"] for r in results.values()])),
    }
    (args.output / "routing.json").write_text(json.dumps(report, indent=2) + "\n")
    print({key: value for key, value in report.items() if key.startswith("macro_")}, flush=True)


if __name__ == "__main__":
    main()
