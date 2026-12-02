"""Route fixed-seed scene candidates through a paired original-image category gate."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torchvision.models import ResNet50_Weights
from transformers import CLIPModel, CLIPProcessor

from dataset.nicopp import SCENES
from evaluate_checkpoint_semantics import SCENE_PROMPTS, encode_images, encode_texts


def route(base, candidate, labels, class_text, prototype_text, scene_text,
          held_out_id, min_similarity):
    baseline_classes = base @ class_text.T
    candidate_classes = candidate @ class_text.T
    rows = np.arange(len(labels))
    baseline_correct = baseline_classes.argmax(axis=1) == labels
    candidate_correct = candidate_classes.argmax(axis=1) == labels
    baseline_margin = baseline_classes[rows, labels] - np.max(
        np.where(np.eye(class_text.shape[0], dtype=bool)[labels], -np.inf,
                 baseline_classes), axis=1)
    candidate_margin = candidate_classes[rows, labels] - np.max(
        np.where(np.eye(class_text.shape[0], dtype=bool)[labels], -np.inf,
                 candidate_classes), axis=1)
    baseline_target = np.sum(base * (class_text[labels] - prototype_text[labels]), axis=1)
    candidate_target = np.sum(candidate * (class_text[labels] - prototype_text[labels]), axis=1)
    baseline_scene = np.einsum("nd,nd->n", base, scene_text[labels, held_out_id])
    candidate_scene = np.einsum("nd,nd->n", candidate, scene_text[labels, held_out_id])
    similarity = np.sum(base * candidate, axis=1)

    accept = ((~baseline_correct | candidate_correct)
              & (candidate_margin >= baseline_margin)
              & (candidate_target >= baseline_target)
              & (candidate_scene > baseline_scene)
              & (similarity >= min_similarity))
    selected = np.where(accept[:, None], candidate, base)
    selected_classes = selected @ class_text.T
    scene_scores = np.einsum("nd,nsd->ns", selected, scene_text[labels])
    return accept, {
        "accepted": int(accept.sum()),
        "class_top1": float(np.mean(selected_classes.argmax(axis=1) == labels)),
        "baseline_class_top1": float(np.mean(baseline_correct)),
        "scene_top1": float(np.mean(scene_scores.argmax(axis=1) == held_out_id)),
        "baseline_scene_top1": float(np.mean(
            np.einsum("nd,nsd->ns", base, scene_text[labels]).argmax(axis=1) == held_out_id)),
        "joint_top1": float(np.mean((selected_classes.argmax(axis=1) == labels)
                                    & (scene_scores.argmax(axis=1) == held_out_id))),
        "mean_image_similarity_accepted": float(np.mean(similarity[accept])) if accept.any() else None,
        "per_class": {str(label): {
            "accepted": int(np.sum(accept & (labels == label))),
            "images": int(np.sum(labels == label)),
            "class_top1": float(np.mean(selected_classes[labels == label].argmax(axis=1) == label)),
            "baseline_class_top1": float(np.mean(baseline_correct[labels == label])),
        } for label in range(class_text.shape[0])},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--held-out", choices=SCENES, default="grass")
    parser.add_argument("--min-similarity", type=float, default=0.9)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if not -1 <= args.min_similarity <= 1:
        parser.error("--min-similarity must be in [-1, 1].")
    run = args.run_dir.resolve()
    init = json.loads((run / "prototype_initialization.json").read_text(encoding="utf-8"))
    names = init["classes"]
    ids = init["imagenet_ids"]
    original = run / "checkpoints" / "step_0000" / "held_out_samples_all"
    base_paths = sorted(original.glob("*.png"))
    labels = np.asarray([int(path.name.split("_", 1)[0]) for path in base_paths])
    if len(base_paths) < 20 or len(names) != 20 or any(np.sum(labels == i) < 8 for i in range(20)):
        raise ValueError("Expected at least eight baseline images for each of 20 classes.")

    torch.set_num_threads(8)
    model_id = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
    processor = CLIPProcessor.from_pretrained(model_id, use_fast=False)
    model = CLIPModel.from_pretrained(model_id, use_safetensors=True).eval()
    class_text = encode_texts(model, processor, [f"a photo of a {name}." for name in names])
    imagenet_names = ResNet50_Weights.DEFAULT.meta["categories"]
    prototype_text = encode_texts(model, processor,
                                  [f"a photo of a {imagenet_names[index]}." for index in ids])
    scene_text = encode_texts(model, processor,
                              [SCENE_PROMPTS[scene].format(name=name)
                               for name in names for scene in SCENES]).reshape(20, len(SCENES), -1)
    base = encode_images(model, processor, base_paths, args.batch_size)
    report = {"model": model_id, "held_out": args.held_out,
              "min_similarity": args.min_similarity, "checkpoints": []}
    for directory in sorted((run / "checkpoints").glob("step_*")):
        if directory.name == "step_0000":
            continue
        candidate_dir = directory / "held_out_samples_all"
        candidate_paths = [candidate_dir / path.name for path in base_paths]
        if not all(path.is_file() for path in candidate_paths):
            raise ValueError(f"Missing paired candidate images at {directory}.")
        features = encode_images(model, processor, candidate_paths, args.batch_size)
        accepted, metrics = route(base, features, labels, class_text, prototype_text,
                                  scene_text, SCENES.index(args.held_out), args.min_similarity)
        step = int(directory.name.rsplit("_", 1)[-1])
        row = {"step": step, **metrics}
        report["checkpoints"].append(row)
        print(f"step={step} accepted={metrics['accepted']}/{len(labels)} "
              f"class={metrics['class_top1']:.4f} scene={metrics['scene_top1']:.4f}", flush=True)
        if any(value["class_top1"] < value["baseline_class_top1"]
               for value in metrics["per_class"].values()):
            raise AssertionError("A category fell below its paired original baseline.")
    (run / "safe_route_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
