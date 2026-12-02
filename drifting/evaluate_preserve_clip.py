"""Audit category and scene semantics of the frozen-backbone NICO++ adapter."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torchvision.models import ResNet50_Weights
from transformers import CLIPModel, CLIPProcessor

from dataset.nicopp import SCENES
from evaluate_checkpoint_semantics import SCENE_PROMPTS, encode_images, encode_texts, score
from evaluate_nicopp_clip_top1 import classify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--held-out", choices=SCENES, default="grass")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    checkpoints = sorted((run / "checkpoints").glob("step_*"))
    names = json.loads((checkpoints[0] / "adapter_metadata.json").read_text(encoding="utf-8"))["nico_classes"]
    prototype_ids = json.loads((checkpoints[0] / "adapter_metadata.json").read_text(encoding="utf-8"))["prototype_ids"]
    labels_by_step = []
    for directory in checkpoints:
        scenes = {}
        for scene in SCENES:
            paths = sorted(path for path in (directory / "samples").glob(f"{scene}_*.png")
                           if path.name != f"{scene}_grid.png")
            labels = np.asarray([int(path.name.split("_")[1]) for path in paths])
            if len(paths) < len(names) or len(paths) % len(names) or any(np.sum(labels == i) != len(paths) // len(names) for i in range(len(names))):
                raise ValueError(f"Incomplete {scene} class samples at {directory}")
            scenes[scene] = (paths, labels)
        labels_by_step.append((directory, scenes))

    torch.set_num_threads(8)
    model_id = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
    processor = CLIPProcessor.from_pretrained(model_id, use_fast=False)
    model = CLIPModel.from_pretrained(model_id, use_safetensors=True).eval()
    class_text = encode_texts(model, processor, [f"a photo of a {name}." for name in names])
    imagenet_names = ResNet50_Weights.DEFAULT.meta["categories"]
    prototype_text = encode_texts(model, processor,
                                  [f"a photo of a {imagenet_names[index]}." for index in prototype_ids])
    scene_text = encode_texts(model, processor, [SCENE_PROMPTS[scene].format(name=name)
                                                for name in names for scene in SCENES]).reshape(len(names), len(SCENES), -1)
    result = []
    for directory, scenes in labels_by_step:
        scene_results = {}
        for scene in SCENES:
            paths, labels = scenes[scene]
            features = encode_images(model, processor, paths, args.batch_size)
            category = classify(features, labels, class_text, names)
            semantics = score(features, labels, class_text, scene_text, SCENES.index(scene))
            target_similarity = np.sum(features * class_text[labels], axis=-1)
            prototype_similarity = np.sum(features * prototype_text[labels], axis=-1)
            if scene == args.held_out:
                for label, name in enumerate(names):
                    category["per_class"][name]["target_over_prototype_margin"] = float(
                        np.mean((target_similarity - prototype_similarity)[labels == label]))
            scene_results[scene] = {"images": len(paths),
                                    "class_top1_macro": category["class_top1_macro"],
                                    "scene_top1": semantics["scene_top1"],
                                    "target_over_prototype_margin": float(np.mean(target_similarity - prototype_similarity))}
            if scene == args.held_out:
                held_out_category = category
        row = {"step": int(directory.name.split("_")[-1]),
               "images": scene_results[args.held_out]["images"],
               "class_top1_macro": held_out_category["class_top1_macro"],
               "class_top1_micro": held_out_category["class_top1_micro"],
               "scene_top1": scene_results[args.held_out]["scene_top1"],
               "seen_scene_top1_macro": float(np.mean([scene_results[scene]["scene_top1"]
                                                        for scene in SCENES if scene != args.held_out])),
               "by_scene": scene_results,
               "class_per_class": held_out_category["per_class"]}
        result.append(row)
        print(f"step={row['step']} class={row['class_top1_macro']:.4f} held_scene={row['scene_top1']:.4f} seen_scene={row['seen_scene_top1_macro']:.4f}", flush=True)
    (run / "clip_semantics.json").write_text(json.dumps({"model": model_id, "held_out": args.held_out,
                                                         "checkpoints": result}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
