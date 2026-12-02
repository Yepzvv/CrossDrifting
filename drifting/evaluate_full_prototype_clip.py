"""Audit held-out category fidelity of prototype-initialized full checkpoints."""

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
    init = json.loads((run / "prototype_initialization.json").read_text(encoding="utf-8"))
    names = init["classes"]
    prototype_ids = init["imagenet_ids"]
    if len(names) != 20 or len(prototype_ids) != 20:
        raise ValueError("Expected 20 NICO classes and prototype IDs.")
    checkpoints = sorted((run / "checkpoints").glob("step_*"))
    if not checkpoints or checkpoints[0].name != "step_0000":
        raise ValueError("The run needs a step-0 original-prototype baseline.")
    samples = []
    for directory in checkpoints:
        paths = sorted((directory / "held_out_samples_all").glob("*.png"))
        labels = np.asarray([int(path.name.split("_", 1)[0]) for path in paths], dtype=np.int32)
        if len(paths) < 20 or len(paths) % 20 or any(np.sum(labels == i) != len(paths) // 20 for i in range(20)):
            raise ValueError(f"Incomplete fixed-seed images at {directory}.")
        samples.append((directory, paths, labels))

    torch.set_num_threads(8)
    model_id = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
    processor = CLIPProcessor.from_pretrained(model_id, use_fast=False)
    model = CLIPModel.from_pretrained(model_id, use_safetensors=True).eval()
    class_text = encode_texts(model, processor, [f"a photo of a {name}." for name in names])
    imagenet_names = ResNet50_Weights.DEFAULT.meta["categories"]
    prototype_text = encode_texts(model, processor,
                                  [f"a photo of a {imagenet_names[index]}." for index in prototype_ids])
    scene_text = encode_texts(model, processor,
                              [SCENE_PROMPTS[scene].format(name=name)
                               for name in names for scene in SCENES]).reshape(20, len(SCENES), -1)
    results = []
    for directory, paths, labels in samples:
        features = encode_images(model, processor, paths, args.batch_size)
        category = classify(features, labels, class_text, names)
        semantics = score(features, labels, class_text, scene_text, SCENES.index(args.held_out))
        target = np.sum(features * class_text[labels], axis=-1)
        prototype = np.sum(features * prototype_text[labels], axis=-1)
        margin = float(np.mean(target - prototype))
        for label, name in enumerate(names):
            category["per_class"][name]["target_over_prototype_margin"] = float(
                np.mean((target - prototype)[labels == label]))
        step = int(directory.name.split("_")[-1])
        row = {"step": step, "images": len(paths),
               "class_top1_macro": category["class_top1_macro"],
               "class_top1_micro": category["class_top1_micro"],
               "scene_top1": semantics["scene_top1"],
               "class_per_class": category["per_class"],
               "by_scene": {args.held_out: {"images": len(paths),
                                            "scene_top1": semantics["scene_top1"],
                                            "target_over_prototype_margin": margin}}}
        results.append(row)
        print(f"step={step} class={row['class_top1_macro']:.4f} scene={row['scene_top1']:.4f} "
              f"target_margin={margin:.4f}", flush=True)
    (run / "clip_semantics.json").write_text(json.dumps({"model": model_id,
        "held_out": args.held_out, "checkpoints": results}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
