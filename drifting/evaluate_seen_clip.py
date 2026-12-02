"""Score fixed-seed generated samples from seen NICO scenes with CLIP."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

from dataset.nicopp import SCENES
from evaluate_checkpoint_semantics import SCENE_PROMPTS, encode_images, encode_texts, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    init = json.loads((args.run_dir / "prototype_initialization.json").read_text())
    names = init["classes"]
    torch.set_num_threads(8)
    model_id = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
    processor = CLIPProcessor.from_pretrained(model_id, use_fast=False)
    model = CLIPModel.from_pretrained(model_id, use_safetensors=True).eval()
    class_text = encode_texts(model, processor, [f"a photo of a {name}." for name in names])
    scene_text = encode_texts(model, processor,
                              [SCENE_PROMPTS[scene].format(name=name)
                               for name in names for scene in SCENES]).reshape(20, len(SCENES), -1)
    rows = []
    for checkpoint in sorted(args.diagnostic_dir.glob("step_*")):
        step = int(checkpoint.name.rsplit("_", 1)[-1])
        for scene_dir in sorted(path for path in checkpoint.iterdir() if path.is_dir()):
            scene = scene_dir.name
            paths = sorted((scene_dir / "held_out_samples_all").glob("*.png"))
            labels = np.asarray([int(path.name.split("_", 1)[0]) for path in paths])
            if (len(paths) < 20 or len(paths) % 20
                    or any(np.sum(labels == index) != len(paths) // 20 for index in range(20))):
                raise ValueError(f"Incomplete class counts in {scene_dir}.")
            features = encode_images(model, processor, paths, args.batch_size)
            metrics = score(features, labels, class_text, scene_text, SCENES.index(scene))
            row = {"step": step, "scene": scene, **metrics}
            rows.append(row)
            print(f"step={step} scene={scene} class={metrics['class_top1']:.4f} "
                  f"scene_top1={metrics['scene_top1']:.4f} joint={metrics['joint_top1']:.4f}", flush=True)
    (args.diagnostic_dir / "clip_seen.json").write_text(json.dumps({"model": model_id,
        "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
