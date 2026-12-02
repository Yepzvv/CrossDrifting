"""Score checkpoint samples for class and held-out scene semantics with CLIP."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from dataset.nicopp import SCENES, load_split


SCENE_PROMPTS = {
    "autumn": "a photo of a {name} in autumn.",
    "dim": "a dimly lit photo of a {name}.",
    "grass": "a photo of a {name} on grass.",
    "outdoor": "a photo of a {name} outdoors.",
    "rock": "a photo of a {name} among rocks.",
    "water": "a photo of a {name} in water.",
}


def tensor_value(output):
    return output if isinstance(output, torch.Tensor) else output.pooler_output


def encode_texts(model, processor, prompts):
    inputs = processor(text=prompts, padding=True, return_tensors="pt")
    with torch.inference_mode():
        features = tensor_value(model.get_text_features(**inputs))
    return F.normalize(features.float(), dim=-1).numpy()


def encode_images(model, processor, paths, batch_size):
    batches = []
    for start in range(0, len(paths), batch_size):
        images = []
        for path in paths[start:start + batch_size]:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        inputs = processor(images=images, return_tensors="pt")
        with torch.inference_mode():
            features = tensor_value(model.get_image_features(**inputs))
        batches.append(F.normalize(features.float(), dim=-1).numpy())
    return np.concatenate(batches)


def score(features, labels, class_text, scene_text, held_out_id):
    class_scores = features @ class_text.T
    scene_scores = np.einsum("nd,nsd->ns", features, scene_text[labels])
    own_class = class_scores[np.arange(len(labels)), labels]
    other_class = class_scores.copy()
    other_class[np.arange(len(labels)), labels] = -np.inf
    own_scene = scene_scores[:, held_out_id]
    other_scene = scene_scores.copy()
    other_scene[:, held_out_id] = -np.inf
    class_correct = class_scores.argmax(axis=1) == labels
    scene_correct = scene_scores.argmax(axis=1) == held_out_id
    return {
        "images": len(labels),
        "class_top1": float(class_correct.mean()),
        "scene_top1": float(scene_correct.mean()),
        "joint_top1": float((class_correct & scene_correct).mean()),
        "class_margin": float(np.mean(own_class - other_class.max(axis=1))),
        "scene_margin": float(np.mean(own_scene - other_scene.max(axis=1))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--held-out", default="grass", choices=SCENES)
    parser.add_argument("--model", default="laion/CLIP-ViT-B-32-laion2B-s34B-b79K")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--real-per-class", type=int, default=16)
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()
    torch.set_num_threads(8)
    split = load_split(args.dataset, args.held_out)
    names = [split.classes[i] for i in sorted(split.classes)]
    class_prompts = [f"a photo of a {name}." for name in names]
    scene_prompts = [SCENE_PROMPTS[scene].format(name=name) for name in names for scene in SCENES]
    processor = CLIPProcessor.from_pretrained(args.model, use_fast=False)
    model = CLIPModel.from_pretrained(args.model, use_safetensors=True).eval()
    class_text = encode_texts(model, processor, class_prompts)
    scene_text = encode_texts(model, processor, scene_prompts).reshape(len(names), len(SCENES), -1)
    held_out_id = SCENES.index(args.held_out)

    rng = np.random.default_rng(args.seed)
    real_paths, real_labels = [], []
    for label, scene_id in sorted(split.test):
        paths = split.test[label, scene_id]
        count = min(args.real_per_class, len(paths))
        selected = rng.choice(len(paths), count, replace=False)
        real_paths.extend(paths[i] for i in selected)
        real_labels.extend([label] * count)
    real_features = encode_images(model, processor, real_paths, args.batch_size)
    reference = score(real_features, np.asarray(real_labels), class_text, scene_text, held_out_id)
    print("real held-out reference", reference, flush=True)

    rows = []
    for directory in sorted((args.run / "checkpoints").glob("step_*")):
        generated = [directory / "held_out_samples" / f"{label:02d}_{name}.png"
                     for label, name in enumerate(names)]
        if not all(path.is_file() for path in generated):
            raise FileNotFoundError(f"Incomplete generated samples in {directory}")
        features = encode_images(model, processor, generated, args.batch_size)
        metrics = score(features, np.arange(len(names)), class_text, scene_text, held_out_id)
        distribution = json.loads((directory / "evaluation.json").read_text(encoding="utf-8"))
        metrics["step"] = int(directory.name.split("_")[-1])
        metrics["mae_energy_distance"] = distribution["mae_energy_distance_macro"]
        metrics["mae_diversity_ratio"] = distribution["mae_diversity_ratio_macro"]
        rows.append(metrics)
        print(metrics, flush=True)

    report = {
        "model": args.model,
        "held_out": args.held_out,
        "prompts": {"class": "a photo of a {name}.", "scene": SCENE_PROMPTS},
        "real_reference": reference,
        "checkpoints": rows,
    }
    (args.run / "clip_semantics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (args.run / "clip_semantics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["step", "images", "mae_energy_distance",
                                                        "mae_diversity_ratio", "class_top1",
                                                        "scene_top1", "joint_top1",
                                                        "class_margin", "scene_margin"])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
