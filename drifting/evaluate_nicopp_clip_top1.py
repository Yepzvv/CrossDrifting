"""Measure CLIP class Top-1 accuracy on all saved held-out images."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

from evaluate_checkpoint_semantics import encode_images, encode_texts


def classify(features, labels, class_text, names):
    predictions = (features @ class_text.T).argmax(axis=1)
    per_class = {}
    for label, name in enumerate(names):
        selected = labels == label
        if not selected.any():
            raise ValueError(f"No images for class {name}")
        per_class[name] = {"top1": float(np.mean(predictions[selected] == label)),
                           "images": int(selected.sum())}
    return {"class_top1_macro": float(np.mean([row["top1"] for row in per_class.values()])),
            "class_top1_micro": float(np.mean(predictions == labels)),
            "images": len(labels), "per_class": per_class}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model", default="laion/CLIP-ViT-B-32-laion2B-s34B-b79K")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    manifest = json.loads((run_dir / "fid_reference.json").read_text(encoding="utf-8"))
    sample_evaluation = json.loads((run_dir / "checkpoints" / "step_0050" / "evaluation.json").read_text(encoding="utf-8"))
    class_map = sample_evaluation["classes"]
    names = [class_map[str(index)] for index in range(len(class_map))]
    name_to_label = {name: label for label, name in enumerate(names)}
    reference_labels = np.asarray([name_to_label[Path(path).parent.name] for path in manifest])
    reference_images = [run_dir / "fid_reference_images" / f"{index:04d}.png"
                        for index in range(len(manifest))]
    if len(reference_images) != 1316 or not all(path.is_file() for path in reference_images):
        raise ValueError("Expected 1316 cropped held-out reference images.")

    checkpoints = []
    for step in range(50, 1001, 50):
        directory = run_dir / "checkpoints" / f"step_{step:04d}"
        images = sorted((directory / "fid_samples").glob("*.png"))
        if len(images) != len(reference_images) or not (directory / "params_ema" / "ema_params.msgpack").is_file():
            raise ValueError(f"Incomplete checkpoint images or EMA at step {step}")
        labels = np.asarray([int(path.stem.split("_", 1)[0]) for path in images])
        if any(np.sum(labels == label) != np.sum(reference_labels == label) for label in range(len(names))):
            raise ValueError(f"Class image counts differ from the real reference at step {step}")
        checkpoints.append((step, directory, images, labels))

    torch.set_num_threads(8)
    processor = CLIPProcessor.from_pretrained(args.model, use_fast=False)
    model = CLIPModel.from_pretrained(args.model, use_safetensors=True).eval()
    prompts = [f"a photo of a {name}." for name in names]
    class_text = encode_texts(model, processor, prompts)
    reference_features = encode_images(model, processor, reference_images, args.batch_size)
    real_reference = classify(reference_features, reference_labels, class_text, names)
    report = {"model": args.model, "prompts": prompts, "real_reference": real_reference,
              "checkpoints": []}
    print(f"Real grass reference: macro={real_reference['class_top1_macro']:.4f} micro={real_reference['class_top1_micro']:.4f}", flush=True)

    for step, directory, images, labels in checkpoints:
        features = encode_images(model, processor, images, args.batch_size)
        metrics = classify(features, labels, class_text, names)
        metrics["step"] = step
        (directory / "clip_class_top1.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        evaluation_path = directory / "evaluation.json"
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
        evaluation.update(clip_class_top1_macro=metrics["class_top1_macro"],
                          clip_class_top1_micro=metrics["class_top1_micro"],
                          clip_class_top1_per_class=metrics["per_class"])
        evaluation_path.write_text(json.dumps(evaluation, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        report["checkpoints"].append(metrics)
        (run_dir / "clip_class_top1_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"step={step} macro={metrics['class_top1_macro']:.4f} micro={metrics['class_top1_micro']:.4f}", flush=True)


if __name__ == "__main__":
    main()
