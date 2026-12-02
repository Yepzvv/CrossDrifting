"""Check whether the frozen MAE teacher recognizes generated NICO++ classes."""

import argparse
import json
from functools import partial
from pathlib import Path

import jax
import numpy as np

from dataset.nicopp import load_pixels
from dataset.vae import vae_enc_decode
from finetune_nicopp import load_mae_encoder, normalized_mae_features
from utils.hsdp_util import set_global_mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--mae", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--scene")
    parser.add_argument("--class-map", type=Path,
                        help="Read class names from a prototype JSON and images from class subdirectories.")
    parser.add_argument("--first-per-class", type=int,
                        help="Use only the first N files in each class directory.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--logits-output", type=Path,
                        help="Save ordered per-image teacher logits for paired routing.")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.class_map:
        names = list(json.loads(args.class_map.read_text(encoding="utf-8")))
        paths, label_list = [], []
        for label, name in enumerate(names):
            selected = sorted((args.images / name).glob("*.png"))
            if args.first_per_class is not None:
                selected = selected[:args.first_per_class]
            if not selected:
                raise ValueError(f"No images for {name} in {args.images}.")
            paths.extend(selected)
            label_list.extend([label] * len(selected))
        labels = np.asarray(label_list, dtype=np.int32)
    else:
        paths = sorted(args.images.glob("*.png"))
        paths = [p for p in paths if not p.name.endswith("_grid.png")]
        if args.scene:
            paths = [p for p in paths if p.name.startswith(f"{args.scene}_")]
        labels = np.asarray([int(p.name.split("_")[1 if args.scene else 0]) for p in paths])
    if not paths:
        raise ValueError(f"No images found in {args.images}")

    set_global_mesh(jax.device_count())
    encode, _ = vae_enc_decode()
    encode = partial(jax.jit(encode.func), **encode.keywords)
    features, mae_params = load_mae_encoder(args.mae)
    feature_fn = jax.jit(lambda params, latents: normalized_mae_features(features(params, latents)))
    with np.load(args.teacher, allow_pickle=False) as record:
        kernel = record["kernel"].copy()
        bias = record["bias"].copy()

    predictions = []
    margins = []
    all_logits = []
    for start in range(0, len(paths), args.batch_size):
        batch = paths[start:start + args.batch_size]
        latents = encode(load_pixels(batch, 256), jax.random.PRNGKey(start + 42))
        logits = np.asarray(feature_fn(mae_params, latents)) @ kernel + bias
        all_logits.append(logits)
        predictions.extend(logits.argmax(axis=-1).tolist())
        target = logits[np.arange(len(batch)), labels[start:start + len(batch)]]
        other = logits.copy()
        other[np.arange(len(batch)), labels[start:start + len(batch)]] = -np.inf
        margins.extend((target - other.max(axis=-1)).tolist())
    predictions = np.asarray(predictions)
    margins = np.asarray(margins)
    result = {"images": len(paths), "top1": float(np.mean(predictions == labels)),
              "mean_target_margin": float(margins.mean()),
              "per_class": {str(label): {"images": int((labels == label).sum()),
                                        "top1": float(np.mean(predictions[labels == label] == label))}
                            for label in sorted(set(labels))}}
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.logits_output:
        np.savez(args.logits_output, paths=np.asarray([str(path.resolve()) for path in paths]),
                 labels=labels, logits=np.concatenate(all_logits))


if __name__ == "__main__":
    main()
