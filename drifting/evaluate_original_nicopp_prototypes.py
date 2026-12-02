"""Evaluate NICO++ class semantics from the untouched ImageNet generator."""

import argparse
import json
from functools import partial
from pathlib import Path

import jax
import numpy as np
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from dataset.vae import vae_enc_decode
from evaluate_checkpoint_semantics import encode_images, encode_texts
from evaluate_nicopp_clip_top1 import classify
from finetune_nicopp import shard_params
from models.generator import DitGen
from models.hf import load_jax_ema_params, read_metadata
from utils.hsdp_util import set_global_mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--prototypes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples-per-class", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Output already exists: {args.output}")
    args.output.mkdir(parents=True)
    prototype_map = json.loads(args.prototypes.read_text(encoding="utf-8"))
    names = list(prototype_map)
    if len(names) != 20:
        raise ValueError("Expected 20 NICO++ classes")

    set_global_mesh(jax.device_count())
    config = dict(read_metadata(args.generator)["model_config"])
    model = DitGen(**config)
    params = shard_params(load_jax_ema_params(args.generator))
    _, decode = vae_enc_decode()
    decode = partial(jax.jit(decode.func), **decode.keywords)
    generate = jax.jit(lambda labels, key: model.apply({"params": params}, c=labels,
                                                      rngs={"noise": key})["samples"])
    paths, labels = [], []
    for label, name in enumerate(names):
        source_id = prototype_map[name][0]["imagenet_id"]
        class_ids = np.full((args.samples_per_class,), source_id, dtype=np.int32)
        latents = generate(class_ids, jax.random.PRNGKey(1000 + label))
        pixels = np.asarray(decode(latents)).transpose(0, 2, 3, 1)
        for index, sample in enumerate(pixels):
            image = Image.fromarray(np.rint(np.clip((sample + 1) * 127.5, 0, 255)).astype(np.uint8))
            path = args.output / f"{label:02d}_{index:03d}.png"
            image.save(path)
            paths.append(path)
            labels.append(label)
        print(f"Generated {name} from ImageNet {source_id}", flush=True)

    processor = CLIPProcessor.from_pretrained("laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
                                              use_fast=False)
    clip = CLIPModel.from_pretrained("laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
                                     use_safetensors=True).eval()
    text = encode_texts(clip, processor, [f"a photo of a {name}." for name in names])
    images = encode_images(clip, processor, paths, 16)
    result = classify(images, np.asarray(labels), text, names)
    result["prototype_ids"] = {name: prototype_map[name][0]["imagenet_id"] for name in names}
    (args.output / "clip_class_top1.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"macro={result['class_top1_macro']:.4f} micro={result['class_top1_micro']:.4f}", flush=True)


if __name__ == "__main__":
    main()
