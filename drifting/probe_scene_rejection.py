"""Test scene-conditioned rejection sampling from the untouched generator."""

import argparse
import json
from functools import partial
from pathlib import Path

import jax
import numpy as np
import torch
from PIL import Image
from torchvision.models import ResNet50_Weights
from transformers import CLIPModel, CLIPProcessor

from dataset.nicopp import SCENES
from dataset.vae import vae_enc_decode
from evaluate_checkpoint_semantics import SCENE_PROMPTS, encode_images, encode_texts
from finetune_nicopp_latent_adapter import load_generator
from utils.hsdp_util import set_global_mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--prototypes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", choices=SCENES, default="grass")
    parser.add_argument("--classes", nargs="+")
    parser.add_argument("--candidates", type=int, default=64)
    parser.add_argument("--select", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists() or args.candidates < args.select or args.batch_size < 1:
        raise ValueError("Output must be new and candidate counts valid.")
    prototype_map = json.loads(args.prototypes.read_text(encoding="utf-8"))
    names = list(prototype_map)
    if len(names) != 20:
        raise ValueError("Expected all 20 NICO++ classes in the prototype map.")
    prototype_ids = {name: int(prototype_map[name][0]["imagenet_id"]) for name in names}
    if args.classes is None:
        args.classes = names
    if any(name not in prototype_ids for name in args.classes):
        raise ValueError("No verified prototype ID for a selected class.")
    args.output.mkdir(parents=True)
    set_global_mesh(jax.device_count())
    generator, params = load_generator(args.generator)
    _, decode = vae_enc_decode()
    decode = partial(jax.jit(decode.func), **decode.keywords)
    generate = jax.jit(lambda labels, key: generator.apply(
        {"params": params}, c=labels, rngs={"noise": key})["samples"])
    paths_by_class = {}
    for name in args.classes:
        directory = args.output / "candidates" / name
        directory.mkdir(parents=True)
        paths = []
        for start in range(0, args.candidates, args.batch_size):
            count = min(args.batch_size, args.candidates - start)
            labels = np.full((count,), prototype_ids[name], dtype=np.int32)
            key = jax.random.fold_in(jax.random.PRNGKey(20261129), names.index(name) * 10000 + start)
            pixels = np.asarray(decode(generate(labels, key))).transpose(0, 2, 3, 1)
            for offset, sample in enumerate(pixels):
                path = directory / f"{start + offset:03d}.png"
                Image.fromarray(np.rint(np.clip((sample + 1) * 127.5, 0, 255)).astype(np.uint8)).save(path)
                paths.append(path)
        paths_by_class[name] = paths
        print(f"Generated {len(paths)} candidates for {name}", flush=True)

    torch.set_num_threads(8)
    model_id = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
    processor = CLIPProcessor.from_pretrained(model_id, use_fast=False)
    clip = CLIPModel.from_pretrained(model_id, use_safetensors=True).eval()
    class_text = encode_texts(clip, processor, [f"a photo of a {name}." for name in names])
    imagenet_names = ResNet50_Weights.DEFAULT.meta["categories"]
    prototype_text = encode_texts(clip, processor,
                                  [f"a photo of a {imagenet_names[prototype_ids[name]]}."
                                   for name in args.classes])
    scene_text = encode_texts(clip, processor,
                              [SCENE_PROMPTS[scene].format(name=name)
                               for name in args.classes for scene in SCENES]).reshape(len(args.classes), len(SCENES), -1)
    summary = {}
    for class_index, name in enumerate(args.classes):
        paths = paths_by_class[name]
        features = encode_images(clip, processor, paths, 32)
        class_scores = features @ class_text.T
        class_correct = class_scores.argmax(axis=-1) == names.index(name)
        target_margin = features @ class_text[names.index(name)] - features @ prototype_text[class_index]
        scene_scores = features @ scene_text[class_index].T
        scene_id = SCENES.index(args.scene)
        other = scene_scores.copy()
        other[:, scene_id] = -np.inf
        margin = scene_scores[:, scene_id] - other.max(axis=-1)
        ranking = sorted(range(len(paths)), key=lambda i: (class_correct[i], margin[i]), reverse=True)
        chosen = ranking[:args.select]
        selected_dir = args.output / "selected" / name
        selected_dir.mkdir(parents=True)
        for position, index in enumerate(chosen):
            (selected_dir / f"{position:02d}_{index:03d}.png").write_bytes(paths[index].read_bytes())
        result = {"candidates": len(paths), "class_correct_candidates": int(class_correct.sum()),
                  "first_class_top1": float(class_correct[:args.select].mean()),
                  "selected_class_top1": float(class_correct[chosen].mean()),
                  "first_scene_top1": float((scene_scores[:args.select].argmax(axis=-1) == scene_id).mean()),
                  "selected_scene_top1": float((scene_scores[chosen].argmax(axis=-1) == scene_id).mean()),
                  "first_target_over_prototype_margin": float(target_margin[:args.select].mean()),
                  "selected_target_over_prototype_margin": float(target_margin[chosen].mean()),
                  "selected_indices": chosen,
                  "selected_scene_margins": [float(margin[index]) for index in chosen]}
        summary[name] = result
        print(f"{name}: class {result['first_class_top1']:.3f}->{result['selected_class_top1']:.3f} "
              f"scene {result['first_scene_top1']:.3f}->{result['selected_scene_top1']:.3f}", flush=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
