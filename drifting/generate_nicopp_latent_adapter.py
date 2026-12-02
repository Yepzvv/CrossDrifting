"""Generate equal-count NICO++ samples from a frozen generator plus latent adapter."""

import argparse
from collections import Counter
import hashlib
import json
from functools import partial
from pathlib import Path

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from dataset.nicopp import SCENES, load_scene_embeddings
from dataset.vae import vae_enc_decode
from finetune_nicopp_class_latent_adapter import ClassLatentAdapter
from finetune_nicopp_latent_adapter import load_generator
from utils.hsdp_util import set_global_mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only-class", help="Generate only this NICO class.")
    parser.add_argument("--num-samples", type=int, help="Number of images for --only-class.")
    parser.add_argument("--disable-classes", nargs="*", default=[])
    parser.add_argument("--active-classes", nargs="+", help="Only these classes use the adapter.")
    parser.add_argument("--class-only", action="store_true",
                        help="Use the untouched original generator for every class.")
    args = parser.parse_args()
    if args.output.exists() or args.batch_size < 1:
        parser.error("Choose a new output directory and positive batch size.")
    metadata = json.loads((args.adapter / "adapter_metadata.json").read_text(encoding="utf-8"))
    names = metadata["classes"]
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    scenes = {row["scene"] for row in rows}
    if len(scenes) != 1:
        parser.error("Expected one held-out scene.")
    scene = scenes.pop()
    counts = Counter(int(row["class_id"]) for row in rows)
    if (len(names) != 20 or sorted(counts) != list(range(len(names)))
            or any(row["class_name"] != names[int(row["class_id"])] for row in rows)):
        raise ValueError("Manifest does not match adapter NICO class IDs.")
    if args.only_class is not None and args.only_class not in names:
        parser.error("--only-class must be a NICO class name.")
    if args.num_samples is not None and (args.only_class is None or args.num_samples < 1):
        parser.error("--num-samples requires --only-class and must be positive.")
    if args.only_class is not None and args.num_samples is not None:
        counts[names.index(args.only_class)] = args.num_samples
    if len(args.disable_classes) != len(set(args.disable_classes)) or not set(args.disable_classes) <= set(names):
        parser.error("--disable-classes must list unique NICO class names.")
    if args.active_classes is not None and (
            args.disable_classes or len(args.active_classes) != len(set(args.active_classes))
            or not set(args.active_classes) <= set(names)):
        parser.error("--active-classes must list unique NICO names and cannot be combined with --disable-classes.")
    if args.class_only and (args.active_classes is not None or args.disable_classes):
        parser.error("--class-only cannot be combined with adapter class routing flags.")
    ids = jnp.asarray(metadata["imagenet_prototype_ids"], dtype=jnp.int32)
    requested = set(args.active_classes) if args.active_classes is not None else set(names) - set(args.disable_classes)
    deployment_path = args.adapter / "deployment.json"
    if deployment_path.is_file():
        deployment = json.loads(deployment_path.read_text(encoding="utf-8"))
        chosen = set(deployment["active_classes"])
        if (not chosen <= set(names) or deployment["source_generator"] != str(args.generator.resolve())
                or deployment["adapter_sha256"] != hashlib.sha256(
                    (args.adapter / "adapter_ema.msgpack").read_bytes()).hexdigest()
                or ((args.active_classes is not None or args.disable_classes) and requested != chosen)):
            raise ValueError("Deployment route, source generator, or adapter hash differs.")
    else:
        chosen = requested
    if args.class_only:
        chosen = set()
    active_values = [name in metadata["active_classes"] and name in chosen for name in names]
    active = jnp.asarray(active_values, dtype=jnp.float32)
    embeddings = np.asarray(load_scene_embeddings(args.embeddings))
    seen = [index for index, name in enumerate(SCENES) if name != scene]
    centered = embeddings - embeddings[seen].mean(axis=0)
    text = centered / np.maximum(np.sqrt(np.mean(centered ** 2, axis=-1, keepdims=True)), 1e-8)
    scene_text = jnp.asarray(text[SCENES.index(scene)])

    set_global_mesh(jax.device_count())
    _, decode = vae_enc_decode()
    decode = partial(jax.jit(decode.func), **decode.keywords)
    generator, generator_params = load_generator(args.generator)
    adapter = ClassLatentAdapter(len(names), metadata["max_residual_ratio"])
    template = adapter.init(jax.random.PRNGKey(args.seed), jnp.zeros((1, 32, 32, 4)),
                            jnp.zeros((1,), dtype=jnp.int32),
                            jnp.zeros((1, scene_text.shape[-1])), active)["params"]
    adapter_params = serialization.from_bytes(template, (args.adapter / "adapter_ema.msgpack").read_bytes())

    @jax.jit
    def generate_base(source, key):
        return generator.apply({"params": generator_params}, c=source,
                               rngs={"noise": key})["samples"]

    @jax.jit
    def generate_adapted(labels, source, texts, key):
        base = generate_base(source, key)
        return adapter.apply({"params": adapter_params}, base, labels, texts,
                             active, metadata["scene_strength"])[0]

    args.output.mkdir(parents=True)
    key = jax.random.PRNGKey(args.seed)
    for label, name in enumerate(names):
        if args.only_class is not None and name != args.only_class:
            continue
        for start in range(0, counts[label], args.batch_size):
            batch_key = jax.random.fold_in(key, label * 100000 + start)
            labels = jnp.full((args.batch_size,), label, dtype=jnp.int32)
            source = jnp.full((args.batch_size,), ids[label], dtype=jnp.int32)
            texts = jnp.repeat(scene_text[None], args.batch_size, axis=0)
            latents = (generate_adapted(labels, source, texts, batch_key)
                       if active_values[label] else generate_base(source, batch_key))
            pixels = np.asarray(decode(latents)).transpose(0, 2, 3, 1)
            for offset, sample in enumerate(pixels[:min(args.batch_size, counts[label] - start)]):
                rgb = np.rint(np.clip((sample + 1) * 127.5, 0, 255)).astype(np.uint8)
                Image.fromarray(rgb).save(args.output / f"{label:02d}_{start + offset:04d}.png")
        print(f"{label:02d} {name} generated={counts[label]}", flush=True)
    report = {"source_generator": str(args.generator.resolve()),
              "adapter": str(args.adapter.resolve()), "adapter_step": metadata["step"],
              "reference_manifest": str(args.manifest.resolve()),
              "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              "scene": scene, "seed": args.seed, "batch_size": args.batch_size,
              "mode": "class_only" if args.class_only else "scene_conditioned",
              "only_class": args.only_class,
              "active_classes": [name for name, enabled in zip(names, active_values) if enabled],
              "disabled_classes": [name for name, enabled in zip(names, active_values) if not enabled],
              "generated_count": counts[names.index(args.only_class)] if args.only_class else len(rows)}
    (args.output.parent / "generation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
