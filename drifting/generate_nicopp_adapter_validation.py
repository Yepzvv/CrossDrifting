"""Generate a multi-scene NICO++ manifest with optional frozen-generator adapter."""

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
    parser.add_argument("--prototypes", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists() or args.batch_size < 1:
        parser.error("Choose a new output directory and positive batch size.")
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    prototypes = json.loads(args.prototypes.read_text(encoding="utf-8"))
    names = list(prototypes)
    counts = Counter((int(row["class_id"]), row["scene"]) for row in rows)
    if (len(names) != 20 or sorted({label for label, _ in counts}) != list(range(20))
            or any(row["class_name"] != names[int(row["class_id"])]
                   or row["scene"] not in SCENES for row in rows)):
        raise ValueError("Manifest does not match the 20 NICO classes or scenes.")
    ids = jnp.asarray([int(prototypes[name][0]["imagenet_id"]) for name in names], dtype=jnp.int32)
    embeddings = np.asarray(load_scene_embeddings(args.embeddings))
    seen = [index for index, scene in enumerate(SCENES) if scene != "grass"]
    centered = embeddings - embeddings[seen].mean(axis=0)
    scene_text = jnp.asarray(centered / np.maximum(
        np.sqrt(np.mean(centered ** 2, axis=-1, keepdims=True)), 1e-8))

    set_global_mesh(jax.device_count())
    _, decode = vae_enc_decode()
    decode = partial(jax.jit(decode.func), **decode.keywords)
    generator, generator_params = load_generator(args.generator)
    adapter = None
    adapter_params = None
    active = None
    scene_strength = None
    if args.adapter is not None:
        metadata = json.loads((args.adapter / "adapter_metadata.json").read_text(encoding="utf-8"))
        if metadata["classes"] != names or metadata["imagenet_prototype_ids"] != ids.tolist():
            raise ValueError("Adapter class IDs or prototypes differ.")
        deployment_path = args.adapter / "deployment.json"
        if deployment_path.is_file():
            deployment = json.loads(deployment_path.read_text(encoding="utf-8"))
            chosen = set(deployment["active_classes"])
            if not chosen <= set(names) or deployment["source_generator"] != str(args.generator.resolve()):
                raise ValueError("Deployment route or source generator differs.")
        else:
            chosen = set(metadata["active_classes"])
        active_values = [name in chosen for name in names]
        active = jnp.asarray(active_values, dtype=jnp.float32)
        scene_strength = metadata["scene_strength"]
        adapter = ClassLatentAdapter(len(names), metadata["max_residual_ratio"])
        template = adapter.init(jax.random.PRNGKey(args.seed), jnp.zeros((1, 32, 32, 4)),
                                jnp.zeros((1,), dtype=jnp.int32),
                                jnp.zeros((1, scene_text.shape[-1])), active)["params"]
        adapter_params = serialization.from_bytes(template,
                                                  (args.adapter / "adapter_ema.msgpack").read_bytes())

    @jax.jit
    def generate_base(source, key):
        return generator.apply({"params": generator_params}, c=source,
                               rngs={"noise": key})["samples"]

    @jax.jit
    def generate_adapted(labels, source, texts, key):
        base = generate_base(source, key)
        return adapter.apply({"params": adapter_params}, base, labels, texts,
                             active, scene_strength)[0]

    args.output.mkdir(parents=True)
    key = jax.random.PRNGKey(args.seed)
    for (label, scene), count in sorted(counts.items()):
        scene_id = SCENES.index(scene)
        directory = args.output / scene / names[label]
        directory.mkdir(parents=True)
        for start in range(0, count, args.batch_size):
            batch_key = jax.random.fold_in(key, label * 100000 + scene_id * 10000 + start)
            labels = jnp.full((args.batch_size,), label, dtype=jnp.int32)
            source = jnp.full((args.batch_size,), ids[label], dtype=jnp.int32)
            texts = jnp.repeat(scene_text[scene_id:scene_id + 1], args.batch_size, axis=0)
            latents = (generate_adapted(labels, source, texts, batch_key)
                       if adapter is not None and active_values[label]
                       else generate_base(source, batch_key))
            pixels = np.asarray(decode(latents)).transpose(0, 2, 3, 1)
            for offset, sample in enumerate(pixels[:min(args.batch_size, count - start)]):
                rgb = np.rint(np.clip((sample + 1) * 127.5, 0, 255)).astype(np.uint8)
                Image.fromarray(rgb).save(directory / f"{start + offset:04d}.png")
        print(f"{scene} {names[label]} generated={count}", flush=True)
    (args.output.parent / "generation.json").write_text(json.dumps({
        "source_generator": str(args.generator.resolve()),
        "adapter": str(args.adapter.resolve()) if args.adapter else None,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "seed": args.seed, "batch_size": args.batch_size, "generated_count": len(rows),
        "groups": len(counts)}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
