"""Generate equal-count held-out images from a 20-class NICO++ EMA checkpoint."""

import argparse
from collections import Counter
import hashlib
import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from dataset.nicopp import SCENES, load_scene_embeddings
from dataset.vae import vae_enc_decode
from finetune_nicopp import shard_params
from models.generator import DitGen
from models.hf import load_jax_ema_params, read_metadata
from utils.hsdp_util import set_global_mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists() or args.batch_size < 1:
        parser.error("Choose a new output directory and positive batch size.")
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    scenes = {row["scene"] for row in rows}
    if len(scenes) != 1:
        parser.error("Expected one held-out scene.")
    scene = scenes.pop()
    names = {int(row["class_id"]): row["class_name"] for row in rows}
    counts = Counter(int(row["class_id"]) for row in rows)
    if sorted(names) != list(range(len(names))) or len(names) != 20:
        raise ValueError("Expected 20 contiguous NICO++ class IDs.")

    set_global_mesh(jax.device_count())
    _, decode = vae_enc_decode()
    decode = partial(jax.jit(decode.func), **decode.keywords)
    config = dict(read_metadata(args.generator)["model_config"])
    if config["num_classes"] != len(names):
        raise ValueError("Checkpoint class count does not match manifest.")
    model = DitGen(**config)
    source = load_jax_ema_params(args.generator)
    params = shard_params(source.get("params", source))
    embeddings = load_scene_embeddings(args.embeddings)
    scene_text = jnp.asarray(embeddings[SCENES.index(scene)])

    @jax.jit
    def generate(labels, texts, key):
        return model.apply({"params": params}, c=labels, scene_embedding=texts,
                           rngs={"noise": key})["samples"]

    args.output.mkdir(parents=True)
    key = jax.random.PRNGKey(args.seed)
    for label in range(len(names)):
        for start in range(0, counts[label], args.batch_size):
            batch_key = jax.random.fold_in(key, label * 100000 + start)
            labels = jnp.full((args.batch_size,), label, dtype=jnp.int32)
            texts = jnp.repeat(scene_text[None], args.batch_size, axis=0)
            pixels = np.asarray(decode(generate(labels, texts, batch_key))).transpose(0, 2, 3, 1)
            for offset, sample in enumerate(pixels[:min(args.batch_size, counts[label] - start)]):
                rgb = np.rint(np.clip((sample + 1) * 127.5, 0, 255)).astype(np.uint8)
                Image.fromarray(rgb).save(args.output / f"{label:02d}_{start + offset:04d}.png")
        print(f"{label:02d} {names[label]} generated={counts[label]}", flush=True)
    source_hash = hashlib.sha256((args.generator / "ema_params.msgpack").read_bytes()).hexdigest()
    report = {"source_generator": str(args.generator.resolve()),
              "source_sha256": source_hash, "reference_manifest": str(args.manifest.resolve()),
              "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              "scene": scene, "seed": args.seed, "batch_size": args.batch_size,
              "class_counts": {names[label]: counts[label] for label in range(len(names))},
              "generated_count": len(rows)}
    (args.output.parent / "generation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
