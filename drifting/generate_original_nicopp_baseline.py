"""Generate an equal-count NICO++ baseline from untouched ImageNet weights."""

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

from dataset.vae import vae_enc_decode
from finetune_nicopp_latent_adapter import load_generator
from utils.hsdp_util import set_global_mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--prototypes", type=Path, required=True)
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
        parser.error("This baseline generator expects one evaluation scene.")
    prototypes = json.loads(args.prototypes.read_text(encoding="utf-8"))
    names = list(prototypes)
    counts = Counter(int(row["class_id"]) for row in rows)
    if (sorted(counts) != list(range(len(names)))
            or any(row["class_name"] != names[int(row["class_id"])] for row in rows)):
        raise ValueError("Reference class IDs and prototype mapping differ.")
    ids = [int(prototypes[name][0]["imagenet_id"]) for name in names]
    set_global_mesh(jax.device_count())
    _, decode = vae_enc_decode()
    decode = partial(jax.jit(decode.func), **decode.keywords)
    model, params = load_generator(args.generator)

    @jax.jit
    def generate(labels, key):
        return model.apply({"params": params}, c=labels,
                           rngs={"noise": key})["samples"]

    args.output.mkdir(parents=True)
    key = jax.random.PRNGKey(args.seed)
    for label, name in enumerate(names):
        source_id = ids[label]
        for start in range(0, counts[label], args.batch_size):
            batch_key = jax.random.fold_in(key, label * 100000 + start)
            labels = jnp.full((args.batch_size,), source_id, dtype=jnp.int32)
            pixels = np.asarray(decode(generate(labels, batch_key))).transpose(0, 2, 3, 1)
            for offset, sample in enumerate(pixels[:min(args.batch_size, counts[label] - start)]):
                rgb = np.rint(np.clip((sample + 1) * 127.5, 0, 255)).astype(np.uint8)
                Image.fromarray(rgb).save(args.output / f"{label:02d}_{start + offset:04d}.png")
        print(f"{label:02d} {name} generated={counts[label]} prototype={source_id}", flush=True)
    source = args.generator / "ema_params.msgpack"
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    source_hash = digest.hexdigest()
    report = {"source_generator": str(args.generator.resolve()),
              "source_sha256": source_hash, "reference_manifest": str(args.manifest.resolve()),
              "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              "scene": scenes.pop(), "seed": args.seed, "batch_size": args.batch_size,
              "class_counts": {names[label]: counts[label] for label in range(len(names))},
              "prototype_ids": ids, "generated_count": len(rows)}
    (args.output.parent / "generation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
