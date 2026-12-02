"""Measure how a saved class block bias changes the frozen generator's latents."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from finetune_nicopp_preserve import load_frozen_generator
from utils.hsdp_util import set_global_mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--prototypes", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    args = parser.parse_args()
    prototypes = json.loads(args.prototypes.read_text(encoding="utf-8"))
    names = list(prototypes)
    set_global_mesh(jax.device_count())
    model, params, ids, _ = load_frozen_generator(args.generator, prototypes, names)
    with np.load(args.adapter, allow_pickle=False) as record:
        bias = np.asarray(record["block_bias"], dtype=np.float32)
    classes = np.asarray([names.index(name) for name in ("dolphin", "sheep", "cactus", "giraffe")])
    labels = jnp.asarray(np.asarray(ids)[classes], dtype=jnp.int32)
    text = jnp.zeros((len(classes), model.scene_text_dim), dtype=jnp.float32)
    selected = jnp.asarray(bias[classes])
    print({"bias_rms": np.sqrt(np.mean(bias[classes] ** 2, axis=(1, 2))).tolist()}, flush=True)
    key = jax.random.PRNGKey(1234)

    @jax.jit
    def generate(block_bias):
        return model.apply({"params": params}, c=labels, scene_embedding=text,
                           block_bias=block_bias, rngs={"noise": key})["samples"]

    baseline = np.asarray(generate(jnp.zeros_like(selected)), dtype=np.float32)
    print({"baseline_latent_rms": np.sqrt(np.mean(baseline ** 2, axis=(1, 2, 3))).tolist()}, flush=True)
    for scale in (1.0, 20.0, 200.0, 2000.0, 20000.0):
        output = np.asarray(generate(selected * scale), dtype=np.float32)
        difference = np.abs(output - baseline)
        print({"scale": scale, "mean_latent_abs_diff": difference.mean(axis=(1, 2, 3)).tolist(),
               "max_latent_abs_diff": difference.max(axis=(1, 2, 3)).tolist()}, flush=True)


if __name__ == "__main__":
    main()
