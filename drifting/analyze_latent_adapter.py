"""Measure whether a trained latent adapter responds to scene text."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from dataset.nicopp import SCENES, load_scene_embeddings
from finetune_nicopp_latent_adapter import ResidualAdapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--held-out", choices=SCENES, default="grass")
    parser.add_argument("--max-ratio", type=float, default=0.3)
    args = parser.parse_args()
    texts = np.array(load_scene_embeddings(args.embeddings), copy=True)
    seen = [i for i, name in enumerate(SCENES) if name != args.held_out]
    texts -= texts[seen].mean(axis=0)
    texts /= np.maximum(np.sqrt(np.mean(texts ** 2, axis=-1, keepdims=True)), 1e-8)
    model = ResidualAdapter(max_ratio=args.max_ratio)
    base = jax.random.normal(jax.random.PRNGKey(10), (1, 32, 32, 4))
    initial = model.init(jax.random.PRNGKey(42), base, jnp.asarray(texts[:1]))["params"]
    params = serialization.from_bytes(initial, args.adapter.read_bytes())
    latents = []
    for text in texts:
        output, ratio = model.apply({"params": params}, base, jnp.asarray(text[None]))
        latents.append(np.asarray(output[0]))
    latents = np.stack(latents)
    differences = np.sqrt(np.mean((latents - latents[0]) ** 2, axis=(1, 2, 3)))
    base_rms = float(np.sqrt(np.mean(np.asarray(base) ** 2)))
    result = {"base_rms": base_rms,
              "residual_ratio_by_scene": {name: float(np.sqrt(np.mean((latents[i] - np.asarray(base[0])) ** 2)) / base_rms)
                                          for i, name in enumerate(SCENES)},
              "scene_difference_ratio_from_autumn": {name: float(value / base_rms)
                                                      for name, value in zip(SCENES, differences)}}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
