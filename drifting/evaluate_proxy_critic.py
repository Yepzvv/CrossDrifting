"""Audit a proxy critic on generated images outside its training candidate set."""

import argparse
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from dataset.nicopp import load_pixels
from dataset.vae import vae_enc_decode
from finetune_nicopp import load_mae_encoder, normalized_mae_features
from utils.hsdp_util import set_global_mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--class-name", required=True)
    parser.add_argument("--mae", type=Path, required=True)
    parser.add_argument("--critic", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    paths = sorted(args.images.glob("*.png"))
    if not paths:
        raise ValueError(f"No PNG images in {args.images}.")
    with np.load(args.critic, allow_pickle=False) as record:
        names = record["classes"].tolist()
        index = names.index(args.class_name)
        kernel = record["kernel"][index].copy()
        bias = float(record["bias"][index])
    set_global_mesh(jax.device_count())
    encode, _ = vae_enc_decode()
    encode = partial(jax.jit(encode.func), **encode.keywords)
    features, mae_params = load_mae_encoder(args.mae)
    feature_fn = jax.jit(lambda params, latents: normalized_mae_features(features(params, latents)))
    logits = []
    for start in range(0, len(paths), args.batch_size):
        batch = paths[start:start + args.batch_size]
        latents = encode(load_pixels(batch, 256), jax.random.PRNGKey(42 + start))
        vectors = np.asarray(feature_fn(mae_params, latents))
        logits.extend((vectors @ kernel + bias).tolist())
    print({"class": args.class_name, "images": len(paths),
           "positive_rate": float(np.mean(np.asarray(logits) > 0)),
           "mean_logit": float(np.mean(logits)), "logits": logits}, flush=True)


if __name__ == "__main__":
    main()
