"""Export a small fixed batch from the untouched generator for CLIP guidance tests."""

import argparse
from functools import partial
from pathlib import Path

import jax
import numpy as np
from PIL import Image

from dataset.vae import vae_enc_decode
from finetune_nicopp_latent_adapter import load_generator
from utils.hsdp_util import set_global_mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError(f"Output already exists: {args.output}")
    args.output.mkdir(parents=True)
    set_global_mesh(jax.device_count())
    model, params = load_generator(args.generator)
    _, decode = vae_enc_decode()
    decode = partial(jax.jit(decode.func), **decode.keywords)
    names = ["kangaroo", "sheep", "fox", "elephant"]
    labels = np.asarray([104, 355, 277, 386], dtype=np.int32)
    latents = jax.jit(lambda: model.apply({"params": params}, c=labels,
                                          rngs={"noise": jax.random.PRNGKey(20261129)})["samples"])()
    np.save(args.output / "latents.npy", np.asarray(latents, dtype=np.float32))
    pixels = np.asarray(decode(latents)).transpose(0, 2, 3, 1)
    for name, sample in zip(names, pixels):
        Image.fromarray(np.rint(np.clip((sample + 1) * 127.5, 0, 255)).astype(np.uint8)).save(
            args.output / f"original_{name}.png")


if __name__ == "__main__":
    main()
