"""Render ImageNet class alternatives for NICO categories missing from the source labels."""

import argparse
from functools import partial
from pathlib import Path

import jax
import numpy as np
from PIL import Image, ImageDraw
from torchvision.models import ResNet50_Weights

from dataset.vae import vae_enc_decode
from finetune_nicopp_latent_adapter import load_generator
from utils.hsdp_util import set_global_mesh


ALTERNATIVES = {
    "sheep": [348, 349, 350, 355],
    "dolphin": [147, 148, 149, 150],
    "giraffe": [340, 351, 353, 354],
    "cactus": [944, 946, 953],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples-per-prototype", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()
    if args.output.exists() or args.samples_per_prototype < 1:
        parser.error("Choose a new output directory and positive sample count.")
    args.output.mkdir(parents=True)
    set_global_mesh(jax.device_count())
    model, params = load_generator(args.generator)
    _, decode = vae_enc_decode()
    decode = partial(jax.jit(decode.func), **decode.keywords)
    generate = jax.jit(lambda labels, key: model.apply(
        {"params": params}, c=labels, rngs={"noise": key})["samples"])
    names = ResNet50_Weights.DEFAULT.meta["categories"]
    for target, ids in ALTERNATIVES.items():
        grid = Image.new("RGB", (len(ids) * 256, args.samples_per_prototype * 280), "white")
        draw = ImageDraw.Draw(grid)
        for column, imagenet_id in enumerate(ids):
            directory = args.output / target / f"{imagenet_id}_{names[imagenet_id].replace(' ', '_')}"
            directory.mkdir(parents=True)
            for row in range(args.samples_per_prototype):
                key = jax.random.fold_in(jax.random.PRNGKey(args.seed),
                                         imagenet_id * 1000 + row)
                latent = generate(np.asarray([imagenet_id], dtype=np.int32), key)
                pixels = np.asarray(decode(latent))[0].transpose(1, 2, 0)
                image = Image.fromarray(np.rint(np.clip((pixels + 1) * 127.5, 0, 255)).astype(np.uint8))
                image.save(directory / f"{row:02d}.png")
                grid.paste(image, (column * 256, row * 280 + 24))
            draw.text((column * 256 + 4, 4), f"{imagenet_id}: {names[imagenet_id]}", fill="black")
        grid.save(args.output / f"{target}_alternatives.png")
        print(f"Saved alternatives for {target}", flush=True)


if __name__ == "__main__":
    main()
