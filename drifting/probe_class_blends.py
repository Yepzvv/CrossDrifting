"""Render class-embedding interpolations while keeping generator weights frozen."""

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


PAIRS = {
    "dolphin": [(150, 149), (150, 148), (149, 148)],
    "giraffe": [(340, 354), (340, 353), (351, 354)],
    "cactus": [(953, 946), (953, 944)],
}
WEIGHTS = (0.25, 0.5, 0.75)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples-per-blend", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()
    if args.output.exists() or args.samples_per_blend < 1:
        parser.error("Choose a new output directory and positive sample count.")
    args.output.mkdir(parents=True)
    set_global_mesh(jax.device_count())
    model, params = load_generator(args.generator)
    table = np.asarray(params["Embed_0"]["embedding"], dtype=np.float32)
    _, decode = vae_enc_decode()
    decode = partial(jax.jit(decode.func), **decode.keywords)
    generate = jax.jit(lambda labels, delta, key: model.apply(
        {"params": params}, c=labels, class_delta=delta,
        rngs={"noise": key})["samples"])
    names = ResNet50_Weights.DEFAULT.meta["categories"]
    for target, pairs in PAIRS.items():
        columns = [(a, b, weight) for a, b in pairs for weight in WEIGHTS]
        grid = Image.new("RGB", (len(columns) * 256, args.samples_per_blend * 280), "white")
        draw = ImageDraw.Draw(grid)
        for column, (base_id, other_id, weight) in enumerate(columns):
            directory = args.output / target / f"{base_id}_{other_id}_{weight:.2f}"
            directory.mkdir(parents=True)
            delta = np.asarray([weight * (table[other_id] - table[base_id])], dtype=np.float32)
            for row in range(args.samples_per_blend):
                key = jax.random.fold_in(jax.random.PRNGKey(args.seed), row)
                latent = generate(np.asarray([base_id], dtype=np.int32), delta, key)
                pixels = np.asarray(decode(latent))[0].transpose(1, 2, 0)
                image = Image.fromarray(np.rint(np.clip((pixels + 1) * 127.5, 0, 255)).astype(np.uint8))
                image.save(directory / f"{row:02d}.png")
                grid.paste(image, (column * 256, row * 280 + 24))
            draw.text((column * 256 + 4, 4),
                      f"{names[base_id][:10]} + {weight:.2f} {names[other_id][:10]}", fill="black")
        grid.save(args.output / f"{target}_blends.png")
        print(f"Saved blends for {target}", flush=True)


if __name__ == "__main__":
    main()
