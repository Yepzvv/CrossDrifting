"""Fit an open-scene MAE critic using only real images from the five seen scenes."""

import argparse
import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from dataset.nicopp import SCENES, load_pixels, load_scene_embeddings, load_split
from dataset.vae import vae_enc_decode
from finetune_nicopp import load_mae_encoder, normalized_mae_features
from utils.hsdp_util import set_global_mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--mae", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--held-out", choices=SCENES, default="grass")
    parser.add_argument("--max-per-group", type=int, default=40)
    parser.add_argument("--held-out-per-group", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists() or min(args.max_per_group, args.held_out_per_group,
                                   args.batch_size, args.epochs) < 2:
        parser.error("Choose a new output directory and positive sample counts.")
    split = load_split(args.dataset, args.held_out)
    seen = [index for index, name in enumerate(SCENES) if name != args.held_out]
    texts = load_scene_embeddings(args.embeddings)
    center = texts[seen].mean(axis=0)
    texts = texts - center
    texts /= np.maximum(np.linalg.norm(texts, axis=-1, keepdims=True), 1e-8)
    kernel = texts[seen] @ texts.T
    rng = np.random.default_rng(args.seed)
    groups = {"train": [], "valid": [], "held_out": []}
    for (label, scene), paths in sorted(split.train.items()):
        selected = rng.choice(len(paths), min(len(paths), args.max_per_group), replace=False)
        valid_count = max(1, round(len(selected) * 0.2))
        groups["valid"].extend((paths[index], scene) for index in selected[:valid_count])
        groups["train"].extend((paths[index], scene) for index in selected[valid_count:])
    for (label, scene), paths in sorted(split.test.items()):
        selected = rng.choice(len(paths), min(len(paths), args.held_out_per_group), replace=False)
        groups["held_out"].extend((paths[index], scene) for index in selected)
    args.output.mkdir(parents=True)
    set_global_mesh(jax.device_count())
    encode, _ = vae_enc_decode()
    encode = partial(jax.jit(encode.func), **encode.keywords)
    features, mae_params = load_mae_encoder(args.mae)
    feature_fn = jax.jit(lambda params, latents: normalized_mae_features(features(params, latents)))
    arrays = {}
    key = jax.random.PRNGKey(args.seed)
    for partition, entries in groups.items():
        parts, labels = [], []
        for start in range(0, len(entries), args.batch_size):
            batch = entries[start:start + args.batch_size]
            paths, scene_ids = zip(*batch)
            key, encode_key = jax.random.split(key)
            latents = encode(load_pixels(paths, 256), encode_key)
            parts.append(np.asarray(feature_fn(mae_params, latents), dtype=np.float32))
            labels.extend(scene_ids)
            if start % (args.batch_size * 50) == 0:
                print(f"{partition} {start + len(batch)}/{len(entries)}", flush=True)
        arrays[partition] = (np.concatenate(parts), np.asarray(labels, dtype=np.int32))
    np.savez_compressed(args.output / "features.npz", **{
        f"{name}_{kind}": value for name, (x, y) in arrays.items()
        for kind, value in (("x", x.astype(np.float16)), ("scene", y))})

    train_x, train_y = arrays["train"]
    valid_x, valid_y = arrays["valid"]
    held_x, held_y = arrays["held_out"]
    scene_to_index = {scene: index for index, scene in enumerate(seen)}
    train_y = np.asarray([scene_to_index[scene] for scene in train_y])
    valid_y = np.asarray([scene_to_index[scene] for scene in valid_y])
    params = {"kernel": jnp.zeros((train_x.shape[1], len(seen)), dtype=jnp.float32),
              "bias": jnp.zeros((len(seen),), dtype=jnp.float32)}
    optimizer = optax.adamw(1e-3, weight_decay=1e-3)
    opt_state = optimizer.init(params)
    gram_seen = jnp.asarray(kernel[:, seen], dtype=jnp.float32)
    x_gpu = jnp.asarray(train_x)
    y_gpu = jnp.asarray(train_y)

    @jax.jit
    def step(parameters, optimizer_state, x, y):
        def objective(p):
            scores = (x @ p["kernel"] + p["bias"]) @ gram_seen
            return optax.softmax_cross_entropy_with_integer_labels(scores, y).mean()
        loss, gradient = jax.value_and_grad(objective)(parameters)
        updates, optimizer_state = optimizer.update(gradient, optimizer_state, parameters)
        return optax.apply_updates(parameters, updates), optimizer_state, loss

    best, best_epoch, best_seen = None, None, -1.0
    for epoch in range(1, args.epochs + 1):
        indices = rng.permutation(len(train_y))
        for start in range(0, len(train_y), 256):
            batch = indices[start:start + 256]
            params, opt_state, loss = step(params, opt_state, x_gpu[batch], y_gpu[batch])
        values = jax.tree.map(lambda x: np.asarray(x), params)
        valid_scores = (valid_x @ values["kernel"] + values["bias"]) @ kernel[:, seen]
        seen_accuracy = float(np.mean(valid_scores.argmax(axis=1) == valid_y))
        if seen_accuracy > best_seen:
            best = jax.tree.map(lambda x: np.asarray(x).copy(), params)
            best_epoch, best_seen = epoch, seen_accuracy
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch={epoch} loss={float(loss):.4f} seen_valid={seen_accuracy:.4f}", flush=True)

    held_scores = (held_x @ best["kernel"] + best["bias"]) @ kernel
    held_accuracy = float(np.mean(held_scores.argmax(axis=1) == held_y))
    report = {"held_out": args.held_out, "seen_scenes": [SCENES[i] for i in seen],
              "samples": {name: len(value[1]) for name, value in arrays.items()},
              "best_epoch": best_epoch, "seen_valid_accuracy": best_seen,
              "held_out_scene_top1": held_accuracy,
              "held_out_mean_target_rank": float(np.mean(np.argsort(np.argsort(-held_scores, axis=1), axis=1)[
                  np.arange(len(held_y)), held_y]) + 1)}
    np.savez(args.output / "teacher.npz", kernel=best["kernel"], bias=best["bias"],
             scene_kernel=kernel, seen_scenes=np.asarray(seen), scene_text_center=center)
    (args.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
