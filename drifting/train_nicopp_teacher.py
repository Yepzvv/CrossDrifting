"""Fit a frozen 20-class teacher on MAE features from seen NICO++ scenes."""

import argparse
import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from dataset.nicopp import load_pixels, load_split
from dataset.vae import vae_enc_decode
from finetune_nicopp import load_mae_encoder
from utils.hsdp_util import set_global_mesh


def normalize_blocks(blocks):
    return jnp.concatenate([
        block * jax.lax.rsqrt(jnp.maximum(jnp.mean(block * block, axis=-1, keepdims=True), 1e-8))
        for block in blocks
    ], axis=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--mae", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--held-out", default="grass")
    parser.add_argument("--max-per-group", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Teacher output already exists: {args.output}")
    args.output.mkdir(parents=True)
    split = load_split(args.dataset, args.held_out)
    rng = np.random.default_rng(args.seed)
    set_global_mesh(jax.device_count())
    encode, _ = vae_enc_decode()
    encode = partial(jax.jit(encode.func), **encode.keywords)
    features, mae_params = load_mae_encoder(args.mae)
    feature_fn = jax.jit(lambda params, latents: normalize_blocks(features(params, latents)))

    records = {"train": [], "valid": [], "held_out": []}
    for (label, _scene), paths in sorted(split.train.items()):
        chosen = rng.choice(len(paths), min(len(paths), args.max_per_group), replace=False)
        selected = [paths[i] for i in chosen]
        valid_count = max(1, round(len(selected) * 0.2))
        records["valid"].extend((path, label) for path in selected[:valid_count])
        records["train"].extend((path, label) for path in selected[valid_count:])
    for (label, _scene), paths in sorted(split.test.items()):
        chosen = rng.choice(len(paths), min(len(paths), 32), replace=False)
        records["held_out"].extend((paths[i], label) for i in chosen)

    arrays = {}
    key = jax.random.PRNGKey(args.seed)
    for partition, entries in records.items():
        x_parts, labels = [], []
        for start in range(0, len(entries), args.batch_size):
            batch = entries[start:start + args.batch_size]
            paths, ys = zip(*batch)
            key, encode_key = jax.random.split(key)
            latents = encode(load_pixels(paths, 256), encode_key)
            x_parts.append(np.asarray(feature_fn(mae_params, latents), dtype=np.float32))
            labels.extend(ys)
            if (start // args.batch_size) % 50 == 0:
                print(f"{partition} {start + len(batch)}/{len(entries)}", flush=True)
        arrays[partition] = (np.concatenate(x_parts), np.asarray(labels, dtype=np.int32))
    del mae_params, encode, feature_fn

    train_x, train_y = arrays["train"]
    valid_x, valid_y = arrays["valid"]
    held_x, held_y = arrays["held_out"]
    dim = train_x.shape[1]
    classes = len(split.classes)
    params = {"kernel": jnp.zeros((dim, classes), dtype=jnp.float32),
              "bias": jnp.zeros((classes,), dtype=jnp.float32)}
    optimizer = optax.adamw(3e-3, weight_decay=1e-4)
    opt_state = optimizer.init(params)
    x_gpu = jnp.asarray(train_x)
    y_gpu = jnp.asarray(train_y)

    @jax.jit
    def step(params, opt_state, x, y):
        def loss_fn(p):
            logits = x @ p["kernel"] + p["bias"]
            return optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()
        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    best = None
    best_accuracy = -1.0
    for epoch in range(1, 101):
        order = rng.permutation(len(train_y))
        for start in range(0, len(order), 256):
            indices = order[start:start + 256]
            params, opt_state, loss = step(params, opt_state, x_gpu[indices], y_gpu[indices])
        valid_logits = valid_x @ np.asarray(params["kernel"]) + np.asarray(params["bias"])
        accuracy = float(np.mean(valid_logits.argmax(axis=1) == valid_y))
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best = jax.tree.map(lambda x: np.asarray(x).copy(), params)
            best_epoch = epoch
        if epoch % 10 == 0 or epoch == 1:
            print(f"epoch={epoch} loss={float(loss):.4f} valid_accuracy={accuracy:.4f}", flush=True)

    def accuracy(x, y):
        return float(np.mean((x @ best["kernel"] + best["bias"]).argmax(axis=1) == y))

    report = {
        "classes": split.classes,
        "held_out": args.held_out,
        "samples": {name: len(y) for name, (_, y) in arrays.items()},
        "best_epoch": best_epoch,
        "train_accuracy": accuracy(train_x, train_y),
        "seen_validation_accuracy": accuracy(valid_x, valid_y),
        "held_out_real_accuracy": accuracy(held_x, held_y),
        "feature_dim": dim,
    }
    np.savez(args.output / "teacher.npz", kernel=best["kernel"], bias=best["bias"])
    (args.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
