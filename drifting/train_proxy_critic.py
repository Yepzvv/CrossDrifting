"""Test whether frozen MAE features separate real NICO concepts from generator proxies."""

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
from finetune_nicopp import load_mae_encoder, normalized_mae_features
from utils.hsdp_util import set_global_mesh


HARD_CLASSES = ("dolphin", "sheep", "cactus", "giraffe")


def real_class_labels(split, max_per_group, held_out_per_group, arrays):
    labels = {"train": [], "valid": [], "held_out": []}
    scenes = {"train": [], "valid": [], "held_out": []}
    for (label, scene), paths in sorted(split.train.items()):
        count = min(len(paths), max_per_group)
        valid_count = max(1, round(count * 0.2))
        for partition, size in (("train", count - valid_count), ("valid", valid_count)):
            labels[partition].extend([label] * size)
            scenes[partition].extend([scene] * size)
    for (label, scene), paths in sorted(split.test.items()):
        size = min(len(paths), held_out_per_group)
        labels["held_out"].extend([label] * size)
        scenes["held_out"].extend([scene] * size)
    for partition in labels:
        if (len(labels[partition]) != len(arrays[f"{partition}_x"])
                or not np.array_equal(scenes[partition], arrays[f"{partition}_scene"])):
            raise ValueError(f"Real feature order differs from the dataset at {partition}.")
        labels[partition] = np.asarray(labels[partition], dtype=np.int32)
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--mae", type=Path, required=True)
    parser.add_argument("--real-features", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-per-group", type=int, default=40)
    parser.add_argument("--held-out-per-group", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory.")
    split = load_split(args.dataset, "grass")
    names = [split.classes[index] for index in range(len(split.classes))]
    with np.load(args.real_features, allow_pickle=False) as record:
        real = {key: record[key].copy() for key in record.files}
    labels = real_class_labels(split, args.max_per_group, args.held_out_per_group, real)
    args.output.mkdir(parents=True)

    set_global_mesh(jax.device_count())
    encode, _ = vae_enc_decode()
    encode = partial(jax.jit(encode.func), **encode.keywords)
    features, mae_params = load_mae_encoder(args.mae)
    feature_fn = jax.jit(lambda params, latents: normalized_mae_features(features(params, latents)))
    candidate_x = {}
    key = jax.random.PRNGKey(args.seed)
    for name in HARD_CLASSES:
        paths = sorted((args.candidates / name).glob("*.png"))
        if len(paths) < 32:
            raise ValueError(f"Expected at least 32 generated proxy images for {name}.")
        parts = []
        for start in range(0, len(paths), args.batch_size):
            batch = paths[start:start + args.batch_size]
            key, encode_key = jax.random.split(key)
            latents = encode(load_pixels(batch, 256), encode_key)
            parts.append(np.asarray(feature_fn(mae_params, latents), dtype=np.float32))
        candidate_x[name] = np.concatenate(parts)
        print(f"Encoded {name} proxies: {len(paths)}", flush=True)

    train_x = real["train_x"].astype(np.float32)
    valid_x = real["valid_x"].astype(np.float32)
    held_x = real["held_out_x"].astype(np.float32)
    rng = np.random.default_rng(args.seed)
    report = {}
    kernels, biases = [], []
    for name in HARD_CLASSES:
        label = names.index(name)
        positive = train_x[labels["train"] == label]
        negative = train_x[labels["train"] != label]
        proxy = candidate_x[name]
        cut = len(proxy) // 2
        proxy_train, proxy_valid = proxy[:cut], proxy[cut:]
        parameters = {"kernel": jnp.zeros((train_x.shape[1],), dtype=jnp.float32),
                      "bias": jnp.asarray(0.0, dtype=jnp.float32)}
        optimizer = optax.chain(optax.clip_by_global_norm(2.0),
                                optax.adamw(1e-3, weight_decay=1e-2))
        optimizer_state = optimizer.init(parameters)

        @jax.jit
        def update(params, state, x, y):
            def objective(p):
                logits = x @ p["kernel"] + p["bias"]
                return optax.sigmoid_binary_cross_entropy(logits, y).mean()
            loss, gradient = jax.value_and_grad(objective)(params)
            changes, state = optimizer.update(gradient, state, params)
            return optax.apply_updates(params, changes), state, loss

        valid_positive = valid_x[labels["valid"] == label]
        valid_other = valid_x[labels["valid"] != label]
        held_positive = held_x[labels["held_out"] == label]
        best, best_score, best_epoch = None, -1.0, None
        for epoch in range(1, 31):
            for _ in range(20):
                x = np.concatenate([
                    positive[rng.integers(len(positive), size=32)],
                    negative[rng.integers(len(negative), size=32)],
                    proxy_train[rng.integers(len(proxy_train), size=32)]])
                y = np.concatenate([np.ones(32), np.zeros(64)]).astype(np.float32)
                parameters, optimizer_state, loss = update(parameters, optimizer_state, x, y)
            values = jax.tree.map(lambda value: np.asarray(value), parameters)
            def accuracy(x, expected_positive):
                logits = x @ values["kernel"] + values["bias"]
                return float(np.mean((logits > 0) == expected_positive))
            score = (accuracy(valid_positive, True) + accuracy(valid_other, False)
                     + accuracy(proxy_valid, False)) / 3
            if score > best_score:
                best, best_score, best_epoch = values, score, epoch
        kernels.append(best["kernel"])
        biases.append(best["bias"])

        def result(x, expected_positive):
            logits = x @ best["kernel"] + best["bias"]
            return {"accuracy": float(np.mean((logits > 0) == expected_positive)),
                    "mean_logit": float(logits.mean()), "images": len(x)}
        report[name] = {"best_epoch": best_epoch, "seen_validation_score": best_score,
                        "seen_real_target": result(valid_positive, True),
                        "seen_real_other": result(valid_other, False),
                        "held_out_real_target": result(held_positive, True),
                        "generated_proxy_validation": result(proxy_valid, False)}
        print(name, report[name], flush=True)
    np.savez(args.output / "critic.npz", kernel=np.stack(kernels), bias=np.asarray(biases),
             classes=np.asarray(HARD_CLASSES))
    (args.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
