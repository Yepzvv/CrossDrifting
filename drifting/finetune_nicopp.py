"""Fine-tune the latent Drifting generator on a NICO++ held-out scene split."""

import argparse
import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct
from flax.training import train_state
from jax.sharding import NamedSharding
from PIL import Image

from dataset.nicopp import SCENES, TEXT_DIM, load_pixels, load_scene_embeddings, load_split, sample_pairs
from drift_loss import drift_loss
from models.generator import DitGen
from models.hf import load_jax_ema_params, read_metadata
from models.mae_model import _mae_from_metadata
from utils.ckpt_util import save_params_ema_artifact
from utils.hsdp_util import get_global_mesh, get_spec, set_global_mesh


ROOT = Path(__file__).resolve().parent.parent
LAYER_NAMES = tuple(f"layer{i}_mean" for i in range(1, 5))


class GeneratorState(train_state.TrainState):
    ema_params: dict
    ema_decay: float = struct.field(pytree_node=False)


def shard_params(params):
    mesh = get_global_mesh()
    return jax.tree_util.tree_map_with_path(
        lambda path, value: jax.device_put(value, NamedSharding(mesh, get_spec(str(path), value))),
        params,
    )


def load_generator(artifact: Path, num_classes: int, rng: np.random.Generator):
    config = dict(read_metadata(artifact)["model_config"])
    config.update(num_classes=num_classes, scene_text_dim=TEXT_DIM, use_remat=True)
    model = DitGen(**config)
    if model.in_channels != 4 or model.out_channels != 4:
        raise ValueError("NICO++ fine-tuning expects a 4-channel latent generator.")

    params = load_jax_ema_params(artifact)
    params = params.get("params", params)
    old_embeddings = np.asarray(params["Embed_0"]["embedding"], dtype=np.float32)
    if old_embeddings.ndim != 2 or old_embeddings.shape[1] != model.cond_dim:
        raise ValueError("Generator checkpoint has an incompatible class embedding table.")
    if "scene_projection" in params:
        raise ValueError("--generator must point to the original ImageNet EMA artifact.")
    class_shape = (num_classes, model.cond_dim)
    # NICO++ manifest IDs are independent of ImageNet class IDs.
    class_embeddings = old_embeddings.mean(axis=0) + rng.normal(0, 0.02, class_shape).astype(np.float32)
    params["Embed_0"] = {"embedding": class_embeddings}
    params["scene_projection"] = {"kernel": np.zeros((TEXT_DIM, model.cond_dim), dtype=np.float32)}
    expected = jax.eval_shape(
        lambda key: model.init({"params": key, "noise": key}, **model.dummy_input())["params"],
        jax.random.PRNGKey(0),
    )
    if (
        jax.tree.structure(params) != jax.tree.structure(expected)
        or any(x.shape != y.shape for x, y in zip(jax.tree.leaves(params), jax.tree.leaves(expected)))
    ):
        raise ValueError(f"Generator parameter shapes do not match artifact metadata: {artifact}")
    return model, config, shard_params(params)


def load_mae_encoder(artifact: Path):
    model = _mae_from_metadata(read_metadata(artifact))
    if model.in_channels != 4:
        raise ValueError("NICO++ fine-tuning expects a latent MAE checkpoint.")
    params = load_jax_ema_params(artifact)
    params = params.get("params", params)
    encoder_params = shard_params({"encoder": params["encoder"]})

    def features(params, latents):
        values = model.apply(
            {"params": params}, latents, method=model.get_activations,
            patch_mean_size=(), patch_std_size=(), use_std=False, every_k_block=0,
        )
        return tuple(values[name][:, 0, :].astype(jnp.float32) for name in LAYER_NAMES)

    return features, encoder_params


def make_train_step(features, per_pair, temperatures, state):
    def single_pair(fake, real):
        losses, _ = drift_loss(fake[None], real[None], R_list=temperatures)
        return losses[0]

    def step(state, mae_params, labels, text, real_latents, noise_key):
        n_pairs = labels.shape[0]
        real = jax.lax.stop_gradient(features(mae_params, real_latents))
        labels = jnp.repeat(labels, per_pair, axis=0)
        text = jnp.repeat(text, per_pair, axis=0)

        def loss_fn(params):
            fake_latents = state.apply_fn(
                {"params": params}, c=labels, scene_embedding=text, train=True,
                rngs={"noise": noise_key},
            )["samples"]
            fake = jax.checkpoint(features)(mae_params, fake_latents)
            losses = [
                jax.vmap(single_pair)(
                    generated.reshape(n_pairs, per_pair, -1),
                    target.reshape(n_pairs, -1, target.shape[-1]),
                )
                for generated, target in zip(fake, real)
            ]
            return jnp.mean(jnp.stack(losses))

        loss, grads = jax.value_and_grad(loss_fn)(state.params)
        state = state.apply_gradients(grads=grads)
        ema = optax.incremental_update(state.params, state.ema_params, 1.0 - state.ema_decay)
        state = state.replace(ema_params=ema)
        return state, (loss, optax.global_norm(grads), jnp.linalg.norm(state.params["scene_projection"]["kernel"]))

    shardings = jax.tree.map(lambda value: value.sharding, state)
    return jax.jit(step, out_shardings=(shardings, None))


def energy_distance(real, fake):
    real = np.asarray(real, dtype=np.float64)
    fake = np.asarray(fake, dtype=np.float64)
    if not np.isfinite(real).all() or not np.isfinite(fake).all():
        raise FloatingPointError("Held-out evaluation produced non-finite MAE features.")

    def mean_dist(a, b):
        square_dist = (a ** 2).sum(axis=1)[:, None] + (b ** 2).sum(axis=1) - 2 * a @ b.T
        return np.sqrt(np.maximum(square_dist, 0.0)).mean()

    return float(max(0.0, 2 * mean_dist(real, fake) - mean_dist(real, real) - mean_dist(fake, fake)))


def evaluate(args, split, model, params, mae_params, features, encode, decode, scene_embeddings):
    def generate(params, labels, text, key):
        return model.apply({"params": params}, c=labels, scene_embedding=text, rngs={"noise": key})["samples"]

    def normalized_features(params, latents):
        blocks = features(params, latents)
        return jnp.concatenate([
            block / jnp.maximum(jnp.linalg.norm(block, axis=-1, keepdims=True), 1e-6)
            for block in blocks
        ], axis=-1)

    generate = jax.jit(generate)
    feature_fn = jax.jit(normalized_features)
    rng = np.random.default_rng(args.seed + 1)
    key = jax.random.PRNGKey(args.seed + 1)
    image_dir = args.workdir / "held_out_samples"
    image_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    pairs = sorted(split.test)
    if args.eval_classes is not None:
        pairs = pairs[:args.eval_classes]

    for label, scene_id in pairs:
        paths = split.test[label, scene_id]
        count = min(args.eval_samples_per_class, len(paths))
        paths = [paths[index] for index in rng.choice(len(paths), count, replace=False)]
        real_features, fake_features = [], []
        batch_size = args.eval_batch_size
        labels = np.full(batch_size, label, dtype=np.int32)
        text = np.repeat(scene_embeddings[scene_id:scene_id + 1], batch_size, axis=0)
        name = split.classes[label]
        for start in range(0, count, batch_size):
            batch = paths[start:start + batch_size]
            valid = len(batch)
            batch = batch + [batch[-1]] * (batch_size - valid)
            key, encode_key, noise_key = jax.random.split(key, 3)
            real = encode(load_pixels(batch, model.input_size * 8), encode_key)
            fake = generate(params, labels, text, noise_key)
            real_features.append(np.asarray(feature_fn(mae_params, real)[:valid]))
            fake_features.append(np.asarray(feature_fn(mae_params, fake)[:valid]))
            if start == 0:
                pixels = np.asarray(decode(fake[:1]), dtype=np.float32)[0].transpose(1, 2, 0)
                if not np.isfinite(pixels).all():
                    raise FloatingPointError(f"VAE decoding failed for held-out class {name}.")
                rgb = np.rint(np.clip((pixels + 1) * 127.5, 0, 255)).astype(np.uint8)
                Image.fromarray(rgb).save(image_dir / f"{label:02d}_{name}.png")
        result = energy_distance(np.concatenate(real_features), np.concatenate(fake_features))
        results[name] = {"real_samples": count, "generated_samples": count, "mae_energy_distance": result}
        print(f"Held-out {args.held_out}/{name} n={count} MAE energy distance={result:.5f}", flush=True)
    return results


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--held-out", required=True, choices=SCENES)
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset" / "NICOpp")
    parser.add_argument("--embeddings", type=Path, default=ROOT / "text_embedding" / "scene_embeddings")
    parser.add_argument("--generator", type=Path, default=ROOT / "model_param" / "gen")
    parser.add_argument("--mae", type=Path, default=ROOT / "model_param" / "mae")
    parser.add_argument("--vae-path", default="pcuenq/sd-vae-ft-mse-flax")
    parser.add_argument("--workdir", type=Path)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--pairs-per-step", type=int, default=2)
    parser.add_argument("--positives-per-pair", type=int, default=4)
    parser.add_argument("--generated-per-pair", type=int, default=4)
    parser.add_argument("--eval-samples-per-class", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--eval-classes", type=int, help="Limit the number of held-out classes for a smoke run.")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-missing-images", action="store_true", help="Use available files for a partial run.")
    parser.add_argument("--check-data", action="store_true", help="Inspect splits and embeddings without loading models.")
    args = parser.parse_args()
    if args.workdir is None and not args.check_data:
        parser.error("--workdir is required for training.")
    counts = (args.steps, args.pairs_per_step, args.positives_per_pair, args.eval_samples_per_class, args.eval_batch_size)
    if min(counts) < 1 or args.generated_per_pair < 2 or (args.eval_classes is not None and args.eval_classes < 1):
        parser.error("Counts must be positive and --generated-per-pair must be at least 2.")
    if not np.isfinite(args.lr) or args.lr <= 0 or not 0 <= args.ema_decay < 1:
        parser.error("--lr must be positive and --ema-decay must be in [0, 1).")
    return args


def main():
    args = parse_args()
    split = load_split(args.dataset, args.held_out)
    scene_embeddings = load_scene_embeddings(args.embeddings)
    for scene in SCENES:
        partition = "held-out test" if scene == args.held_out else "train"
        print(f"{scene:7s} {partition:13s} available={split.available[scene]} missing={split.missing[scene]}", flush=True)
    print(f"classes={len(split.classes)} train_pairs={len(split.train)} test_pairs={len(split.test)}", flush=True)
    if not args.allow_missing_images and (any(split.missing.values()) or not all(split.available.values())):
        raise SystemExit("NICO++ images are missing. Use --allow-missing-images to test with the available subset.")
    if not split.train or not split.test:
        raise SystemExit("Both the training scenes and the held-out test scene need local images.")
    if args.check_data:
        return
    if jax.process_count() != 1:
        raise SystemExit("Run NICO++ fine-tuning from one JAX process with all local devices visible.")
    if args.workdir.exists() and any(args.workdir.iterdir()):
        raise SystemExit(f"Choose an empty run directory: {args.workdir}")
    args.workdir.mkdir(parents=True, exist_ok=True)
    set_global_mesh(jax.device_count())

    from dataset.vae import vae_enc_decode

    encode, decode = vae_enc_decode(model_path=args.vae_path)
    encode = partial(jax.jit(encode.func), **encode.keywords)
    decode = partial(jax.jit(decode.func), **decode.keywords)
    rng = np.random.default_rng(args.seed)
    key = jax.random.PRNGKey(args.seed)
    print(f"Loading generator and frozen MAE on {jax.devices()}", flush=True)
    model, config, params = load_generator(args.generator, len(split.classes), rng)
    features, mae_params = load_mae_encoder(args.mae)
    optimizer = optax.chain(optax.clip_by_global_norm(2.0), optax.adamw(args.lr, b2=0.95, weight_decay=0.01))
    state = GeneratorState.create(
        apply_fn=model.apply, params=params, tx=optimizer,
        ema_params=params, ema_decay=args.ema_decay,
    ).replace(step=jnp.asarray(0, dtype=jnp.int32))
    del params
    temperatures = (0.02, 0.05, 0.2)
    train_step = make_train_step(features, args.generated_per_pair, temperatures, state)

    print("Training generator with grouped real and generated samples", flush=True)
    with (args.workdir / "training.jsonl").open("w", encoding="utf-8") as log:
        for step in range(1, args.steps + 1):
            labels, scene_ids, paths = sample_pairs(split.train, args.pairs_per_step, args.positives_per_pair, rng)
            key, encode_key, noise_key = jax.random.split(key, 3)
            real = encode(load_pixels(paths, model.input_size * 8), encode_key)
            state, metrics = train_step(state, mae_params, labels, scene_embeddings[scene_ids], real, noise_key)
            loss, grad_norm, projection_norm = (float(value) for value in metrics)
            if not np.isfinite([loss, grad_norm, projection_norm]).all():
                raise FloatingPointError(f"Non-finite training metrics at step {step}: {metrics}")
            log.write(json.dumps(dict(step=step, loss=loss, grad_norm=grad_norm, scene_projection_norm=projection_norm)) + "\n")
            log.flush()
            print(f"step={step} loss={loss:.6f} grad_norm={grad_norm:.6f} scene_projection_norm={projection_norm:.6f}", flush=True)

    save_params_ema_artifact(state, workdir=str(args.workdir), kind="gen", model_config=config)
    ema = state.ema_params
    del state, train_step
    results = evaluate(args, split, model, ema, mae_params, features, encode, decode, scene_embeddings)
    summary = {
        "held_out": args.held_out, "classes": split.classes, "available": split.available, "missing": split.missing,
        "train_pairs": len(split.train), "test_pairs": len(split.test), "evaluated_classes": len(results),
        "mae_energy_distance_macro": float(np.mean([result["mae_energy_distance"] for result in results.values()])),
        "per_class": results,
    }
    (args.workdir / "evaluation.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved generator and held-out evaluation to {args.workdir}", flush=True)


if __name__ == "__main__":
    main()
