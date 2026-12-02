"""Fine-tune the latent Drifting generator on a NICO++ held-out scene split."""

import argparse
import json
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct
from flax.training import train_state
from jax.sharding import NamedSharding, PartitionSpec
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


class BalancedPairSampler:
    def __init__(self, groups, seed):
        self.groups = groups
        self.pairs = sorted(groups)
        self.rng = np.random.default_rng(seed)
        self.order = np.empty(0, dtype=np.int32)
        self.cursor = 0

    def sample(self, count, positives_per_pair):
        indices = []
        while len(indices) < count:
            if self.cursor == len(self.order):
                self.order = self.rng.permutation(len(self.pairs))
                self.cursor = 0
            take = min(count - len(indices), len(self.order) - self.cursor)
            indices.extend(self.order[self.cursor:self.cursor + take].tolist())
            self.cursor += take
        chosen = np.asarray([self.pairs[index] for index in indices], dtype=np.int32)
        paths = []
        for index in indices:
            candidates = self.groups[self.pairs[index]]
            selected = self.rng.choice(len(candidates), positives_per_pair,
                                       replace=positives_per_pair > len(candidates))
            paths.extend(candidates[item] for item in selected)
        return chosen[:, 0], chosen[:, 1], paths


def shard_params(params):
    mesh = get_global_mesh()
    return jax.tree_util.tree_map_with_path(
        lambda path, value: jax.device_put(value, NamedSharding(mesh, get_spec(str(path), value))),
        params,
    )


def load_generator(artifact: Path, num_classes: int, rng: np.random.Generator,
                   resume=False, prototype_ids=None):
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
    if resume:
        if "scene_projection" not in params or old_embeddings.shape[0] != num_classes:
            raise ValueError("Resume artifact must contain the fine-tuned class and scene embeddings.")
        # Match initialization's NumPy position before replaying pair selection.
        if prototype_ids is None:
            rng.normal(0, 0.02, (num_classes, model.cond_dim))
    else:
        if "scene_projection" in params:
            raise ValueError("--generator must point to the original ImageNet EMA artifact.")
        if prototype_ids is None:
            class_shape = (num_classes, model.cond_dim)
            class_embeddings = old_embeddings.mean(axis=0) + rng.normal(0, 0.02, class_shape).astype(np.float32)
        else:
            ids = np.asarray(prototype_ids, dtype=np.int32)
            if (len(ids) != num_classes or len(old_embeddings) != 1000
                    or np.any((ids < 0) | (ids >= 1000))):
                raise ValueError("Prototype IDs must map each NICO class to the original ImageNet table.")
            class_embeddings = old_embeddings[ids].copy()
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


def normalized_mae_features(blocks):
    return jnp.concatenate([
        block * jax.lax.rsqrt(jnp.maximum(jnp.mean(block * block, axis=-1, keepdims=True), 1e-8))
        for block in blocks
    ], axis=-1)


def load_teacher(path: Path, num_classes: int, feature_dim: int):
    with np.load(path, allow_pickle=False) as record:
        kernel = np.asarray(record["kernel"], dtype=np.float32)
        bias = np.asarray(record["bias"], dtype=np.float32)
    if kernel.shape != (feature_dim, num_classes) or bias.shape != (num_classes,):
        raise ValueError(f"Teacher shape does not match MAE features/classes: {path}")
    if not np.isfinite(kernel).all() or not np.isfinite(bias).all():
        raise ValueError(f"Non-finite teacher weights: {path}")
    return {"kernel": jnp.asarray(kernel), "bias": jnp.asarray(bias)}


def load_proxy_critic(path: Path, class_names, feature_dim: int, train_classes):
    with np.load(path, allow_pickle=False) as record:
        names = record["classes"].tolist()
        kernels = np.asarray(record["kernel"], dtype=np.float32)
        biases = np.asarray(record["bias"], dtype=np.float32)
    if (kernels.shape != (len(names), feature_dim) or biases.shape != (len(names),)
            or len(names) != len(set(names)) or not set(train_classes) <= set(names)
            or not np.isfinite(kernels).all() or not np.isfinite(biases).all()):
        raise ValueError("Proxy critic does not cover every trained class with finite weights.")
    full_kernel = np.zeros((len(class_names), feature_dim), dtype=np.float32)
    full_bias = np.zeros((len(class_names),), dtype=np.float32)
    for index, name in enumerate(class_names):
        if name in names:
            source = names.index(name)
            full_kernel[index] = kernels[source]
            full_bias[index] = biases[source]
    return {"kernel": jnp.asarray(full_kernel), "bias": jnp.asarray(full_bias)}


def make_train_step(features, per_pair, real_per_pair, temperatures, state,
                    teacher=None, kl_weight=0.0, kl_temperature=2.0,
                    original_model=None, original_params=None, prototype_ids=None,
                    identity_feature_weight=0.0, identity_kl_weight=0.0,
                    proxy_critic=None, proxy_weight=0.0):
    def single_pair(fake, real):
        losses, _ = drift_loss(fake[None], real[None], R_list=temperatures)
        return losses[0]

    def step(state, mae_params, labels, text, real_latents, noise_key):
        n_pairs = labels.shape[0]
        real = jax.lax.stop_gradient(features(mae_params, real_latents))
        labels = jnp.repeat(labels, per_pair, axis=0)
        text = jnp.repeat(text, per_pair, axis=0)
        if original_model is not None:
            original_labels = jnp.asarray(prototype_ids)[labels]
            original_latents = jax.lax.stop_gradient(original_model.apply(
                {"params": original_params}, c=original_labels,
                train=True, rngs={"noise": noise_key})["samples"])
            original_features = jax.lax.stop_gradient(features(mae_params, original_latents))
            original_vectors = normalized_mae_features(original_features)
            if teacher is not None:
                original_logits = (original_vectors @ teacher["kernel"] + teacher["bias"]) / kl_temperature
                original_probs = jax.lax.stop_gradient(jax.nn.softmax(original_logits, axis=-1))

        if teacher is not None:
            real_vectors = normalized_mae_features(real).reshape(n_pairs, real_per_pair, -1)
            real_logits = (real_vectors @ teacher["kernel"] + teacher["bias"]) / kl_temperature
            real_probs = jax.nn.softmax(real_logits, axis=-1).mean(axis=1)
            anchors = jax.nn.one_hot(labels[::per_pair], teacher["bias"].shape[0])
            targets = jax.lax.stop_gradient(0.5 * real_probs + 0.5 * (0.95 * anchors + 0.05 / anchors.shape[-1]))

        def loss_fn(params):
            fake_latents = state.apply_fn(
                {"params": params}, c=labels, scene_embedding=text, train=True,
                rngs={"noise": noise_key},
            )["samples"]
            fake = jax.checkpoint(features)(mae_params, fake_latents)
            fake_vectors = normalized_mae_features(fake)
            losses = [
                jax.vmap(single_pair)(
                    generated.reshape(n_pairs, per_pair, -1),
                    target.reshape(n_pairs, -1, target.shape[-1]),
                )
                for generated, target in zip(fake, real)
            ]
            drift = jnp.mean(jnp.stack(losses))
            if original_model is None:
                identity_feature = jnp.asarray(0.0, dtype=jnp.float32)
                identity_kl = jnp.asarray(0.0, dtype=jnp.float32)
            else:
                identity_feature = jnp.mean(jnp.square(fake_vectors - original_vectors))
                if teacher is None:
                    identity_kl = jnp.asarray(0.0, dtype=jnp.float32)
                else:
                    fake_logits = (fake_vectors @ teacher["kernel"] + teacher["bias"]) / kl_temperature
                    identity_kl = jnp.mean(jnp.sum(
                        original_probs * (jnp.log(jnp.maximum(original_probs, 1e-8))
                                          - jax.nn.log_softmax(fake_logits, axis=-1)),
                        axis=-1)) * kl_temperature ** 2
            if teacher is None:
                kl = jnp.asarray(0.0, dtype=jnp.float32)
            else:
                grouped_vectors = fake_vectors.reshape(n_pairs, per_pair, -1)
                fake_logits = (grouped_vectors @ teacher["kernel"] + teacher["bias"]) / kl_temperature
                log_probs = jax.nn.log_softmax(fake_logits, axis=-1)
                kl = jnp.mean(jnp.sum(
                    targets[:, None, :] * (jnp.log(jnp.maximum(targets[:, None, :], 1e-8)) - log_probs),
                    axis=-1,
                ))
            if proxy_critic is None:
                proxy_loss = jnp.asarray(0.0, dtype=jnp.float32)
                proxy_positive = jnp.asarray(0.0, dtype=jnp.float32)
            else:
                proxy_logits = jnp.sum(fake_vectors * proxy_critic["kernel"][labels], axis=-1)
                proxy_logits = proxy_logits + proxy_critic["bias"][labels]
                proxy_loss = jnp.mean(jax.nn.softplus(-proxy_logits))
                proxy_positive = jnp.mean(proxy_logits > 0)
            return (drift + kl_weight * kl + identity_feature_weight * identity_feature
                    + identity_kl_weight * identity_kl + proxy_weight * proxy_loss), (
                        drift, kl, identity_feature, identity_kl, proxy_loss, proxy_positive)

        (loss, (drift, kl, identity_feature, identity_kl, proxy_loss, proxy_positive)), grads = jax.value_and_grad(
            loss_fn, has_aux=True)(state.params)
        state = state.apply_gradients(grads=grads)
        ema = optax.incremental_update(state.params, state.ema_params, 1.0 - state.ema_decay)
        state = state.replace(ema_params=ema)
        return state, (loss, drift, kl, identity_feature, identity_kl, proxy_loss, proxy_positive,
                       optax.global_norm(grads),
                       jnp.linalg.norm(state.params["scene_projection"]["kernel"]))

    return jax.jit(step)


def energy_distance(real, fake):
    real = np.asarray(real, dtype=np.float64)
    fake = np.asarray(fake, dtype=np.float64)
    if not np.isfinite(real).all() or not np.isfinite(fake).all():
        raise FloatingPointError("Held-out evaluation produced non-finite MAE features.")

    def mean_dist(a, b):
        square_dist = (a ** 2).sum(axis=1)[:, None] + (b ** 2).sum(axis=1) - 2 * a @ b.T
        return np.sqrt(np.maximum(square_dist, 0.0)).mean()

    return float(max(0.0, 2 * mean_dist(real, fake) - mean_dist(real, real) - mean_dist(fake, fake)))


def mean_pairwise_distance(values):
    values = np.asarray(values, dtype=np.float64)
    square_dist = (values ** 2).sum(axis=1)[:, None] + (values ** 2).sum(axis=1) - 2 * values @ values.T
    distances = np.sqrt(np.maximum(square_dist, 0.0))
    return float(distances.sum() / (len(values) * (len(values) - 1)))


def make_evaluation_fns(model, features):
    def generate(params, labels, text, key):
        return model.apply({"params": params}, c=labels, scene_embedding=text, rngs={"noise": key})["samples"]

    def normalized_features(params, latents):
        blocks = features(params, latents)
        return jnp.concatenate([
            block / jnp.maximum(jnp.linalg.norm(block, axis=-1, keepdims=True), 1e-6)
            for block in blocks
        ], axis=-1)

    return jax.jit(generate), jax.jit(normalized_features)


def evaluate(args, split, model, params, mae_params, encode, decode, scene_embeddings,
             output_dir, generate, feature_fn):
    rng = np.random.default_rng(args.seed + 1)
    eval_key = jax.random.PRNGKey(args.seed + 1)
    image_dir = output_dir / "held_out_samples"
    image_dir.mkdir(parents=True, exist_ok=True)
    all_image_dir = output_dir / "held_out_samples_all" if args.save_eval_samples else None
    if all_image_dir is not None:
        all_image_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    thumbnails = []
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
            batch_key = jax.random.fold_in(eval_key, label * 10000 + start)
            encode_key, noise_key = jax.random.split(batch_key)
            real = encode(load_pixels(batch, model.input_size * 8), encode_key)
            fake = generate(params, labels, text, noise_key)
            real_features.append(np.asarray(feature_fn(mae_params, real)[:valid]))
            fake_features.append(np.asarray(feature_fn(mae_params, fake)[:valid]))
            decoded = None
            if all_image_dir is not None:
                decoded = np.asarray(decode(fake[:valid]), dtype=np.float32)
                for offset, pixels in enumerate(decoded):
                    rgb = np.rint(np.clip((pixels.transpose(1, 2, 0) + 1) * 127.5, 0, 255)).astype(np.uint8)
                    Image.fromarray(rgb).save(all_image_dir / f"{label:02d}_{name}_{start + offset:03d}.png")
            if start == 0:
                pixels = (decoded[0] if decoded is not None
                          else np.asarray(decode(fake[:1]), dtype=np.float32)[0]).transpose(1, 2, 0)
                if not np.isfinite(pixels).all():
                    raise FloatingPointError(f"VAE decoding failed for held-out class {name}.")
                rgb = np.rint(np.clip((pixels + 1) * 127.5, 0, 255)).astype(np.uint8)
                sample = Image.fromarray(rgb)
                sample.save(image_dir / f"{label:02d}_{name}.png")
                thumbnails.append(sample.copy())
        real_features = np.concatenate(real_features)
        fake_features = np.concatenate(fake_features)
        result = energy_distance(real_features, fake_features)
        real_diversity = mean_pairwise_distance(real_features)
        fake_diversity = mean_pairwise_distance(fake_features)
        results[name] = {
            "real_samples": count, "generated_samples": count,
            "mae_energy_distance": result,
            "mae_diversity_ratio": fake_diversity / max(real_diversity, 1e-8),
        }
        print(f"Held-out {args.held_out}/{name} n={count} MAE energy distance={result:.5f}", flush=True)
    if thumbnails:
        columns = 5
        width, height = thumbnails[0].size
        sheet = Image.new("RGB", (columns * width, ((len(thumbnails) + columns - 1) // columns) * height))
        for index, sample in enumerate(thumbnails):
            sheet.paste(sample, ((index % columns) * width, (index // columns) * height))
        sheet.save(output_dir / "held_out_grid.png")
    return results


def write_evaluation(args, split, model, params, mae_params, encode, decode,
                     scene_embeddings, output_dir, step, generate, feature_fn):
    results = evaluate(args, split, model, params, mae_params, encode, decode,
                       scene_embeddings, output_dir, generate, feature_fn)
    summary = {
        "step": step, "held_out": args.held_out, "classes": split.classes,
        "train_pairs": len(split.train), "test_pairs": len(split.test),
        "evaluated_classes": len(results),
        "mae_energy_distance_macro": float(np.mean([r["mae_energy_distance"] for r in results.values()])),
        "mae_diversity_ratio_macro": float(np.mean([r["mae_diversity_ratio"] for r in results.values()])),
        "per_class": results,
    }
    (output_dir / "evaluation.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary


def evaluate_fid(args, split, params, decode, scene_embeddings, output_dir, generate):
    image_dir = output_dir / "fid_samples"
    image_dir.mkdir(parents=True, exist_ok=True)
    scene_id = SCENES.index(args.held_out)
    total = 0
    for label, pair_scene in sorted(split.test):
        if pair_scene != scene_id:
            continue
        count = len(split.test[label, pair_scene])
        for start in range(0, count, args.fid_batch_size):
            valid = min(args.fid_batch_size, count - start)
            labels = np.full(args.fid_batch_size, label, dtype=np.int32)
            text = np.repeat(scene_embeddings[scene_id:scene_id + 1], args.fid_batch_size, axis=0)
            key = jax.random.fold_in(jax.random.PRNGKey(args.seed + 100000), label * 10000 + start)
            latents = generate(params, labels, text, key)
            pixels = np.asarray(decode(latents[:valid]), dtype=np.float32)
            if not np.isfinite(pixels).all():
                raise FloatingPointError(f"Non-finite FID images for class {label}.")
            for index, sample in enumerate(pixels):
                rgb = np.rint(np.clip((sample.transpose(1, 2, 0) + 1) * 127.5, 0, 255)).astype(np.uint8)
                Image.fromarray(rgb).save(image_dir / f"{label:02d}_{start + index:04d}.png")
            total += valid
    expected = sum(len(paths) for paths in split.test.values())
    if total != expected:
        raise RuntimeError(f"FID generated {total} images, expected {expected}.")
    manifest = args.workdir / "fid_reference.json"
    if not manifest.exists():
        paths = [str(path) for pair in sorted(split.test) for path in split.test[pair]]
        manifest.write_text(json.dumps(paths) + "\n", encoding="utf-8")
    subprocess.run([
        sys.executable, str(Path(__file__).with_name("fid_nicopp.py")),
        "--reference-manifest", str(manifest),
        "--generated-dir", str(image_dir),
        "--stats-cache", str(args.workdir / "fid_reference_stats.npz"),
        "--output", str(output_dir / "fid.json"),
    ], check=True)
    fid_result = json.loads((output_dir / "fid.json").read_text(encoding="utf-8"))
    summary_path = output_dir / "evaluation.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary.update(fid=fid_result["fid"], fid_real_count=fid_result["real_count"],
                   fid_generated_count=fid_result["generated_count"])
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"FID {args.held_out} n={total}: {fid_result['fid']:.4f}", flush=True)


def verify_kl_gradient(args, split, model, state, features, mae_params, encode,
                       scene_embeddings, teacher):
    if teacher is None:
        raise ValueError("KL gradient verification requires a teacher.")
    label, scene_id = sorted(split.train)[0]
    real = encode(load_pixels(split.train[label, scene_id][:2], model.input_size * 8),
                  jax.random.PRNGKey(args.seed + 30))
    real_blocks = features(mae_params, real)
    real_logits = (normalized_mae_features(real_blocks) @ teacher["kernel"] + teacher["bias"]) / args.kl_temperature
    real_probs = jax.nn.softmax(real_logits).mean(axis=0)
    one_hot = jax.nn.one_hot(label, len(split.classes))
    target = jax.lax.stop_gradient(0.5 * real_probs + 0.5 * (0.95 * one_hot + 0.05 / len(split.classes)))
    labels = jnp.full((2,), label, dtype=jnp.int32)
    text = jnp.repeat(scene_embeddings[scene_id:scene_id + 1], 2, axis=0)
    noise_key = jax.random.PRNGKey(args.seed + 31)

    def kl_for_projection(kernel):
        params = {**state.params, "scene_projection": {"kernel": kernel}}
        fake_latents = model.apply({"params": params}, c=labels, scene_embedding=text,
                                   train=True, rngs={"noise": noise_key})["samples"]
        fake_logits = (normalized_mae_features(features(mae_params, fake_latents)) @
                       teacher["kernel"] + teacher["bias"]) / args.kl_temperature
        return jnp.mean(jnp.sum(target * (jnp.log(target) - jax.nn.log_softmax(fake_logits)), axis=-1))

    def check(kernel):
        value, gradient = jax.value_and_grad(kl_for_projection)(kernel)
        return value, jnp.linalg.norm(gradient)

    scalar_sharding = NamedSharding(get_global_mesh(), PartitionSpec())
    kl, gradient_norm = jax.jit(check, out_shardings=(scalar_sharding, scalar_sharding))(
        state.params["scene_projection"]["kernel"])
    norm = float(gradient_norm)
    value = float(kl)
    if not np.isfinite([value, norm]).all() or value <= 0 or norm <= 1e-9:
        raise RuntimeError(f"KL gradient check failed: loss={value}, projection_grad_norm={norm}")
    print(f"KL gradient check passed: loss={value:.6f} scene_projection_grad_norm={norm:.6f}", flush=True)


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
    parser.add_argument("--balanced-pairs", action="store_true",
                        help="Cycle through every seen class-scene pair once per pass.")
    parser.add_argument("--train-classes", nargs="+",
                        help="Restrict parameter updates to these NICO classes; evaluation still covers all classes.")
    parser.add_argument("--positives-per-pair", type=int, default=4)
    parser.add_argument("--generated-per-pair", type=int, default=4)
    parser.add_argument("--eval-samples-per-class", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--eval-classes", type=int, help="Limit the number of held-out classes for a smoke run.")
    parser.add_argument("--save-eval-samples", action="store_true",
                        help="Save every fixed-seed held-out sample for CLIP category evaluation.")
    parser.add_argument("--checkpoint-every", type=int, default=0,
                        help="Save and evaluate EMA weights every N steps; 0 disables intermediate snapshots.")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--teacher", type=Path, help="Frozen MAE feature classifier weights (.npz).")
    parser.add_argument("--prototypes", type=Path,
                        help="NICO-to-ImageNet prototype JSON for category-preserving initialization.")
    parser.add_argument("--resume-ema", type=Path, help="Continue from a fine-tuned EMA artifact; optimizer state restarts.")
    parser.add_argument("--kl-weight", type=float, default=0.0)
    parser.add_argument("--kl-temperature", type=float, default=2.0)
    parser.add_argument("--identity-feature-weight", type=float, default=0.0,
                        help="Match each generated MAE feature to the frozen original with the same noise.")
    parser.add_argument("--identity-kl-weight", type=float, default=0.0,
                        help="Distill each frozen-original teacher distribution into the generated image.")
    parser.add_argument("--proxy-critic", type=Path,
                        help="Frozen MAE classifier of real NICO concepts versus generated proxies.")
    parser.add_argument("--proxy-weight", type=float, default=0.0)
    parser.add_argument("--fid", action="store_true", help="Generate all held-out images and score FID at checkpoints.")
    parser.add_argument("--fid-batch-size", type=int, default=8)
    parser.add_argument("--verify-kl-gradient", action="store_true")
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-missing-images", action="store_true", help="Use available files for a partial run.")
    parser.add_argument("--check-data", action="store_true", help="Inspect splits and embeddings without loading models.")
    args = parser.parse_args()
    if args.workdir is None and not args.check_data:
        parser.error("--workdir is required for training.")
    counts = (args.steps, args.pairs_per_step, args.positives_per_pair, args.eval_samples_per_class, args.eval_batch_size)
    if min((*counts, args.fid_batch_size)) < 1 or args.generated_per_pair < 2 or args.checkpoint_every < 0 or (args.eval_classes is not None and args.eval_classes < 1):
        parser.error("Counts must be positive and --generated-per-pair must be at least 2.")
    if not np.isfinite(args.lr) or args.lr <= 0 or not 0 <= args.ema_decay < 1:
        parser.error("--lr must be positive and --ema-decay must be in [0, 1).")
    if not np.isfinite(args.kl_weight) or args.kl_weight < 0 or not np.isfinite(args.kl_temperature) or args.kl_temperature <= 0:
        parser.error("KL weight must be nonnegative and temperature must be positive.")
    if args.kl_weight > 0 and args.teacher is None:
        parser.error("--teacher is required when --kl-weight is positive.")
    if (not np.isfinite(args.identity_feature_weight) or args.identity_feature_weight < 0
            or not np.isfinite(args.identity_kl_weight) or args.identity_kl_weight < 0):
        parser.error("Identity weights must be finite and nonnegative.")
    if args.identity_kl_weight > 0 and args.teacher is None:
        parser.error("--identity-kl-weight requires --teacher.")
    if ((args.identity_feature_weight > 0 or args.identity_kl_weight > 0)
            and (args.resume_ema or args.prototypes is None)):
        parser.error("Original-image consistency requires a new run with --prototypes.")
    if (not np.isfinite(args.proxy_weight) or args.proxy_weight < 0
            or (args.proxy_weight > 0 and (args.proxy_critic is None or args.train_classes is None))):
        parser.error("Proxy loss requires finite nonnegative weight, critic, and --train-classes.")
    if args.fid and not args.checkpoint_every:
        parser.error("--fid requires --checkpoint-every.")
    return args


def main():
    args = parse_args()
    split = load_split(args.dataset, args.held_out)
    if args.train_classes is not None:
        names = [split.classes[index] for index in range(len(split.classes))]
        if len(args.train_classes) != len(set(args.train_classes)) or not set(args.train_classes) <= set(names):
            raise ValueError("--train-classes must list unique NICO class names.")
        labels = {index for index, name in split.classes.items() if name in args.train_classes}
        split.train = {pair: paths for pair, paths in split.train.items() if pair[0] in labels}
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
    if args.workdir.exists() and any(args.workdir.iterdir()) and not args.resume_ema:
        raise SystemExit(f"Choose an empty run directory: {args.workdir}")
    if args.resume_ema and ((args.workdir / "prototype_initialization.json").is_file() != bool(args.prototypes)):
        raise SystemExit("Resume must use the same prototype initialization mode as the original run.")
    schedule_path = args.workdir / "pair_schedule.json"
    if args.resume_ema and args.balanced_pairs and not schedule_path.is_file():
        raise SystemExit("Cannot resume balanced sampling without its original schedule metadata.")
    if args.resume_ema and schedule_path.is_file():
        saved = json.loads(schedule_path.read_text(encoding="utf-8"))
        if saved != {"balanced_pairs": args.balanced_pairs, "pairs_per_step": args.pairs_per_step}:
            raise SystemExit("Resume pair schedule differs from the original run.")
    start_step = 0
    if args.resume_ema:
        start_step = int(read_metadata(args.resume_ema)["step"])
        log_path = args.workdir / "training.jsonl"
        if not log_path.is_file() or not (args.workdir / "checkpoints" / f"step_{start_step:04d}").is_dir():
            raise SystemExit("Resume requires the existing run directory and matching checkpoint.")
        last_record = json.loads(log_path.read_text(encoding="utf-8").splitlines()[-1])
        if last_record["step"] != start_step or args.steps <= start_step:
            raise SystemExit("Resume step must match the training log and precede --steps.")
    args.workdir.mkdir(parents=True, exist_ok=True)
    filter_path = args.workdir / "train_class_filter.json"
    filter_record = {"train_classes": sorted(args.train_classes) if args.train_classes else None}
    if args.resume_ema:
        if not filter_path.is_file() or json.loads(filter_path.read_text(encoding="utf-8")) != filter_record:
            raise ValueError("Resume class filter differs from the original run.")
    else:
        filter_path.write_text(json.dumps(filter_record, indent=2) + "\n", encoding="utf-8")
    if not args.resume_ema:
        schedule_path.write_text(json.dumps({"balanced_pairs": args.balanced_pairs,
                                             "pairs_per_step": args.pairs_per_step}) + "\n", encoding="utf-8")
    prototype_ids = None
    if args.prototypes:
        prototype_map = json.loads(args.prototypes.read_text(encoding="utf-8"))
        names = [split.classes[index] for index in range(len(split.classes))]
        if set(prototype_map) != set(names):
            raise ValueError("Prototype map does not match the 20 NICO++ classes.")
        prototype_ids = [int(prototype_map[name][0]["imagenet_id"]) for name in names]
        record_path = args.workdir / "prototype_initialization.json"
        record = {"classes": names, "imagenet_ids": prototype_ids,
                  "source": str(args.prototypes.resolve())}
        if args.resume_ema:
            if json.loads(record_path.read_text(encoding="utf-8")) != record:
                raise ValueError("Resume prototype initialization differs from the original run.")
        else:
            record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    set_global_mesh(jax.device_count())

    from dataset.vae import vae_enc_decode

    encode, decode = vae_enc_decode(model_path=args.vae_path)
    encode = partial(jax.jit(encode.func), **encode.keywords)
    decode = partial(jax.jit(decode.func), **decode.keywords)
    rng = np.random.default_rng(args.seed)
    balanced_sampler = BalancedPairSampler(split.train, args.seed + 17) if args.balanced_pairs else None
    key = jax.random.PRNGKey(args.seed)
    print(f"Loading generator and frozen MAE on {jax.devices()}", flush=True)
    model, config, params = load_generator(args.resume_ema or args.generator,
                                           len(split.classes), rng, resume=bool(args.resume_ema),
                                           prototype_ids=prototype_ids)
    features, mae_params = load_mae_encoder(args.mae)
    teacher = load_teacher(args.teacher, len(split.classes), sum((640, 1280, 2560, 5120))) if args.teacher else None
    proxy_critic = None
    if args.proxy_weight > 0:
        proxy_critic = load_proxy_critic(args.proxy_critic,
                                        [split.classes[index] for index in range(len(split.classes))],
                                        sum((640, 1280, 2560, 5120)), args.train_classes)
    original_model = original_params = None
    if args.identity_feature_weight > 0 or args.identity_kl_weight > 0:
        original_config = dict(read_metadata(args.generator)["model_config"])
        if original_config["num_classes"] != 1000:
            raise ValueError("Identity reference must be the original 1000-class generator.")
        original_model = DitGen(**original_config)
        original_params = load_jax_ema_params(args.generator)
        original_params = shard_params(original_params.get("params", original_params))
    optimizer = optax.chain(optax.clip_by_global_norm(2.0), optax.adamw(args.lr, b2=0.95, weight_decay=0.01))
    state = GeneratorState.create(
        apply_fn=model.apply, params=params, tx=optimizer,
        ema_params=params, ema_decay=args.ema_decay,
    ).replace(step=jnp.asarray(start_step, dtype=jnp.int32))
    del params
    temperatures = (0.02, 0.05, 0.2)
    train_step = make_train_step(features, args.generated_per_pair, args.positives_per_pair,
                                 temperatures, state, teacher, args.kl_weight, args.kl_temperature,
                                 original_model, original_params, prototype_ids,
                                 args.identity_feature_weight, args.identity_kl_weight,
                                 proxy_critic, args.proxy_weight)
    generate, feature_fn = make_evaluation_fns(model, features)

    if args.verify_kl_gradient:
        verify_kl_gradient(args, split, model, state, features, mae_params, encode,
                           scene_embeddings, teacher)
        return

    if args.resume_ema:
        for _ in range(start_step):
            if balanced_sampler is not None:
                balanced_sampler.sample(args.pairs_per_step, args.positives_per_pair)
            else:
                sample_pairs(split.train, args.pairs_per_step, args.positives_per_pair, rng)
            key, _, _ = jax.random.split(key, 3)
        print(f"Resuming after step {start_step} from EMA; AdamW moments restart from zero.", flush=True)

    if args.checkpoint_every and not args.resume_ema:
        baseline_dir = args.workdir / "checkpoints" / "step_0000"
        baseline_dir.mkdir(parents=True)
        write_evaluation(args, split, model, state.ema_params, mae_params, encode,
                         decode, scene_embeddings, baseline_dir, 0, generate, feature_fn)

    print("Training generator with grouped real and generated samples", flush=True)
    with (args.workdir / "training.jsonl").open("a" if args.resume_ema else "w", encoding="utf-8") as log:
        for step in range(start_step + 1, args.steps + 1):
            labels, scene_ids, paths = (
                balanced_sampler.sample(args.pairs_per_step, args.positives_per_pair)
                if balanced_sampler is not None else
                sample_pairs(split.train, args.pairs_per_step, args.positives_per_pair, rng))
            key, encode_key, noise_key = jax.random.split(key, 3)
            real = encode(load_pixels(paths, model.input_size * 8), encode_key)
            state, metrics = train_step(state, mae_params, labels, scene_embeddings[scene_ids], real, noise_key)
            loss, drift, kl, identity_feature, identity_kl, proxy_loss, proxy_positive, grad_norm, projection_norm = (
                float(value) for value in metrics)
            if not np.isfinite([loss, drift, kl, identity_feature, identity_kl, proxy_loss, proxy_positive,
                                grad_norm, projection_norm]).all():
                raise FloatingPointError(f"Non-finite training metrics at step {step}: {metrics}")
            log.write(json.dumps(dict(step=step, loss=loss, drift_loss=drift, kl_loss=kl,
                                      identity_feature_loss=identity_feature,
                                      identity_kl_loss=identity_kl,
                                      proxy_loss=proxy_loss, proxy_positive_rate=proxy_positive,
                                      grad_norm=grad_norm, scene_projection_norm=projection_norm)) + "\n")
            log.flush()
            print(f"step={step} loss={loss:.6f} drift={drift:.6f} kl={kl:.6f} "
                  f"identity_feature={identity_feature:.6f} identity_kl={identity_kl:.6f} "
                  f"proxy_loss={proxy_loss:.6f} proxy_positive={proxy_positive:.4f} "
                  f"grad_norm={grad_norm:.6f} scene_projection_norm={projection_norm:.6f}", flush=True)
            if args.checkpoint_every and step % args.checkpoint_every == 0:
                snapshot_dir = args.workdir / "checkpoints" / f"step_{step:04d}"
                save_params_ema_artifact(state, workdir=str(snapshot_dir), kind="gen", model_config=config)
                write_evaluation(args, split, model, state.ema_params, mae_params, encode,
                                 decode, scene_embeddings, snapshot_dir, step, generate, feature_fn)
                if args.fid:
                    evaluate_fid(args, split, state.ema_params, decode, scene_embeddings,
                                 snapshot_dir, generate)

    save_params_ema_artifact(state, workdir=str(args.workdir), kind="gen", model_config=config)
    ema = state.ema_params
    del state, train_step
    if args.checkpoint_every and args.steps % args.checkpoint_every == 0:
        final_snapshot = args.workdir / "checkpoints" / f"step_{args.steps:04d}"
        shutil.copy2(final_snapshot / "evaluation.json", args.workdir / "evaluation.json")
        shutil.copy2(final_snapshot / "held_out_grid.png", args.workdir / "held_out_grid.png")
        shutil.copytree(final_snapshot / "held_out_samples", args.workdir / "held_out_samples")
        if args.fid:
            shutil.copy2(final_snapshot / "fid.json", args.workdir / "fid.json")
    else:
        write_evaluation(args, split, model, ema, mae_params, encode, decode,
                         scene_embeddings, args.workdir, args.steps, generate, feature_fn)
    print(f"Saved generator and held-out evaluation to {args.workdir}", flush=True)


if __name__ == "__main__":
    main()
