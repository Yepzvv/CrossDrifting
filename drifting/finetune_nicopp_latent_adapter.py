"""Train a scene-conditioned latent residual while the original generator stays frozen."""

import argparse
import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn, serialization, struct
from flax.training import train_state
from PIL import Image

from dataset.nicopp import SCENES, load_pixels, load_scene_embeddings, load_split, sample_pairs
from dataset.vae import vae_enc_decode
from drift_loss import drift_loss
from finetune_nicopp import load_mae_encoder, load_teacher, normalized_mae_features, shard_params
from models.generator import DitGen
from models.hf import load_jax_ema_params, read_metadata
from utils.hsdp_util import set_global_mesh


class ResidualAdapter(nn.Module):
    max_ratio: float
    channels: int = 64

    @nn.compact
    def __call__(self, base, scene_text):
        base = base.astype(jnp.float32)
        style = nn.silu(nn.Dense(self.channels)(scene_text))
        hidden = nn.Conv(self.channels, (3, 3), padding="SAME")(base)
        for _ in range(2):
            scale, shift = jnp.split(nn.Dense(2 * self.channels)(style), 2, axis=-1)
            hidden = nn.silu(nn.Conv(self.channels, (3, 3), padding="SAME")(hidden))
            hidden = hidden * (1 + scale[:, None, None, :]) + shift[:, None, None, :]
        residual = nn.Conv(base.shape[-1], (3, 3), padding="SAME",
                           kernel_init=nn.initializers.zeros,
                           bias_init=nn.initializers.zeros)(hidden)
        base_rms = jnp.sqrt(jnp.mean(jnp.square(base), axis=(1, 2, 3), keepdims=True))
        residual_rms = jnp.sqrt(jnp.mean(jnp.square(residual), axis=(1, 2, 3), keepdims=True) + 1e-8)
        ratio = residual_rms / jnp.maximum(base_rms, 1e-6)
        bounded = residual * jnp.minimum(1.0, self.max_ratio / jnp.maximum(ratio, 1e-8))
        return base + bounded, jnp.mean(jnp.minimum(ratio, self.max_ratio))


class AdapterState(train_state.TrainState):
    ema_params: dict
    ema_decay: float = struct.field(pytree_node=False)


def load_generator(artifact):
    config = dict(read_metadata(artifact)["model_config"])
    if config["num_classes"] != 1000:
        raise ValueError("Expected the original 1000-class ImageNet generator.")
    model = DitGen(**config)
    source = load_jax_ema_params(artifact)
    params = source.get("params", source)
    return model, shard_params(params)


def make_train_step(generator, frozen_params, adapter_model, features, mae_params,
                    prototype_ids, scene_text, fake_per_pair, real_per_pair,
                    teacher, kl_weight, temperature):
    def pair_loss(fake, real):
        return drift_loss(fake[None], real[None], R_list=(0.02, 0.05, 0.2))[0][0]

    @jax.jit
    def step(state, labels, scene_ids, real_latents, noise_key):
        pair_count = labels.shape[0]
        real = jax.lax.stop_gradient(features(mae_params, real_latents))
        source_labels = jnp.repeat(prototype_ids[labels], fake_per_pair)
        texts = jnp.repeat(scene_text[scene_ids], fake_per_pair, axis=0)
        base = jax.lax.stop_gradient(generator.apply(
            {"params": frozen_params}, c=source_labels,
            rngs={"noise": noise_key})["samples"])
        if teacher is not None:
            vectors = normalized_mae_features(real).reshape(pair_count, real_per_pair, -1)
            logits = (vectors @ teacher["kernel"] + teacher["bias"]) / temperature
            real_probs = jax.nn.softmax(logits, axis=-1).mean(axis=1)
            one_hot = jax.nn.one_hot(labels, teacher["bias"].shape[0])
            targets = jax.lax.stop_gradient(0.5 * real_probs + 0.5 * (0.95 * one_hot + 0.05 / one_hot.shape[-1]))

        def loss_fn(params):
            generated, ratio = adapter_model.apply({"params": params}, base, texts)
            fake = jax.checkpoint(features)(mae_params, generated)
            losses = [jax.vmap(pair_loss)(
                a.reshape(pair_count, fake_per_pair, -1),
                b.reshape(pair_count, real_per_pair, -1)) for a, b in zip(fake, real)]
            drift = jnp.mean(jnp.stack(losses))
            if teacher is None:
                kl = jnp.asarray(0.0, dtype=jnp.float32)
                class_top1 = jnp.asarray(0.0, dtype=jnp.float32)
            else:
                vectors = normalized_mae_features(fake)
                logits = (vectors @ teacher["kernel"] + teacher["bias"]) / temperature
                log_probs = jax.nn.log_softmax(logits, axis=-1)
                repeated = jnp.repeat(targets, fake_per_pair, axis=0)
                kl = jnp.mean(jnp.sum(repeated * (
                    jnp.log(jnp.maximum(repeated, 1e-8)) - log_probs), axis=-1)) * temperature ** 2
                class_top1 = jnp.mean(jnp.argmax(logits, axis=-1) == jnp.repeat(labels, fake_per_pair))
            return drift + kl_weight * kl, (drift, kl, class_top1, ratio)

        (loss, (drift, kl, class_top1, ratio)), grads = jax.value_and_grad(
            loss_fn, has_aux=True)(state.params)
        state = state.apply_gradients(grads=grads)
        ema = optax.incremental_update(state.params, state.ema_params, 1.0 - state.ema_decay)
        state = state.replace(ema_params=ema)
        return state, (loss, drift, kl, class_top1, ratio, optax.global_norm(grads))

    return step


def save_checkpoint(directory, state, args, names, prototype_ids):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "adapter_ema.msgpack").write_bytes(
        serialization.to_bytes(jax.device_get(state.ema_params)))
    metadata = {"step": int(state.step), "source_generator": str(args.generator.resolve()),
                "original_classes": 1000, "nico_classes": names,
                "prototype_ids": prototype_ids.tolist(),
                "adapter_type": "bounded_scene_latent_residual",
                "max_latent_residual_ratio": args.max_residual_ratio,
                "scene_preprocessing": "center_seen_scenes",
                "class_kl_weight": args.class_kl_weight,
                "teacher": str(args.teacher.resolve()) if args.teacher else None,
                "frozen_parameters": ["original generator", "MAE", "teacher"]}
    (directory / "adapter_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def sample_grid(directory, generator, frozen_params, adapter_model, adapter_params,
                decode, scene_text, prototype_ids, names, seed, held_out, repeats):
    directory.mkdir(parents=True, exist_ok=True)

    @jax.jit
    def generate(labels, texts, key):
        base = generator.apply({"params": frozen_params}, c=labels,
                               rngs={"noise": key})["samples"]
        return adapter_model.apply({"params": adapter_params}, base, texts)[0]

    for scene_id, scene in enumerate(SCENES):
        grid = Image.new("RGB", (5 * 256, 4 * 256))
        for repeat in range(repeats if scene == held_out else 1):
            for start in range(0, len(names), 4):
                classes = np.arange(start, min(start + 4, len(names)))
                labels = prototype_ids[classes]
                texts = np.repeat(scene_text[scene_id:scene_id + 1], len(classes), axis=0)
                key = jax.random.fold_in(jax.random.PRNGKey(seed + scene_id), repeat * 100 + start)
                pixels = np.asarray(decode(generate(labels, texts, key))).transpose(0, 2, 3, 1)
                for offset, sample in enumerate(pixels):
                    label = start + offset
                    image = Image.fromarray(np.rint(np.clip((sample + 1) * 127.5, 0, 255)).astype(np.uint8))
                    image.save(directory / f"{scene}_{label:02d}_{names[label]}_{repeat:03d}.png")
                    if repeat == 0:
                        grid.paste(image, ((label % 5) * 256, (label // 5) * 256))
        grid.save(directory / f"{scene}_grid.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--mae", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--prototypes", type=Path, required=True)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--held-out", choices=SCENES, default="grass")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--pairs-per-step", type=int, default=2)
    parser.add_argument("--real-per-pair", type=int, default=8)
    parser.add_argument("--fake-per-pair", type=int, default=8)
    parser.add_argument("--class-eval-samples", type=int, default=8)
    parser.add_argument("--max-residual-ratio", type=float, default=0.3)
    parser.add_argument("--class-kl-weight", type=float, default=0.5)
    parser.add_argument("--class-temperature", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-samples", action="store_true")
    args = parser.parse_args()
    if args.workdir.exists():
        parser.error(f"Choose a new output directory: {args.workdir}")
    if (min(args.steps, args.checkpoint_every, args.pairs_per_step,
            args.real_per_pair, args.fake_per_pair, args.class_eval_samples) < 1
            or not 0 < args.max_residual_ratio <= 1
            or args.class_kl_weight < 0 or args.class_temperature <= 0
            or (args.class_kl_weight > 0 and args.teacher is None)):
        parser.error("Invalid counts, residual ratio, or class KL configuration.")
    args.workdir.mkdir(parents=True)
    split = load_split(args.dataset, args.held_out)
    if any(split.missing.values()):
        raise ValueError("NICO++ split has missing images.")
    names = [split.classes[index] for index in range(len(split.classes))]
    prototypes = json.loads(args.prototypes.read_text(encoding="utf-8"))
    prototype_ids = np.asarray([int(prototypes[name][0]["imagenet_id"]) for name in names], dtype=np.int32)
    if len(prototype_ids) != 20 or np.any((prototype_ids < 0) | (prototype_ids >= 1000)):
        raise ValueError("Expected 20 valid ImageNet prototype IDs.")
    embeddings = np.array(load_scene_embeddings(args.embeddings), copy=True)
    seen = [index for index, scene in enumerate(SCENES) if scene != args.held_out]
    center = embeddings[seen].mean(axis=0)
    embeddings -= center
    scene_text = embeddings / np.maximum(np.sqrt(np.mean(embeddings ** 2, axis=-1, keepdims=True)), 1e-8)
    np.savez(args.workdir / "scene_center.npz", center=center,
             seen_scenes=np.asarray(seen))

    set_global_mesh(jax.device_count())
    encode, decode = vae_enc_decode()
    encode = partial(jax.jit(encode.func), **encode.keywords)
    decode = partial(jax.jit(decode.func), **decode.keywords)
    generator, frozen_params = load_generator(args.generator)
    features, mae_params = load_mae_encoder(args.mae)
    teacher = None
    if args.teacher:
        with np.load(args.teacher, allow_pickle=False) as record:
            feature_dim = int(record["kernel"].shape[0])
        teacher = load_teacher(args.teacher, len(names), feature_dim)
    adapter_model = ResidualAdapter(max_ratio=args.max_residual_ratio)
    adapter_params = adapter_model.init(jax.random.PRNGKey(args.seed),
                                        jnp.zeros((1, 32, 32, 4)),
                                        jnp.zeros((1, scene_text.shape[-1])))["params"]
    state = AdapterState.create(apply_fn=adapter_model.apply, params=adapter_params,
                                tx=optax.chain(optax.clip_by_global_norm(2.0), optax.adamw(args.lr)),
                                ema_params=adapter_params, ema_decay=0.99)
    train_step = make_train_step(generator, frozen_params, adapter_model, features, mae_params,
                                 jnp.asarray(prototype_ids), jnp.asarray(scene_text),
                                 args.fake_per_pair, args.real_per_pair, teacher,
                                 args.class_kl_weight, args.class_temperature)
    baseline_key = jax.random.PRNGKey(args.seed + 987)
    baseline = generator.apply({"params": frozen_params}, c=jnp.asarray(prototype_ids[:4]),
                               rngs={"noise": baseline_key})["samples"]
    zero_output = adapter_model.apply({"params": state.params}, baseline,
                                      jnp.repeat(jnp.asarray(scene_text[:1]), 4, axis=0))[0]
    if not np.array_equal(np.asarray(baseline), np.asarray(zero_output)):
        raise AssertionError("Zero residual adapter changed the original generator output.")
    print("Verified zero adapter leaves original generated latents unchanged.", flush=True)
    save_checkpoint(args.workdir / "checkpoints" / "step_0000", state, args, names, prototype_ids)
    if not args.skip_samples:
        sample_grid(args.workdir / "checkpoints" / "step_0000" / "samples", generator,
                    frozen_params, adapter_model, state.ema_params, decode, scene_text,
                    prototype_ids, names, args.seed + 100, args.held_out, args.class_eval_samples)
    rng = np.random.default_rng(args.seed)
    key = jax.random.PRNGKey(args.seed)
    with (args.workdir / "training.jsonl").open("w", encoding="utf-8") as log:
        for step in range(1, args.steps + 1):
            labels, scene_ids, paths = sample_pairs(split.train, args.pairs_per_step,
                                                     args.real_per_pair, rng)
            key, encode_key, noise_key = jax.random.split(key, 3)
            real = encode(load_pixels(paths, generator.input_size * 8), encode_key)
            state, metrics = train_step(state, labels, scene_ids, real, noise_key)
            loss, drift, kl, top1, ratio, grad_norm = [float(value) for value in metrics]
            if not np.isfinite([loss, drift, kl, top1, ratio, grad_norm]).all() or ratio > args.max_residual_ratio + 1e-4:
                raise FloatingPointError(f"Invalid metrics at step {step}: {metrics}")
            record = {"step": step, "total_loss": loss, "drift_loss": drift,
                      "class_kl": kl, "teacher_class_top1": top1,
                      "latent_residual_ratio": ratio, "grad_norm": grad_norm}
            log.write(json.dumps(record) + "\n")
            log.flush()
            if step % args.checkpoint_every == 0:
                directory = args.workdir / "checkpoints" / f"step_{step:04d}"
                save_checkpoint(directory, state, args, names, prototype_ids)
                if not args.skip_samples:
                    sample_grid(directory / "samples", generator, frozen_params, adapter_model,
                                state.ema_params, decode, scene_text, prototype_ids, names,
                                args.seed + 100, args.held_out, args.class_eval_samples)
                print(record, flush=True)
    print(f"Saved latent scene adapter to {args.workdir}", flush=True)


if __name__ == "__main__":
    main()
