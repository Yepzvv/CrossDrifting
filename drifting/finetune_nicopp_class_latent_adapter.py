"""Fit NICO class residuals while keeping the ImageNet generator and MAE frozen."""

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

from dataset.nicopp import SCENES, load_pixels, load_scene_embeddings, load_split
from dataset.vae import vae_enc_decode
from drift_loss import drift_loss
from finetune_nicopp import (BalancedPairSampler, load_mae_encoder, load_teacher,
                             normalized_mae_features)
from finetune_nicopp_latent_adapter import load_generator
from utils.hsdp_util import set_global_mesh


class ClassLatentAdapter(nn.Module):
    num_classes: int
    max_ratio: float
    channels: int = 128

    @nn.compact
    def __call__(self, base, class_ids, scene_text, active_mask, scene_strength=0.0):
        base = base.astype(jnp.float32)
        style = nn.Embed(self.num_classes, self.channels)(class_ids)
        style = nn.silu(style + scene_strength * nn.Dense(self.channels)(scene_text))
        hidden = nn.Conv(self.channels, (3, 3), padding="SAME")(base)
        for _ in range(3):
            scale, shift = jnp.split(nn.Dense(self.channels * 2)(style), 2, axis=-1)
            hidden = nn.silu(nn.Conv(self.channels, (3, 3), padding="SAME")(hidden))
            hidden = hidden * (1 + scale[:, None, None, :]) + shift[:, None, None, :]
        residual = nn.Conv(base.shape[-1], (3, 3), padding="SAME",
                           kernel_init=nn.initializers.zeros,
                           bias_init=nn.initializers.zeros)(hidden)
        base_rms = jnp.sqrt(jnp.mean(base ** 2, axis=(1, 2, 3), keepdims=True))
        residual_rms = jnp.sqrt(jnp.mean(residual ** 2, axis=(1, 2, 3), keepdims=True) + 1e-8)
        ratio = residual_rms / jnp.maximum(base_rms, 1e-6)
        bounded = residual * jnp.minimum(1.0, self.max_ratio / jnp.maximum(ratio, 1e-8))
        enabled = active_mask[class_ids][:, None, None, None]
        return base + bounded * enabled, jnp.mean(jnp.minimum(ratio, self.max_ratio))


class AdapterState(train_state.TrainState):
    ema_params: dict
    ema_decay: float = struct.field(pytree_node=False)


def make_step(generator, generator_params, model, features, mae_params,
              prototype_ids, scene_text, active_mask, real_per_pair, fake_per_pair,
              teacher, kl_weight, temperature, transport_weight,
              transport_temperature, scene_strength):
    def pair_loss(fake, real):
        return drift_loss(fake[None], real[None], R_list=(0.02, 0.05, 0.2))[0][0]

    @jax.jit
    def step(state, labels, scene_ids, real_latents, key):
        pair_count = labels.shape[0]
        fake_labels = jnp.repeat(labels, fake_per_pair)
        texts = jnp.repeat(scene_text[scene_ids], fake_per_pair, axis=0)
        source_ids = prototype_ids[fake_labels]
        base = jax.lax.stop_gradient(generator.apply(
            {"params": generator_params}, c=source_ids,
            rngs={"noise": key})["samples"])
        real = jax.lax.stop_gradient(features(mae_params, real_latents))
        real_vectors = normalized_mae_features(real).reshape(pair_count, real_per_pair, -1)
        real_logits = (real_vectors @ teacher["kernel"] + teacher["bias"]) / temperature
        real_probs = jax.nn.softmax(real_logits, axis=-1).mean(axis=1)
        anchors = jax.nn.one_hot(labels, teacher["bias"].shape[0])
        targets = jax.lax.stop_gradient(0.5 * real_probs + 0.5 * (0.95 * anchors + 0.05 / anchors.shape[-1]))

        def loss_fn(params):
            generated, ratio = model.apply({"params": params}, base, fake_labels,
                                           texts, active_mask, scene_strength)
            fake = jax.checkpoint(features)(mae_params, generated)
            losses = [jax.vmap(pair_loss)(
                a.reshape(pair_count, fake_per_pair, -1),
                b.reshape(pair_count, real_per_pair, -1))
                for a, b in zip(fake, real)]
            drift = jnp.mean(jnp.stack(losses))
            fake_vectors = normalized_mae_features(fake)
            if transport_weight > 0:
                grouped = fake_vectors.reshape(pair_count, fake_per_pair, -1)
                similarity = jnp.einsum("pfd,prd->pfr", grouped, real_vectors) / 4.0
                logits = similarity / transport_temperature
                for _ in range(12):
                    logits = logits - jax.nn.logsumexp(logits, axis=2, keepdims=True)
                    logits = logits - jax.nn.logsumexp(logits, axis=1, keepdims=True)
                assignment = jax.lax.stop_gradient(jax.nn.softmax(logits, axis=2))
                real_grouped = real_latents.reshape(pair_count, real_per_pair, *base.shape[1:]).astype(jnp.float32)
                targets_latent = jnp.einsum("pfr,prhwc->pfhwc", assignment, real_grouped)
                transport = jnp.mean((generated.reshape(pair_count, fake_per_pair, *base.shape[1:])
                                      - targets_latent) ** 2)
            else:
                transport = jnp.asarray(0.0, dtype=jnp.float32)
            fake_logits = (fake_vectors @ teacher["kernel"] + teacher["bias"]) / temperature
            log_probs = jax.nn.log_softmax(fake_logits, axis=-1)
            repeated = jnp.repeat(targets, fake_per_pair, axis=0)
            kl = jnp.mean(jnp.sum(repeated * (
                jnp.log(jnp.maximum(repeated, 1e-8)) - log_probs), axis=-1)) * temperature ** 2
            top1 = jnp.mean(jnp.argmax(fake_logits, axis=-1) == fake_labels)
            return drift + kl_weight * kl + transport_weight * transport, (
                drift, kl, transport, top1, ratio)

        (loss, (drift, kl, transport, top1, ratio)), grads = jax.value_and_grad(
            loss_fn, has_aux=True)(state.params)
        state = state.apply_gradients(grads=grads)
        ema = optax.incremental_update(state.params, state.ema_params, 1.0 - state.ema_decay)
        state = state.replace(ema_params=ema)
        return state, (loss, drift, kl, transport, top1, ratio, optax.global_norm(grads))

    return step


def save_checkpoint(path, state, args, names, ids):
    path.mkdir(parents=True)
    (path / "adapter_ema.msgpack").write_bytes(serialization.to_bytes(jax.device_get(state.ema_params)))
    metadata = {"step": int(state.step), "source_generator": str(args.generator.resolve()),
                "adapter_type": "class_latent_residual", "classes": names,
                "active_classes": args.train_classes, "imagenet_prototype_ids": ids.tolist(),
                "max_residual_ratio": args.max_residual_ratio,
                "transport_weight": args.transport_weight,
                "transport_temperature": args.transport_temperature,
                "scene_strength": args.scene_strength,
                "frozen_parameters": ["ImageNet generator", "MAE", "class teacher"]}
    (path / "adapter_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def save_samples(path, generator, generator_params, model, adapter_params,
                 decode, ids, active_mask, class_ids, names, scene_text, seed, repeats,
                 scene_strength):
    path.mkdir(parents=True)

    @jax.jit
    def generate(labels, source_ids, texts, key):
        base = generator.apply({"params": generator_params}, c=source_ids,
                               rngs={"noise": key})["samples"]
        return model.apply({"params": adapter_params}, base, labels,
                           texts, active_mask, scene_strength)[0]

    grid = Image.new("RGB", (256 * len(class_ids), 256 * repeats))
    labels = np.asarray(class_ids, dtype=np.int32)
    source = ids[labels]
    texts = np.repeat(scene_text[SCENES.index("grass"):SCENES.index("grass") + 1],
                      len(labels), axis=0)
    for repeat in range(repeats):
        key = jax.random.fold_in(jax.random.PRNGKey(seed), repeat)
        pixels = np.asarray(decode(generate(labels, source, texts, key))).transpose(0, 2, 3, 1)
        for col, sample in enumerate(pixels):
            image = Image.fromarray(np.rint(np.clip((sample + 1) * 127.5, 0, 255)).astype(np.uint8))
            image.save(path / f"{names[labels[col]]}_{repeat:03d}.png")
            grid.paste(image, (256 * col, 256 * repeat))
    grid.save(path / "grid.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--mae", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--prototypes", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--train-classes", nargs="+", required=True)
    parser.add_argument("--held-out", choices=SCENES, default="grass")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--real-per-pair", type=int, default=8)
    parser.add_argument("--fake-per-pair", type=int, default=8)
    parser.add_argument("--sample-repeats", type=int, default=4)
    parser.add_argument("--max-residual-ratio", type=float, default=1.0)
    parser.add_argument("--kl-weight", type=float, default=5.0)
    parser.add_argument("--kl-temperature", type=float, default=2.0)
    parser.add_argument("--transport-weight", type=float, default=0.0)
    parser.add_argument("--transport-temperature", type=float, default=0.05)
    parser.add_argument("--scene-strength", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    counts = (args.steps, args.checkpoint_every, args.real_per_pair,
              args.fake_per_pair, args.sample_repeats)
    if (min(counts) < 1 or not 0 < args.max_residual_ratio <= 2
            or not np.isfinite([args.lr, args.kl_weight, args.kl_temperature,
                                args.transport_weight, args.transport_temperature]).all()
            or args.lr <= 0 or args.kl_weight < 0 or args.kl_temperature <= 0
            or args.transport_weight < 0 or args.transport_temperature <= 0
            or args.scene_strength < 0 or not np.isfinite(args.scene_strength)
            or (args.transport_weight > 0 and args.real_per_pair != args.fake_per_pair)):
        parser.error("Invalid training counts or hyperparameters.")
    if args.workdir.exists():
        parser.error(f"Choose a new output directory: {args.workdir}")
    split = load_split(args.dataset, args.held_out)
    if any(split.missing.values()):
        raise ValueError("NICO++ split has missing images.")
    names = [split.classes[index] for index in range(len(split.classes))]
    if len(args.train_classes) != len(set(args.train_classes)) or not set(args.train_classes) <= set(names):
        parser.error("--train-classes must list unique NICO names.")
    class_ids = [names.index(name) for name in args.train_classes]
    active = np.zeros(len(names), dtype=np.float32)
    active[class_ids] = 1.0
    split.train = {pair: paths for pair, paths in split.train.items() if pair[0] in class_ids}
    prototypes = json.loads(args.prototypes.read_text(encoding="utf-8"))
    ids = np.asarray([int(prototypes[name][0]["imagenet_id"]) for name in names], dtype=np.int32)
    embeddings = np.asarray(load_scene_embeddings(args.embeddings))
    seen = [i for i, scene in enumerate(SCENES) if scene != args.held_out]
    centered = embeddings - embeddings[seen].mean(axis=0)
    scene_text = centered / np.maximum(np.sqrt(np.mean(centered ** 2, axis=-1, keepdims=True)), 1e-8)
    args.workdir.mkdir(parents=True)
    set_global_mesh(jax.device_count())
    encode, decode = vae_enc_decode()
    encode = partial(jax.jit(encode.func), **encode.keywords)
    decode = partial(jax.jit(decode.func), **decode.keywords)
    generator, generator_params = load_generator(args.generator)
    features, mae_params = load_mae_encoder(args.mae)
    teacher = load_teacher(args.teacher, len(names), sum((640, 1280, 2560, 5120)))
    model = ClassLatentAdapter(len(names), args.max_residual_ratio)
    init = model.init(jax.random.PRNGKey(args.seed), jnp.zeros((1, 32, 32, 4)),
                      jnp.zeros((1,), dtype=jnp.int32), jnp.zeros((1, scene_text.shape[-1])),
                      jnp.asarray(active))["params"]
    state = AdapterState.create(apply_fn=model.apply, params=init,
                                tx=optax.chain(optax.clip_by_global_norm(2.0), optax.adamw(args.lr)),
                                ema_params=init, ema_decay=0.99)
    probe = jnp.zeros((len(names), 32, 32, 4))
    probe_out, _ = model.apply({"params": init}, probe,
                               jnp.arange(len(names)), jnp.zeros((len(names), scene_text.shape[-1])),
                               jnp.asarray(active))
    if not np.array_equal(np.asarray(probe), np.asarray(probe_out)):
        raise AssertionError("Zero adapter changed the original latent tensor.")
    train_step = make_step(generator, generator_params, model, features, mae_params,
                           jnp.asarray(ids), jnp.asarray(scene_text), jnp.asarray(active),
                           args.real_per_pair, args.fake_per_pair, teacher,
                           args.kl_weight, args.kl_temperature,
                           args.transport_weight, args.transport_temperature,
                           args.scene_strength)
    save_checkpoint(args.workdir / "checkpoints" / "step_0000", state, args, names, ids)
    save_samples(args.workdir / "checkpoints" / "step_0000" / "samples", generator,
                 generator_params, model, state.ema_params, decode, ids,
                 jnp.asarray(active), class_ids, names, scene_text, args.seed + 100,
                 args.sample_repeats, args.scene_strength)
    sampler = BalancedPairSampler(split.train, args.seed + 17)
    key = jax.random.PRNGKey(args.seed)
    with (args.workdir / "training.jsonl").open("w", encoding="utf-8") as log:
        for step in range(1, args.steps + 1):
            labels, scene_ids, paths = sampler.sample(1, args.real_per_pair)
            key, encode_key, noise_key = jax.random.split(key, 3)
            real = encode(load_pixels(paths, generator.input_size * 8), encode_key)
            state, metrics = train_step(state, labels, scene_ids, real, noise_key)
            loss, drift, kl, transport, top1, ratio, grad_norm = [float(value) for value in metrics]
            if not np.isfinite([loss, drift, kl, transport, top1, ratio, grad_norm]).all():
                raise FloatingPointError(f"Non-finite training metrics at step {step}.")
            record = {"step": step, "class": names[int(labels[0])],
                      "scene": SCENES[int(scene_ids[0])], "loss": loss,
                      "drift_loss": drift, "class_kl": kl, "transport_loss": transport,
                      "teacher_class_top1": top1, "latent_residual_ratio": ratio,
                      "grad_norm": grad_norm}
            log.write(json.dumps(record) + "\n")
            log.flush()
            if step % args.checkpoint_every == 0:
                directory = args.workdir / "checkpoints" / f"step_{step:04d}"
                save_checkpoint(directory, state, args, names, ids)
                save_samples(directory / "samples", generator, generator_params,
                             model, state.ema_params, decode, ids, jnp.asarray(active),
                             class_ids, names, scene_text, args.seed + 100,
                             args.sample_repeats, args.scene_strength)
                print(record, flush=True)
    print(f"Saved class latent adapter to {args.workdir}", flush=True)


if __name__ == "__main__":
    main()
