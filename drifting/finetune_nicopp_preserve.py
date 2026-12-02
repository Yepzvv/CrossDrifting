"""Train a bounded NICO++ scene adapter while keeping the ImageNet generator frozen."""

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
from jax.sharding import NamedSharding, PartitionSpec
from PIL import Image

from dataset.nicopp import SCENES, TEXT_DIM, load_pixels, load_scene_embeddings, load_split, sample_pairs
from dataset.vae import vae_enc_decode
from drift_loss import drift_loss
from finetune_nicopp import (BalancedPairSampler, load_mae_encoder, load_teacher,
                             normalized_mae_features, shard_params)
from models.generator import DitGen
from models.hf import load_jax_ema_params, read_metadata
from utils.hsdp_util import get_global_mesh, set_global_mesh


class AdapterState(train_state.TrainState):
    ema_params: dict
    ema_decay: float = struct.field(pytree_node=False)


def load_frozen_generator(artifact, prototypes, class_names):
    metadata = read_metadata(artifact)
    config = dict(metadata["model_config"])
    if config["num_classes"] != 1000:
        raise ValueError("Expected the untouched ImageNet generator with 1000 classes.")
    source = load_jax_ema_params(artifact)
    source = source.get("params", source)
    source_table = np.asarray(source["Embed_0"]["embedding"], dtype=np.float32)
    ids = [int(prototypes[name][0]["imagenet_id"]) for name in class_names]
    if any(index < 0 or index >= 1000 for index in ids):
        raise ValueError("Prototype index out of range.")
    params = dict(source)
    params["scene_projection"] = {"kernel": np.zeros((TEXT_DIM, config["cond_dim"]), dtype=np.float32)}
    config.update(scene_text_dim=TEXT_DIM,
                  scene_preserve_dtype=True, use_remat=True)
    model = DitGen(**config)
    expected = jax.eval_shape(lambda key: model.init({"params": key, "noise": key},
                                                     **model.dummy_input())["params"],
                              jax.random.PRNGKey(0))
    if (jax.tree.structure(params) != jax.tree.structure(expected)
            or any(a.shape != b.shape for a, b in zip(jax.tree.leaves(params), jax.tree.leaves(expected)))):
        raise ValueError("Frozen generator parameter structure does not match model.")
    return model, shard_params(params), ids, source_table


def full_params(frozen_params, adapter):
    kernel = adapter.get("scene_projection", frozen_params["scene_projection"]["kernel"])
    return {**frozen_params, "scene_projection": {"kernel": kernel}}


def make_step(model, frozen_params, features, real_per_pair, fake_per_pair,
              normalized_text, max_scene_ratio, class_norm, ema_decay, state,
              prototype_weight, seen_scene_ids, teacher, class_kl_weight,
              class_temperature, prototype_ids, class_only=False,
              block_bias_weight=0.0, block_bias_scale=1.0):
    def pair_loss(fake, real):
        return drift_loss(fake[None], real[None], R_list=(0.02, 0.05, 0.2))[0][0]

    def step(state, mae_params, labels, scene_ids, real_latents, noise_key):
        pair_count = labels.shape[0]
        real = jax.lax.stop_gradient(features(mae_params, real_latents))
        generated_labels = jnp.repeat(prototype_ids[labels], fake_per_pair)
        texts = jnp.repeat(normalized_text[scene_ids], fake_per_pair, axis=0)
        if class_only:
            texts = texts * 0.0
        if teacher is not None:
            real_vectors = normalized_mae_features(real).reshape(pair_count, real_per_pair, -1)
            real_logits = (real_vectors @ teacher["kernel"] + teacher["bias"]) / class_temperature
            real_probs = jax.nn.softmax(real_logits, axis=-1).mean(axis=1)
            anchors = jax.nn.one_hot(labels, teacher["bias"].shape[0])
            targets = jax.lax.stop_gradient(0.5 * real_probs + 0.5 * (0.95 * anchors + 0.05 / anchors.shape[-1]))

        def loss_fn(adapter):
            class_delta = (jnp.repeat(adapter["nico_offsets"][labels], fake_per_pair, axis=0)
                           if "nico_offsets" in adapter else None)
            block_bias = (jnp.repeat(adapter["block_bias"][labels], fake_per_pair, axis=0) * block_bias_scale
                          if "block_bias" in adapter else None)
            fake_latents = model.apply({"params": full_params(frozen_params, adapter)},
                                       c=generated_labels, scene_embedding=texts,
                                       class_delta=class_delta, block_bias=block_bias,
                                       train=True, rngs={"noise": noise_key})["samples"]
            fake = jax.checkpoint(features)(mae_params, fake_latents)
            per_layer = [jax.vmap(pair_loss)(a.reshape(pair_count, fake_per_pair, -1),
                                              b.reshape(pair_count, real_per_pair, -1))
                         for a, b in zip(fake, real)]
            drift = jnp.mean(jnp.stack(per_layer))
            if teacher is None:
                class_kl = jnp.asarray(0.0, dtype=jnp.float32)
                class_top1 = jnp.asarray(0.0, dtype=jnp.float32)
            else:
                fake_vectors = normalized_mae_features(fake)
                fake_logits = (fake_vectors @ teacher["kernel"] + teacher["bias"]) / class_temperature
                log_probs = jax.nn.log_softmax(fake_logits, axis=-1)
                repeated_targets = jnp.repeat(targets, fake_per_pair, axis=0)
                class_kl = jnp.mean(jnp.sum(
                    repeated_targets * (jnp.log(jnp.maximum(repeated_targets, 1e-8)) - log_probs),
                    axis=-1)) * class_temperature ** 2
                class_top1 = jnp.mean(jnp.argmax(fake_logits, axis=-1) == jnp.repeat(labels, fake_per_pair))
            loss = drift + class_kl_weight * class_kl
            if "nico_offsets" in adapter:
                anchor = jnp.mean(jnp.square(adapter["nico_offsets"]))
                loss += prototype_weight * anchor
            if "block_bias" in adapter:
                loss += block_bias_weight * jnp.mean(jnp.square(adapter["block_bias"]))
            return loss, (drift, class_kl, class_top1)

        (loss, (drift, class_kl, class_top1)), grads = jax.value_and_grad(
            loss_fn, has_aux=True)(state.params)
        state = state.apply_gradients(grads=grads)
        kernel = (frozen_params["scene_projection"]["kernel"] if class_only
                  else state.params["scene_projection"])
        scene_norms = jnp.linalg.norm(normalized_text[seen_scene_ids] @ kernel, axis=-1)
        scale = jnp.minimum(1.0, max_scene_ratio * class_norm / jnp.maximum(scene_norms.max(), 1e-8))
        bounded = state.params if class_only else {**state.params, "scene_projection": kernel * scale}
        ema = optax.incremental_update(bounded, state.ema_params, 1.0 - ema_decay)
        state = state.replace(params=bounded, ema_params=ema)
        return state, (loss, drift, class_kl, class_top1,
                       optax.global_norm(grads), scene_norms.max() * scale / class_norm)

    return jax.jit(step)


def save_adapter(directory, state, artifact, ids, class_names, max_scene_ratio, center_scenes,
                 normalized_text, class_norm, class_only=False, cond_dim=None,
                 block_bias_scale=1.0):
    directory.mkdir(parents=True, exist_ok=True)
    kernel = (np.zeros((TEXT_DIM, cond_dim), dtype=np.float32)
              if class_only else np.asarray(jax.device_get(state.ema_params["scene_projection"])))
    values = {"scene_projection": kernel}
    if "nico_offsets" in state.ema_params:
        values["nico_offsets"] = np.asarray(jax.device_get(state.ema_params["nico_offsets"]))
    if "block_bias" in state.ema_params:
        values["block_bias"] = np.asarray(jax.device_get(state.ema_params["block_bias"]))
    np.savez(directory / "adapter_ema.npz", **values)
    record = {"step": int(state.step), "source_generator": str(artifact.resolve()),
              "original_classes": 1000, "nico_classes": class_names,
              "prototype_ids": ids, "max_scene_ratio": max_scene_ratio,
              "scene_preprocessing": "center_seen_scenes" if center_scenes else "original",
              "trainable_parameters": ([name for name in values if name != "scene_projection"]
                                       if class_only else list(values)),
              "frozen_parameters": (["ImageNet class table", "generator backbone", "MAE",
                                     "scene_projection"] if class_only else
                                    ["ImageNet class table", "generator backbone", "MAE"]),
              "class_only": class_only,
              "block_bias_scale": block_bias_scale,
              "scene_to_class_norm_ratio_by_scene": {
                  scene: float(np.linalg.norm(normalized_text[index] @ kernel) / class_norm)
                  for index, scene in enumerate(SCENES)}}
    (directory / "adapter_metadata.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def sample_grid(directory, model, frozen_params, adapter, decode, text, class_names,
                prototype_ids, seed, held_out, class_eval_samples, block_bias_scale=1.0):
    directory.mkdir(parents=True, exist_ok=True)
    generate = jax.jit(lambda labels, classes, scenes, key: model.apply(
        {"params": full_params(frozen_params, adapter)}, c=labels, scene_embedding=scenes,
        class_delta=(adapter["nico_offsets"][classes] if "nico_offsets" in adapter else None),
        block_bias=(adapter["block_bias"][classes] * block_bias_scale
                    if "block_bias" in adapter else None),
        rngs={"noise": key})["samples"])
    for scene_id, scene in enumerate(SCENES):
        grid = Image.new("RGB", (5 * 256, 4 * 256))
        repeats = class_eval_samples if scene == held_out else 1
        for repeat in range(repeats):
            for start in range(0, len(class_names), 4):
                classes = np.arange(start, min(start + 4, len(class_names)), dtype=np.int32)
                labels = np.asarray(prototype_ids, dtype=np.int32)[classes]
                scenes = np.repeat(text[scene_id:scene_id + 1], len(classes), axis=0)
                key = jax.random.fold_in(jax.random.PRNGKey(seed + scene_id), repeat * 100 + start)
                latents = generate(labels, classes, scenes, key)
                pixels = np.asarray(decode(latents)).transpose(0, 2, 3, 1)
                for offset, sample in enumerate(pixels):
                    label = start + offset
                    image = Image.fromarray(np.rint(np.clip((sample + 1) * 127.5, 0, 255)).astype(np.uint8))
                    image.save(directory / f"{scene}_{label:02d}_{class_names[label]}_{repeat:03d}.png")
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
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--held-out", choices=SCENES, default="grass")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--pairs-per-step", type=int, default=2)
    parser.add_argument("--real-per-pair", type=int, default=8)
    parser.add_argument("--fake-per-pair", type=int, default=8)
    parser.add_argument("--max-scene-ratio", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--class-eval-samples", type=int, default=8)
    parser.add_argument("--center-scenes", action="store_true")
    parser.add_argument("--train-nico-embeddings", action="store_true")
    parser.add_argument("--train-block-bias", action="store_true",
                        help="Train class-specific additive features after every DiT block.")
    parser.add_argument("--block-bias-weight", type=float, default=0.1)
    parser.add_argument("--block-bias-scale", type=float, default=1.0)
    parser.add_argument("--train-classes", nargs="+",
                        help="Update only these NICO class-scene groups.")
    parser.add_argument("--class-only", action="store_true",
                        help="Learn only NICO class offsets; hold scene projection at zero.")
    parser.add_argument("--balanced-pairs", action="store_true",
                        help="Cycle through every seen class-scene group once per pass.")
    parser.add_argument("--prototype-weight", type=float, default=0.1)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--class-kl-weight", type=float, default=0.0)
    parser.add_argument("--class-temperature", type=float, default=2.0)
    parser.add_argument("--skip-samples", action="store_true", help="Skip image grids while debugging the train step.")
    args = parser.parse_args()
    if min(args.steps, args.checkpoint_every, args.pairs_per_step,
           args.real_per_pair, args.fake_per_pair, args.class_eval_samples) < 1 or not 0 < args.max_scene_ratio <= 1:
        parser.error("Counts must be positive and max scene ratio must be in (0, 1].")
    if (not np.isfinite(args.prototype_weight) or args.prototype_weight < 0
            or not np.isfinite(args.block_bias_weight) or args.block_bias_weight < 0
            or not np.isfinite(args.block_bias_scale) or args.block_bias_scale <= 0):
        parser.error("Adapter penalties must be finite and nonnegative.")
    if (not np.isfinite(args.class_kl_weight) or args.class_kl_weight < 0
            or not np.isfinite(args.class_temperature) or args.class_temperature <= 0
            or (args.class_kl_weight > 0 and args.teacher is None)):
        parser.error("Class KL requires a teacher, nonnegative weight, and positive temperature.")
    if args.class_only and not (args.train_nico_embeddings or args.train_block_bias):
        parser.error("--class-only requires class embeddings or block bias.")
    if args.workdir.exists():
        raise SystemExit(f"Choose a new output directory: {args.workdir}")
    args.workdir.mkdir(parents=True)
    split = load_split(args.dataset, args.held_out)
    if any(split.missing.values()):
        raise ValueError("NICO++ split has missing images.")
    names = [split.classes[index] for index in range(len(split.classes))]
    if args.train_classes is not None:
        if (len(args.train_classes) != len(set(args.train_classes))
                or not set(args.train_classes) <= set(names)):
            parser.error("--train-classes must list unique NICO class names.")
        active = {index for index, name in enumerate(names) if name in args.train_classes}
        split.train = {pair: paths for pair, paths in split.train.items() if pair[0] in active}
    prototypes = json.loads(args.prototypes.read_text(encoding="utf-8"))
    scene_embeddings = load_scene_embeddings(args.embeddings)
    if args.center_scenes:
        seen_ids = [index for index, scene in enumerate(SCENES) if scene != args.held_out]
        center = scene_embeddings[seen_ids].mean(axis=0)
        scene_embeddings = scene_embeddings - center
        np.savez(args.workdir / "scene_center.npz", center=center, seen_scenes=np.asarray(seen_ids))
    normalized_text = scene_embeddings / np.maximum(
        np.sqrt(np.mean(scene_embeddings ** 2, axis=-1, keepdims=True)), 1e-8)
    set_global_mesh(jax.device_count())
    encode, decode = vae_enc_decode()
    encode = partial(jax.jit(encode.func), **encode.keywords)
    decode = partial(jax.jit(decode.func), **decode.keywords)
    model, frozen_params, ids, source_table = load_frozen_generator(args.generator, prototypes, names)
    features, mae_params = load_mae_encoder(args.mae)
    teacher = None
    if args.teacher is not None:
        with np.load(args.teacher, allow_pickle=False) as record:
            feature_dim = int(record["kernel"].shape[0])
        teacher = load_teacher(args.teacher, len(names), feature_dim)
    class_norm = float(np.median(np.linalg.norm(source_table[ids], axis=-1)))
    adapter = {}
    if not args.class_only:
        adapter["scene_projection"] = jax.device_put(
            np.zeros((TEXT_DIM, model.cond_dim), dtype=np.float32),
            NamedSharding(get_global_mesh(), PartitionSpec(None, "fsdp")))
    if args.train_nico_embeddings:
        adapter["nico_offsets"] = jax.device_put(
            np.zeros((len(ids), model.cond_dim), dtype=np.float32),
            NamedSharding(get_global_mesh(), PartitionSpec()))
    if args.train_block_bias:
        adapter["block_bias"] = jax.device_put(
            np.zeros((len(ids), model.depth, model.hidden_size), dtype=np.float32),
            NamedSharding(get_global_mesh(), PartitionSpec()))
    optimizer = optax.chain(optax.clip_by_global_norm(2.0), optax.adamw(args.lr, weight_decay=0.0))
    state = AdapterState.create(apply_fn=model.apply, params=adapter, tx=optimizer,
                                ema_params=adapter, ema_decay=0.99).replace(
        step=jax.device_put(jnp.asarray(0, dtype=jnp.int32),
                            NamedSharding(get_global_mesh(), PartitionSpec())))
    train_step = make_step(model, frozen_params, features, args.real_per_pair,
                           args.fake_per_pair, jnp.asarray(normalized_text),
                           args.max_scene_ratio, class_norm, state.ema_decay, state,
                           args.prototype_weight,
                           jnp.asarray([index for index, scene in enumerate(SCENES)
                                        if scene != args.held_out]), teacher,
                           args.class_kl_weight, args.class_temperature,
                           jnp.asarray(ids, dtype=jnp.int32), args.class_only,
                           args.block_bias_weight, args.block_bias_scale)
    rng = np.random.default_rng(args.seed)
    balanced_sampler = BalancedPairSampler(split.train, args.seed + 17) if args.balanced_pairs else None
    key = jax.random.PRNGKey(args.seed)
    save_adapter(args.workdir / "checkpoints" / "step_0000", state,
                 args.generator, ids, names, args.max_scene_ratio, args.center_scenes,
                 normalized_text, class_norm, args.class_only, model.cond_dim,
                 args.block_bias_scale)
    if not args.skip_samples:
        sample_grid(args.workdir / "checkpoints" / "step_0000" / "samples", model,
                    frozen_params, state.ema_params, decode, scene_embeddings, names,
                    ids, args.seed + 100, args.held_out, args.class_eval_samples,
                    args.block_bias_scale)
    with (args.workdir / "training.jsonl").open("w", encoding="utf-8") as log:
        for step in range(1, args.steps + 1):
            labels, scene_ids, paths = (
                balanced_sampler.sample(args.pairs_per_step, args.real_per_pair)
                if balanced_sampler is not None else
                sample_pairs(split.train, args.pairs_per_step, args.real_per_pair, rng))
            key, encode_key, noise_key = jax.random.split(key, 3)
            real = encode(load_pixels(paths, model.input_size * 8), encode_key)
            replicated = NamedSharding(get_global_mesh(), PartitionSpec())
            labels = jax.device_put(jnp.asarray(labels), replicated)
            scene_ids = jax.device_put(jnp.asarray(scene_ids), replicated)
            state, metrics = train_step(state, mae_params, labels, scene_ids, real, noise_key)
            loss, drift, class_kl, class_top1, grad_norm, scene_ratio = [float(value) for value in metrics]
            if not np.isfinite([loss, drift, class_kl, class_top1, grad_norm, scene_ratio]).all() or scene_ratio > args.max_scene_ratio + 1e-4:
                raise FloatingPointError(f"Invalid metrics at step {step}: {metrics}")
            record = {"step": step, "total_loss": loss, "drift_loss": drift,
                      "class_kl": class_kl, "teacher_class_top1": class_top1,
                      "grad_norm": grad_norm, "scene_to_class_norm_ratio": scene_ratio}
            log.write(json.dumps(record) + "\n")
            log.flush()
            if step % args.checkpoint_every == 0:
                directory = args.workdir / "checkpoints" / f"step_{step:04d}"
                save_adapter(directory, state, args.generator, ids, names, args.max_scene_ratio,
                             args.center_scenes, normalized_text, class_norm,
                             args.class_only, model.cond_dim, args.block_bias_scale)
                if not args.skip_samples:
                    sample_grid(directory / "samples", model, frozen_params, state.ema_params,
                                decode, scene_embeddings, names, ids, args.seed + 100,
                                args.held_out, args.class_eval_samples, args.block_bias_scale)
                print(record, flush=True)
    print(f"Saved bounded scene adapter to {args.workdir}", flush=True)


if __name__ == "__main__":
    main()
