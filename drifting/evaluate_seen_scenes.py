"""Compare fixed-seed NICO generator checkpoints on scenes used during training."""

import argparse
import gc
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np

from dataset.nicopp import NICOppSplit, SCENES, load_scene_embeddings, load_split
from dataset.vae import vae_enc_decode
from finetune_nicopp import (load_generator, load_mae_encoder,
                             make_evaluation_fns, write_evaluation)
from utils.hsdp_util import set_global_mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--mae", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True,
                        help="Official seen-scene test images, never training images.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=[0, 25, 100])
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=["outdoor", "water"])
    parser.add_argument("--samples-per-class", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists() or args.samples_per_class < 2:
        parser.error("Choose a new output directory and at least two samples per class.")
    init = json.loads((args.run_dir / "prototype_initialization.json").read_text())
    split = load_split(args.dataset, "grass")
    if any(scene == "grass" for scene in args.scenes):
        parser.error("This diagnostic must use training scenes only.")
    if init["classes"] != [split.classes[i] for i in range(len(split.classes))]:
        raise ValueError("Run and dataset class maps differ.")
    validation = {}
    training_paths = {path.resolve() for paths in split.train.values() for path in paths}
    for line in args.validation_manifest.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        scene = row["scene"]
        if scene == "grass" or scene not in SCENES:
            raise ValueError(f"Invalid validation scene: {scene}")
        label = int(row["class_id"])
        if split.classes[label] != row["class_name"]:
            raise ValueError(f"Validation class mismatch: {row}")
        path = (args.dataset / row["image"]).resolve()
        if path in training_paths or not path.is_file():
            raise ValueError(f"Validation image overlaps training or is missing: {path}")
        validation.setdefault((label, SCENES.index(scene)), []).append(path)
    if not validation:
        raise ValueError("Validation manifest is empty.")
    args.output.mkdir(parents=True)
    set_global_mesh(jax.device_count())
    encode, decode = vae_enc_decode()
    encode = partial(jax.jit(encode.func), **encode.keywords)
    decode = partial(jax.jit(decode.func), **decode.keywords)
    features, mae_params = load_mae_encoder(args.mae)
    scene_embeddings = load_scene_embeddings(args.embeddings)
    summary = []
    for step in args.steps:
        artifact = (args.generator if step == 0 else
                    args.run_dir / "checkpoints" / f"step_{step:04d}" / "params_ema")
        model, _, params = load_generator(artifact, len(split.classes),
                                           np.random.default_rng(args.seed),
                                           resume=step != 0,
                                           prototype_ids=init["imagenet_ids"] if step == 0 else None)
        generate, feature_fn = make_evaluation_fns(model, features)
        for scene in args.scenes:
            scene_id = SCENES.index(scene)
            selected = {(label, scene_id): paths for (label, index), paths in validation.items()
                        if index == scene_id}
            scene_split = NICOppSplit(split.classes, {}, selected, split.available, split.missing)
            output = args.output / f"step_{step:04d}" / scene
            output.mkdir(parents=True)
            options = SimpleNamespace(seed=args.seed, held_out=scene,
                                      eval_samples_per_class=args.samples_per_class,
                                      eval_batch_size=2, eval_classes=None,
                                      save_eval_samples=True)
            result = write_evaluation(options, scene_split, model, params, mae_params,
                                      encode, decode, scene_embeddings, output,
                                      step, generate, feature_fn)
            summary.append({"step": step, "scene": scene,
                            "mae_energy_distance_macro": result["mae_energy_distance_macro"],
                            "mae_diversity_ratio_macro": result["mae_diversity_ratio_macro"]})
            print(summary[-1], flush=True)
        del model, params, generate, feature_fn
        gc.collect()
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
