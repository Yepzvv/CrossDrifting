"""Compare the untouched generator with a zero NICO scene/class adapter."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from finetune_nicopp_preserve import load_frozen_generator
from models.generator import DitGen
from models.hf import read_metadata
from utils.hsdp_util import set_global_mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--prototypes", type=Path, required=True)
    parser.add_argument("--adapter", type=Path,
                        help="Test the class-only path with a trained scene projection.")
    args = parser.parse_args()
    prototypes = json.loads(args.prototypes.read_text(encoding="utf-8"))
    set_global_mesh(jax.device_count())
    adapted, params, ids, _ = load_frozen_generator(args.generator, prototypes, list(prototypes))
    original = DitGen(**read_metadata(args.generator)["model_config"])
    original_params = {name: value for name, value in params.items() if name != "scene_projection"}
    if args.adapter is not None:
        with np.load(args.adapter, allow_pickle=False) as record:
            kernel = np.asarray(record["scene_projection"], dtype=np.float32)
        if kernel.shape != params["scene_projection"]["kernel"].shape:
            raise ValueError("Adapter scene projection shape does not match generator.")
        params = {**params, "scene_projection": {"kernel": jnp.asarray(kernel)}}
    labels = jnp.asarray(ids[:4], dtype=jnp.int32)
    key = jax.random.PRNGKey(9081)
    adapted = replace(adapted, use_remat=False)
    noise_labels = jnp.zeros((len(labels), max(1, original.noise_coords)), dtype=jnp.int32)
    original_cond = original.apply({"params": original_params}, labels, 1.0, noise_labels,
                                   method=original.c_cfg_noise_to_cond)
    adapted_cond = adapted.apply({"params": params}, labels, 1.0, noise_labels,
                                 scene_embedding=jnp.zeros((len(labels), 1536)),
                                 class_delta=jnp.zeros((len(labels), adapted.cond_dim)),
                                 method=adapted.c_cfg_noise_to_cond)
    for name, model, kwargs, weights in [
        ("original", original, {}, original_params),
        ("scene_zero", adapted, {"scene_embedding": jnp.zeros((len(labels), 1536))}, params),
        ("scene_class_zero", adapted, {"scene_embedding": jnp.zeros((len(labels), 1536)),
                                       "class_delta": jnp.zeros((len(labels), adapted.cond_dim))}, params),
        ("scene_bypass", adapted, {}, params),
    ]:
        output = jax.jit(lambda: model.apply({"params": weights}, c=labels,
                                             rngs={"noise": key}, **kwargs))()
        if name == "original":
            baseline = output
            continue
        a, b = np.asarray(baseline["samples"]), np.asarray(output["samples"])
        x = np.asarray(baseline["noise"]["x"])
        x_other = np.asarray(output["noise"]["x"])
        print(json.dumps({"comparison": name,
                          "condition_equal": bool(np.array_equal(np.asarray(original_cond), np.asarray(adapted_cond))),
                          "condition_max_diff": float(np.max(np.abs(np.asarray(original_cond, dtype=np.float32) - np.asarray(adapted_cond, dtype=np.float32)))),
                          "noise_equal": bool(np.array_equal(x, x_other)),
                          "bitwise_equal": bool(np.array_equal(a, b)),
                          "max_abs_difference": float(np.max(np.abs(a.astype(np.float32) - b.astype(np.float32))))}))


if __name__ == "__main__":
    main()
