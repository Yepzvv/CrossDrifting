"""Verify the NICO++ adapter keeps every original generator parameter intact."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from finetune_nicopp_preserve import load_frozen_generator
from models.hf import load_jax_ema_params, read_metadata
from utils.hsdp_util import set_global_mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--prototypes", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    args = parser.parse_args()
    prototypes = json.loads(args.prototypes.read_text(encoding="utf-8"))
    names = list(prototypes)
    set_global_mesh(jax.device_count())
    original = load_jax_ema_params(args.generator)
    original = original.get("params", original)
    config = read_metadata(args.generator)["model_config"]
    _, expanded, ids, _ = load_frozen_generator(args.generator, prototypes, names)
    if set(expanded) != set(original) | {"scene_projection"}:
        raise AssertionError("Unexpected changes to the generator parameter tree.")
    for name in original:
        old = original[name]
        new = jax.device_get(expanded[name])
        if name == "Embed_0":
            if not np.array_equal(old["embedding"], new["embedding"]):
                raise AssertionError("Original ImageNet class embeddings changed.")
        elif not all(np.array_equal(a, b) for a, b in zip(jax.tree.leaves(old), jax.tree.leaves(new))):
            raise AssertionError(f"Original generator layer changed: {name}")
    with np.load(args.adapter, allow_pickle=False) as adapter:
        if not {"scene_projection"} <= set(adapter.files) <= {"scene_projection", "nico_offsets", "block_bias"}:
            raise AssertionError("Adapter contains unexpected parameters.")
        if adapter["scene_projection"].shape != (1536, config["cond_dim"]):
            raise AssertionError("Scene projection shape mismatch.")
        if "nico_offsets" in adapter and adapter["nico_offsets"].shape != (len(ids), config["cond_dim"]):
            raise AssertionError("NICO offset shape mismatch.")
        if ("block_bias" in adapter and adapter["block_bias"].shape !=
                (len(ids), config["depth"], config["hidden_size"])):
            raise AssertionError("NICO block bias shape mismatch.")
        trainable = adapter.files
    print(f"Verified all original generator parameters and 1000 class embeddings unchanged; adapter parameters={trainable}; NICO prototypes={len(ids)}", flush=True)


if __name__ == "__main__":
    main()
