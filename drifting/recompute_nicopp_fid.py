"""Recompute class-macro FID for every saved NICO++ EMA checkpoint."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--every", type=int, default=50)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    reference = run_dir / "fid_reference.json"
    reference_paths = json.loads(reference.read_text(encoding="utf-8"))
    if len(reference_paths) != 1316:
        raise ValueError(f"Expected 1316 held-out reference images, got {len(reference_paths)}")

    checkpoints = []
    for step in range(args.every, args.steps + 1, args.every):
        directory = run_dir / "checkpoints" / f"step_{step:04d}"
        artifact = directory / "params_ema"
        metadata = json.loads((artifact / "metadata.json").read_text(encoding="utf-8"))
        if metadata["step"] != step or not (artifact / "ema_params.msgpack").is_file():
            raise ValueError(f"Missing or mismatched EMA artifact at step {step}")
        generated = sorted((directory / "fid_samples").glob("*.png"))
        if len(generated) != len(reference_paths):
            raise ValueError(f"Step {step} has {len(generated)} generated images, expected {len(reference_paths)}")
        checkpoints.append((step, directory))

    summary = []
    for step, directory in checkpoints:
        subprocess.run([
            sys.executable, str(Path(__file__).with_name("fid_nicopp.py")),
            "--reference-manifest", str(reference),
            "--generated-dir", str(directory / "fid_samples"),
            "--stats-cache", str(run_dir / "fid_reference_stats.npz"),
            "--output", str(directory / "fid.json"),
        ], check=True)
        result = json.loads((directory / "fid.json").read_text(encoding="utf-8"))
        if len(result["fid_per_class"]) != 20 or not np.isfinite([result["fid"], result["fid_global"]]).all():
            raise ValueError(f"Incomplete FID results at step {step}")
        summary.append({"step": step, "fid_macro": result["fid"],
                        "fid_global": result["fid_global"],
                        "fid_per_class": result["fid_per_class"]})
        (run_dir / "fid_macro_summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(f"step={step} macro={result['fid']:.4f} global={result['fid_global']:.4f}", flush=True)


if __name__ == "__main__":
    main()
