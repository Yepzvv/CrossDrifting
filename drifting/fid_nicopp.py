"""Score a generated held-out NICO++ scene against its real test images."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from pytorch_fid.fid_score import calculate_frechet_distance, get_activations
from pytorch_fid.inception import InceptionV3


def class_fid(real, fake):
    """Compute FID using the small-sample covariance product without a 2048D sqrtm."""
    real_mean, fake_mean = real.mean(axis=0), fake.mean(axis=0)
    real_centered, fake_centered = real - real_mean, fake - fake_mean
    cross = real_centered @ fake_centered.T / np.sqrt((len(real) - 1) * (len(fake) - 1))
    distance = (np.square(real_mean - fake_mean).sum()
                + np.square(real_centered).sum() / (len(real) - 1)
                + np.square(fake_centered).sum() / (len(fake) - 1)
                - 2 * np.linalg.svd(cross, compute_uv=False).sum())
    return float(max(distance, 0.0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-manifest", type=Path, required=True)
    parser.add_argument("--generated-dir", type=Path, required=True)
    parser.add_argument("--stats-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    real_paths = [Path(path) for path in json.loads(args.reference_manifest.read_text(encoding="utf-8"))]
    generated_paths = sorted(args.generated_dir.glob("*.png"))
    if not real_paths or len(real_paths) != len(generated_paths):
        raise ValueError(f"FID requires equal nonzero samples: real={len(real_paths)} generated={len(generated_paths)}")
    if any(not path.is_file() for path in real_paths):
        raise FileNotFoundError("At least one held-out reference image is missing.")
    evaluation_path = args.output.parent / "evaluation.json"
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    class_map = evaluation["classes"]
    classes = [class_map[str(index)] for index in range(len(class_map))]
    names_to_ids = {name: index for index, name in enumerate(classes)}
    real_labels = np.asarray([names_to_ids[path.parent.name] for path in real_paths], dtype=np.int32)
    fake_labels = np.asarray([int(path.stem.split("_", 1)[0]) for path in generated_paths], dtype=np.int32)
    for label in range(len(classes)):
        real_count, fake_count = np.sum(real_labels == label), np.sum(fake_labels == label)
        if real_count != fake_count or real_count < 2:
            raise ValueError(f"Class {classes[label]} requires equal sample counts >= 2: real={real_count} fake={fake_count}")

    torch.set_num_threads(8)
    model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to("cpu").eval()
    activations_cache = args.stats_cache.with_name("fid_reference_activations.npz")
    if activations_cache.exists():
        with np.load(activations_cache, allow_pickle=False) as cached:
            real_features = cached["features"]
            if not np.array_equal(cached["labels"], real_labels):
                raise ValueError("Cached FID class labels differ from the current held-out split.")
    else:
        with Image.open(generated_paths[0]) as sample:
            resolution = sample.size
        reference_dir = args.stats_cache.parent / "fid_reference_images"
        reference_dir.mkdir(parents=True, exist_ok=True)
        cropped_paths = []
        for index, path in enumerate(real_paths):
            cropped = reference_dir / f"{index:04d}.png"
            if not cropped.exists():
                with Image.open(path) as source:
                    image = ImageOps.fit(source.convert("RGB"), resolution, Image.Resampling.BICUBIC)
                    image.save(cropped)
            cropped_paths.append(cropped)
        real_features = get_activations(cropped_paths, model, batch_size=32, dims=2048,
                                        device="cpu", num_workers=4)
        np.savez(activations_cache, features=real_features, labels=real_labels)
    if len(real_features) != len(real_paths):
        raise ValueError("Cached real FID feature count differs from the held-out split.")
    if args.stats_cache.exists():
        with np.load(args.stats_cache, allow_pickle=False) as cached:
            if int(cached["count"]) != len(real_paths):
                raise ValueError("Cached FID reference count differs from the current held-out split.")
            real_mean, real_cov = cached["mean"], cached["cov"]
    else:
        real_mean, real_cov = real_features.mean(axis=0), np.cov(real_features, rowvar=False)
        np.savez(args.stats_cache, mean=real_mean, cov=real_cov, count=len(real_paths))
    fake_features = get_activations(generated_paths, model, batch_size=32, dims=2048,
                                    device="cpu", num_workers=4)
    fake_mean, fake_cov = fake_features.mean(axis=0), np.cov(fake_features, rowvar=False)
    fid_global = float(calculate_frechet_distance(real_mean, real_cov, fake_mean, fake_cov))
    per_class = {
        name: {"fid": class_fid(real_features[real_labels == label], fake_features[fake_labels == label]),
               "real_count": int(np.sum(real_labels == label)),
               "generated_count": int(np.sum(fake_labels == label))}
        for label, name in enumerate(classes)
    }
    fid = float(np.mean([row["fid"] for row in per_class.values()]))
    if not np.isfinite([fid, fid_global]).all():
        raise FloatingPointError("FID is non-finite.")
    result = {"fid": fid, "fid_global": fid_global, "fid_per_class": per_class,
              "real_count": len(real_paths), "generated_count": len(generated_paths),
              "inception": "pytorch-fid 2048-dimensional pool3",
              "real_preprocessing": "RGB center crop to generated image size with bicubic resampling",
              "reference_stats": str(args.stats_cache)}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    evaluation.update(fid=fid, fid_global=fid_global, fid_per_class=per_class,
                      fid_real_count=len(real_paths), fid_generated_count=len(generated_paths))
    evaluation_path.write_text(json.dumps(evaluation, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"FID macro={fid:.4f} global={fid_global:.4f} classes={len(per_class)}", flush=True)


if __name__ == "__main__":
    main()
