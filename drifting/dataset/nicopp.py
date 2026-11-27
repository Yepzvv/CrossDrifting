"""Read NICO++ manifests and sample real images by (class, scene)."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


SCENES = ("autumn", "dim", "grass", "outdoor", "rock", "water")
TEXT_DIM = 1536


@dataclass
class NICOppSplit:
    classes: dict
    train: dict
    test: dict
    available: dict
    missing: dict


def load_split(root: Path, held_out: str) -> NICOppSplit:
    classes, labels_by_name = {}, {}
    train, test = defaultdict(list), defaultdict(list)
    available, missing = {}, {}
    for scene_id, scene in enumerate(SCENES):
        partition = "test" if scene == held_out else "train"
        target = test if scene == held_out else train
        manifest = root / "splits" / f"{scene}_{partition}.txt"
        seen = set()
        available[scene] = missing[scene] = 0
        for line_num, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            relative, value = line.rsplit(maxsplit=1)
            path = Path(relative)
            if len(path.parts) != 3 or path.parts[0] != scene or ".." in path.parts or path in seen:
                raise ValueError(f"{manifest}:{line_num}: invalid or repeated image path {relative}")
            seen.add(path)
            label = int(value)
            name = path.parts[1]
            if classes.setdefault(label, name) != name or labels_by_name.setdefault(name, label) != label:
                raise ValueError(f"{manifest}:{line_num}: inconsistent label {label} for {name}")
            image = root / path
            if image.is_file():
                target[label, scene_id].append(image)
                available[scene] += 1
            else:
                missing[scene] += 1
    if set(classes) != set(range(len(classes))):
        raise ValueError("NICO++ class IDs must be contiguous and zero-based.")
    return NICOppSplit(dict(sorted(classes.items())), dict(train), dict(test), available, missing)


def load_scene_embeddings(directory: Path) -> np.ndarray:
    vectors = []
    for scene in SCENES:
        path = directory / f"{scene}.npz"
        with np.load(path, allow_pickle=False) as record:
            vector = record["embedding"]
            if (
                record["scene"].item() != scene or vector.shape != (TEXT_DIM,)
                or not np.isfinite(vector).all() or not np.any(vector)
            ):
                raise ValueError(f"Invalid scene embedding in {path}")
            vectors.append(vector.astype(np.float32))
    return np.stack(vectors)


def load_pixels(paths, resolution: int) -> np.ndarray:
    """Return RGB crops in VAE input format (N, 3, H, W), scaled to [-1, 1]."""
    images = []
    for path in paths:
        try:
            with Image.open(path) as image:
                image = ImageOps.fit(image.convert("RGB"), (resolution, resolution), Image.Resampling.BICUBIC)
                images.append(np.asarray(image, dtype=np.float32))
        except OSError as exc:
            raise ValueError(f"Cannot decode NICO++ image {path}: {exc}") from exc
    return np.stack(images).transpose(0, 3, 1, 2) / 127.5 - 1.0


def sample_pairs(groups, pairs_per_step, positives_per_pair, rng):
    pairs = sorted(groups)
    indices = rng.choice(len(pairs), pairs_per_step, replace=pairs_per_step > len(pairs))
    chosen = np.asarray([pairs[index] for index in indices], dtype=np.int32)
    paths = []
    for index in indices:
        candidates = groups[pairs[index]]
        samples = rng.choice(
            len(candidates), positives_per_pair, replace=positives_per_pair > len(candidates)
        )
        paths.extend(candidates[sample] for sample in samples)
    return chosen[:, 0], chosen[:, 1], paths
