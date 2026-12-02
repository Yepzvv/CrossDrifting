"""Evaluate equal-count NICO++ generations against a condition manifest."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image, ImageOps
from pytorch_fid.fid_score import get_activations
from pytorch_fid.inception import InceptionV3
from transformers import CLIPModel, CLIPProcessor

from build_nicopp_condition_manifests import SCENE_PROMPTS
from dataset.nicopp import SCENES
from evaluate_checkpoint_semantics import encode_images, encode_texts
from fid_nicopp import class_fid


FLAT_NAME = re.compile(r"^(\d{2})_(\d+)\.png$")


def load_reference(manifest, dataset):
    records = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    if not records:
        raise ValueError("Reference manifest is empty.")
    names = {}
    real_paths = []
    groups = []
    for row in records:
        label, name, scene = int(row["class_id"]), row["class_name"], row["scene"]
        if scene not in SCENES or names.setdefault(label, name) != name:
            raise ValueError(f"Invalid class or scene in reference: {row}")
        path = dataset / row["image"]
        if not path.is_file() or Path(row["image"]).parts[:2] != (scene, name):
            raise ValueError(f"Missing or mismatched reference image: {path}")
        real_paths.append(path)
        groups.append((label, scene))
    if sorted(names) != list(range(len(names))) or len(set(real_paths)) != len(real_paths):
        raise ValueError("Reference classes must be contiguous and image paths unique.")
    return records, real_paths, groups, [names[index] for index in sorted(names)]


def find_generated(root, expected, names):
    paths = sorted(root.rglob("*.png"))
    if not paths:
        raise ValueError(f"No generated PNGs in {root}.")
    scenes = {scene for _, scene in expected}
    actual = {}
    for path in paths:
        relative = path.relative_to(root)
        if len(relative.parts) == 1:
            match = FLAT_NAME.fullmatch(path.name)
            if match is None or len(scenes) != 1:
                raise ValueError(f"Flat layout requires one scene and NN_index.png: {path}")
            group = (int(match.group(1)), next(iter(scenes)))
        elif len(relative.parts) == 3:
            scene, name, _ = relative.parts
            if scene not in SCENES or name not in names:
                raise ValueError(f"Unknown scene or class in generated path: {path}")
            group = (names.index(name), scene)
        else:
            raise ValueError(f"Expected flat or scene/class/image.png layout: {path}")
        actual.setdefault(group, []).append(path)
    expected_counts = Counter(expected)
    actual_counts = {group: len(images) for group, images in actual.items()}
    if actual_counts != dict(expected_counts):
        missing = {str(k): (v, actual_counts.get(k, 0)) for k, v in expected_counts.items()
                   if actual_counts.get(k, 0) != v}
        extra = {str(k): v for k, v in actual_counts.items() if k not in expected_counts}
        raise ValueError(f"Generated condition counts differ: mismatched={missing}, extra={extra}")
    ordered = []
    counters = Counter()
    for group in expected:
        ordered.append(actual[group][counters[group]])
        counters[group] += 1
    return ordered, actual_counts


def inception_features(paths, model, batch_size):
    return get_activations(paths, model, batch_size=batch_size, dims=2048,
                           device="cpu", num_workers=4)


def real_inception_features(real_paths, generated_size, manifest_hash, cache_dir,
                            model, batch_size):
    cache = cache_dir / f"inception_{manifest_hash[:16]}_{generated_size[0]}x{generated_size[1]}.npz"
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as record:
            if (record["manifest_hash"].item() != manifest_hash
                    or record["resolution"].tolist() != list(generated_size)
                    or len(record["features"]) != len(real_paths)):
                raise ValueError(f"Invalid reference cache: {cache}")
            return np.asarray(record["features"])
    with TemporaryDirectory(dir=cache_dir) as temporary:
        cropped = []
        for index, path in enumerate(real_paths):
            target = Path(temporary) / f"{index:05d}.png"
            with Image.open(path) as image:
                ImageOps.fit(image.convert("RGB"), generated_size,
                             Image.Resampling.BICUBIC).save(target)
            cropped.append(target)
        features = inception_features(cropped, model, batch_size)
    np.savez(cache, features=features, manifest_hash=manifest_hash,
             resolution=np.asarray(generated_size))
    return features


def clip_scores(features, labels, scenes, names, model, processor):
    articles = ["an" if name[0].lower() in "aeiou" else "a" for name in names]
    class_text = encode_texts(model, processor,
                              [f"a photo of {article} {name}."
                               for article, name in zip(articles, names)])
    scene_text = encode_texts(model, processor,
                              [SCENE_PROMPTS[scene].format(article=article, name=name)
                               for article, name in zip(articles, names) for scene in SCENES]
                              ).reshape(len(names), len(SCENES), -1)
    class_logits = features @ class_text.T
    scene_logits = np.einsum("nd,nsd->ns", features, scene_text[labels])
    class_correct = class_logits.argmax(axis=1) == labels
    scene_correct = scene_logits.argmax(axis=1) == scenes
    return {"class_top1": float(class_correct.mean()),
            "scene_top1": float(scene_correct.mean()),
            "joint_top1": float((class_correct & scene_correct).mean())}, class_correct, scene_correct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--generated-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--clip-model", default="laion/CLIP-ViT-B-32-laion2B-s34B-b79K")
    parser.add_argument("--check-layout", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or (not args.check_layout and (args.output is None or args.cache_dir is None)):
        parser.error("Positive batch size, output, and cache directory are required.")
    records, real_paths, groups, names = load_reference(args.manifest, args.dataset)
    generated, counts = find_generated(args.generated_dir, groups, names)
    print({"images": len(generated), "classes": len(names), "groups": len(counts),
           "per_group_equal": True}, flush=True)
    if args.check_layout:
        return
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(args.cache_dir / "torch_hub"))
    torch.set_num_threads(8)
    with Image.open(generated[0]) as image:
        resolution = image.size
    for path in generated[1:]:
        with Image.open(path) as image:
            if image.size != resolution:
                raise ValueError(f"Generated images have mixed resolutions: {path}")
    inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to("cpu").eval()
    manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    real_features = real_inception_features(real_paths, resolution, manifest_hash,
                                            args.cache_dir, inception, args.batch_size)
    fake_features = inception_features(generated, inception, args.batch_size)
    labels = np.asarray([label for label, _ in groups], dtype=np.int32)
    scenes = np.asarray([SCENES.index(scene) for _, scene in groups], dtype=np.int32)
    per_class = {}
    for label, name in enumerate(names):
        selected = labels == label
        per_class[name] = {"fid": class_fid(real_features[selected], fake_features[selected]),
                           "real_count": int(selected.sum()), "generated_count": int(selected.sum())}
    per_group = {}
    for (label, scene), count in sorted(counts.items()):
        selected = (labels == label) & (scenes == SCENES.index(scene))
        if count >= 2:
            per_group[f"{names[label]}_{scene}"] = {"fid": class_fid(
                real_features[selected], fake_features[selected]), "count": count}
    processor = CLIPProcessor.from_pretrained(args.clip_model, use_fast=False)
    clip = CLIPModel.from_pretrained(args.clip_model, use_safetensors=True).eval()
    real_clip = encode_images(clip, processor, real_paths, args.batch_size)
    fake_clip = encode_images(clip, processor, generated, args.batch_size)
    real_metrics, real_class_correct, real_scene_correct = clip_scores(
        real_clip, labels, scenes, names, clip, processor)
    fake_metrics, class_correct, scene_correct = clip_scores(
        fake_clip, labels, scenes, names, clip, processor)
    for label, name in enumerate(names):
        selected = labels == label
        per_class[name]["clip_class_top1"] = float(class_correct[selected].mean())
        per_class[name]["clip_scene_top1"] = float(scene_correct[selected].mean())
        per_class[name]["real_clip_class_top1"] = float(real_class_correct[selected].mean())
        per_class[name]["real_clip_scene_top1"] = float(real_scene_correct[selected].mean())
    result = {"reference_manifest": str(args.manifest.resolve()),
              "manifest_sha256": manifest_hash, "generated_dir": str(args.generated_dir.resolve()),
              "images": len(generated), "groups": len(counts), "classes": names,
              "fid_class_macro": float(np.mean([entry["fid"] for entry in per_class.values()])),
              "fid_group_macro": float(np.mean([entry["fid"] for entry in per_group.values()])),
              "clip_class_macro": float(np.mean([entry["clip_class_top1"] for entry in per_class.values()])),
              "clip_scene_macro": float(np.mean([entry["clip_scene_top1"] for entry in per_class.values()])),
              "per_class": per_class, "per_group": per_group,
              "clip_generated": fake_metrics, "clip_real_reference": real_metrics,
              "clip_model": args.clip_model}
    if not np.isfinite([result["fid_class_macro"], result["fid_group_macro"]]).all():
        raise FloatingPointError("FID metrics are non-finite.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({"fid_class_macro": result["fid_class_macro"],
           "fid_group_macro": result["fid_group_macro"],
           "clip_generated": fake_metrics}, flush=True)


if __name__ == "__main__":
    main()
