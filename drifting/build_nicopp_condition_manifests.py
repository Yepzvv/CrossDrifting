"""Build disjoint NICO++ train, seen-scene validation, and held-out test lists."""

import argparse
from collections import Counter
import json
from pathlib import Path

from dataset.nicopp import SCENES, load_split


SCENE_PROMPTS = {
    "autumn": "a photo of {article} {name} in autumn.",
    "dim": "a dimly lit photo of {article} {name}.",
    "grass": "a photo of {article} {name} on grass.",
    "outdoor": "a photo of {article} {name} outdoors.",
    "rock": "a photo of {article} {name} among rocks.",
    "water": "a photo of {article} {name} in water.",
}


def read_manifest(dataset: Path, scene: str, source: str, classes: dict):
    manifest = dataset / "splits" / f"{scene}_{source}.txt"
    records = []
    seen = set()
    for number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        relative, label_text = line.rsplit(maxsplit=1)
        path = Path(relative)
        label = int(label_text)
        if (len(path.parts) != 3 or path.parts[0] != scene or ".." in path.parts
                or path in seen or label not in classes or path.parts[1] != classes[label]):
            raise ValueError(f"Invalid record in {manifest}:{number}: {line}")
        seen.add(path)
        if not (dataset / path).is_file():
            raise FileNotFoundError(dataset / path)
        name = classes[label]
        article = "an" if name[0].lower() in "aeiou" else "a"
        records.append({"image": path.as_posix(), "class_id": label,
                        "class_name": name, "scene_id": SCENES.index(scene),
                        "scene": scene,
                        "prompt": SCENE_PROMPTS[scene].format(article=article, name=name)})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--held-out", choices=SCENES, default="grass")
    parser.add_argument("--include-heldout-train-as-final", action="store_true",
                        help="Reserve the held-out scene's official train split for final evaluation only.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a new output directory: {args.output}")
    split = load_split(args.dataset, args.held_out)
    if any(split.missing.values()):
        raise ValueError("NICO++ has missing files in the training or held-out manifests.")
    partitions = {"train": [], "validation": [], "held_out_test": []}
    if args.include_heldout_train_as_final:
        partitions["held_out_final"] = []
    excluded_held_out_train = 0
    for scene in SCENES:
        if scene == args.held_out:
            final_records = read_manifest(args.dataset, scene, "train", split.classes)
            excluded_held_out_train = len(final_records)
            if args.include_heldout_train_as_final:
                partitions["held_out_final"] = final_records
            partitions["held_out_test"] = read_manifest(args.dataset, scene, "test", split.classes)
        else:
            partitions["train"].extend(read_manifest(args.dataset, scene, "train", split.classes))
            partitions["validation"].extend(read_manifest(args.dataset, scene, "test", split.classes))

    paths = [record["image"] for records in partitions.values() for record in records]
    if len(paths) != len(set(paths)):
        raise ValueError("Training, validation, and held-out images overlap.")
    if (len(partitions["train"]) != sum(split.available[scene] for scene in SCENES if scene != args.held_out)
            or len(partitions["held_out_test"]) != split.available[args.held_out]
            or (args.include_heldout_train_as_final
                and len(partitions["held_out_final"]) != excluded_held_out_train)):
        raise ValueError("Manifest counts do not match the repository's NICO++ split loader.")
    expected_train = {(label, scene) for label in split.classes for scene in SCENES if scene != args.held_out}
    expected_test = {(label, args.held_out) for label in split.classes}
    missing_validation_groups = []
    expected_partitions = [("train", expected_train), ("validation", expected_train),
                           ("held_out_test", expected_test)]
    if args.include_heldout_train_as_final:
        expected_partitions.append(("held_out_final", expected_test))
    for partition, expected in expected_partitions:
        found = {(record["class_id"], record["scene"]) for record in partitions[partition]}
        if partition == "validation":
            if not found <= expected:
                raise ValueError(f"Unexpected class-scene groups in {partition}: {found - expected}")
            missing_validation_groups = [f"{label:02d}_{scene}" for label, scene in sorted(expected - found)]
        elif found != expected:
            raise ValueError(f"Missing class-scene groups in {partition}: {expected - found}")

    args.output.mkdir(parents=True)
    summary = {"dataset": str(args.dataset.resolve()), "held_out": args.held_out,
               "classes": split.classes, "excluded_held_out_train": excluded_held_out_train,
               "missing_validation_groups": missing_validation_groups,
               "counts": {partition: len(records) for partition, records in partitions.items()},
               "per_group": {partition: {f"{label:02d}_{scene}": count
                                         for (label, scene), count in sorted(Counter(
                                             (r["class_id"], r["scene"]) for r in records).items())}
                             for partition, records in partitions.items()}}
    for partition, records in partitions.items():
        with (args.output / f"{partition}.jsonl").open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=True) + "\n")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print({"counts": summary["counts"], "excluded_held_out_train": excluded_held_out_train,
           "groups": {part: len(groups) for part, groups in summary["per_group"].items()},
           "missing_validation_groups": missing_validation_groups}, flush=True)


if __name__ == "__main__":
    main()
