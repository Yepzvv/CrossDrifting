"""Create a paired original/final NICO++ sample sheet for visual inspection."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--prototypes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--classes", nargs="+", required=True)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    names = list(json.loads(args.prototypes.read_text(encoding="utf-8")))
    if len(args.classes) != len(set(args.classes)) or not set(args.classes) <= set(names):
        parser.error("Classes must be unique NICO names.")
    if args.index < 0:
        parser.error("Index must be nonnegative.")
    header = 32
    row_height = 282
    canvas = Image.new("RGB", (512, header + row_height * len(args.classes)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 9), "Original", fill="black")
    draw.text((268, 9), "Final routed", fill="black")
    for row, name in enumerate(args.classes):
        label = names.index(name)
        filename = f"{label:02d}_{args.index:04d}.png"
        top = header + row * row_height
        for col, directory in enumerate((args.original, args.candidate)):
            with Image.open(directory / filename) as image:
                canvas.paste(image.convert("RGB"), (col * 256, top))
        draw.text((8, top + 260), f"{name} / sample {args.index}", fill="black")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
