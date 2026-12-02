"""Arrange generated PNG samples in a labeled contact sheet."""

import argparse
from math import ceil
from pathlib import Path

from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--title", default="Generated samples")
    args = parser.parse_args()
    paths = sorted(args.images.glob("*.png"))
    if not paths or args.columns < 1:
        parser.error("Expected PNG images and a positive column count.")
    with Image.open(paths[0]) as first:
        width, height = first.size
    label_height = 24
    title_height = 34
    sheet = Image.new("RGB", (width * args.columns,
                              title_height + ceil(len(paths) / args.columns) * (height + label_height)),
                      "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 10), args.title, fill="black")
    for index, path in enumerate(paths):
        x = index % args.columns * width
        y = title_height + index // args.columns * (height + label_height)
        with Image.open(path) as image:
            if image.size != (width, height):
                raise ValueError(f"Image size differs: {path}")
            sheet.paste(image.convert("RGB"), (x, y))
        draw.text((x + 6, y + height + 4), path.stem, fill="black")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
