"""Rank ImageNet class prototypes for NICO++ classes using frozen CLIP text features."""

import json
from pathlib import Path

import numpy as np
from torchvision.models import ResNet50_Weights
from transformers import CLIPModel, CLIPProcessor

from dataset.nicopp import load_split
from evaluate_checkpoint_semantics import encode_texts


def main():
    root = Path(__file__).resolve().parent.parent
    names = list(load_split(root / "dataset" / "NICOpp", "grass").classes.values())
    imagenet = ResNet50_Weights.DEFAULT.meta["categories"]
    processor = CLIPProcessor.from_pretrained("laion/CLIP-ViT-B-32-laion2B-s34B-b79K", use_fast=False)
    model = CLIPModel.from_pretrained("laion/CLIP-ViT-B-32-laion2B-s34B-b79K", use_safetensors=True).eval()
    source = np.concatenate([encode_texts(model, processor, [f"a photo of a {name}." for name in imagenet[i:i + 64]])
                             for i in range(0, 1000, 64)])
    target = encode_texts(model, processor, [f"a photo of a {name}." for name in names])
    ranks = target @ source.T
    result = {name: [{"imagenet_id": int(index), "name": imagenet[index], "similarity": float(ranks[label, index])}
                     for index in np.argsort(-ranks[label])[:10]] for label, name in enumerate(names)}
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
