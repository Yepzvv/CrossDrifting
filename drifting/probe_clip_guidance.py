"""Probe CLIP scene guidance while constraining category and latent change."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
if os.environ.get("CROSSDRIFTING_SITE_PACKAGES"):
    sys.path.append(os.environ["CROSSDRIFTING_SITE_PACKAGES"])
from diffusers import AutoencoderKL
from diffusers.models.modeling_pytorch_flax_utils import load_flax_checkpoint_in_pytorch_model
from flax.serialization import from_bytes
from flax.traverse_util import flatten_dict
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from dataset.nicopp import SCENES
from evaluate_checkpoint_semantics import SCENE_PROMPTS, tensor_value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latents", type=Path, required=True)
    parser.add_argument("--vae", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--max-ratio", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--delta-size", type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    device = torch.device("cuda:0")
    config = json.loads((args.vae / "config.json").read_text(encoding="utf-8"))
    vae = AutoencoderKL.from_config(config)
    weights_path = args.vae / "diffusion_flax_model.msgpack"
    vae = load_flax_checkpoint_in_pytorch_model(vae, str(weights_path))
    flax_weights = flatten_dict(from_bytes(None, weights_path.read_bytes()), sep=".")
    state = vae.state_dict()
    attention_names = {"query": "to_q", "key": "to_k", "value": "to_v",
                       "proj_attn": "to_out.0"}
    mapped = 0
    for key, value in flax_weights.items():
        if ".attentions_0." not in key:
            continue
        for old, new in attention_names.items():
            if f".{old}." not in key:
                continue
            target = key.replace(".attentions_0.", ".attentions.0.").replace(f".{old}.", f".{new}.")
            target = target.replace(".kernel", ".weight")
            array = np.asarray(value).T if key.endswith(".kernel") else np.asarray(value)
            if target not in state or tuple(state[target].shape) != tuple(array.shape):
                raise ValueError(f"Cannot map Flax VAE attention weight {key} to {target}.")
            state[target] = torch.from_numpy(array.copy())
            mapped += 1
    if mapped != 16:
        raise ValueError(f"Expected 16 Flax VAE attention weights, mapped {mapped}.")
    vae.load_state_dict(state, strict=True)
    vae = vae.to(device).eval()
    vae.requires_grad_(False)
    clip_id = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
    processor = CLIPProcessor.from_pretrained(clip_id, use_fast=False, local_files_only=True)
    clip = CLIPModel.from_pretrained(clip_id, use_safetensors=True,
                                    local_files_only=True).to(device).eval()
    clip.requires_grad_(False)
    names = ["kangaroo", "dolphin", "sailboat", "pumpkin", "gun", "sheep", "tent",
             "mailbox", "cactus", "car", "spider", "tortoise", "fox", "lion",
             "elephant", "racket", "umbrella", "crab", "giraffe", "chair"]
    labels = torch.tensor([0, 5, 12, 14], device=device)
    scene_id = SCENES.index("grass")

    def text_features(prompts):
        tokens = processor(text=prompts, padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            return F.normalize(tensor_value(clip.get_text_features(**tokens)).float(), dim=-1)

    class_text = text_features([f"a photo of a {name}." for name in names])
    scene_text = text_features([SCENE_PROMPTS[scene].format(name=names[i])
                                for i in labels.tolist() for scene in SCENES]).reshape(4, len(SCENES), -1)
    base = torch.from_numpy(np.load(args.latents).transpose(0, 3, 1, 2)).float().to(device)
    delta = torch.nn.Parameter(torch.zeros((base.shape[0], base.shape[1],
                                            args.delta_size, args.delta_size), device=device))
    optimizer = torch.optim.Adam([delta], lr=args.lr)
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device)[None, :, None, None]
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device)[None, :, None, None]

    def forward():
        residual = F.interpolate(delta, size=base.shape[-2:], mode="bicubic", align_corners=False)
        base_rms = base.square().mean(dim=(1, 2, 3), keepdim=True).sqrt()
        ratio = residual.square().mean(dim=(1, 2, 3), keepdim=True).add(1e-8).sqrt() / base_rms
        bounded = residual * (args.max_ratio / ratio).clamp(max=1.0)
        pixels = vae.decode((base + bounded) / 0.18215).sample
        image = F.interpolate(((pixels + 1) / 2).clamp(0, 1), size=(224, 224),
                              mode="bicubic", align_corners=False)
        image = (image - mean) / std
        features = F.normalize(tensor_value(clip.get_image_features(pixel_values=image)).float(), dim=-1)
        class_scores = 50 * features @ class_text.T
        scene_scores = 50 * torch.einsum("nd,nsd->ns", features, scene_text)
        return pixels, class_scores, scene_scores, ratio.mean(), residual

    def report(step, pixels, class_scores, scene_scores, ratio):
        rgb = ((pixels.detach().float().cpu().clamp(-1, 1) + 1) * 127.5).round().byte().numpy()
        for name, image in zip([names[i] for i in labels.tolist()], rgb):
            Image.fromarray(image.transpose(1, 2, 0)).save(args.output / f"step_{step:03d}_{name}.png")
        result = {"step": step, "class_top1": float((class_scores.argmax(-1) == labels).float().mean()),
                  "grass_scene_top1": float((scene_scores.argmax(-1) == scene_id).float().mean()),
                  "mean_grass_margin": float((scene_scores[:, scene_id] - scene_scores.masked_fill(
                      F.one_hot(torch.full_like(labels, scene_id), len(SCENES)).bool(), -1e9).max(-1).values).mean()),
                  "latent_ratio": float(ratio)}
        print(json.dumps(result), flush=True)
        return result

    results = []
    for step in range(args.steps + 1):
        pixels, class_scores, scene_scores, ratio, residual = forward()
        if step % 5 == 0 or step == args.steps:
            results.append(report(step, pixels, class_scores, scene_scores, ratio))
        if step == args.steps:
            break
        loss = (F.cross_entropy(class_scores, labels) * 2
                + F.cross_entropy(scene_scores, torch.full_like(labels, scene_id))
                + 2 * ((residual / base.square().mean().sqrt()) ** 2).mean())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(delta.grad).all():
            raise FloatingPointError(f"Non-finite CLIP guidance gradient at step {step}.")
        optimizer.step()
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
