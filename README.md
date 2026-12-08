# CrossDrifting

## Zero-Shot Cross-Scene Image Generation with Drifting Models

[![Project](https://img.shields.io/badge/project-Generative%20AI-blue)](./)
[![Task](https://img.shields.io/badge/task-zero--shot%20scene%20generation-orange)](./)

> Can a class-conditional, one-step image generator place familiar object categories in unseen scenes without adapting to images from the target scene?

CrossDrifting extends [Drifting Model](https://arxiv.org/abs/2602.04770) to zero-shot cross-scene image generation on a multi-scene subset of NICO++.

[Code Repository](https://github.com/Yepzvv/CrossDrifting) · [Method Overview](#method-overview) · [Results](#results)

<p align="center">
  <img src="./assets/fox-scenes.png" alt="Fox examples across six scenes" width="768" />
</p>

## Motivation

The original Drifting Model controls image content through class labels, but a class label alone does not specify the surrounding environment. For a condition such as `Fox + Grass`, successful generation requires both:

1. Scene consistency: the image exhibits the visual attributes of `Grass`.
2. Object preservation: the subject remains a `Fox` throughout scene adaptation.

We hold out `Grass` as an unseen test scene. During downstream training, the model observes images from other scenes; at inference, it receives only the target scene name or description. Here, **zero-shot means that target-scene images are excluded from downstream adaptation**. It does not imply that related visual concepts were absent from pretraining.

## Method Overview

CrossDrifting adds three complementary components to a pretrained one-step generator.

### 1. Transferable Scene Semantics

Discrete scene IDs provide learned representations only for scenes observed during training. We use an LLM to expand each scene name into a description of visible attributes, such as lighting, terrain, and background texture. A frozen text encoder produces a continuous scene embedding, which a trainable Scene Adapter maps into the generator's conditioning space. An unseen scene can therefore be represented through its semantics without learning a separate embedding for `Grass`.

### 2. Joint Class–Scene Conditional Drifting Alignment

Adding a scene input alone does not ensure that the generated distribution matches the intended environment. For each observed class–scene combination `(c, s)`, we extract frozen MAE features from real and generated samples and estimate a conditional drifting direction. A drifting regression objective aligns the student's conditional distribution with the corresponding real distribution. This supervision operates during training and adds no iterative refinement at inference.

### 3. Class-Semantic Preservation

Scene alignment can change object appearance and weaken class identity. We retain the original pretrained generator as a frozen teacher and feed the teacher and student the same class label and random noise. Their outputs pass through the same frozen VAE and distillation classifier to obtain class probabilities. A KL divergence loss encourages the student to preserve the teacher's class semantics while allowing the scene to change.

Only the student generator and Scene Adapter are updated. The teacher, MAE, and classifier are unnecessary at inference.

## Training and Inference

### Training

```text
Scene description ──> Frozen text encoder ──> Scene Adapter
                                                  │
Class c + Noise z ─────────────────────────> Student Generator
                                                  │
                                         Generated latent
                                         /              \
                            Frozen MAE features     Frozen VAE + classifier
                                     │                       │
                        Conditional drifting loss    KL class-preservation loss
                                     │                       │
                                     └───────────┬───────────┘
                                                 ▼
                                   L = L_drift + λ_KL L_KL
```

The drifting target uses real and generated features from the same observed class–scene group. The KL target comes from the frozen teacher, conditioned on the same class and noise as the student.

The student generator and Scene Adapter are trainable. The teacher generator, MAE feature encoder, VAE, text encoder, and distillation classifier remain frozen.

### Inference

```text
Unseen-scene description ──> Text encoder ──> Scene Adapter
                                                  │
Class c + Noise z ─────────────────────────> Student Generator
                                           (one forward pass)
                                                  │
                                              VAE decoder
                                                  │
                                             Output image
```

Inference requires no target-scene images, teacher, drifting field, or classifier. The generator retains the one-step generation structure of Drifting Model.

## Experimental Setup

- **Dataset:** a NICO++ subset containing 20 object categories and 6 scenes.
- **Scene split:** `Autumn / Dim / Rock / Water` for training, `Outdoor` for validation, and `Grass` for testing.
- **Backbone:** pretrained `latent_L_sota` generator, `mae_latent_640` feature encoder, and latent-space decoder.
- **Comparisons:** Original Drifting, Scene ID, Text Embedding, Ours w/o KL, and Ours Full.
- **Metrics:** FID, KID, Scene Accuracy, Object Accuracy, and Joint Accuracy. Joint Accuracy requires both the object and scene predictions to be correct for the same sample.

Valid comparisons require consistent class–scene combinations, sample counts, random seeds, real reference sets, preprocessing, and evaluators. The results below are taken from the current course report; reproduction requires the corresponding checkpoints and evaluation records.

## Results

<p align="center">
  <img src="./assets/qualitative-comparison.png" alt="Qualitative comparison of Original, w/o KL, and Ours for fox, car, and elephant" width="571" />
</p>

Qualitative examples for fox, car, and elephant. Columns show Original, w/o KL, and Ours. These examples illustrate object identity and scene appearance; they are not strictly paired ablations because some training configurations and random seeds differ.

Reported results on the held-out `Grass` scene:

| Method | FID ↓ | KID ↓ | Scene Acc ↑ | Object Acc ↑ | Joint Acc ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Drifting | 61.7 | 34.9 | 0.328 | 0.880 | 0.288 |
| Scene ID | 59.1 | 33.5 | 0.346 | 0.873 | 0.300 |
| Text Embedding | 50.5 | 25.7 | 0.682 | 0.866 | 0.594 |
| Ours w/o KL | 47.8 | 23.1 | 0.723 | 0.621 | 0.579 |
| **Ours Full** | **45.0** | **22.7** | **0.788** | **0.892** | **0.689** |

The reported results suggest that continuous scene semantics improve unseen-scene control over discrete scene IDs. Joint conditional drifting further improves scene consistency but can degrade object identity. With KL preservation, Object Accuracy increases from `0.621` to `0.892`, and Joint Accuracy reaches `0.689`.

These observations depend on a consistent evaluation protocol. The reported FID values are not directly comparable to ImageNet results from the original Drifting Model paper.

## Repository Structure

```text
.
├── README.md
├── assets/                 # Scene examples and qualitative comparison
├── drifting/               # Model implementation, training, and evaluation
│   ├── configs/            # Generator and MAE configurations
│   ├── dataset/            # Dataset and latent-space utilities
│   ├── models/             # Generator and feature encoders
│   ├── finetune_nicopp.py
│   ├── finetune_nicopp_preserve.py
│   ├── evaluate_nicopp_generated.py
│   ├── requirements.txt
│   └── README.md           # Backbone documentation
├── dataset/                # Dataset placeholder
├── model_param/            # Pretrained checkpoint placeholders
└── scene_embeddings/       # Precomputed scene embeddings
```

See the [backbone README](./drifting/README.md) for its documentation and the [dependency list](./drifting/requirements.txt) for required packages. The reported experimental configurations still need to be matched to specific scripts, checkpoints, and evaluation records.

## Resources

- [Generative Modeling via Drifting](https://arxiv.org/abs/2602.04770)
- [Pretrained weights](https://huggingface.co/Goodeat/drifting)
- [NICO++ dataset](https://huggingface.co/datasets/2018LZY/NICOplusplus)

## Reproducibility Status

The repository contains training and evaluation code, but the exact commands and configurations used for the reported results have not yet been verified against the course experiment records. Batch sizes, learning rates, training steps, random seeds, and the mapping between checkpoints and evaluation files remain to be documented. The KID scaling convention also needs clarification. The table has not yet been reconciled with the original evaluation records, and means and standard deviations across multiple seeds are unavailable.

The project adapts a pretrained generator to downstream scene conditions; it does not reproduce full ImageNet pretraining from scratch. One-step generation refers to a single generator forward pass. Text encoding and VAE decoding remain separate operations.

## Acknowledgments

We thank Drifting Model, NICO++, and the related open-source projects for providing the foundations of this work. CrossDrifting is a final research project for the Introduction to Generative Artificial Intelligence course.

---

**Status:** Course experimental version · **Last updated:** December 8, 2026
