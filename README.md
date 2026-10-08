# Wavelet-Based Biomedical Segmentation with Foundation Models

This project studies frequency-separated adaptation of pretrained vision encoders for 2D biomedical image segmentation.

## Pipeline

A one-level Haar transform separates each image into low- and high-frequency components. DINOv3 or MedDINOv3 extracts features from LL, while a trainable ResNet or TinyViT processes LH, HL, and HH. Feature fusion and a shared segmentation decoder produce image-sized predictions. The foundation encoder is either frozen or adapted with LoRA.

Image → Haar DWT → {LL → foundation encoder; LH/HL/HH → detail encoder} → fusion → segmentation

## Experiments

We compare whole-image frozen and LoRA baselines with wavelet models under the same segmentation protocol. RGB-detail branches control for the additional encoder. Ablations vary the detail encoder, fusion strategy, and LoRA adaptation.

## Evaluation

The study evaluates segmentation overlap and boundary accuracy alongside trainable parameters, memory, and runtime. It tests whether explicit frequency separation provides benefits beyond an additional spatial detail branch.
