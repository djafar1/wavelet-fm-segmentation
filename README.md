# Wavelet-Based Biomedical Segmentation with Foundation Models

This project studies frequency-separated adaptation of pretrained vision encoders for 2D biomedical image segmentation.

## Pipeline

A one-level Haar transform separates each image into low- and high-frequency components. DINOv3 or MedDINOv3 extracts features from LL, while a trainable ResNet or TinyViT processes LH, HL, and HH. Feature fusion and a shared segmentation decoder produce image-sized predictions. The foundation encoder is either frozen or adapted with LoRA.

Image → Haar DWT → {LL → foundation encoder; LH/HL/HH → detail encoder} → fusion → segmentation

## Experiments

We compare whole-image frozen and LoRA baselines with wavelet models under the same segmentation protocol. RGB-detail branches control for the additional encoder. Ablations vary the detail encoder, fusion strategy, and LoRA adaptation.

## Evaluation

The study evaluates segmentation overlap and boundary accuracy alongside trainable parameters, memory, and runtime. It tests whether explicit frequency separation provides benefits beyond an additional spatial detail branch.


## Direct-HF A-G study

The isolated `mostafa_direct_hf_ag_v1` route compares RGB448, antialiased RGB224, LL-only, and raw-HF or HF-energy residuals before or after the unchanged SegDINO-v2 head. Early fusion shares one3x3 convolution across the four native DINO feature maps. Late fusion operates once on final logits. The LL224 routes bridge14-to28 only with external bilinear interpolation after the original token projections. Haar and HF preparation use FP32; training uses native BF16 autocast and FP32 BCE+Dice loss.

The seven `configs/mostafa_direct_hf_*.yaml` arm files share the original200-epoch, batch8, seed0 LoRA recipe. Dataset/checkpoint/output paths are supplied externally:

```bash
python run.py train --config configs/mostafa_direct_hf_D_early_raw9.yaml --paths /path/to/storage.yaml --output /path/to/new-empty-run
```

Research reports, exact frozen study snapshots, data-membership/config identities and remote checkpoint locations are maintained in the sibling private `wavelet-fm-segmentation-work` repository. Weights and medical images are external inputs. See the SegDINO-v2 and DINOv3 vendor notices for upstream attribution.
