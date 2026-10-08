# DINOv3 runtime attribution

Copyright (c) Meta Platforms, Inc. and affiliates.

The ViT runtime in this directory derives from [DINOv3](https://github.com/facebookresearch/dinov3), revision `6876159a11b4df116f30f667f8c9888617df0751`, and is distributed under the accompanying DINOv3 License Agreement in [LICENSE.md](LICENSE.md).

Changes comprise namespaced imports, a minimal package initializer and utility dependency closure, and removal of two global Torch Dynamo tuning assignments from `block.py`. Encoder and attention computations are preserved.

The MedDINOv3 profile follows [MedDINOv3](https://github.com/ricklisz/MedDINOv3), revision `a2460c2547899283446e520b84523454f7e25608`. Its encoder layers are identical to the corresponding DINOv3 layers. Its released CT encoder uses distinct constructor parameters and a teacher/backbone checkpoint layout.

References: DINOv3, Meta AI (2025); Li et al., *MedDINOv3: How to adapt vision foundation models for medical image segmentation?*, arXiv:2509.02379 (2025).
