# Wavelet segmentation with DINOv3

We studied whether separating low and high image frequencies could preserve segmentation quality at lower training cost. The project is finished and shelved. It includes RGB and LL-only baselines, learned HF encoders and fusion, fixed interpolation, and the final raw-HF/energy experiments A-G on Kvasir-SEG and BUSI.

**Across the configurations tested, we did not find a wavelet variant that consistently improved segmentation over the full-resolution RGB baseline while also delivering a substantial training-time reduction. Some variants reduced peak memory or improved individual metrics.**

The final phase compared 14 independent seed-0 LoRA runs with 14 freshly trained models using the original, fully frozen DINO encoder. Removing LoRA lowered Dice in all 14 pairs. These are validation-selected, single-seed results. See [results and limitations](docs/RESULTS.md) and the [chronological experiments](docs/EXPERIMENTS.md).

## Install and prepare inputs

Use Python 3.12 and a compatible NVIDIA/CUDA driver. The recorded B200 stack used PyTorch 2.8.0+cu128 and CUDA 12.8.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Obtain the original ViT-B/16 LVD weights and dataset archives under their providers' terms, using the [input instructions](docs/DATA.md). No weights or medical images are distributed here. The recorded TRAIN/VAL membership and input hashes are included; no new split is sampled.

```bash
python scripts/prepare_data.py --dataset kvasir --input /external/Kvasir-SEG --output /external/kvasir
python scripts/prepare_data.py --dataset busi --input /external/BUSI --output /external/busi
```

Copy [the path template](configs/paths.ag.example.yaml) outside the checkout, set your foundation/data/manifest paths, and use a separate file for each dataset. The preparation commands create only TRAIN/VAL masks and manifests.

## Run and evaluate

A is full RGB448. G is LL224 with a three-channel HF-energy residual on the final logits. All four DINO taps and the SegDINO-v2 head are retained.

```bash
python run.py validate --config configs/direct_hf_G_late_energy3.yaml
python run.py train --config configs/direct_hf_A_rgb448.yaml --paths /external/kvasir.yaml --output /external/runs/kvasir-A-lora
python run.py train --config configs/direct_hf_G_late_energy3.yaml --paths /external/kvasir.yaml --output /external/runs/kvasir-G-lora
python run.py train --config configs/direct_hf_frozen_G_late_energy3.yaml --paths /external/kvasir.yaml --output /external/runs/kvasir-G-frozen
python scripts/run_ag.py --mode frozen --paths /external/busi.yaml --output-root /external/runs/busi-frozen
# The matrix command prints seven commands. Add --execute to train them.
python run.py evaluate --run /external/runs/kvasir-G-frozen --checkpoint best --split validation
```

Use --mode lora for the matching seven LoRA configurations. Do not change only --adapter on a LoRA study config: frozen configs also select the explicit frozen study version. See [experiment details](docs/EXPERIMENTS.md) for earlier families and HD95 definitions.

## Rebuild tables without training

```bash
python scripts/regenerate_tables.py --output /external/regenerated-tables
```

This stdlib-only command reads the 28 saved measurements in results/ag_measurements.json. It needs neither PyTorch, datasets, checkpoints nor a GPU. [Compact results](docs/RESULTS.md) distinguish full 200-epoch minutes from controlled B8 update milliseconds and B1 inference.

Preserved research notes, exact historical configs/snapshots and failure evidence are in the separate private [work repository](https://github.com/djafar1/wavelet-fm-segmentation-work). This code repository is also private until its owner changes visibility. Third-party licenses and notices remain under third_party; see [attribution](docs/ATTRIBUTION.md).

The final release uses method-based names. See [release naming and historical reproducibility](docs/REPRODUCIBILITY.md) for the relationship to the original audited training snapshots.
