# Experimental record

The project is finished. This is a chronology of completed phases, not a proposal to launch them again. Exact historical configs, native manifests, commands, seeds, histories, hardware, negative results and failed operational attempts are preserved in the separate work repository. Use each phase's accepted snapshot and manifest for exact reproduction; do not silently apply the final A-G recipe to older studies.

| Phase | What actually ran | Outcome / authoritative work record |
|---|---|---|
| Initial backbone and frequency controls, October8-15 | Whole-image frozen/LoRA DINOv3 and MedDINOv3, LL-only, RGB-detail controls, ResNet/TinyViT HF branches, fusion placement/refinement and boundary controls. | convergence, refinement and three-dataset-fusion-boundary artifacts retain source/seed-specific results; not all initial ideas were admitted. |
| Overnight development, October15-16 | Finite144-cell development matrix, then LL224 efficiency screening/confirmation and BUSI no-LoRA comparisons. | ucloud-overnight-20261015; ll224-efficiency-20261016/FINAL_HANDOFF.md records90 new cells plus72 reused references. Single-seed screening and multi-seed confirmation are distinct. Memory gains did not establish a consistent wavelet-specific gain. |
| Distillation, October16-18 | Resolution-distillation pilot, Kvasir seed1/2 confirmation, final fixed cosine/HF distillation comparison across Kvasir/BUSI/GlaS and both backbones. | resolution-distillation-pilot-20261016; kd-seed-confirmation-20261017; frequency-kd-final-20261017/FINAL_FINDINGS_AND_QA.md. Final phase records90 new/180 total identities and historical frozen held-out evaluations. Seeds0/1/2 and teacher/cache cost remain separate. These completed historical tests are not new TEST access during closeout. |
| SegDINO feature synthesis/projectors, October20-21 | External detail synthesis, direct/shared/late coefficient readouts and SegDINO-v2 integration. | segdino-v2-feature-synthesis-20261020T213220Z and segdino-v2-hf-projector-late-fusion-20261021T102939Z. Technical admission/proposals are distinguished from completed rows in their final status. |
| CNN-A/B/C and inverse synthesis, October22-23 | RGB448/LL224 baselines; shared per-band CNN-A/B/C; direct early/late synthesis and learned IDWT14 to28. | segdino-v2-mostafa-kvasir-ab-20261022T132447Z/final-results-20261023-v1. CNN capacity/connectivity differs; these are not causal effects of one gate alone. |
| HF28 and normalization, October23-24 | HF28 direct features to align with the fusion grid, centered HF versus canonical w/4+0.5, and w/2 alternatives. Haar/preprocessing remain FP32 while learned operations use native BF16. | segdino-v2-mostafa-hf28-20261023T114301Z, segdino-v2-hf-centered-20261023T142616Z, segdino-v2-hf-w2-20261024T061951Z. Downstream amplitude and offset affect arithmetic; BF16 relative precision is not equivalent to a fixed absolute precision floor. Preserve neutral/worse outcomes. |
| Gates, boundaries and replication, October24-25 | FGRF residual fusion variants, a separate hybrid-gating family, threshold/boundary analyses and selected seed1 replication. | mostafa-gated12-20261024T192105Z/final63-results-20261025-v3; mostafa-threshold-boundary-20261024T125918Z; kvasir-b28-seed1-replication-20261025T204111Z. FGRF is the reader-facing name of the original frequency-guided residual gate; the unrelated hybrid family is not the same method. |
| BUSI12, October26 | Twelve independently trained seed0/full200 BUSI models matching selected RGB/LL/CNN/direct/FGRF/IDWT and normalization choices. | mostafa-busi12-seed0-20261026T043948Z/output/pdf/BUSI_SEED0_12_RESULTS.md. Four interrupted full TRAIN totals remain unavailable. Row08 recovered an actual same-epoch state with explicit provenance. RGB verification was reconciled on original A100 hardware; failed A40 evidence remains intact. |
| Parameter-free HF replacement, October28 | Six new full trainings: Direct28, FGRF28, IDWT14 independently on both datasets, versus the existing CNN references. Per-band bilinear antialiased interpolation and deterministic channel j%3 repetition remove only the HF-CNN. Learned fusion/projections/IDWT readouts stay trainable. | fixed-bilinear-hf-ablation-20261028. No learned encoder parameters; 256 repeated channels are not256 learned features. Normal/HF-neutral VAL evaluations and HD95 are separate. Historical BUSI reference reproduction qualifications on original A40/A100 hardware remain explicit. |
| FGRF HF56/HF112 skips, October29 | Six new seed0 trainings:56 skip,112 skip,both on Kvasir and BUSI; reuse two verified baselines. Four bounded investigations covered HF dependency, alignment/shuffling, gate/residual use and HD95 failures. | fgrf28-hf56-hf112-20261029-v1/EXECUTION_UPDATE_20261029_ALL_SIX_AND_REPORT_COMPLETE_v1.md. Kvasir variants improved the reused FGRF baseline's Dice individually; BUSI variants remained below its current B200 baseline. Neither result establishes superiority to full RGB across datasets. |
| Simplified A-G with LoRA, November1 | Seven independent models per dataset: RGB448,RGB224,LL224,early raw9,early energy3,late raw9,late energy3; no HF-CNN, IDWT, FGRF or internal head change. | mostafa-direct-hf-ag-20261101-v1; studies/mostafa-ag-20261101; reports/mostafa-ag-20261101. Fourteen full200 seed0 runs, VAL/HD95 and isolated costs completed. |
| Fully frozen A-G, November3-4 | Fourteen NEW independent full200/B8/seed0 models, replacing only LoRA with the original frozen DINO foundation. | mostafa-ag-frozen-no-lora-20261103-v1/report-20261104-v1. All14 new quality verifications and28 paired costs passed. Six diagnostic component profiles failed; no decoder bottleneck conclusion. This is the final headline comparison. |

## Final A-G implementation

Four DINO taps are blocks [2,5,8,11] (zero-based), all768 channels. A uses RGB448 and native28 grids. B antialiased-resizes RGB to224. C-G use LL224: FP32 signed orthonormal Haar on2x-1, then LL/4+0.5 and fixed DINO normalization once. HF stays raw signed. Energy is sqrt(LH^2+HL^2+HH^2+1e-6) per image channel, computed before interpolation; invalid blocks are zeroed.

D/E share one3x3 convolution (777/771 to768 with bias) and one unrestricted scalar lambda across all four native14 feature taps. Fusion is outside frozen DINO's no-grad scope and before the existing head projections. F/G add one3x3 convolution (10/4 to1 with bias) and one lambda at the final448 logits. Lambdas start0 and are learned; BEST values are in the measurements. B-G use external parameter-free bilinear14-to28 after the four768-to256 head projections. The SegDINO-v2 source and its internal architecture were unchanged.

For frozen mode, DINO stays eval with zero trainable backbone/LoRA parameters. The trainable head/projections/fusion are outside no_grad. Fresh shared-module initialization matched the LoRA reference, and no task-adapted encoder or segmentation checkpoint initialized a new run. See RESULTS.md for all28 quality rows and cost scopes.

## Running earlier configurations

The current checkout retains explicit config families. Validate before supplying external paths:

```bash
python run.py validate --config configs/mostafa_ab_b_cnn_b_idwt.yaml
python run.py validate --config configs/mostafa_hf28_cnn_b28_option_a_direct.yaml
python run.py validate --config configs/fixed_bilinear_hf_fgrf28.yaml
python run.py validate --config configs/fgrf28_skip56_112.yaml
python run.py train --config configs/mostafa_hf28_cnn_b28_option_a_direct.yaml --paths /external/paths.yaml --output /external/runs/new-hf28
```

These are interfaces, not instructions to retrain during closeout. For a historical run, take the exact dataset/split/seed/normalization/gate overrides from its run manifest and accepted source snapshot in the work repository. Phase-specific runtime hashes differ; strict checkpoint compatibility is intentional. Historical student seeds are not all0. Some early proposal files never produced scientific results and remain labeled as such in the private archive.

## New-checkpoint HD95 evaluation

After a future independently trained run, `python scripts/evaluate_hd95.py --run /external/runs/new-run --output /external/val-hd95` evaluates validation only at Dice-BEST. `scripts/hd95_metric.py` preserves the original accepted evaluator bytes (SHA256 3ec46ac5cafa1334bf02a702ecaf76de6ad1a1e5d7f18256039c6f7602c48fc5). This helper was source/CLI checked during closeout; no checkpoint was evaluated and no TEST data was accessed. Native hardware-dependent reproduction still requires the original protocol and compatible device.
