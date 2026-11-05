# Results

The final A-G comparison is the authority for the headline conclusions below. Every row is an independently trained seed-0 model, 200 epochs, batch8, native BF16; the reported checkpoint is selected by positive-case validation Dice. No final-phase TEST evaluation was performed.

Across the configurations tested, we did not find a wavelet variant that consistently improved segmentation over full-resolution RGB while also delivering a substantial training-time reduction. Some reduced peak memory or improved individual metrics. This is a tradeoff, not evidence that HF never helped.

## Selected final comparisons

| Dataset | Method | Encoder | Dice (%) | Trainable | Full TRAIN min | Allocated GiB |
|---|---|---|---:|---:|---:|---:|
| kvasir | A / RGB448 | lora | 91.94 | 3,987,721 | 67.84 | 9.022 |
| kvasir | C / LL224 | lora | 90.98 | 3,987,721 | 67.71 | 7.735 |
| kvasir | G / late HF energy | lora | 91.09 | 3,987,759 | 68.48 | 7.751 |
| kvasir | A / RGB448 | frozen | 88.82 | 3,692,809 | 65.15 | 7.193 |
| kvasir | C / LL224 | frozen | 86.57 | 3,692,809 | 67.13 | 7.124 |
| kvasir | G / late HF energy | frozen | 86.50 | 3,692,847 | 64.78 | 7.143 |
| busi | A / RGB448 | lora | 82.24 | 3,987,721 | 53.01 | 9.022 |
| busi | C / LL224 | lora | 80.71 | 3,987,721 | 51.87 | 7.735 |
| busi | G / late HF energy | lora | 81.32 | 3,987,759 | 53.91 | 7.749 |
| busi | A / RGB448 | frozen | 80.06 | 3,692,809 | 51.37 | 7.193 |
| busi | C / LL224 | frozen | 77.42 | 3,692,809 | 51.71 | 7.124 |
| busi | G / late HF energy | frozen | 77.60 | 3,692,847 | 50.45 | 7.141 |

Full TRAIN is actual 200-epoch invocation minutes including validation and checkpoint writing, on the recorded B200. Historical/new runs used different physical devices and concurrent training. These durations are not controlled speed measurements.

Controlled GPU time is the median milliseconds for one complete resident-input B8 update on the SAME otherwise idle physical B200, 10 warmups/30 synchronized repetitions, paired/interleaved after both queues drained. It includes forward, FP32 loss, backward, clipping and AdamW. B1 inference is measured separately and excludes data loading, transfer and native restoration. The CSV retains medians, p95 and benchmark-scope allocated memory. Do not equate those scopes with full-run minutes or whole-run VRAM.

Kvasir LoRA G adds38 trainable fusion parameters and reduces whole-run peak memory relative to A (7.751 vs9.022GiB), but its recorded full run is longer (68.48 vs67.84min) and Dice is lower (91.09 vs91.94). BUSI LoRA G improves Dice over LL-only C (81.32 vs80.71) while staying below RGB448 A (82.24). Its BF1 is slightly lower than C's.

Removing LoRA lowers Dice in14/14 matched final-phase comparisons by2.19-5.00percentage points. The7.8-20.3% memory savings and3.7-7.1% controlled B8-step savings compare frozen versus LoRA, NOT wavelets versus RGB. All six separate component-profile attempts failed with a PyTorch SDPA profiler int64 overflow. The common head is a possible explanation for modest step savings; the bottleneck was not established.

## Complete final quality and boundary results

All metrics use the same Dice-BEST checkpoint; BEST epochs are one-based. Dice/IoU/BF1 average GT-positive cases (Kvasir150, BUSI98). Main P/R average all valid images (Kvasir150, BUSI118), with zero denominators scoring0. Positive-only P/R are separate saved columns. BF1 radius is2 native pixels. HD95 uses restored FP32 logits, threshold0.5, 4-connected inner boundaries and the maximum of two directed linear95th-percentile Euclidean distances. No millimetre spacing is assumed. An empty prediction on positive GT gives INF.

| Dataset | Arm | Encoder | Dice | IoU | BF1 | P(all) | R(all) | HD95 main px | Finite HD95 px (n/N) | Misses | Normal FP | Normal area % | BEST |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|
| kvasir | A | lora | 91.9383 | 86.3667 | 46.3365 | 93.8857 | 92.0876 | 41.068 | 41.068 (150/150) | 0 | 0/0 | N/A | 80 |
| kvasir | A | frozen | 88.8183 | 82.2880 | 41.6419 | 92.8311 | 88.9583 | 56.253 | 56.253 (150/150) | 0 | 0/0 | N/A | 65 |
| kvasir | B | lora | 90.6875 | 84.2547 | 33.9462 | 92.4790 | 91.0431 | 44.339 | 44.339 (150/150) | 0 | 0/0 | N/A | 45 |
| kvasir | B | frozen | 86.2099 | 78.1971 | 24.9919 | 87.3813 | 88.8735 | 67.033 | 67.033 (150/150) | 0 | 0/0 | N/A | 50 |
| kvasir | C | lora | 90.9819 | 84.6971 | 35.8320 | 91.5962 | 92.4445 | 43.547 | 43.547 (150/150) | 0 | 0/0 | N/A | 70 |
| kvasir | C | frozen | 86.5691 | 78.4605 | 25.8760 | 87.8843 | 89.1168 | 68.767 | 68.767 (150/150) | 0 | 0/0 | N/A | 55 |
| kvasir | D | lora | 90.7399 | 84.2777 | 35.6716 | 92.4323 | 91.1615 | 49.427 | 49.427 (150/150) | 0 | 0/0 | N/A | 115 |
| kvasir | D | frozen | 86.2525 | 78.2329 | 27.2505 | 89.3987 | 87.3739 | 68.756 | 68.756 (150/150) | 0 | 0/0 | N/A | 105 |
| kvasir | E | lora | 91.0389 | 84.8062 | 35.4665 | 92.6782 | 91.4606 | 43.046 | 43.046 (150/150) | 0 | 0/0 | N/A | 70 |
| kvasir | E | frozen | 86.0392 | 78.0036 | 26.5618 | 88.7049 | 87.9595 | 68.530 | 68.530 (150/150) | 0 | 0/0 | N/A | 90 |
| kvasir | F | lora | 90.9814 | 84.6843 | 36.6066 | 92.2951 | 91.7819 | 45.419 | 45.419 (150/150) | 0 | 0/0 | N/A | 95 |
| kvasir | F | frozen | 86.5629 | 78.5138 | 25.0359 | 88.0209 | 88.9942 | 69.223 | 69.223 (150/150) | 0 | 0/0 | N/A | 55 |
| kvasir | G | lora | 91.0882 | 84.9701 | 36.3993 | 92.7858 | 91.5496 | 42.859 | 42.859 (150/150) | 0 | 0/0 | N/A | 70 |
| kvasir | G | frozen | 86.4993 | 78.6288 | 27.4202 | 89.0275 | 88.2026 | 70.812 | 70.812 (150/150) | 0 | 0/0 | N/A | 90 |
| busi | A | lora | 82.2444 | 74.1569 | 30.9431 | 70.3863 | 69.8274 | INF | 39.284 (96/98) | 2 | 7/20 | 1.8854 | 35 |
| busi | A | frozen | 80.0574 | 70.7783 | 28.9460 | 69.3173 | 67.0202 | 61.099 | 61.099 (98/98) | 0 | 14/20 | 2.5579 | 65 |
| busi | B | lora | 80.5829 | 72.0477 | 27.9553 | 70.0116 | 66.7949 | INF | 34.173 (94/98) | 4 | 3/20 | 0.5465 | 75 |
| busi | B | frozen | 77.8659 | 68.0346 | 23.2904 | 67.7215 | 64.9207 | INF | 58.898 (97/98) | 1 | 11/20 | 0.7703 | 85 |
| busi | C | lora | 80.7060 | 71.9860 | 27.6484 | 70.8670 | 66.5785 | INF | 40.676 (95/98) | 3 | 7/20 | 1.0215 | 65 |
| busi | C | frozen | 77.4156 | 67.1605 | 21.6363 | 65.7719 | 66.1762 | INF | 69.606 (97/98) | 1 | 12/20 | 0.9288 | 65 |
| busi | D | lora | 81.4551 | 72.6359 | 25.4081 | 68.9067 | 69.1795 | INF | 37.058 (95/98) | 3 | 9/20 | 1.1803 | 55 |
| busi | D | frozen | 76.6361 | 66.4135 | 21.2166 | 65.8942 | 65.3443 | INF | 68.376 (97/98) | 1 | 12/20 | 1.1135 | 65 |
| busi | E | lora | 81.4716 | 72.8139 | 27.4954 | 70.6375 | 67.6590 | INF | 36.636 (96/98) | 2 | 8/20 | 1.5171 | 65 |
| busi | E | frozen | 76.9592 | 66.7310 | 21.7574 | 68.4544 | 63.7214 | INF | 64.799 (97/98) | 1 | 8/20 | 0.4862 | 85 |
| busi | F | lora | 80.8339 | 72.4671 | 28.5461 | 68.9083 | 67.5469 | INF | 34.275 (94/98) | 4 | 4/20 | 0.8045 | 115 |
| busi | F | frozen | 77.8485 | 67.5375 | 20.9976 | 66.6296 | 65.7284 | INF | 63.480 (97/98) | 1 | 12/20 | 1.0451 | 45 |
| busi | G | lora | 81.3157 | 72.7358 | 27.1359 | 70.8788 | 67.2990 | INF | 35.287 (95/98) | 3 | 8/20 | 1.4491 | 55 |
| busi | G | frozen | 77.5964 | 67.4784 | 22.1883 | 68.6525 | 63.9836 | INF | 58.761 (97/98) | 1 | 7/20 | 0.4837 | 85 |

Main HD95 retains infinities. Finite-only supports differ and do not replace the main metric. Matched finite HD95 effects use the intersection of finite cases. Nonempty zero-overlap positives are distinct from entirely empty predictions; all are retained in saved measurements. Normal FP means any predicted foreground pixel; area averages all20 normal images. Normal support is0 for Kvasir, so normal outcomes are not applicable.

[Full-precision measurements](../results/ag_measurements.json), [all final rows](../results/tables/ag_results.csv), and [four-page report](../results/AG_LORA_VS_FROZEN.pdf) are included. The work repository retains paired finite-case comparisons, anonymized per-case records, all historical result tables and failure evidence. The chronological guide identifies older phases and source locations. In particular, historical BUSI A40/A100 reproduction qualifications remain unresolved for the earlier comparison; the new B200 A-G results do not resolve them.

Final-phase limits: single seed0, reuse of validation for BEST selection and reporting, unknown patient/video grouping, image-class imbalance, device/scope-dependent costs, no clinical or statistical-significance claim. Earlier three-seed or historically TEST-evaluated phases have their own recorded scopes; they are not pooled with these validation rows. No new TEST evaluation was performed during closeout.
