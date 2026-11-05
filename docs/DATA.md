# Inputs and exact development splits

DINOv3 ViT-B/16 LVD weights are obtained through the [official DINOv3 access/download instructions](https://github.com/facebookresearch/dinov3#pretrained-models). Accept the upstream terms and obtain the authorized original PyTorch checkpoint URL. The file used in the final study has SHA256 73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c. A Hugging Face-converted checkpoint is not automatically byte-identical or layout-compatible. Do not initialize from a task-adapted segmentation model.

Download [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) and the original [BUSI dataset](https://scholar.cu.edu.eg/?q=afahmy/pages/dataset) from their providers under their terms. The BUSI archive used here has parallel Images/Labels directories and explicit normal masks. A repackaged/corrected version may have different bytes; preparation checks the archived raw-image hashes and stops on mismatch. Retrieval links can change; never substitute different data silently.

After obtaining authorized download URLs, ordinary download/extraction commands are:

```bash
curl --fail --location "$DINO_URL" --output /external/weights/dinov3_vitb16_pretrain_lvd1689m.pth
curl --fail --location "$KVASIR_URL" --output /external/Kvasir-SEG.zip
curl --fail --location "$BUSI_URL" --output /external/BUSI.zip
unzip /external/Kvasir-SEG.zip -d /external/Kvasir-SEG
unzip /external/BUSI.zip -d /external/BUSI
sha256sum /external/weights/dinov3_vitb16_pretrain_lvd1689m.pth
```

The URLs above are user-supplied provider URLs, not embedded access tokens. The release does not automatically download anything. MedDINOv3 was used in earlier phases: obtain its original teacher checkpoint via [the upstream release](https://github.com/ricklisz/MedDINOv3); use its explicit profile and the historical phase's config, never a relabeled DINO checkpoint.

The preparation specifications in results/*_preparation.json contain deidentified dataset sample IDs, original file hashes and original TRAIN/VAL membership. They contain no images, masks or patient identities. Kvasir uses TRAIN700/VAL150. BUSI uses TRAIN544/VAL118 (98 positive,20 normal). Masks are binary; multiple BUSI masks are OR-unioned. BUSI normal masks must be explicitly present. No missing mask is imputed. Patient/video grouping is unknown; these image partitions do not establish patient-independent evidence. The original BUSI duplicate/exclusion and membership audit is preserved privately.

scripts/prepare_data.py selects this membership, verifies original image bytes, prepares masks and copies selected images into the external output root and writes a root-relative manifest. It never opens unselected TEST images. Use --check-only to inspect counts without reading images. This closeout verified CLI/config/membership and table-regeneration paths, not a fresh environment install or GPU retraining. Future reproduction requires an authorized GPU and original input bytes.

Kvasir JPEG annotations are thresholded at >127 before binary-mask output, matching the archived prepared masks. BUSI binary annotations use >0 and OR-union across same-stem masks. These distinct conventions are retained.
