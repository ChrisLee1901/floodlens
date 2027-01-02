# Model card: unet-r18-v1

Water segmentation from a pair of Sentinel-1 images, before and after. It is a research model for a personal project, **not a warning system**. It was released but **never run live**: until [floodlens-v2](model-card.md), its successor, the live map was `change_rule` with the slope, size and seasonal rules.

- **Release:** [`model-unet-r18-v1`](https://github.com/ChrisLee1901/floodlens/releases/tag/model-unet-r18-v1). Model meant for live runs: `model-int8.onnx` (14.5 MB, SHA-256 `4ccd00064f9fb20d0768dcf97580e5851fec4cd17d552bc3d1a19ec20361eb4a`). Also published: `model-fp32.onnx` (57 MB, SHA-256 `6466c0cd5e3c0a8f8842cb3a19a9057f42567773d27e7242cd29b941ce2752b6`).
- **Architecture:** U-Net with a ResNet18 encoder, ONNX opset 17, INT8 static quantization (per channel).
- **Input:** `[N, 4, 512, 512]` float32: `pre_vv, pre_vh, post_vv, post_vh`, linear backscatter turned into dB, clipped to -35..5 dB, then standardised by the per-band mean and standard deviation in `src/floodlens/preprocess.py` (not min-max scaled). **Output:** `[N, 3, 512, 512]` logits (land, permanent water, flood).
- **Training record:** [public Kaggle notebook](https://www.kaggle.com/code/danhthin/floodlens-train-a) (log, curves, metrics), code at commit `b5b2003`, seed 0, 20 epochs, two T4.

## Data

- 2,555 `train` tiles and 128 dry-season tiles; 620 `val` tiles. **No Vietnamese flood event is in `train` or `val`.** The 128 dry-season tiles are Vietnamese: images of quang-nam, quang-ngai and le-thuy from 2025, screened as dry with GFM (which judges only part of each swath) and labelled from JRC permanent water.
- Labels: [GEOID-Flood](https://huggingface.co/datasets/links-ads/geoid-flood) (CC BY 4.0), from Copernicus EMS `observedEvent` polygons. Where a label was drawn from the same Sentinel-1 image, a score means agreement with the analyst, not accuracy.
- Images: Sentinel-1 RTC from Microsoft Planetary Computer. Contains modified Copernicus Sentinel data. Copernicus EMS © European Union. Permanent water from EC JRC/Google; cropland from ESA WorldCover (CC BY 4.0).
- Splits: `data/splits.csv`.

## Licences

- Code and this repository's own part of the weights: MIT (see `LICENSE`); the data attributions above still apply.
- The encoder started from torchvision ResNet18 ImageNet weights, served by `segmentation-models-pytorch`. Their licence is stated differently by source: `other` on smp-hub (the file is torchvision's), BSD-3-Clause for timm's copy, and torchvision says weights may carry conditions of the dataset they were trained on. ImageNet is for non-commercial use. Check this before any commercial use.

## Results

Flood IoU is pooled over pixels. Intervals are 95% bootstrap intervals, from [`experiments/eval-v1/evaluation.json`](../experiments/eval-v1/evaluation.json).

| | `val` (620 tiles, no Vietnam) | `vn_dev` (47 tiles, one Vietnamese event) |
|---|---|---|
| v1 INT8 | 0.444 (0.402 to 0.483) | 0.359 (0.232 to 0.443) |
| v1 FP32 | 0.445 (0.402 to 0.484) | 0.360 (0.235 to 0.445) |
| `change_rule` | 0.220 (0.186 to 0.257) | 0.276 (0.177 to 0.353) |
| Otsu | 0.086 (0.070 to 0.104) | 0.086 (0.050 to 0.131) |

On the pixels GFM judged, `vn_dev` flood IoU is: v1 FP32 0.392, v1 INT8 0.391, GFM 0.364, `change_rule` 0.321, Otsu 0.102. v1 INT8 minus GFM is +0.027, paired 95% interval -0.020 to +0.083: there is no evidence that the model beats GFM. The `val` tiles have no GFM layer. The `change_rule` thresholds were also tuned on `val`.

**With its release post-processing v1 scores lower on `vn_dev`: 0.303 (0.192 to 0.392)**, against 0.359 for the raw decision (and 0.335 against GFM's 0.364 on the pixels GFM judged). The slope, size and permanent water rules cost 0.055 there, by cutting recall from 0.49 to 0.39. Measured on 2027-01-02 ([`experiments/evaluate_v2-i1_full.json`](../experiments/evaluate_v2-i1_full.json)).

Read `vn_dev` with care: the table scores the raw decision, not the post-processed map; all its tiles come from one event and many are neighbours, so the intervals are probably too narrow (ADR 0007); and it had already been scored three times on earlier models in Phase 0 (ADR 0011), so it is not a fresh test.

Mean per-event flood IoU on `val` (`val_macro`) is 0.378, lower than the pooled 0.445: some events do much worse than the total suggests.

**False alarms on dry-season cropland** (`dry_fp`, 8 passes, [`experiments/dry_fp-v1.json`](../experiments/dry_fp-v1.json)), before and after the seasonal rule:

| Method | `dry_fp_raw` | `dry_fp_final` |
|---|---|---|
| v1 INT8 | 0.42% | 0.044% |
| v1 FP32 | 0.54% | 0.060% |
| `change_rule` | 19.34% | 2.80% |
| Otsu | 29.56% | 5.16% |
| GFM (its judged pixels only) | 0.21% | 0.046% |

On the same pixels as GFM, v1 INT8 is 0.47% and 0.048%: **pooled, GFM raises fewer false alarms.**

These dry passes are not a clean test. Six of the 8 are the same three areas the model saw in dry-season training, one year later. Only Hue was never trained on: there v1 INT8 raw is 0.033% (GFM 0.226%, model 0.036% on GFM's pixels), against 0.549% in the three other areas (model 0.618%, GFM 0.198%). The same numbers also broke the tie between training variants. GFM screened which dates count as dry and is itself a baseline, so these rates, GFM's most of all, are probably optimistic.

**`vn_test`: not opened yet.** How the three training variants compared: [`docs/ablation.md`](ablation.md).

## Correct use

- Read the output as "newly appeared water, not verified", with the image acquisition time and a link to official sources.
- Apply the post-processing stored in `models/production.json` at tag `model-unet-r18-v1` (threshold 0.5, slope at most 5°, area at least 0.5 ha, seasonal rule).
- A missing or broken image is `no_data` or `low_confidence`, never "no flood".
- No person checks the maps by hand.

## Where it goes wrong

Measured: precision 0.59 and recall 0.64 on `val`; on `vn_dev` INT8 precision 0.57 and recall 0.49, so it misses about half of the labelled flood there and about four in ten predicted flood pixels are not in the label.

Known limits of C-band radar, **not measured for this model**: water among buildings or under vegetation can be missed; smooth dry surfaces and radar shadow can look like water; a flood that has drained before the satellite passes is invisible.

Each configuration was trained with one seed, and the training epoch was picked on `val`, so `val` numbers are optimistic.
