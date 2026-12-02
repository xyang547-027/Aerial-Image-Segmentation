# Multi-modal Deep Neural Network for Aerial Image Segmentation

Capstone project with **HERE Technologies** (M.S. in Applied Data Science, University of Chicago, Autumn 2026).
Team: Ali Mardan, Henry Xu, Olivia Yang, Sissy Wan.

## What this project does

HERE keeps its maps current by extracting road markings (crosswalks, stop lines, arrows and so on) from aerial imagery. Doing this by hand across several image sources is slow and costly. We train segmentation models that label every pixel of an aerial tile with one of seven road-marking classes, and we test whether adding a second image source (high-resolution imagery) improves on a low-resolution baseline.

- **Data:** 3,597 low-res tiles with masks (3,049 train / 548 validation, split by 2,048 px parent tile). High-res imagery exists for about 79% of tiles.
- **Metric:** mean IoU over the 7 foreground classes (background excluded), because about 99% of pixels are background and plain accuracy is not informative.
- **Model:** U-Net with attention gates and a ConvNeXtV2-tiny encoder; weighted cross-entropy + Dice loss; AdamW, one-cycle schedule, 512 px crops.

## Key results (validation set, one training run per model)

| Model | Mean IoU |
|---|---|
| Low-res baseline (40 epochs) | 0.686 |
| Early fusion (stack low-res + high-res channels) | 0.683 |
| Feature-level fusion (one encoder per source) | 0.687 |
| Gated fusion (high-res added to the trained low-res model) | 0.687 |
| Low-res baseline (25 epochs) | 0.664 |
| Late fusion (average predictions, 25 epochs) | 0.647 |

Per-class IoU for the baseline: crosswalk stripes 0.824, logical crosswalk 0.790, stop line 0.705, direction arrow 0.702, bus sign 0.687, bicycle sign 0.565, yield indication 0.532.

Fusion variants stay within 0.004 of the baseline. One factor to keep in mind when reading this: the low-res and high-res masks overlap by only 0.18 IoU, and every model is trained and scored against the low-res masks (see notebooks 0, 5 and 6).

## Repository layout

```
notebooks/
  0_data/               data overview and low-res vs high-res mask agreement
  1_baseline/           low-res U-Net baseline
  2_fusion/             fusion experiments, diagnostics and evaluation
  3_exploratory_san/    exploratory work adapting the Side Adapter Network (sponsor-suggested paper)
figures/                legend of mask colors
requirements.txt
```

## Notebook guide (suggested reading order)

| # | Notebook | What it answers |
|---|---|---|
| 0 | `0_data/0_data_v2.ipynb` | What is in the data? Class shares, tile counts, build of the sample table. Run first: later notebooks read its output. |
| 0 | `0_data/0_mask_alignment_disagreement.ipynb` | How much do low-res and high-res masks agree across 2,835 paired tiles? |
| 1 | `1_baseline/1_baseline_v2.ipynb` | Trains and scores the low-res U-Net baseline. |
| 2 | `2_fusion/2_fusion_40ep.ipynb` | Trains early and feature-level fusion with the same recipe and compares with the baseline. |
| 2 | `2_fusion/2_fusion_extras.ipynb` | Ensemble, test-time augmentation and a high-res alignment check using saved checkpoints. |
| 3 | `2_fusion/3_fusion_v2.ipynb` | Diagnostic of where low-res fails, and gated fine-tuning with high-res. |
| 4 | `2_fusion/4_larger_encoder.ipynb` | Tests a larger encoder on low-res only. |
| 5 | `2_fusion/5_mask_disagreement_diagnosis.ipynb` | Is the mask disagreement due to preprocessing, class coverage or geometry? |
| 6 | `2_fusion/6_data_class_disagreement.ipynb` | Class-level audit, including logical crosswalk coverage in high-res. |
| 7 | `2_fusion/7_eval_drop_crosswalk.ipynb` | Re-scores finished models without the crosswalk class; no retraining, no GPU. |
| 8 | `2_fusion/8_qualitative_examples.ipynb` | Input, reference and prediction for a strong tile and for missed yield and bicycle markings. |
| 8-10 | `3_exploratory_san/` | Exploratory adaptation of the SAN architecture to low-res + high-res input. Not part of the reported results. |

## Setup

```bash
pip install -r requirements.txt
jupyter lab
```

A GPU is needed to train the models (notebooks 1 to 4). Notebooks 5 to 7 re-use saved outputs and run on CPU.

## Data and checkpoints

The imagery, masks and trained weights are provided by HERE Technologies and are **not stored in this repository**. The notebooks expect the data under a `ProjectData/` folder and write run outputs to `runs/`. Update the path settings in the configuration cell at the top of each notebook to match your environment. Notebook 0 builds the sample table that the other notebooks read.

## Limitations

- One training run per model, so run-to-run variation is not measured.
- The validation tiles are also used to pick the best checkpoint, and there is no separate test set.
- Leakage between neighboring parent tiles has not been checked.
- Results describe fusion under the current labeling setup (low-res masks as ground truth) and do not show that high-res imagery lacks value.

## Next steps

Align masks across resolutions and score against high-res masks, evaluate on an independent test set, repeat runs to estimate variance, and add labels for rare markings (yield, bicycle).
