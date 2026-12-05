# Monocular Depth Estimation: Depth Anything V2 vs. MiDaS on NYU Depth V2

Course project for **YZV416E Computer Vision**, Istanbul Technical University (Spring 2026).

We fine-tune and compare two state-of-the-art monocular depth models, **Depth Anything V2** (metric depth)
and **MiDaS / DPT-BEiT** (relative inverse depth), on the NYU Depth V2 indoor dataset, with a focus on
near-range (< 2 m) accuracy relevant to obstacle detection.

## Results (test split, validation-calibrated)

| Model | AbsRel ↓ | RMSE (m) ↓ | δ<1.25 ↑ | Obstacle@2m F1 ↑ |
|---|---|---|---|---|
| DA2 pretrained | 0.114 | 0.494 | 0.892 | 0.856 |
| **DA2 fine-tuned** | **0.095** | **0.420** | **0.925** | **0.883** |
| MiDaS pretrained | 0.221 | 0.941 | 0.594 | 0.728 |
| MiDaS fine-tuned | 0.220 | 0.936 | 0.596 | 0.731 |

Calibration is fitted **only on the validation split** and applied to the test split (no test leakage).
Per-image affine-aligned results are reported separately as relative-geometry analysis.

## Structure
```
src/          dataset, models, loss, training, calibration, metrics, evaluation
configs/      paths.yaml (Google Colab / Drive paths)
results/      metrics CSV/JSON, final tables, training logs, figures
report/       project report and presentation
SON.ipynb     end-to-end notebook (Colab)
```

## Data
Download `nyu_depth_v2_labeled.mat` and `splits.mat` (NYU Depth V2) and set paths in `configs/paths.yaml`.
Pretrained checkpoints: Depth Anything V2 Metric (Hypersim, ViT-L) and MiDaS DPT-BEiT-L-512.

## Setup
```bash
pip install -r requirements.txt
```
