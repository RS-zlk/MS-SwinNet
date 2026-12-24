# MS-SwinNet

[Paper (IEEE JSTARS)](https://ieeexplore.ieee.org/document/11552857) · [Dataset (Zenodo)](https://zenodo.org/records/20205336) · [Citation](#citation)

This repository provides the code for the MS-SwinNet paper. The study uses **KMaras-MSBD**, a dataset of RGB and eight-band multispectral WorldView-2 imagery acquired after the 2023 Kahramanmaraş earthquakes in Türkiye.

MS-SwinNet is a configuration-driven semantic segmentation project for earthquake building damage assessment. The repository unifies training, evaluation, and inference workflows for RGB-only, early-fusion RGB+MS, dual-stream, and CFFormer-style models.

## Highlights

- Single entry points for all major workflows: `scripts/train.py`, `scripts/test.py`, and `scripts/infer.py`
- Multiple input modes:
  - RGB-only
  - 11-channel early fusion (`RGB + MS`)
  - Dual-stream RGB/MS feature fusion
  - CFFormer dual-stream inference and training
- Experiment-friendly configuration layout for baselines, ablations, and architecture comparisons

## Repository Layout

```text
MS-SwinNet/
├─ configs/
│  ├─ experiment/
│  ├─ inference/
│  └─ model/
├─ scripts/
├─ src/vit_seg/
├─ requirements.txt
└─ README.md
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you run Hugging Face models in offline mode, export the variables below before training or testing:

```bash
export PYTHONPATH=./src
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

## Quick Start

Before running any experiment, place your dataset under `data/Dataset/` or update `data.root` in the YAML configs to match your local dataset location.

Train:

```bash
PYTHONPATH=./src python scripts/train.py \
  --config configs/experiment/exp001_baseline_11ch.yaml
```

Evaluate:

```bash
PYTHONPATH=./src python scripts/test.py \
  --config configs/experiment/exp001_baseline_11ch.yaml \
  --checkpoint experiments/<EXP_DIR>/checkpoints/final_model.pth
```

Run inference:

```bash
PYTHONPATH=./src python scripts/infer.py \
  --config configs/inference/rgb_single.yaml
```

Count model parameters:

```bash
PYTHONPATH=./src python scripts/count_model_params.py --dir experiments
```

## Data Layout

Training configs default to `data/Dataset`. The expected structure is:

```text
data/Dataset/
├─ train_images_RGB/
├─ train_images_MS/
├─ train_labels/
├─ valid_images_RGB/
├─ valid_images_MS/
└─ valid_labels/
```

Test-time examples in `scripts/test.py` use repository-local paths under `data/exp_sets/...`. If your data lives elsewhere, pass `--rgb-dir`, `--ms-dir`, and `--label-dir` explicitly.

## Common Configurations

Representative experiment configs:

- `configs/experiment/exp003_swin_upernet.yaml`
- `configs/experiment/exp004_segformer_rgb_only.yaml`
- `configs/experiment/exp005_setr.yaml`
- `configs/experiment/exp006_swin_upernet_early11ch.yaml`
- `configs/experiment/exp007_swin_dualstream_fusion.yaml`
- `configs/experiment/exp008_segformer_early11ch.yaml`
- `configs/experiment/exp009_setr_early11ch.yaml`
- `configs/experiment/exp010_cfformer_smt_t.yaml`

Ablation examples:

- `configs/experiment/ablation/exp103_ablation_ms_band56_mask.yaml`
- `configs/experiment/ablation/exp104_ablation_ms_band234_mask.yaml`
- `configs/experiment/ablation/exp112_ablation_swin_ms_only_single.yaml`

## Workflow Notes

Training:

```bash
PYTHONPATH=./src python scripts/train.py --config <CONFIG_PATH>
```

Testing:

```bash
PYTHONPATH=./src python scripts/test.py \
  --config <CONFIG_PATH> \
  --checkpoint <CKPT_PATH> \
  --output-json experiments/test_metrics.json
```

Batch evaluation with multiple checkpoints:

```bash
PYTHONPATH=./src python scripts/test.py \
  --config <CONFIG_PATH> \
  --checkpoint-glob 'experiments/<EXP_PREFIX>*/checkpoints/final_model.pth' \
  --output-json experiments/test_metrics_all.json
```

Misregistration sensitivity testing:

```bash
PYTHONPATH=./src python scripts/test.py \
  --config configs/experiment/exp006_swin_upernet_early11ch.yaml \
  --checkpoint experiments/<EXP_DIR>/checkpoints/final_model.pth \
  --ms-shift-sweep 0,1,2,3,4,5 \
  --ms-shift-axis x \
  --output-json experiments/ms_shift_x_sensitivity.json
```

Inference examples:

```bash
PYTHONPATH=./src python scripts/infer.py --config configs/inference/rgb_single.yaml
PYTHONPATH=./src python scripts/infer.py --config configs/inference/fusion_single.yaml
PYTHONPATH=./src python scripts/infer.py --config configs/inference/cfformer_single.yaml
```

## Input Modes

- `rgb_*`: RGB-only inference or evaluation
- `fusion_*`: 11-channel early fusion
- `dual` / `feature_fusion_*`: dual-stream RGB/MS feature fusion
- `cfformer_*`: CFFormer dual-stream models

For dual-stream and CFFormer inference, both `rgb_path` and `ms_path` are required.

## Reproducibility Checklist

- Recompute dataset statistics when switching datasets: `python scripts/calc_stats.py --help`
- Keep data split, normalization, augmentation, optimizer, and epoch budget fixed during comparisons
- Use at least 3 seeds when reporting final numbers
- Report pretrained vs non-pretrained runs as paired comparisons when applicable
- Use the same checkpoint policy across experiments: `best_model` or `final_model`

## Output Summary

- Training outputs are saved under `experiments/<EXP_NAME>/`
- Checkpoints are typically stored in `experiments/<EXP_NAME>/checkpoints/`
- Evaluation can export JSON summaries with `--output-json`
- Inference saves visualization PNGs and GeoTIFF predictions when `output_dir` is configured

## Citation

If you use this code, please cite the paper and specify the experiment configuration you used. If you use KMaras-MSBD, please cite both the paper and the dataset.

### Paper

L. Zhang, L. Chen, and J. Lu, “[MS-SwinNet: Early Fusion of RGB and Multispectral Imagery for Postearthquake Building Damage Segmentation](https://ieeexplore.ieee.org/document/11552857),” *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing*, vol. 19, pp. 19392–19409, 2026. DOI [10.1109/JSTARS.2026.3700171](https://doi.org/10.1109/JSTARS.2026.3700171).

```bibtex
@article{zhang2026msswinnet,
  author  = {Zhang, Longkun and Chen, Liqiong and Lu, Jianzhong},
  title   = {{MS-SwinNet}: Early Fusion of {RGB} and Multispectral Imagery for Postearthquake Building Damage Segmentation},
  journal = {IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  year    = {2026},
  volume  = {19},
  pages   = {19392--19409},
  doi     = {10.1109/JSTARS.2026.3700171}
}
```

### Dataset

L. Zhang, “[KMaras-MSBD](https://zenodo.org/records/20205336),” Zenodo, 2026. [Dataset]. DOI [10.5281/zenodo.20205336](https://doi.org/10.5281/zenodo.20205336).

```bibtex
@misc{zhang2026kmarasmsbd,
  author       = {Zhang, Longkun},
  title        = {{KMaras-MSBD}},
  year         = {2026},
  howpublished = {Zenodo},
  note         = {Dataset},
  doi          = {10.5281/zenodo.20205336},
  url          = {https://doi.org/10.5281/zenodo.20205336}
}
```
