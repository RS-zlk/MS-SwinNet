# MS-SwinNet

Semantic segmentation for post-earthquake building damage assessment.

## Features

- Supports `11ch` early fusion and `RGB + MS` dual-stream input
- Unified entry points: `scripts/train.py`, `scripts/test.py`, `scripts/infer.py`
- Includes main experiment and ablation configs

## Install

```bash
pip install -r requirements.txt
```

```bash
export PYTHONPATH=./src
```

## Data

Datasets, checkpoints, and experiment outputs are not included. Prepare data paths in the config files before running.

## Usage

Train:

```bash
python scripts/train.py --config configs/experiment/exp006_swin_upernet_early11ch.yaml
```

Test:

```bash
python scripts/test.py \
  --config configs/experiment/exp006_swin_upernet_early11ch.yaml \
  --checkpoint <checkpoint_path>
```

Infer:

```bash
python scripts/infer.py --config configs/inference/rgb_single.yaml
```

## Configs

- Main experiments: `configs/experiment/exp003` to `exp007`
- Ablations: `configs/experiment/ablation/`

## Layout

```text
configs/
scripts/
src/vit_seg/
```
