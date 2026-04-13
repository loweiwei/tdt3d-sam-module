# tdt3d-sam-module

A lightweight standalone SAM refinement module for 2D perception and 2D-to-3D pipelines.

This repository is designed for the workflow:

```text
Open-vocabulary / detector / VLM
→ coarse candidate (box / point)
→ SAM refinement
→ clean mask
→ depth filtering
→ 2D→3D projection
```

## What this repo does

This repo focuses only on segmentation refinement.

- input: RGB image + point/box prompt
- output: binary object mask

It does **not** handle:
- natural language understanding
- open-vocabulary detection
- 3D fusion
- planning / NBV
- long-term memory

## Folder structure

```text
tdt3d-sam-module/
├── checkpoints/
│   └── SAM/
│       └── PUT_SAM_CHECKPOINT_HERE.txt
├── sam_module/
│   ├── __init__.py
│   ├── segmenter.py
│   └── utils.py
├── examples/
│   ├── demo_point_prompt.py
│   └── demo_box_prompt.py
├── download_sam_checkpoint.sh
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Install

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

or

```bash
pip install -e .
pip install git+https://github.com/facebookresearch/segment-anything.git
```

## SAM checkpoint

You still need the official SAM checkpoint.

Put it here:

```text
checkpoints/SAM/sam_vit_h_4b8939.pth
```

This repo already includes the folder and placeholder file, so you know exactly where to place it.

## Quick start

### 1. Point prompt

```python
from sam_module import SAMSegmenter

segmenter = SAMSegmenter(
    checkpoint_path="checkpoints/SAM/sam_vit_h_4b8939.pth",
    model_type="vit_h",
    device="cpu",
)

mask = segmenter.segment_from_point(image_rgb, (300, 200))
```

### 2. Box prompt

```python
from sam_module import SAMSegmenter

segmenter = SAMSegmenter(
    checkpoint_path="checkpoints/SAM/sam_vit_h_4b8939.pth",
    model_type="vit_h",
    device="cpu",
)

mask = segmenter.segment_from_box(image_rgb, [120, 80, 420, 360])
```

## Useful helpers

### Resize mask to depth shape

```python
from sam_module import resize_mask_to_shape

mask = resize_mask_to_shape(mask, depth.shape)
```

### Apply mask to depth

```python
from sam_module import apply_mask_to_depth

masked_depth = apply_mask_to_depth(depth, mask)
```

### Back-project masked depth to 3D points

```python
from sam_module import backproject_masked_depth_to_points

points = backproject_masked_depth_to_points(depth, intrinsic, mask=mask)
```

## Example: connect to a 2D→3D pipeline

```python
from sam_module import SAMSegmenter, resize_mask_to_shape, apply_mask_to_depth

segmenter = SAMSegmenter(
    checkpoint_path="checkpoints/SAM/sam_vit_h_4b8939.pth",
    model_type="vit_h",
    device="cpu",
)

mask = segmenter.segment_from_box(rgb, [x1, y1, x2, y2])
mask = resize_mask_to_shape(mask, depth.shape)
masked_depth = apply_mask_to_depth(depth, mask)

# then send masked_depth into your 2D→3D module
# points, bbox = tool.run_single_view(rgb=rgb, depth=masked_depth, intrinsic=K)
```

## GitHub note

Do not commit large checkpoint files.

The repo keeps the checkpoint folder structure, but the actual `.pth` file should stay local.
