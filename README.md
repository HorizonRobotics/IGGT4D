<h1 align="center">
  <img src="assets/icon.png" alt="IGGT4D logo" width="51" align="absmiddle">
  IGGT4D: Streaming 4D Instance-Grounded<br>
  Geometry Transformer
</h1>

<p align="center">
  Zhengyu Zou<sup>1,&#8224;</sup>, Hao Li<sup>2</sup>, Kuixuan Jiao<sup>1,&#8224;</sup>, Liu Liu<sup>1,&#8225;</sup>, Tingyang Xiao<sup>1</sup>,<br>
  Xiaolin Zhou<sup>1</sup>, Fangzhou Hong<sup>2</sup>, Zhizhong Su<sup>1</sup>, Dingwen Zhang<sup>3,&#9993;</sup>, Ziwei Liu<sup>2</sup>
</p>

<p align="center">
  <sup>1</sup>Horizon Robotics &nbsp;&nbsp;&nbsp;
  <sup>2</sup>S-Lab, Nanyang Technological University<br>
  <sup>3</sup>Institute of Artificial Intelligence, Hefei Comprehensive National Science Center
</p>

<p align="center">
  <sup>&#8224;</sup>Intern at Horizon Robotics &nbsp;&nbsp;&nbsp;
  <sup>&#8225;</sup>Project Leader &nbsp;&nbsp;&nbsp;
  <sup>&#9993;</sup>Corresponding Author
</p>

<p align="center">
  <a href="https://iggt4d.github.io/"><img src="assets/project-page-badge.svg" alt="Project Page: IGGT4D" height="22"></a>
  <a href="https://arxiv.org/abs/2607.19228"><img src="assets/arxiv-badge.svg" alt="arXiv: 2607.19228" height="22"></a>
  <a href="https://huggingface.co/HorizonRobotics/IGGT4D"><img src="assets/huggingface-badge.svg" alt="Hugging Face: IGGT4D checkpoint" height="22"></a>
  <a href="https://huggingface.co/datasets/HorizonRobotics/IGGT4D-Benchmark"><img src="assets/huggingface-benchmark-badge.svg" alt="Hugging Face: IGGT4D Benchmark" height="22"></a>
  <a href="https://huggingface.co/datasets/HorizonRobotics/IGGT4D-InsScene4D-147K"><img src="assets/huggingface-dataset-badge.svg" alt="Hugging Face: InsScene4D-147K Dataset" height="22"></a>
</p>

---

This is the official repository for the paper **IGGT4D: Streaming 4D Instance-Grounded Geometry Transformer**.

## Overview

**IGGT4D** is a streaming instance-grounded geometry Transformer for online 4D scene understanding. It processes video frames sequentially, reuses historical context through causal spatiotemporal modeling, and incrementally updates a unified representation of camera motion, scene geometry, and object identity. We also introduce **InsScene4D-147K**, a large-scale dataset with RGB images, depth, camera poses, and temporally consistent instance masks for unified geometry-instance learning.

## Installation

Clone [HorizonRobotics/IGGT4D](https://github.com/HorizonRobotics/IGGT4D), create
a Conda environment with Python 3.10, and install PyTorch. The commands below
use PyTorch 2.8.0 with CUDA 12.8 as an example:

```bash
git clone https://github.com/HorizonRobotics/IGGT4D.git
cd IGGT4D

conda create -n iggt4d python=3.10 -y
conda activate iggt4d

pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

## Checkpoint

Download the model checkpoint from [Hugging Face](https://huggingface.co/HorizonRobotics/IGGT4D)
and save it as `checkpoints/model.safetensors`.

## Inference

Run streaming inference on the demo sequence:

```bash
python streaming_infer.py
```

### Options

- `--mode full`: use full-attention (offline) inference.
- `--camera`: enable camera pose input.
- `--save-npy`: save prediction results as NPY files.
- `--save-ply`: save RGB and instance-feature PCA point clouds.

Run on a custom image sequence:

```bash
python streaming_infer.py \
  --image-dir /path/to/images \
  --output-dir /path/to/output
```

### Input

```python
image       # RGB image sequence (B, N, 3, H, W)
extrinsics  # Optional world-to-camera extrinsics (B, N, 4, 4)
intrinsics  # Optional camera intrinsics (B, N, 3, 3)
```

### Output

```python
pred["depth"]        # Predicted depth maps (B, N, H, W)
pred["depth_conf"]   # Per-pixel depth confidence scores (B, N, H, W)
pred["ins_feature"]  # Per-pixel instance embeddings (B, N, 8, H, W)
pred["ins_mask"]     # Instance masks produced by clustering (B, N, H, W)
pred["extrinsics"]   # World-to-camera extrinsics (B, N, 3, 4)
pred["intrinsics"]   # Camera intrinsics (B, N, 3, 3)
```

## Evaluation

See the [evaluation guide](evaluation/evaluation.md) for static and dynamic geometry, instance segmentation, and open-vocabulary semantic segmentation. The [IGGT4D Benchmark](https://huggingface.co/datasets/HorizonRobotics/IGGT4D-Benchmark) hosts the instance and semantic evaluation archives.

## Training

Prepare the RoboTwin, RE10K and HOI4D subsets of [InsScene4D-147K](https://huggingface.co/datasets/HorizonRobotics/IGGT4D-InsScene4D-147K) with the [dataset guide](training/datasets/datasets.md). The [training guide](training/train.md) covers initialization from DA3 Large, DA3 Giant or IGGT4D checkpoints, streaming geometry training, joint geometry and instance training, and checkpoint resumption.

## To-Do List

- [x] Release the paper and project page
- [x] Release the inference code
- [x] Release the model checkpoints
- [x] Release the [dataset](https://huggingface.co/datasets/HorizonRobotics/IGGT4D-InsScene4D-147K)
- [x] Release the [training code](training/train.md)
- [x] Release the [benchmark](https://huggingface.co/datasets/HorizonRobotics/IGGT4D-Benchmark)
- [x] Release the [evaluation code](evaluation/evaluation.md)

## Acknowledgements

IGGT4D is built upon the following excellent open-source projects:

- [Depth Anything 3](https://github.com/bytedance-seed/depth-anything-3)
- [IGGT](https://github.com/lifuguan/IGGT_official)

We sincerely thank the authors for making their work publicly available and
encourage readers to explore and cite the corresponding works.

## License

Original code is licensed under the Apache License 2.0. See [LICENSE](LICENSE).
Third-party code remains subject to its respective licenses.

## Citation

```bibtex
@article{zou2026iggt4d,
  title={IGGT4D: Streaming 4D Instance-Grounded Geometry Transformer},
  author={Zou, Zhengyu and Li, Hao and Jiao, Kuixuan and Liu, Liu and Xiao, Tingyang and Zhou, Xiaolin and Hong, Fangzhou and Su, Zhizhong and Zhang, Dingwen and Liu, Ziwei},
  journal={arXiv preprint arXiv:2607.19228},
  year={2026}
}
```
