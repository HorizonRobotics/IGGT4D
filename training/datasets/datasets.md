# InsScene4D-147K Datasets

## 1. Download and Extraction

Download **RoboTwin, HOI4D, and RE10K** from [InsScene4D-147K on Hugging Face](https://huggingface.co/datasets/HorizonRobotics/IGGT4D-InsScene4D-147K). Each dataset includes RGB images, depth, camera parameters, instance masks, and a precomputed index.

| Dataset | Sequences | Images |
| --- | ---: | ---: |
| RoboTwin | 7,765 | 1,186,199 |
| HOI4D | 2,947 | 884,100 |
| RE10K | 9,326 | 1,254,526 |
| Total | 20,038 | 3,324,825 |

Download all ZIP parts from the corresponding `robotwin/`, `hoi4d/`, or `re10k/` directory. Each part is independently extractable; part `001` includes `train.joblib`. Extract all parts into the same directory:

```bash
DATA=/path/to/InsScene4D-147K
mkdir -p "$DATA"
ARCHIVES=/path/to/InsScene4D-147K-archives
for dataset in robotwin hoi4d re10k; do
  for archive in "$ARCHIVES/$dataset/"*.zip; do
    unzip "$archive" -d "$DATA" || exit 1
  done
done
```

Expected directory structure:

```text
InsScene4D-147K/
├── robotwin/   # train.joblib, scenes/
├── hoi4d/      # train.joblib, scenes/
└── re10k/      # train.joblib, scenes/
```

The following datasets are also components of **InsScene4D-147K**. Download them separately:

| Dataset | Download |
| --- | --- |
| ScanNet++ v2 | [Dataset](https://huggingface.co/datasets/lifuguan/InsScene-15K) |
| Aria Synthetic Environments | [Dataset](https://facebookresearch.github.io/projectaria_tools/docs/open_datasets/aria_synthetic_environments_dataset) |
| SceneNet RGB-D | [Dataset](https://robotvault.bitbucket.io/scenenet-rgbd.html) |
| Infinigen | [Dataset](https://huggingface.co/datasets/lifuguan/InsScene-15K) |
| Hypersim | [Dataset](https://github.com/apple-aiml-research/ml-hypersim) |
| KubricF | [Dataset](https://github.com/google-research/kubric) |
| DynamicReplica | [Dataset](https://github.com/facebookresearch/dynamic_stereo#download-the-dynamic-replica-dataset) |
| PointOdyssey | [Dataset](https://pointodyssey.com/) |
| VKITTI2 | [Dataset](https://europe.naverlabs.com/proxy-virtual-worlds-vkitti-2/) |
| Waymo | [Dataset](https://waymo.com/open/) |
| Aria Digital Twin | [Dataset](https://facebookresearch.github.io/projectaria_tools/docs/open_datasets/aria_digital_twin_dataset) |

## 2. Dataset Indices and Data Format

Each dataset includes `train.joblib`. Set `index` in [dataset.yaml](../configs/dataset.yaml) to its absolute path. Modality paths are relative to the index directory.

### Building Indices

To rebuild a missing index or update it after changing the data, run from the repository root:

```bash
DATA=/path/to/InsScene4D-147K
for dataset in robotwin hoi4d re10k; do
  python -m training.datasets.build_index "$dataset" --root "$DATA" --workers 8 || exit 1
done
```

The [index builder](build_index.py) scans `scenes/` and creates or overwrites `train.joblib`.

### Unified Index Format

Load the index with `joblib.load(index)`. RE10K example:

```python
{
    "header": {
        "version": 1, "dataset": "re10k", "split": "train",
        "path_base": "index_directory",
        "extrinsics": "world_to_camera_opencv",
        "intrinsics": "pixel_coordinates", "depth_unit": "relative",
    },
    "scenes": [{
        "scene_id": "scene_name",
        "frame_ids": [...],       # Instance frame IDs
        "array_rows": [...],      # Row indices in geometry arrays
        "rgb_files": [...],       # Corresponding RGB filenames
        "modalities": {           # Paths relative to the index directory
            "rgb": "scenes/.../rgb",
            "instances": "scenes/.../instances",  # Instance mask directory or array file
            "depth": "scenes/.../geometry/depths.npy",
            "intrinsics": "scenes/.../geometry/intrinsics.npy",
            "extrinsics": "scenes/.../geometry/extrinsics.npy",
        },
        "depth_shape": [280, 504], # Original depth height and width
    }],
}
```

HOI4D and RE10K use relative depth; RoboTwin stores raw depth in millimeters. Instance masks are read from `modalities.instances` as follows:

| Dataset | Instance file | Frame index |
| --- | --- | --- |
| RE10K | `instances/{frame_id:05d}_mask.npy` | `frame_ids` |
| HOI4D | `instances/{frame_id:05d}.png` | `frame_ids` |
| RoboTwin | `mesh_segmentation.npy` | `array_rows` |

### Training Batch Format

`B` denotes the number of sequences and `T` the frames per sequence:

| Field | Batch shape | Description |
| --- | --- | --- |
| `images` | `[B, T, 3, H, W]` | RGB with ImageNet normalization |
| `depth` | `[B, T, H, W]` | Depth; invalid values are 0 |
| `intrinsic` | `[B, T, 3, 3]` | Intrinsics adjusted for resizing and cropping |
| `extrinsic` | `[B, T, 3, 4]` | World-to-camera extrinsics in OpenCV convention |
| `ins_mask` | `[B, T, H, W]` | Temporally consistent instance IDs |
| `valid_ins` / `ignore_mask` | `[B, T, H, W]` | Instance IDs > 0 / ≤ 0, respectively |

See [dataset.yaml](../configs/dataset.yaml) for sampling and augmentation settings, and [train.md](../train.md) for training commands.

### Adding a Dataset

1. Implement a reader returning the fields above; reuse shared processing in `common/`.
2. Extend the [index builder](build_index.py), preserving alignment between frame IDs, RGB images, and array rows.
3. Register the dataset in [reader_class](__init__.py) and [configuration validation](../train_utils/config_validation.py).
4. Add an entry to `dataset.yaml`.
