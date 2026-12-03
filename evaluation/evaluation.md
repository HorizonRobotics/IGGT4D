# IGGT4D Evaluation

[Set up the CUDA environment](../README.md#installation), place the IGGT4D weights at `checkpoints/model.safetensors`, and run the commands below from the repository root.

By default, evaluation reads from `benchmarks/` and writes to `outputs/evaluation/`. Use `--data` and `--output` to change these paths, or `--datasets` to select datasets. Each run prints per-dataset metrics and their average (`Avg`) and saves them to `summary-*.json` in the output directory.

```text
benchmarks/
├── geo_bench/
│   ├── da3_bench/
│   │   ├── streaming_frame_orders/       # Four frame-order JSON files provided with the repository
│   │   └── {hiroom,eth3d,7scenes,scannetpp}/
│   └── dynamic_bench/
│       ├── sintel/training/{final,depth,camdata_left}/
│       ├── rgbd_bonn_dataset/<sequence>/
│       └── tum/<sequence>/
└── ins_sem_bench/                       # Each dataset contains short.json and long.json
    ├── hoi4d/<scene>/{image,ins}/
    ├── pointodyssey/<scene>/{image,ins,cam,depth}/
    ├── waymo/
    │   ├── semantic_classes.txt
    │   └── <scene>/{image,ins,sem,cam,depth}/
    └── scannetpp/
        ├── top100.txt
        └── <scene>/{image,ins,sem_top100}/
```

## Geometry Benchmark

### DA3 Benchmark

We use the [official Depth Anything 3 benchmark](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/docs/BENCHMARK.md) and reorder the frames in each sequence for streaming evaluation.

Extract the [four official DA3 archives](https://huggingface.co/datasets/depth-anything/DA3-BENCH) into `benchmarks/geo_bench/da3_bench/`, alongside `streaming_frame_orders/`.

```bash
# Install dependencies for static geometry evaluation
pip install -e . scipy scikit-learn open3d plyfile huggingface_hub

# Download and extract the four DA3 datasets
DA=benchmarks/geo_bench/da3_bench
for ds in hiroom eth3d 7scenes scannetpp; do
  hf download depth-anything/DA3-BENCH "$ds.zip" --repo-type dataset --local-dir "$DA"
  unzip -nq "$DA/$ds.zip" -d "$DA"
done

# Evaluate using the frame order provided with IGGT4D
python -m evaluation geo_da3
```

Camera pose AUC, reconstruction F1, and Chamfer distance (CD) are saved to `outputs/evaluation/geo/da3/stream/`.

### Dynamic Geometry Benchmark

Prepare Sintel, Bonn, and TUM-Dynamics using the [MonST3R data preparation guide](https://github.com/Junyi42/monst3r/blob/main/data/evaluation_script.md). Place the prepared datasets under `benchmarks/geo_bench/dynamic_bench/` as shown above. The evaluator selects the sequences automatically.

For Waymo and PointOdyssey, extract the two corresponding [instance benchmark archives](#instance-evaluation) into `benchmarks/`. The evaluator reads their data from `benchmarks/ins_sem_bench/`.

```bash
# Install dependencies for dynamic geometry evaluation
pip install -e . scipy

# Run dynamic geometry evaluation
python -m evaluation geo_dynamic
```

Camera pose metrics (AUC@3, AUC@30) and depth metrics (δ₁.₂₅, AbsRel) are saved to `outputs/evaluation/geo/dynamic/stream/`.

### Additional Geometry Benchmarks

To complement the static and dynamic evaluations above, explore additional tasks and datasets in [SpatialBench](https://github.com/Ropedia/SpatialBench) and [SpatialArena](https://github.com/mvp-ai-lab/SpatialArena).

## Instance and Semantic Evaluation

The paper reports results for both the Short and Long splits. Generate instance masks for both splits before running semantic evaluation.

Both protocols use streaming inference: `online` scores each frame as it arrives, while `offline` (default) uses final instance masks and whole-scene semantic votes.

### Instance Evaluation

For the full instance benchmark, download all four [dataset archives](https://huggingface.co/datasets/HorizonRobotics/IGGT4D-Benchmark/tree/main) (HOI4D, PointOdyssey, Waymo, and ScanNet++) and extract each into `benchmarks/`. Each archive contains `ins_sem_bench/<dataset>/` with one copy of the scene data and both split files, `short.json` and `long.json`.

```bash
# Install dependencies for instance evaluation
pip install -e . scipy

# Evaluate both splits and generate masks for semantic evaluation
python -m evaluation instance --split short
python -m evaluation instance --split long
```

Per-frame instance masks and tracking metrics (T-mIoU, T-SR) are saved to `outputs/evaluation/ins_sem/instance/<split>/`.

### Semantic Evaluation

Semantic evaluation requires only the Waymo and ScanNet++ archives. Use the same output directory, split, and mode as the instance run to load the corresponding masks. The default encoders are [LSeg](https://huggingface.co/isl-org/lang-seg/blob/main/demo_e200.ckpt) for Waymo and [OpenSeg](https://github.com/tensorflow/tpu/blob/master/models/official/detection/projects/openseg/OpenSeg_demo.ipynb) for ScanNet++.

```bash
# Install dependencies for semantic evaluation
pip install huggingface_hub timm==1.0.26 pytorch-lightning tensorflow==2.21.0 git+https://github.com/openai/CLIP.git

# Download the LSeg checkpoint
hf download isl-org/lang-seg demo_e200.ckpt --local-dir checkpoints/lseg

# Set the OpenSeg download URL and local directory
MODEL=checkpoints/openseg_exported_clip
BASE=https://storage.googleapis.com/cloud-tpu-checkpoints/detection/projects/openseg/colab/exported_model
mkdir -p "$MODEL/variables"

# Download the OpenSeg SavedModel graph and variables
for file in saved_model.pb variables/variables.index variables/variables.data-00000-of-00001; do
  curl -fL --retry 3 "$BASE/$file" -o "$MODEL/$file"
done
```

After downloading the weights, the checkpoint directory should look like this.

```text
checkpoints/
├── model.safetensors                 # IGGT4D
├── lseg/
│   └── demo_e200.ckpt                # LSeg
└── openseg_exported_clip/            # OpenSeg
    ├── saved_model.pb
    └── variables/
        ├── variables.index
        └── variables.data-00000-of-00001
```

```bash
# Evaluate each split using its instance masks
python -m evaluation semantic --split short
python -m evaluation semantic --split long
```

Semantic metrics (mIoU, mAcc) are saved to `outputs/evaluation/ins_sem/semantic/<split>/`.
