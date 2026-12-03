# Training

Follow the [installation guide](../README.md#installation), then install training dependencies from the repository root:

```bash
pip install -e . joblib PyYAML tensorboard "setuptools<81"
```

## 1. Configuration

Download `model.safetensors` from [DA3 Large](https://huggingface.co/depth-anything/DA3-LARGE-1.1/tree/main) or [DA3 Giant](https://huggingface.co/depth-anything/DA3-GIANT-1.1/tree/main), and edit [train.yaml](configs/train.yaml):

```yaml
size: large                         # Match the checkpoint model size
initialization: da3
pretrained_checkpoint: /path/to/model.safetensors
output_dir: /path/to/outputs
experiment_name: iggt4d-large
dataset_config: dataset.yaml        # Relative to train.yaml
resume: null
```

Download RoboTwin, HOI4D, and RE10K from [InsScene4D-147K on Hugging Face](https://huggingface.co/datasets/HorizonRobotics/IGGT4D-InsScene4D-147K). Follow the [dataset guide](datasets/datasets.md) for extraction, then set the index paths in [dataset.yaml](configs/dataset.yaml):

| Field | Path |
| --- | --- |
| `datasets.robotwin.index` | `/path/to/InsScene4D-147K/robotwin/train.joblib` |
| `datasets.hoi4d.index` | `/path/to/InsScene4D-147K/hoi4d/train.joblib` |
| `datasets.re10k.index` | `/path/to/InsScene4D-147K/re10k/train.joblib` |

The default Large frame budget is `24`. For Giant, set `size: giant`, select the Giant checkpoint, and set `frames_per_batch: 8` in `dataset.yaml`.

## 2. Training

```bash
# Single GPU
python -m training.train --config training/configs/train.yaml

# Single node, 8 GPUs
torchrun --standalone --nproc-per-node=8 \
  -m training.train --config training/configs/train.yaml
```

Training runs geometry optimization followed by joint geometry and instance optimization. Outputs are saved to `output_dir/experiment_name/`, with a shared TensorBoard run in `tensorboard/`. Geometry uses one continuous learning-rate schedule across both stages; instance warmup starts in the joint stage.

For two nodes with 8 GPUs each, run the following on both nodes with `NODE_RANK` set to `0` and `1`, respectively. Set `MASTER_ADDR` to the first node’s IP and use shared data and output paths.

```bash
MASTER_ADDR=10.0.0.1
NODE_RANK=0
torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port=29500 \
  -m training.train --config training/configs/train.yaml
```

## 3. Resuming

Set `resume` in `train.yaml`, or pass the checkpoint directory at launch:

```bash
python -m training.train --config training/configs/train.yaml \
  --resume /path/to/outputs/iggt4d-large/geometry/checkpoint-epoch-3
```

Joint-stage checkpoints are saved under `geometry_instance/`. Resume with the same training configuration, dataset indices, and GPU count.
