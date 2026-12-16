# ActAlign: Action-Aware Representation Alignment for Generalizable Vision-Language-Action Models

[![Paper](https://img.shields.io/badge/arXiv-2612.21677-b31b1b.svg)](https://arxiv.org/abs/2612.21677)
[![Project Page](https://img.shields.io/badge/Project-Page-2f7d24.svg)](https://lydia-yang.github.io/ActAlign/)
[![Real-Robot Videos](https://img.shields.io/badge/Real--Robot-Videos-ef8a2b.svg)](https://lydia-yang.github.io/ActAlign/#rollouts)

**Yiyuan Yang**<sup>1</sup>, **Guodong Long**<sup>1</sup>, **Xiangpeng Yang**<sup>1</sup>, **Dikai Liu**<sup>1</sup>, **Qinghua Lu**<sup>2</sup>, **Jing Jiang**<sup>1</sup>  
<sup>1</sup>University of Technology Sydney, <sup>2</sup>CSIRO

<p align="center">
  <img src="docs/assets/figs/schematic.svg" width="70%" alt="Animated schematic: three objects stay in separate columns for Qwen3-VL, QwenGR00T and ActAlign, while the three actions are mixed in Qwen3-VL, partly grouped in QwenGR00T and form separate rows in ActAlign.">
</p>

A VLM's features separate objects but mix actions, and standard VLA fine-tuning only partly fixes that. ActAlign trains the VLM's own tokens to reconstruct the demonstrated action trajectory, through the same decoder that the diffusion action head uses. It needs no extra data or annotations, and the alignment branch is dropped at inference.

<p align="center">
  <img src="docs/assets/figs/framework.svg" width="100%" alt="ActAlign framework: a VLM encoder, an action-aware alignment module used only in training, and an action prediction module that shares its decoder with the alignment module.">
</p>

## News

- **2026.12.16** Code and [project page](https://lydia-yang.github.io/ActAlign/) released.
- **2026.12.14** Paper released on [arXiv](https://arxiv.org/abs/2612.21677).

## Quick start

ActAlign is built on [starVLA](https://github.com/starVLA/starVLA). The `code/` folder of this repository replaces the `starVLA/` package of starVLA at commit `b154df2`. The method itself is one framework, `QwenGR00TDifAction`, in [`code/model/framework/QwenGR00TDifAction.py`](code/model/framework/QwenGR00TDifAction.py). Data loading, training and evaluation are starVLA's.

### Install

```bash
git clone https://github.com/Lydia-yang/ActAlign.git
git clone https://github.com/starVLA/starVLA.git
cd starVLA
git checkout b154df2

# put the ActAlign code over the starVLA package
cp -r ../ActAlign/code/. starVLA/

# same environment as starVLA (Python 3.10)
conda create -n starVLA python=3.10 -y
conda activate starVLA
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
pip install -e .
```

All commands below are run from the root of this `starVLA` checkout.

### Prepare the backbone and data

```bash
# Qwen3-VL-4B with the action tokens that the alignment branch reads
hf download StarVLA/Qwen3-VL-4B-Instruct-Action \
  --local-dir playground/Pretrained_models/Qwen3-VL-4B-Instruct-Action

# LIBERO in LeRobot format, linked under playground/Datasets/LEROBOT_LIBERO_DATA
export DEST=/path/to/your/data
bash examples/LIBERO/data_preparation.sh
```

The backbone folder name must contain `-Action`: that is how the code knows the action tokens are present. To build it yourself from `Qwen/Qwen3-VL-4B-Instruct`, see [`add_qwen_special_tokens`](code/model/modules/vlm/tools/add_qwen_special_tokens/README.md).

### Training

LIBERO, all four suites, on 8 GPUs:

```bash
accelerate launch \
  --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes 8 \
  starVLA/training/train_starvla.py \
  --config_yaml examples/LIBERO/train_files/starvla_cotrain_libero.yaml \
  --framework.name QwenGR00TDifAction \
  --framework.qwenvl.base_vlm playground/Pretrained_models/Qwen3-VL-4B-Instruct-Action \
  --datasets.vla_data.data_root_dir playground/Datasets/LEROBOT_LIBERO_DATA \
  --datasets.vla_data.data_mix libero_all \
  --datasets.vla_data.per_device_batch_size 8 \
  --trainer.loss_scale.vlm 0.1 \
  --trainer.max_train_steps 30000 \
  --trainer.save_interval 10000 \
  --run_root_dir results/Checkpoints \
  --run_id actalign_libero \
  --wandb_entity your_wandb_entity \
  --wandb_project actalign
```

- `--framework.name QwenGR00TDifAction` selects ActAlign. `QwenGR00T` trains the same model without alignment (the baseline).
- `--trainer.loss_scale.vlm` is the alignment loss weight λ (0.1 in the paper).
- Any key of the YAML config can be overridden on the command line in the same way.
- Checkpoints are saved to `results/Checkpoints/actalign_libero/checkpoints/steps_<N>_pytorch_model.pt`.
- Set `export WANDB_MODE=disabled` to train without Weights & Biases.

Settings used in the paper (NVIDIA H100 94 GB, DeepSpeed ZeRO-2):

| Benchmark | GPUs | Batch / GPU | Steps | Time / run |
| --- | :---: | :---: | :---: | :---: |
| LIBERO (also evaluated on LIBERO-Plus) | 8 | 8 | 30K | ≈ 6.8 h |
| SimplerEnv (Bridge-v2 + Fractal) | 4 | 16 | 50K | ≈ 24 h |
| RoboTwin 2.0 | 8 | 16 | 150K | ≈ 50 h |
| Real robot | 4 | 16 | 5K | ≈ 2 h |

For SimplerEnv and RoboTwin 2.0, use the configs and data guides in `examples/SimplerEnv` and `examples/Robotwin` with the same `--framework.name`.

### Evaluation

Evaluation uses two terminals: a policy server in the `starVLA` environment and the simulator in its own environment. Install LIBERO as described in `examples/LIBERO/README.md`.

```bash
# terminal 1 (starVLA environment): policy server
export PYTHONPATH=$(pwd):${PYTHONPATH}
CUDA_VISIBLE_DEVICES=0 python deployment/model_server/server_policy.py \
  --ckpt_path results/Checkpoints/actalign_libero/checkpoints/steps_30000_pytorch_model.pt \
  --port 5694 \
  --use_bf16
```

```bash
# terminal 2 (LIBERO environment): simulator
export LIBERO_HOME=/path/to/LIBERO
export LIBERO_CONFIG_PATH=${LIBERO_HOME}/libero
export PYTHONPATH=$(pwd):${LIBERO_HOME}:${PYTHONPATH}
python examples/LIBERO/eval_files/eval_libero.py \
  --args.pretrained-path results/Checkpoints/actalign_libero/checkpoints/steps_30000_pytorch_model.pt \
  --args.host 127.0.0.1 \
  --args.port 5694 \
  --args.task-suite-name libero_goal \
  --args.num-trials-per-task 50 \
  --args.video-out-path results/libero_goal/actalign_libero
```

`--args.task-suite-name` is one of `libero_spatial`, `libero_object`, `libero_goal`, `libero_10`. LIBERO-Plus is evaluated zero-shot with the same LIBERO checkpoint; follow `examples/LIBERO-plus/README.md`. SimplerEnv and RoboTwin 2.0 follow the same server and client pattern under `examples/SimplerEnv` and `examples/Robotwin`.

## Results

Success rate (%). The baseline is the same architecture trained without alignment: QwenGR00T, or VLAct-GR00T on RoboTwin 2.0, where both models use a VLAct backbone.

| Benchmark | Setting | Baseline | ActAlign |
| --- | --- | :---: | :---: |
| LIBERO-Plus | out-of-domain, average | 74.1 | **78.4** |
| LIBERO | in-domain, average | 96.4 | **96.8** |
| RoboTwin 2.0 | Clean / Random | 89.6 / 87.4 | **90.7** / **91.6** |
| SimplerEnv Google Robot | average | 59.0 | **59.4** |
| SimplerEnv WidowX | average | 62.9 | **63.4** |

Full tables and real-robot rollouts are in the [paper](https://arxiv.org/abs/2612.21677) and on the [project page](https://lydia-yang.github.io/ActAlign/).

## Citation

```bibtex
@article{yang2026actalign,
  title   = {ActAlign: Action-Aware Representation Alignment for
             Generalizable Vision-Language-Action Models},
  author  = {Yang, Yiyuan and Long, Guodong and Yang, Xiangpeng and
             Liu, Dikai and Lu, Qinghua and Jiang, Jing},
  journal = {arXiv preprint arXiv:2612.21677},
  year    = {2026}
}
```

## Acknowledgements

This codebase is built on [starVLA](https://github.com/starVLA/starVLA). We also thank the authors of Qwen3-VL, LIBERO, LIBERO-Plus, SimplerEnv, RoboTwin 2.0 and VLAct for making their models and benchmarks available.
