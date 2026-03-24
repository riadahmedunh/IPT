# IPT — Interpretable Policy Thinking

End-to-end pipeline for training 3D point-cloud robot manipulation policies, extracting their learned representations via a Sparse Autoencoder (SAE), and visualising what the policy "thinks" at each timestep as a real-time consciousness strip.

```
Demo Point Cloud  →  PointNet Encoder  →  Flow-Matching UNet  →  Actions
                            ↓
                     Freeze Encoder
                            ↓
                     TopK Sparse Autoencoder  →  8192 Monosemantic Neurons
                            ↓
                     "This neuron fires when the gripper closes"
```

---

## Table of Contents

- [Features](#features)
- [Supported Environments](#supported-environments)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Pipeline Overview](#pipeline-overview)
  - [Step 1 — Generate Expert Demonstrations](#step-1--generate-expert-demonstrations)
  - [Step 2 — Convert HDF5 → Zarr](#step-2--convert-hdf5--zarr)
  - [Step 3 — Train the Flow Policy](#step-3--train-the-flow-policy)
  - [Step 4 — Run the SAE Analysis Pipeline](#step-4--run-the-sae-analysis-pipeline)
  - [Step 5 — Render Thinking Visualisation Video](#step-5--render-thinking-visualisation-video)
  - [Step 6 — Live Rollout Thinking Visualisation](#step-6--live-rollout-thinking-visualisation)
- [Stage 2 — Fine-Tuning with SAE](#stage-2--fine-tuning-with-sae)
- [Advanced Analysis Tools](#advanced-analysis-tools)
- [Using Different Policy Architectures](#using-different-policy-architectures)
- [Configuration Reference](#configuration-reference)
- [Full Examples](#full-examples)
- [Project Structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [Citation](#citation)
- [License](#license)

---

## Features

- **3D Point Cloud Policies** — PointNet encoder operating on raw 1024-point clouds (xyz + rgb)
- **Conditional Flow Matching** — ODE-based action generation (30-step integration), faster and more stable than DDPM
- **TopK Sparse Autoencoder** — 8192 monosemantic neurons with Top-K sparsity (k=32), ghost-gradient auxiliary loss for dead neuron prevention
- **Automated Neuron Labelling** — correlation-based analysis auto-generates human-readable labels ("gripper closing", "arm raising")
- **Thinking Visualisation** — per-frame consciousness strip showing which concepts are active
- **Multi-Environment Support** — MetaWorld (Sawyer), Adroit (Shadow Hand), Robosuite (Franka Panda)
- **Single & Dual View** — single camera for MetaWorld/Adroit, dual camera (AgentView + Eye-in-Hand) for Robosuite
- **Stage 2 Fine-Tuning** — jointly fine-tune policy + SAE for interpretable-by-construction policies

---

## Supported Environments

| `--env-type` | Robot | State dim | Action dim | Views | Point Cloud |
|---|---|---|---|---|---|
| `metaworld` | Sawyer arm | 4 | 4 | single | 1024 × 6 |
| `adroit` | Shadow Hand | 24 | 24–30 | single | 1024 × 6 |
| `robosuite` | Franka Panda | 21 | 7 | dual | 1024 × 6 × 2 |

---

## Installation

### Prerequisites

- **OS:** Ubuntu 18.04+ (tested on 20.04, 22.04)
- **GPU:** NVIDIA GPU with CUDA 11.7+ (training); CPU-only supported for SAE analysis
- **MuJoCo 2.1:** Required for all simulation environments

### 1. Install MuJoCo 2.1

```bash
mkdir -p ~/.mujoco
wget https://github.com/deepmind/mujoco/releases/download/2.1.0/mujoco210-linux-x86_64.tar.gz
tar -xzf mujoco210-linux-x86_64.tar.gz -C ~/.mujoco/

# Add to your shell profile (~/.bashrc or ~/.zshrc):
echo 'export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$HOME/.mujoco/mujoco210/bin' >> ~/.bashrc
echo 'export MUJOCO_PY_MUJOCO_PATH=$HOME/.mujoco/mujoco210' >> ~/.bashrc
source ~/.bashrc
```

### 2. Create Conda Environment

```bash
conda create -n ipt python=3.9 -y
conda activate ipt
```

### 3. Install PyTorch

```bash
# CUDA 11.8 (recommended)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Or CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 4. Install Python Dependencies

```bash
pip install numpy zarr h5py omegaconf hydra-core \
    opencv-python matplotlib scipy scikit-learn \
    termcolor tqdm einops dill \
    dm-env open3d
```

### 5. Install Third-Party Dependencies

The repository bundles specific versions of simulation libraries in `third_party/`. Install them in editable mode:

```bash
# From the repo root
bash install_deps.sh
```

This installs:
- `mujoco-py 2.1.2.14` — MuJoCo Python bindings (from `third_party/mujoco-py-2.1.2.14/`)
- `gym 0.21.0` — OpenAI Gym (from `third_party/gym-0.21.0/`)
- `mj_envs` — Adroit hand environments (from `third_party/rrl-dependencies/mj_envs/`)
- `mjrl` — MuJoCo RL utilities (from `third_party/rrl-dependencies/mjrl/`)
- `dm-env` — DeepMind Environment API

> **Note:** Edit the `TP=` path in `install_deps.sh` to point to your repo location before running.

### 6. (Optional) Install MetaWorld

```bash
cd third_party/Metaworld
pip install -e .
```

### 7. (Adroit only) Download VRL3 Expert Checkpoints

Required for generating Adroit demonstrations:

```bash
# Download from: https://drive.google.com/file/d/1iNkSrLD_N4NrezLx58L1YoBBqYYg-33u/view
# Extract and place checkpoint files as:
third_party/VRL3/ckpts/vrl3_door.pt
third_party/VRL3/ckpts/vrl3_hammer.pt
third_party/VRL3/ckpts/vrl3_pen.pt
third_party/VRL3/ckpts/vrl3_relocate.pt
```

### Verify Installation

```bash
conda activate ipt
python -c "import torch; print('PyTorch', torch.__version__, '| CUDA', torch.cuda.is_available())"
python -c "import mujoco_py; print('mujoco_py OK')"
python -c "import zarr; print('zarr OK')"
python -c "import flow_policy_3d" 2>/dev/null || echo "Note: flow_policy_3d is used via sys.path from IPT_3d/policy/"
```

---

## Quick Start

Run the full pipeline on **MetaWorld door-open** in 5 commands:

```bash
conda activate ipt
cd /path/to/IPT

# 1. Generate 100 expert demos
cd IPT_3d/env/Metaworld
python generate_metaworld_demos.py --task door-open-v3 --n-demos 100 --cameras topview \
    --output demos/door-open-v3_topview_100demos.hdf5
cd ../../..

# 2. Convert to zarr
python create_zarr.py --config config/metaworld.yaml \
    --hdf5 IPT_3d/env/Metaworld/demos/door-open-v3_topview_100demos.hdf5 \
    --output zarr/metaworld_door-open-v3.zarr --task door-open-v3

# 3. Train policy (~400 epochs)
cd IPT_3d/policy
python train_cfm_flowpolicy.py --config config/metaworld_door_open_v3.yaml \
    --zarr ../../zarr/metaworld_door-open-v3.zarr \
    --output ../../outputs/metaworld_door_open_v3 --epochs 400 --device cuda
cd ../..

# 4. SAE pipeline (extract → train → think → label)
bash run_thinking_pipeline.sh \
    --zarr zarr/metaworld_door-open-v3.zarr \
    --ckpt outputs/metaworld_door_open_v3/checkpoints/<best>.ckpt \
    --output analysis/metaworld_door_open_v3 \
    --env-type metaworld --sae-epochs 200 --device cuda

# 5. Visualise
bash run_demo_visualization.sh \
    --zarr zarr/metaworld_door-open-v3.zarr \
    --ckpt outputs/metaworld_door_open_v3/checkpoints/<best>.ckpt \
    --sae-ckpt analysis/metaworld_door_open_v3/sae_best.pt \
    --thinking analysis/metaworld_door_open_v3/thinking_profile.json \
    --hdf5 IPT_3d/env/Metaworld/demos/door-open-v3_topview_100demos.hdf5 \
    --episode 0 --output analysis/metaworld_door_open_v3/demo_thinking_ep0.mp4 \
    --env-type metaworld --device cuda
```

---

## Pipeline Overview

```
┌─────────────┐     ┌──────────┐     ┌──────────────┐     ┌──────────────────┐
│ Step 1       │     │ Step 2    │     │ Step 3        │     │ Step 4            │
│ Generate     │────▶│ HDF5 →   │────▶│ Train Flow   │────▶│ SAE Pipeline      │
│ Expert Demos │     │ Zarr     │     │ Policy (CFM) │     │ (4 sub-steps)     │
└─────────────┘     └──────────┘     └──────────────┘     └────────┬───────────┘
                                                                    │
                                     ┌──────────────┐     ┌────────▼───────────┐
                                     │ Step 6        │     │ Step 5              │
                                     │ Live Rollout  │◀────│ Demo Thinking       │
                                     │ Thinking      │     │ Video               │
                                     └──────────────┘     └────────────────────┘
```

### Step 1 — Generate Expert Demonstrations

Collect scripted expert rollouts and save them to HDF5.

#### MetaWorld

```bash
cd IPT_3d/env/Metaworld

python generate_metaworld_demos.py \
    --task     door-open-v3 \
    --n-demos  100 \
    --cameras  topview \
    --output   demos/door-open-v3_topview_100demos.hdf5
```

**Available MetaWorld tasks:**

```
door-open-v3        drawer-open-v3      pick-place-v3
push-v3             reach-v3            window-open-v3
button-press-v3     peg-insert-side-v3  drawer-close-v3
window-close-v3     button-press-topdown-v3
```

**Available cameras:**

```
corner   corner2   corner3   corner4   topview   behindGripper   gripperPOV
```

Or use the convenience shell script:

```bash
TASK="door-open-v3" NUM_DEMOS=100 CAMERAS="topview" bash generate_demos.sh
```

#### Adroit Hand

Adroit uses VRL3 pretrained expert policies. First download the checkpoints (see [Installation](#7-adroit-only-download-vrl3-expert-checkpoints)).

```bash
cd IPT_3d/env/adroit

# Generate 100 successful demos for each task
TASK=door     NUM_DEMOS=100 DEVICE=cuda bash generate_adroit_demos.sh
TASK=hammer   NUM_DEMOS=100 DEVICE=cuda bash generate_adroit_demos.sh
TASK=pen      NUM_DEMOS=100 DEVICE=cuda bash generate_adroit_demos.sh
TASK=relocate NUM_DEMOS=100 DEVICE=cuda bash generate_adroit_demos.sh
```

Output HDF5 files are saved to `demos/adroit_<task>/adroit_<task>_top_<N>demos.hdf5`.

**Task reference:**

| Task | Env ID | Camera | Action dim |
|---|---|---|---|
| `door` | `door-v0` | `top` | 28 |
| `hammer` | `hammer-v0` | `top` | 26 |
| `pen` | `pen-v0` | `vil_camera` | 24 |
| `relocate` | `relocate-v0` | `cam1` | 30 |

> **Note:** `MIN_GOAL_ACHIEVED=10` (default) requires 10 goal-achieved sub-steps before accepting an episode.

#### Inspecting Demos

```bash
cd IPT_3d/env/adroit

# Print summary
python view_adroit_demos.py demos/adroit_door/adroit_door_top_100demos.hdf5

# Save image strip (headless)
python view_adroit_demos.py demos/adroit_door/adroit_door_top_100demos.hdf5 \
    --episode 0 --peek ep0_peek.png

# Save rollout video
python view_adroit_demos.py demos/adroit_door/adroit_door_top_100demos.hdf5 \
    --episode 0 --video ep0_rollout.mp4 --fps 10

# Live playback (press q to stop)
python view_adroit_demos.py demos/adroit_door/adroit_door_top_100demos.hdf5 \
    --episode 0 --play

# Inspect point cloud at a specific frame (requires open3d)
python view_adroit_demos.py demos/adroit_door/adroit_door_top_100demos.hdf5 \
    --episode 0 --pointcloud --frame 5
```

---

### Step 2 — Convert HDF5 → Zarr

Convert the HDF5 demonstrations to the zarr format used by the policy trainer.

```bash
cd /path/to/IPT

python create_zarr.py \
    --config  config/metaworld.yaml \
    --hdf5    IPT_3d/env/Metaworld/demos/door-open-v3_topview_100demos.hdf5 \
    --output  zarr/metaworld_door-open-v3.zarr \
    --task    door-open-v3
```

Or use the convenience script:

```bash
ENV=metaworld TASK=door-open-v3 \
    HDF5=IPT_3d/env/Metaworld/demos/door-open-v3_topview_100demos.hdf5 \
    OUTPUT=zarr/metaworld_door-open-v3.zarr \
    bash create_zarr.sh
```

**Config files** for each environment family live in `config/`:

| Config | Environment |
|---|---|
| `config/metaworld.yaml` | All MetaWorld tasks |
| `config/adroit_door.yaml` | Adroit Door |
| `config/adroit_hammer.yaml` | Adroit Hammer |
| `config/adroit_pen.yaml` | Adroit Pen |
| `config/adroit_relocate.yaml` | Adroit Relocate |
| `config/robosuite.yaml` | Robosuite tasks |
| `config/dexart_*.yaml` | DexArt tasks |

**CLI reference:**

| Flag | Required | Description |
|---|---|---|
| `--config` | yes | YAML config describing HDF5 structure |
| `--hdf5` | yes | Source HDF5 file |
| `--output` | yes | Output zarr store path |
| `--task` | no | Override task name |
| `--limit` | no | Process only first N episodes |

---

### Step 3 — Train the Flow Policy

Train a Conditional Flow Matching (CFM) policy on the zarr dataset.

```bash
cd IPT_3d/policy

python train_cfm_flowpolicy.py \
    --config  config/metaworld_door_open_v3.yaml \
    --zarr    ../../zarr/metaworld_door-open-v3.zarr \
    --output  ../../outputs/metaworld_door_open_v3 \
    --epochs  400 \
    --device  cuda
```

**CLI reference:**

| Flag | Required | Default | Description |
|---|---|---|---|
| `--config` | yes | — | YAML config file (see `IPT_3d/policy/config/`) |
| `--zarr` | no | from YAML | Override zarr dataset path |
| `--output` | no | from YAML | Override output directory |
| `--epochs` | no | from YAML | Override number of epochs |
| `--batch_size` | no | from YAML | Override batch size |
| `--lr` | no | from YAML | Override learning rate |
| `--device` | no | from YAML | `cuda` or `cpu` |

Checkpoints are saved to `outputs/<task>/checkpoints/`. Pick the best checkpoint (lowest train loss or highest eval score):

```
outputs/metaworld_door_open_v3/checkpoints/epoch=360-train_loss=0.002.ckpt
```

**Pre-built policy configs** are available for 14 tasks:

```
IPT_3d/policy/config/
├── adroit_door.yaml               ├── metaworld_drawer_close_v3.yaml
├── adroit_hammer.yaml             ├── metaworld_drawer_open_v3.yaml
├── adroit_pen.yaml                ├── metaworld_peg_insert_side_v3.yaml
├── adroit_relocate.yaml           ├── metaworld_pick_place_v3.yaml
├── metaworld_button_press_        ├── metaworld_push_v3.yaml
│   topdown_v3.yaml                ├── metaworld_reach_v3.yaml
├── metaworld_door_open_v3.yaml    ├── metaworld_window_close_v3.yaml
                                   └── metaworld_window_open_v3.yaml
```

To create a config for a new task, copy an existing one and update `paths`, `task_name`, `exp_name`, `shape_meta`, and the `env_runner` section.

---

### Step 4 — Run the SAE Analysis Pipeline

Extract encoder activations → train SAE → extract thinking profile → auto-label neurons.

```bash
cd /path/to/IPT

bash run_thinking_pipeline.sh \
    --zarr       zarr/metaworld_door-open-v3.zarr \
    --ckpt       outputs/metaworld_door_open_v3/checkpoints/<best>.ckpt \
    --output     analysis/metaworld_door_open_v3 \
    --env-type   metaworld \
    --sae-epochs 200 \
    --device     cuda
```

#### What each step produces

| Step | Script | Output |
|---|---|---|
| 1/4 Extract activations | `extract_sae_activations.py` | `activations.npy` — (N_frames, d_encoder) frozen encoder features |
| 2/4 Train SAE | `train_sae.py` | `sae_best.pt` — TopK-SAE weights (d_hidden=8192, k=32) |
| 3/4 Extract thinking | `extract_thinking.py` | `thinking_profile.json` — temporal phases + feature stats |
| 4/4 Auto-label neurons | `auto_label_sae.py` | `auto_labels.json` — human-readable neuron labels |

#### Pipeline options

| Flag | Default | Description |
|---|---|---|
| `--d-hidden` | `8192` | SAE latent dimension (number of concepts) |
| `--sae-k` | `32` | Top-K sparsity (active features per frame) |
| `--sae-epochs` | `50` | SAE training epochs (200+ recommended for best results) |
| `--env-type` | auto-detect | `metaworld` / `adroit` / `robosuite` |
| `--device` | `cuda` | `cuda` or `cpu` |

#### Running individual steps

<details>
<summary>Click to expand individual step commands</summary>

```bash
# Step 1 — Extract frozen encoder activations
python extract_sae_activations.py \
    --checkpoint outputs/metaworld_door_open_v3/checkpoints/<best>.ckpt \
    --zarr       zarr/metaworld_door-open-v3.zarr \
    --output     analysis/metaworld_door_open_v3/activations.npy \
    --env-type   metaworld --device cuda

# Step 2 — Train TopK SAE
python train_sae.py \
    --activations analysis/metaworld_door_open_v3/activations.npy \
    --output      analysis/metaworld_door_open_v3 \
    --d-hidden 8192 --k 32 --epochs 200 --device cuda

# Step 3 — Extract thinking profile
python extract_thinking.py \
    --activations analysis/metaworld_door_open_v3/activations.npy \
    --sae-ckpt    analysis/metaworld_door_open_v3/sae_best.pt \
    --zarr        zarr/metaworld_door-open-v3.zarr \
    --output      analysis/metaworld_door_open_v3/thinking_profile.json \
    --d-hidden 8192 --k 32 --env-type metaworld --device cuda

# Step 4 — Auto-label neurons
python auto_label_sae.py \
    --activations analysis/metaworld_door_open_v3/activations.npy \
    --sae-ckpt    analysis/metaworld_door_open_v3/sae_best.pt \
    --zarr        zarr/metaworld_door-open-v3.zarr \
    --output      analysis/metaworld_door_open_v3/auto_labels.json \
    --d-hidden 8192 --k 32 --env-type metaworld --device cuda
```

</details>

---

### Step 5 — Render Thinking Visualisation Video

Render a per-frame video showing the policy's SAE-decoded "thinking" from a recorded demo episode:

```bash
bash run_demo_visualization.sh \
    --zarr       zarr/metaworld_door-open-v3.zarr \
    --ckpt       outputs/metaworld_door_open_v3/checkpoints/<best>.ckpt \
    --sae-ckpt   analysis/metaworld_door_open_v3/sae_best.pt \
    --thinking   analysis/metaworld_door_open_v3/thinking_profile.json \
    --hdf5       IPT_3d/env/Metaworld/demos/door-open-v3_topview_100demos.hdf5 \
    --episode    0 \
    --output     analysis/metaworld_door_open_v3/demo_thinking_ep0.mp4 \
    --env-type   metaworld --device cuda --fps 10
```

The video shows four panels:

```
┌──────────────────────────────┬───────────────────────────────────────┐
│  Topview RGB camera (HDF5)   │  Top-32 Feature Activation Bars       │
├──────────────────────────────┤  (sorted by temporal centroid)         │
│  Front-View X-Z Point Cloud  │                                       │
│  (arm height, EEF star=★)    │                                       │
├──────────────────────────────┴───────────────────────────────────────┤
│  THINKING: Moving toward target | Raising arm | Closing gripper       │
├──────────────────────────────────────────────────────────────────────┤
│  Feature activation timeline heatmap (columns=frames, rows=features) │
└──────────────────────────────────────────────────────────────────────┘
```

| Flag | Default | Description |
|---|---|---|
| `--episode` | `0` | Episode index to visualise |
| `--fps` | `10` | Output video frame rate |
| `--n-features` | `32` | Number of top features to display |
| `--hdf5` | — | Original HDF5 for RGB images (recommended) |

---

### Step 6 — Live Rollout Thinking Visualisation

Run a **live simulation rollout** and watch the policy's thinking in real time.

```bash
bash run_rollout_visualization.sh \
    --config    IPT_3d/policy/config/metaworld_door_open_v3.yaml \
    --ckpt      outputs/metaworld_door_open_v3/checkpoints/<best>.ckpt \
    --sae-ckpt  analysis/metaworld_door_open_v3/sae_best.pt \
    --thinking  analysis/metaworld_door_open_v3/thinking_profile.json \
    --output    analysis/metaworld_door_open_v3/rollout_thinking.mp4 \
    --env-type  metaworld --seed 0 --max-steps 200 --device cuda
```

Add `--no-live` for headless / server environments (produces the same MP4 without any cv2 windows):

```bash
bash run_rollout_visualization.sh ... --no-live
```

| Flag | Default | Description |
|---|---|---|
| `--seed` | `0` | Random seed for the env + policy |
| `--max-steps` | `200` | Maximum rollout steps |
| `--render-size` | `480` | Env render resolution |
| `--fps` | `10` | Output video frame rate |
| `--n-features` | `32` | Number of top SAE features to display |
| `--no-live` | off | Disable live cv2 windows (headless) |

---

## Stage 2 — Fine-Tuning with SAE

After the SAE pipeline, optionally **jointly fine-tune** the full system (Encoder + SAE + UNet) so the policy operates *through* the sparse bottleneck — producing interpretable-by-construction policies.

```bash
python finetune_with_sae.py \
    --policy-checkpoint  outputs/metaworld_door_open_v3/checkpoints/<best>.ckpt \
    --sae-checkpoint     analysis/metaworld_door_open_v3/sae_best.pt \
    --zarr               zarr/metaworld_door-open-v3.zarr \
    --output             outputs/metaworld_door_open_v3_finetuned/ \
    --epochs 100 \
    --lr 1e-4 \
    --batch-size 50 \
    --sae-d-hidden 8192 \
    --sae-k 32 \
    --rec-weight 0.1 \
    --aux-weight 0.03
```

**Training objectives (jointly):**

```
L_total = L_CFM + λ_rec · L_reconstruction + λ_aux · L_ghost_gradient
```

| Flag | Default | Description |
|---|---|---|
| `--policy-checkpoint` | required | Stage 0 policy `.ckpt` |
| `--sae-checkpoint` | required | Stage 1 SAE `sae_best.pt` |
| `--zarr` | required | Dataset zarr |
| `--output` | required | Output directory for finetuned checkpoint |
| `--epochs` | `100` | Fine-tuning epochs |
| `--lr` | `1e-4` | Learning rate (lower than Stage 0) |
| `--rec-weight` | `0.1` | SAE reconstruction loss weight |
| `--aux-weight` | `0.03` | Ghost gradient auxiliary loss weight |

---

## Advanced Analysis Tools

### Policy Health Monitor

Build a "golden pattern" from successful demos and detect deviations at inference time:

```bash
# Build golden pattern from demos
python policy_health_monitor.py --mode build \
    --checkpoint outputs/<task>/checkpoints/<best>.ckpt \
    --zarr zarr/<task>.zarr \
    --output golden_pattern/

# Compare a single episode against golden pattern
python policy_health_monitor.py --mode compare \
    --golden golden_pattern/golden_pattern.npz \
    --checkpoint outputs/<task>/checkpoints/<best>.ckpt \
    --zarr zarr/<task>.zarr --episode 5

# Generate a health report video
python policy_health_monitor.py --mode video \
    --golden golden_pattern/golden_pattern.npz \
    --checkpoint outputs/<task>/checkpoints/<best>.ckpt \
    --zarr zarr/<task>.zarr
```

### Neuron Phase Analysis

Discover which neurons are responsible for each task phase:

```bash
python analyze_neuron_phases.py \
    --golden golden_pattern/golden_pattern.npz \
    --zarr zarr/<task>.zarr \
    --top_n 32 \
    --output neuron_phase_labels.json
```

### SAE Feature Analysis

Find max-activating exemplar frames for each neuron and optionally run causal interventions:

```bash
python analyze_sae_features.py \
    --policy-checkpoint outputs/<task>/checkpoints/<best>.ckpt \
    --sae-checkpoint analysis/<task>/sae_best.pt \
    --zarr zarr/<task>.zarr \
    --activations analysis/<task>/activations.npy \
    --output analysis/<task>/ \
    --top-neurons 100 --top-frames 5 \
    --run-causal-test   # optional: ablate neurons and measure action change
```

---

## Using Different Policy Architectures

### Current Architecture: Conditional Flow Matching (CFM)

The default policy uses **Conditional Flow Matching** (also known as Consistency Flow Matching), which generates actions by solving an ODE from noise to the action distribution:

```
x_t = (1-t) · x_noise + t · x_action     # linear interpolation path
v_θ(x_t, t) = x_action - x_noise          # learned velocity field
```

This is implemented in `FlowPolicy` with a `ConditionalUnet1D` backbone and 30-step ODE integration. It is **faster** and **more stable** to train than traditional diffusion models (DDPM).

### Adapting for Diffusion Policy (DDPM)

The codebase includes diffusion model architectures in `IPT_3d/policy/flow_policy_3d/models/` that can serve as a starting point for a DDPM-based policy:

- `ddpm.py` — Denoising Diffusion Probabilistic Model (U-Net variant)
- `ncsnpp.py` — Noise-Conditional Score Network++ (score-based diffusion)
- `ema.py` — Exponential Moving Average for model smoothing

To use a diffusion-based policy instead of flow matching:

1. **Create a new policy class** extending `BasePolicy` (in `flow_policy_3d/policy/`) that uses DDPM forward/reverse diffusion instead of ODE integration.

2. **Modify the training config** — replace the `Conditional_ConsistencyFM` block with DDPM-appropriate config:

   ```yaml
   # Instead of:
   Conditional_ConsistencyFM:
     eps: 5.0e-3
     num_segments: 3
     num_inference_step: 30

   # Use:
   DDPM:
     num_diffusion_timesteps: 100
     beta_schedule: linear
     beta_start: 0.0001
     beta_end: 0.02
     num_inference_steps: 100
   ```

3. **Create a new training script** — adapt `train_cfm_flowpolicy.py` to use DDPM noise schedules and the denoising score matching objective.

4. **SAE pipeline is architecture-agnostic** — the SAE analysis pipeline works on any policy that uses the same `FlowPolicyEncoder` (PointNet). As long as your policy uses the same encoder, Steps 4–6 work unchanged:
   ```
   Any Policy Encoder (frozen) → extract_sae_activations.py → train_sae.py → ...
   ```

> **Key insight:** The interpretability pipeline (SAE + thinking extraction) is **decoupled** from the action-generation method. You only need the same encoder architecture — the downstream UNet/diffusion/flow-matching method doesn't affect the SAE analysis.

### Adapting for Other Encoder Architectures

If you want to use a different encoder (e.g., PointNet++, DGCNN, or a vision transformer):

1. Replace `FlowPolicyEncoder` in `flow_policy_3d/model/vision/pointnet_extractor.py`
2. Update `encoder_output_dim` in the YAML config to match your new encoder's output dimension
3. The SAE's `d_in` will automatically match the encoder output dimension via `extract_sae_activations.py`

---

## Configuration Reference

### HDF5 → Zarr Config (`config/*.yaml`)

Controls how raw HDF5 demonstrations are converted to zarr format:

```yaml
task:
  name: metaworld_task
hdf5:
  observations:
    agent_pos:
      - path: obs/hand_pos           # key path inside HDF5
    point_clouds:
      - name: point_cloud
        path: obs/{camera}/pointcloud # {camera} resolved at runtime
        shape: [1024, 6]              # 1024 points × (xyz + rgb)
  action:
    path: action
    shape: [4]                        # action dimension
output:
  num_points: 1024
```

### Policy Training Config (`IPT_3d/policy/config/*.yaml`)

Controls the full training setup — model architecture, dataset handling, evaluation:

```yaml
# ---- Paths ----
paths:
  zarr_path: /path/to/dataset.zarr
  output_dir: /path/to/outputs/

# ---- Shape meta ----
shape_meta:
  obs:
    point_cloud:
      shape: [1024, 6]         # 1024 points × 6 channels (xyz+rgb)
    agent_pos:
      shape: [4]               # proprioceptive state dimension
  action:
    shape: [4]                 # action dimension

# ---- Temporal ----
horizon: 16                    # prediction horizon T
n_obs_steps: 2                 # observation window fed to encoder
n_action_steps: 8              # action steps executed per inference

# ---- Policy architecture ----
policy:
  use_dual_view: false         # true for robosuite (dual camera)
  condition_type: film         # FiLM conditioning for UNet
  diffusion_step_embed_dim: 128
  down_dims: [256, 512, 1024]  # UNet channel dimensions
  encoder_output_dim: 64       # PointNet output channels
  use_pc_color: true           # use RGB in point cloud (6-ch vs 3-ch)
  pointnet_type: mlp
  Conditional_ConsistencyFM:
    eps: 5.0e-3
    num_segments: 3
    num_inference_step: 30     # ODE integration steps

# ---- Env runner (eval during training) ----
env_runner:
  _target_: flow_policy_3d.env_runner.metaworld_v3_runner.MetaWorldV3Runner
  task_name: door-open-v3
  camera: topview
  eval_episodes: 3
  max_steps: 200

# ---- Training ----
training:
  num_epochs: 400
  seed: 42
  use_ema: true
```

---

## Full Examples

### MetaWorld — Drawer Open (end-to-end)

<details>
<summary>Click to expand</summary>

```bash
conda activate ipt
cd /path/to/IPT

# 1. Generate demos
cd IPT_3d/env/Metaworld
python generate_metaworld_demos.py \
    --task drawer-open-v3 --num_demos 100 \
    --cameras topview \
    --output demos/drawer-open-v3_topview_100demos.hdf5
cd ../../..

# 2. Convert to zarr
python create_zarr.py \
    --config config/metaworld.yaml \
    --hdf5   IPT_3d/env/Metaworld/demos/drawer-open-v3_topview_100demos.hdf5 \
    --output zarr/metaworld_drawer-open-v3.zarr \
    --task   drawer-open-v3

# 3. Train policy
cd IPT_3d/policy
python train_cfm_flowpolicy.py \
    --config config/metaworld_drawer_open_v3.yaml \
    --zarr   ../../zarr/metaworld_drawer-open-v3.zarr \
    --output ../../outputs/metaworld_drawer_open_v3 \
    --epochs 400 --device cuda
cd ../..

# 4. SAE pipeline
bash run_thinking_pipeline.sh \
    --zarr       zarr/metaworld_drawer-open-v3.zarr \
    --ckpt       outputs/metaworld_drawer_open_v3/checkpoints/<best>.ckpt \
    --output     analysis/metaworld_drawer_open_v3 \
    --env-type   metaworld --sae-epochs 200 --device cuda

# 5. Demo visualisation
bash run_demo_visualization.sh \
    --zarr       zarr/metaworld_drawer-open-v3.zarr \
    --ckpt       outputs/metaworld_drawer_open_v3/checkpoints/<best>.ckpt \
    --sae-ckpt   analysis/metaworld_drawer_open_v3/sae_best.pt \
    --thinking   analysis/metaworld_drawer_open_v3/thinking_profile.json \
    --hdf5       IPT_3d/env/Metaworld/demos/drawer-open-v3_topview_100demos.hdf5 \
    --episode    0 \
    --output     analysis/metaworld_drawer_open_v3/demo_thinking_ep0.mp4 \
    --env-type   metaworld --device cuda

# 6. Live rollout (headless)
bash run_rollout_visualization.sh \
    --config    IPT_3d/policy/config/metaworld_drawer_open_v3.yaml \
    --ckpt      outputs/metaworld_drawer_open_v3/checkpoints/<best>.ckpt \
    --sae-ckpt  analysis/metaworld_drawer_open_v3/sae_best.pt \
    --thinking  analysis/metaworld_drawer_open_v3/thinking_profile.json \
    --output    analysis/metaworld_drawer_open_v3/rollout_thinking.mp4 \
    --env-type  metaworld --seed 0 --max-steps 200 --device cuda --no-live
```

</details>

### Adroit Hand — Door (end-to-end)

<details>
<summary>Click to expand</summary>

```bash
conda activate ipt
cd /path/to/IPT

# 1. Generate expert demos
cd IPT_3d/env/adroit
TASK=door NUM_DEMOS=100 DEVICE=cuda bash generate_adroit_demos.sh

# (optional) verify
python view_adroit_demos.py demos/adroit_door/adroit_door_top_100demos.hdf5 \
    --episode 0 --peek ep0_peek.png
cd ../../..

# 2. Convert HDF5 → zarr
python create_zarr.py \
    --config config/adroit_door.yaml \
    --hdf5   IPT_3d/env/adroit/demos/adroit_door/adroit_door_top_100demos.hdf5 \
    --output zarr/adroit_door.zarr

# 3. Train FlowPolicy
cd IPT_3d/policy
python train_cfm_flowpolicy.py \
    --config config/adroit_door.yaml \
    --zarr   ../../zarr/adroit_door.zarr \
    --output ../../outputs/adroit_door \
    --epochs 400 --device cuda
cd ../..

# 4. SAE analysis pipeline
bash run_thinking_pipeline.sh \
    --zarr       zarr/adroit_door.zarr \
    --ckpt       outputs/adroit_door/checkpoints/<best>.ckpt \
    --output     analysis/adroit_door \
    --env-type   adroit --sae-epochs 200 --device cuda

# 5. Demo thinking video
bash run_demo_visualization.sh \
    --zarr       zarr/adroit_door.zarr \
    --ckpt       outputs/adroit_door/checkpoints/<best>.ckpt \
    --sae-ckpt   analysis/adroit_door/sae_best.pt \
    --thinking   analysis/adroit_door/thinking_profile.json \
    --hdf5       IPT_3d/env/adroit/demos/adroit_door/adroit_door_top_100demos.hdf5 \
    --episode    0 \
    --output     analysis/adroit_door/demo_thinking_ep0.mp4 \
    --env-type   adroit --device cuda --fps 10

# 6. Live rollout (headless)
bash run_rollout_visualization.sh \
    --config    IPT_3d/policy/config/adroit_door.yaml \
    --ckpt      outputs/adroit_door/checkpoints/<best>.ckpt \
    --sae-ckpt  analysis/adroit_door/sae_best.pt \
    --thinking  analysis/adroit_door/thinking_profile.json \
    --output    analysis/adroit_door/rollout_thinking.mp4 \
    --env-type  adroit --seed 0 --max-steps 200 --device cuda --no-live
```

Replace `door` with `hammer`, `pen`, or `relocate` and use the matching config file (`config/adroit_hammer.yaml`, etc.).

</details>

---

## Project Structure

```
IPT/
├── README.md                          # This file
├── env_config.py                      # Environment registry (auto-detection, state/action specs)
│
├── ── Pipeline Scripts ──
├── create_zarr.py                     # HDF5 → Zarr converter
├── extract_sae_activations.py         # Freeze encoder, extract activations → .npy
├── train_sae.py                       # Train TopK Sparse Autoencoder
├── extract_thinking.py                # Discover task phases, compute feature stats
├── auto_label_sae.py                  # Auto-generate neuron labels
├── finetune_with_sae.py               # Stage 2: joint policy+SAE fine-tuning
│
├── ── Visualisation ──
├── visualize_thinking.py              # Static consciousness strip (selected frames)
├── visualize_demo_thinking.py         # Per-frame thinking video from demo episode
├── visualize_rollout_thinking.py      # Live rollout + thinking video
├── visualize_policy.py                # Policy action predictions
├── visualize_zarr_pc.py               # Inspect zarr point clouds
│
├── ── Analysis ──
├── policy_health_monitor.py           # Golden pattern + deviation detection
├── analyze_neuron_phases.py           # Phase-aware neuron role analysis
├── analyze_sae_features.py            # Max-activating exemplars + causal tests
├── analyze_rollout_video.py           # Offline real-robot rollout analysis
│
├── ── Shell Orchestrators ──
├── run_thinking_pipeline.sh           # 4-step SAE pipeline (one command)
├── run_demo_visualization.sh          # Demo thinking video
├── run_rollout_visualization.sh       # Live rollout thinking video
├── create_zarr.sh                     # HDF5 → Zarr convenience script
├── install_deps.sh                    # Third-party dependency installer
│
├── ── Configuration ──
├── config/                            # HDF5 → Zarr conversion configs
│   ├── metaworld.yaml
│   ├── adroit_door.yaml
│   ├── adroit_hammer.yaml
│   ├── robosuite.yaml
│   └── ...
│
├── ── Core Library ──
├── IPT_3d/
│   ├── env/
│   │   ├── Metaworld/                 # MetaWorld demo generation
│   │   └── adroit/                    # Adroit demo generation
│   └── policy/
│       ├── train_cfm_flowpolicy.py    # Main policy training script
│       ├── train.py                   # TrainFlowPolicyWorkspace (Hydra)
│       ├── config/                    # Policy training YAML configs (14 tasks)
│       └── flow_policy_3d/
│           ├── policy/
│           │   ├── flowpolicy.py      # FlowPolicy (CFM + PointNet + UNet)
│           │   └── base_policy.py     # Base policy interface
│           ├── model/
│           │   ├── vision/
│           │   │   └── pointnet_extractor.py  # PointNet encoder
│           │   ├── flow/
│           │   │   └── conditional_unet1d.py  # Conditional UNet1D
│           │   └── sae/
│           │       └── top_k_sae.py           # TopK SAE implementation
│           └── models/
│               ├── ddpm.py            # DDPM architecture (reference)
│               ├── ncsnpp.py          # Score-based diffusion (reference)
│               └── ema.py             # EMA utilities
│
├── ── Third-Party (bundled) ──
├── third_party/
│   ├── mujoco-py-2.1.2.14/           # MuJoCo Python bindings
│   ├── gym-0.21.0/                    # OpenAI Gym (pinned version)
│   ├── Metaworld/                     # MetaWorld environments
│   ├── VRL3/                          # VRL3 (Adroit expert policies)
│   ├── rrl-dependencies/              # mj_envs + mjrl
│   ├── dexart-release/                # DexArt environments
│   └── pytorch3d_simplified/          # Simplified PyTorch3D
│
├── ── Outputs ──
├── zarr/                              # Converted zarr datasets
├── outputs/                           # Policy checkpoints + logs
├── analysis/                          # SAE results + thinking profiles
│
└── docs/
    ├── ipt_paper.tex                  # Technical paper (LaTeX)
    └── ipt_pipeline.tex               # Pipeline documentation
```

---

## Output Directory Structure

After running the full pipeline, you get:

```
analysis/<task>/
├── activations.npy              # (N_frames, d_encoder) frozen encoder features
├── activations.meta.json        # traceability metadata
├── sae_best.pt                  # best SAE checkpoint
├── sae_epoch*.pt                # intermediate SAE checkpoints
├── thinking_profile.json        # per-feature stats + temporal phases
├── auto_labels.json             # human-readable neuron labels
├── demo_corr_matrices.npz       # pre-computed correlations
├── demo_thinking_ep0.mp4        # demo thinking visualisation video
└── rollout_thinking.mp4         # live rollout thinking video

outputs/<task>/
├── checkpoints/
│   ├── epoch=100-train_loss=0.015.ckpt
│   ├── epoch=200-train_loss=0.008.ckpt
│   └── epoch=360-train_loss=0.002.ckpt
└── logs/                        # training logs
```

---

## Troubleshooting

| Error | Fix |
|---|---|
| `ModuleNotFoundError: flow_policy_3d` | Check that `sys.path` includes `IPT_3d/policy`. The scripts set this automatically. |
| `ZeroDivisionError` in `train_sae.py` | Dataset too small for batch size; lower `--batch-size` |
| `NameError: get_env_config` | Ensure `env_config.py` is in the repo root and `ipt` env is active |
| Black/sparse point cloud in video | Pass `--hdf5` to `visualize_demo_thinking.py` for RGB images |
| CUDA out of memory | Lower `--batch-size` in training or use `--device cpu` for SAE |
| `mujoco_py` build errors | Ensure MuJoCo 2.1 is at `~/.mujoco/mujoco210/` and `LD_LIBRARY_PATH` is set |
| `ImportError: No module named 'mj_envs'` | Run `bash install_deps.sh` (editable installs from `third_party/`) |
| `FileNotFoundError: vrl3_*.pt` | Download VRL3 checkpoints to `third_party/VRL3/ckpts/` (see Installation) |
| `gym.error.NameNotFound` for MetaWorld | Install MetaWorld: `cd third_party/Metaworld && pip install -e .` |
| `LD_LIBRARY_PATH` not set | Add `export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$HOME/.mujoco/mujoco210/bin` to `~/.bashrc` |

---


## License

This project is provided for research purposes. See individual third-party components for their respective licenses.
