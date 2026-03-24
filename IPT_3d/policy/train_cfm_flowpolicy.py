#!/usr/bin/env python3
"""
FlowPolicy training script – config-driven via YAML.

All hyperparameters, paths, and shape metadata live in a YAML file under
config/. Pass the config file with --config:

  python train_cfm_flowpolicy.py --config config/metaworld_drawer_open_v3.yaml

Optional overrides:
  --zarr /path/to/custom.zarr
  --output /path/to/output_dir
  --epochs 200
  --batch_size 32
  --device cpu
"""

import sys
import os
import argparse
import pathlib

import numpy as np
import torch
import torch.nn as nn
import zarr
from omegaconf import OmegaConf

# ---------------------------------------------------------------------------
# Bootstrap: resolve FlowPolicy root and change working directory before
# importing flow_policy_3d, which expects to run from its own root.
# ---------------------------------------------------------------------------
SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
FLOWPOLICY_ROOT = SCRIPT_DIR / 'FlowPolicy' / 'FlowPolicy'
if FLOWPOLICY_ROOT.exists():
    sys.path.insert(0, str(FLOWPOLICY_ROOT))
    os.chdir(str(FLOWPOLICY_ROOT))

from flow_policy_3d.policy.flowpolicy import FlowPolicy
from flow_policy_3d.model.common.normalizer import LinearNormalizer
from flow_policy_3d.dataset.base_dataset import BaseDataset
from train import TrainFlowPolicyWorkspace

from action_normalizer import (
    array_to_stats,
    SingleFieldLinearNormalizer,
    _identity_info_like,
)
from flow_policy_3d.model.vision.pointnet_extractor import (
    PointNetEncoderXYZRGB,
    PointNetEncoderXYZ,
    create_mlp,
)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def dict_apply(data, func):
    if isinstance(data, dict):
        return {k: dict_apply(v, func) for k, v in data.items()}
    return func(data)


# ---------------------------------------------------------------------------
# Action normalizer (identity – no normalization)
# ---------------------------------------------------------------------------

def custom_robot_action_normalizer_from_stat(stat):
    example = stat['max'].astype(np.float32)
    scale  = np.ones_like(example, dtype=np.float32)
    offset = np.zeros_like(example, dtype=np.float32)
    info   = _identity_info_like(example)
    return SingleFieldLinearNormalizer.create_manual(
        scale=scale, offset=offset, input_stats_dict=info
    )


# ---------------------------------------------------------------------------
# Single-view point cloud encoder
# ---------------------------------------------------------------------------

class SingleViewFlowPolicyEncoder(nn.Module):
    """
    Single point cloud view + agent_pos encoder.
    Produces a flat feature vector for FlowPolicy's global conditioning.
    """
    def __init__(self,
                 observation_space: dict,
                 out_channel: int = 64,
                 state_mlp_size=(64, 64),
                 state_mlp_activation_fn=nn.ReLU,
                 pointcloud_encoder_cfg: dict = None,
                 use_pc_color: bool = True,
                 pointnet_type: str = 'mlp'):
        super().__init__()
        self.pc_key    = 'point_cloud'
        self.state_key = 'agent_pos'
        self.use_pc_color  = use_pc_color
        self.pointnet_type = pointnet_type

        self.pc_shape    = observation_space[self.pc_key]     # (N, C)
        self.state_shape = observation_space[self.state_key]  # (D,)

        cfg = dict(pointcloud_encoder_cfg or {})

        if pointnet_type == 'mlp':
            if use_pc_color:
                cfg['in_channels'] = 6
                self.pc_encoder = PointNetEncoderXYZRGB(**cfg)
            else:
                cfg['in_channels'] = 3
                self.pc_encoder = PointNetEncoderXYZ(**cfg)
        else:
            raise NotImplementedError(f"pointnet_type={pointnet_type}")

        # State MLP
        if len(state_mlp_size) == 1:
            net_arch = []
        else:
            net_arch = list(state_mlp_size[:-1])
        state_out = state_mlp_size[-1]
        self.state_mlp = nn.Sequential(
            *create_mlp(self.state_shape[0], state_out, net_arch, state_mlp_activation_fn)
        )

        self.n_output_channels = out_channel + state_out

    def forward(self, obs: dict) -> torch.Tensor:
        pc    = obs[self.pc_key]
        state = obs[self.state_key]
        if not self.use_pc_color:
            pc = pc[..., :3]
        pc_feat    = self.pc_encoder(pc)
        state_feat = self.state_mlp(state)
        return torch.cat([pc_feat, state_feat], dim=-1)

    def output_shape(self):
        return self.n_output_channels


# ---------------------------------------------------------------------------
# FlowPolicy subclass with enhanced loss tracking
# ---------------------------------------------------------------------------

class FlowPolicyWithActionMSE(FlowPolicy):
    def __init__(self, use_action_mse=True, **kwargs):
        super().__init__(**kwargs)
        self.use_action_mse = use_action_mse

        self.epoch_losses = {
            'cfm_loss': [], 'total_loss': [], 'action_mse': []
        }
        self.current_epoch = 0
        self.batch_count   = 0

        import time
        self.last_print_time   = time.time()
        self.tqdm_interval_sec = 50
        self.log_dir           = None
        self.epoch_log_file    = None
        self.batch_log_file    = None

    def setup_logging(self, log_dir):
        from datetime import datetime
        self.log_dir = pathlib.Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.epoch_log_file = self.log_dir / f"epoch_losses_{ts}.csv"
        self.batch_log_file = self.log_dir / f"batch_losses_{ts}.csv"
        with open(self.epoch_log_file, 'w') as f:
            f.write("epoch,cfm_loss_avg,cfm_loss_std,total_loss_avg,total_loss_std,"
                    "action_mse_avg,action_mse_std,num_batches\n")
        with open(self.batch_log_file, 'w') as f:
            f.write("epoch,batch,cfm_loss,total_loss,action_mse\n")
        print(f"Logging -> {self.log_dir}")

    def predict_action(self, obs_dict):
        nobs = self.normalizer.normalize(obs_dict)
        if not self.use_pc_color:
            nobs['point_cloud'] = nobs['point_cloud'][..., :3]

        value = next(iter(nobs.values()))
        B, To = value.shape[:2]
        T, Da = self.horizon, self.action_dim
        device, dtype = self.device, self.dtype

        if self.obs_as_global_cond:
            this_nobs    = dict_apply(nobs, lambda x: x[:, :To, ...].reshape(-1, *x.shape[2:]))
            nobs_feat    = self.obs_encoder(this_nobs)
            global_cond  = nobs_feat.reshape(B, -1)
            cond_data    = torch.zeros((B, T, Da), device=device, dtype=dtype)
            cond_mask    = torch.zeros_like(cond_data, dtype=torch.bool)
            local_cond   = None
        else:
            this_nobs    = dict_apply(nobs, lambda x: x[:, :To, ...].reshape(-1, *x.shape[2:]))
            nobs_feat    = self.obs_encoder(this_nobs).reshape(B, To, -1)
            Do           = nobs_feat.shape[-1]
            cond_data    = torch.zeros((B, T, Da + Do), device=device, dtype=dtype)
            cond_mask    = torch.zeros_like(cond_data, dtype=torch.bool)
            cond_data[:, :To, Da:] = nobs_feat
            cond_mask[:, :To, Da:] = True
            global_cond  = None
            local_cond   = None

        z   = torch.randn_like(cond_data)
        eps = self.eps
        num_steps = max(10, int((1 - eps) / self.delta))
        dt  = (1 - eps) / num_steps

        for i in range(num_steps):
            t = torch.ones(B, device=device) * (eps + i * dt)
            v = self.model(z, t * 99, local_cond=local_cond, global_cond=global_cond)
            v[cond_mask] = cond_data[cond_mask]
            z = z + v * dt
            z[cond_mask] = cond_data[cond_mask]

        action_pred = self.normalizer['action'].unnormalize(z[..., :Da])
        start  = To - 1
        action = action_pred[:, start:start + self.n_action_steps]
        return {'action': action, 'action_pred': action_pred}

    def compute_loss(self, batch):
        cfm_loss, loss_dict = super().compute_loss(batch)
        action_mse_weight   = 0.1 if self.use_action_mse else 0.0
        total_loss          = cfm_loss

        if self.use_action_mse:
            try:
                nobs    = self.normalizer.normalize(batch['obs'])
                naction = self.normalizer['action'].normalize(batch['action'])
                if not self.use_pc_color:
                    nobs['point_cloud'] = nobs['point_cloud'][..., :3]

                B, T, Da = naction.shape
                To       = self.n_obs_steps
                device, dtype = naction.device, naction.dtype

                if self.obs_as_global_cond:
                    this_nobs   = dict_apply(nobs,
                        lambda x: x[:, :To, ...].reshape(-1, *x.shape[2:]))
                    global_cond = self.obs_encoder(this_nobs).reshape(B, -1)
                    local_cond  = None
                    cond_data   = torch.zeros(B, T, Da, device=device, dtype=dtype)
                    cond_mask   = torch.zeros_like(cond_data, dtype=torch.bool)
                else:
                    this_nobs  = dict_apply(nobs,
                        lambda x: x[:, :To, ...].reshape(-1, *x.shape[2:]))
                    nobs_feat  = self.obs_encoder(this_nobs).reshape(B, To, -1)
                    Do         = nobs_feat.shape[-1]
                    global_cond = None
                    local_cond  = nobs_feat
                    cond_data   = torch.zeros(B, T, Da + Do, device=device, dtype=dtype)
                    cond_mask   = torch.zeros_like(cond_data, dtype=torch.bool)
                    cond_data[:, :To, Da:] = nobs_feat
                    cond_mask[:, :To, Da:] = True

                z   = torch.randn_like(cond_data)
                eps = self.eps
                num_steps = 5
                dt  = (1.0 - eps) / num_steps
                for i in range(num_steps):
                    t = torch.full((B,), eps + i * dt, device=device, dtype=dtype)
                    v = self.model(z, t * 99, local_cond=local_cond, global_cond=global_cond)
                    z = z + v * dt
                z[cond_mask] = cond_data[cond_mask]

                action_mse = nn.functional.mse_loss(z[..., :Da], naction)
                total_loss = total_loss + action_mse_weight * action_mse
                loss_dict['action_mse'] = action_mse.item()
            except Exception as e:
                loss_dict['action_mse'] = float('nan')
                print(f"Action MSE failed: {e}")

        self.epoch_losses['cfm_loss'].append(cfm_loss.item())
        self.epoch_losses['total_loss'].append(total_loss.item())
        if 'action_mse' in loss_dict:
            self.epoch_losses['action_mse'].append(loss_dict['action_mse'])

        import time
        if time.time() - self.last_print_time >= self.tqdm_interval_sec:
            print(f"[Epoch {self.current_epoch} | Batch {self.batch_count:4d}] "
                  f"CFM: {cfm_loss.item():.6f} | "
                  f"ActionMSE: {loss_dict.get('action_mse', 0.0):.6f} | "
                  f"Total: {total_loss.item():.6f}")
            self.last_print_time = time.time()

        if self.batch_log_file:
            with open(self.batch_log_file, 'a') as f:
                f.write(f"{self.current_epoch},{self.batch_count},"
                        f"{cfm_loss.item():.8f},{total_loss.item():.8f},"
                        f"{loss_dict.get('action_mse', 0.0):.8f}\n")

        self.batch_count += 1
        return total_loss, loss_dict

    def print_epoch_summary(self):
        if not self.epoch_losses['cfm_loss']:
            return
        print(f"\n{'='*70}")
        print(f"EPOCH {self.current_epoch} SUMMARY")
        for name, vals in self.epoch_losses.items():
            if vals:
                print(f"  {name:20s}: avg={np.mean(vals):.6f}  std={np.std(vals):.6f}")
        print('='*70 + '\n')

        if self.epoch_log_file:
            stats = {k: (np.mean(v), np.std(v)) for k, v in self.epoch_losses.items() if v}
            with open(self.epoch_log_file, 'a') as f:
                f.write(f"{self.current_epoch},"
                        f"{stats['cfm_loss'][0]:.8f},{stats['cfm_loss'][1]:.8f},"
                        f"{stats['total_loss'][0]:.8f},{stats['total_loss'][1]:.8f},"
                        f"{stats.get('action_mse', (0.0, 0.0))[0]:.8f},"
                        f"{stats.get('action_mse', (0.0, 0.0))[1]:.8f},"
                        f"{len(self.epoch_losses['cfm_loss'])}\n")

        for k in self.epoch_losses:
            self.epoch_losses[k] = []
        self.current_epoch += 1

    def set_eval(self):
        self.print_epoch_summary()
        super().eval()


class RealRobotFlowPolicy(FlowPolicyWithActionMSE):
    """Single-view FlowPolicy for simulation tasks."""

    def __init__(self, use_action_mse=True, log_dir=None, **kwargs):
        super().__init__(use_action_mse=use_action_mse, **kwargs)

        # Replace built-in obs_encoder with our single-view encoder
        shape_meta     = kwargs.get('shape_meta', {})
        obs_shape_meta = shape_meta.get('obs', {})
        obs_dict = {k: v['shape'] for k, v in obs_shape_meta.items()}

        self.obs_encoder = SingleViewFlowPolicyEncoder(
            observation_space=obs_dict,
            out_channel=kwargs.get('encoder_output_dim', 64),
            pointcloud_encoder_cfg=kwargs.get('pointcloud_encoder_cfg', {}),
            use_pc_color=kwargs.get('use_pc_color', True),
            pointnet_type=kwargs.get('pointnet_type', 'mlp'),
        )

        new_dim = self.obs_encoder.output_shape()
        self.obs_feature_dim = new_dim

        if self.obs_as_global_cond:
            new_global_cond_dim = new_dim * self.n_obs_steps
            from flow_policy_3d.model.flow.conditional_unet1d import ConditionalUnet1D
            self.model = ConditionalUnet1D(
                input_dim=self.action_dim,
                local_cond_dim=None,
                global_cond_dim=new_global_cond_dim,
                diffusion_step_embed_dim=kwargs.get('diffusion_step_embed_dim', 128),
                down_dims=kwargs.get('down_dims', (256, 512, 1024)),
                kernel_size=kwargs.get('kernel_size', 5),
                n_groups=kwargs.get('n_groups', 8),
                condition_type=kwargs.get('condition_type', 'film'),
                use_down_condition=kwargs.get('use_down_condition', True),
                use_mid_condition=kwargs.get('use_mid_condition', True),
                use_up_condition=kwargs.get('use_up_condition', True),
            )
            print(f"Rebuilt ConditionalUnet1D: global_cond_dim={new_global_cond_dim}")

        if log_dir:
            self.setup_logging(log_dir)
        print("RealRobotFlowPolicy ready.")


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class RealRobotDataset(BaseDataset):
    """
    Zarr dataset for simulation tasks (MetaWorld / Adroit).
    Expects zarr keys: data/point_cloud, data/agent_pos, data/action, meta/episode_ends.
    """

    def __init__(self,
                 zarr_path: str,
                 horizon: int = 16,
                 n_obs_steps: int = 2,
                 n_action_steps: int = 8,
                 train: bool = True,
                 split_ratio: float = 0.9,
                 demo_fraction: float = 1.0,
                 **kwargs):
        self.zarr_path     = zarr_path
        self.horizon       = horizon
        self.n_obs_steps   = n_obs_steps
        self.n_action_steps = n_action_steps
        self.train         = train
        self.split_ratio   = split_ratio
        self.demo_fraction = demo_fraction

        print(f"Loading zarr: {zarr_path}")
        z = zarr.open(zarr_path, mode='r')

        self.point_cloud_data = np.array(z['data']['point_cloud'][:]).astype(np.float32)
        self.agent_pos_data   = np.array(z['data']['agent_pos'][:]).astype(np.float32)
        self.action_data      = np.array(z['data']['action'][:]).astype(np.float32)
        self.episode_ends     = z['meta']['episode_ends'][:]
        self.episode_starts   = np.concatenate([[0], self.episode_ends[:-1]])

        total_demos = len(self.episode_ends)
        if demo_fraction < 1.0:
            n_use = max(1, int(total_demos * demo_fraction))
            rng_sel = np.random.RandomState(42)
            sel = np.sort(rng_sel.choice(total_demos, n_use, replace=False))
            self.episode_starts = self.episode_starts[sel]
            self.episode_ends   = self.episode_ends[sel]
            print(f"Using {n_use}/{total_demos} demos (demo_fraction={demo_fraction})")

        print(f"point_cloud : {self.point_cloud_data.shape}")
        print(f"agent_pos   : {self.agent_pos_data.shape}")
        print(f"action      : {self.action_data.shape}")
        ram_gb = (self.point_cloud_data.nbytes + self.agent_pos_data.nbytes +
                  self.action_data.nbytes) / 1024**3
        print(f"RAM cached  : {ram_gb:.3f} GB")

        # Valid sequence indices
        self.indices = []
        for s, e in zip(self.episode_starts, self.episode_ends):
            if (e - s) >= horizon + n_obs_steps - 1:
                max_s = e - horizon - n_obs_steps + 1
                self.indices.extend(range(s, max_s + 1))
        self.indices = np.array(self.indices)

        rng = np.random.RandomState(42)
        rng.shuffle(self.indices)
        n_train = int(len(self.indices) * split_ratio)
        self.indices = self.indices[:n_train] if train else self.indices[n_train:]
        self._rng    = rng

        if len(self.indices) == 0:
            raise RuntimeError("No valid sequences after split. "
                               "Check zarr episode lengths vs horizon + n_obs_steps.")

        print(f"{'Train' if train else 'Val'} sequences: {len(self.indices)}")

        # Fit identity action normalizer
        sample_sz = min(2000, len(self.indices))
        sample_idx = rng.choice(self.indices, sample_sz, replace=False)
        action_samples = []
        for idx in sample_idx:
            a_s = idx + n_obs_steps - 1
            a_e = a_s + horizon
            action_samples.append(self.action_data[a_s:a_e].reshape(-1, self.action_data.shape[-1]))
        all_actions = np.concatenate(action_samples).astype(np.float32)

        stat = array_to_stats(all_actions)
        self.dp_action_norm: SingleFieldLinearNormalizer = \
            custom_robot_action_normalizer_from_stat(stat)

        a_enc = self.dp_action_norm.encode(all_actions)
        rt_err = np.abs(self.dp_action_norm.decode(a_enc) - all_actions).mean()
        print(f"Action norm round-trip L1: {rt_err:.2e} (identity check)")

        # Pre-normalize all actions
        self.action_data_normalized = \
            self.dp_action_norm.encode(self.action_data).astype(np.float32)
        self.normalizer = None

    def get_normalizer(self, mode='limits', **kwargs):
        sample_sz  = min(1000, len(self.indices))
        sample_idx = self._rng.choice(self.indices, sample_sz, replace=False)

        pc_list, pos_list, act_list = [], [], []
        for idx in sample_idx:
            o_s, o_e = idx, idx + self.n_obs_steps
            a_s, a_e = o_e - 1, o_e - 1 + self.horizon
            pc_list.append(self.point_cloud_data[o_s:o_e].reshape(-1, self.point_cloud_data.shape[-1]))
            pos_list.append(self.agent_pos_data[o_s:o_e].reshape(-1, self.agent_pos_data.shape[-1]))
            act_raw = self.action_data[a_s:a_e].astype(np.float32)
            act_list.append(self.dp_action_norm.encode(act_raw).reshape(-1, act_raw.shape[-1]))

        normalizer = LinearNormalizer()
        normalizer.fit(data={
            'action':      np.concatenate(act_list).astype(np.float32),
            'agent_pos':   np.concatenate(pos_list).astype(np.float32),
            'point_cloud': np.concatenate(pc_list).astype(np.float32),
        }, last_n_dims=1, mode=mode, **kwargs)
        self.normalizer = normalizer
        return normalizer

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        i     = self.indices[idx]
        o_s   = i
        o_e   = o_s + self.n_obs_steps
        a_s   = o_e - 1
        a_e   = a_s + self.horizon
        return {
            'obs': {
                'point_cloud': torch.from_numpy(self.point_cloud_data[o_s:o_e]).float(),
                'agent_pos':   torch.from_numpy(self.agent_pos_data[o_s:o_e]).float(),
            },
            'action': torch.from_numpy(self.action_data_normalized[a_s:a_e]).float(),
        }

    def get_validation_dataset(self):
        val = RealRobotDataset(
            zarr_path=self.zarr_path,
            horizon=self.horizon,
            n_obs_steps=self.n_obs_steps,
            n_action_steps=self.n_action_steps,
            train=False,
            split_ratio=self.split_ratio,
            demo_fraction=self.demo_fraction,
        )
        val.dp_action_norm          = self.dp_action_norm
        val.action_data_normalized  = self.action_data_normalized
        val.normalizer              = self.normalizer
        return val


# ---------------------------------------------------------------------------
# Config builder (loads YAML + applies CLI overrides)
# ---------------------------------------------------------------------------

def build_config(args) -> OmegaConf:
    cfg = OmegaConf.load(args.config)

    # CLI overrides
    if args.zarr:
        cfg.paths.zarr_path = args.zarr
    if args.output:
        cfg.paths.output_dir = args.output
    if args.epochs:
        cfg.training.num_epochs = args.epochs
    if args.batch_size:
        cfg.dataloader.batch_size = args.batch_size
        cfg.val_dataloader.batch_size = args.batch_size
    if args.device:
        cfg.training.device = args.device
    if args.lr:
        cfg.optimizer.lr = args.lr

    # Resolve shape_meta lists → tuples for OmegaConf compatibility
    # (OmegaConf keeps them as ListConfig which is fine, but let's ensure
    #  down_dims is a plain Python list when passed to torch modules.)
    return cfg


def cfg_to_omegaconf(cfg: OmegaConf) -> OmegaConf:
    """Build the OmegaConf dict that TrainFlowPolicyWorkspace expects."""
    zarr_path  = cfg.paths.zarr_path
    output_dir = cfg.paths.output_dir
    log_dir    = str(pathlib.Path(output_dir) / 'loss_logs')

    sm = OmegaConf.to_container(cfg.shape_meta, resolve=True)

    policy_cfg = OmegaConf.to_container(cfg.policy, resolve=True)
    # Use the module name so hydra can locate the class when called from
    # any script (not just when train_cfm_flowpolicy.py is __main__).
    _this_module = 'train_cfm_flowpolicy'
    policy_cfg['_target_']    = f'{_this_module}.RealRobotFlowPolicy'
    policy_cfg['shape_meta']  = sm
    policy_cfg['horizon']     = cfg.horizon
    policy_cfg['n_obs_steps'] = cfg.n_obs_steps
    policy_cfg['n_action_steps'] = cfg.n_action_steps
    policy_cfg['obs_as_global_cond'] = cfg.obs_as_global_cond
    policy_cfg['log_dir']     = log_dir
    policy_cfg['down_dims']   = list(policy_cfg['down_dims'])

    dataset_cfg = OmegaConf.to_container(cfg.dataset, resolve=True)
    dataset_cfg['_target_'] = f'{_this_module}.RealRobotDataset'
    dataset_cfg['zarr_path'] = zarr_path

    # env_runner: None disables rollouts; a _target_ dict enables them
    if hasattr(cfg, 'env_runner') and cfg.env_runner is not None:
        runner_cfg = OmegaConf.to_container(cfg.env_runner, resolve=True)
    else:
        runner_cfg = None

    full = OmegaConf.create({
        'name':                  cfg.name,
        'task_name':             cfg.task_name,
        'shape_meta':            sm,
        'exp_name':              cfg.exp_name,
        'horizon':               cfg.horizon,
        'n_obs_steps':           cfg.n_obs_steps,
        'n_action_steps':        cfg.n_action_steps,
        'n_latency_steps':       cfg.n_latency_steps,
        'dataset_obs_steps':     cfg.dataset_obs_steps,
        'keypoint_visible_rate': cfg.keypoint_visible_rate,
        'obs_as_global_cond':    cfg.obs_as_global_cond,

        'policy': policy_cfg,

        'task': {
            'dataset':    dataset_cfg,
            'env_runner': runner_cfg,
        },

        'dataloader':     OmegaConf.to_container(cfg.dataloader,     resolve=True),
        'val_dataloader': OmegaConf.to_container(cfg.val_dataloader, resolve=True),

        'optimizer': OmegaConf.to_container(cfg.optimizer, resolve=True),

        'training': OmegaConf.to_container(cfg.training, resolve=True),

        'ema': dict(
            _target_='flow_policy_3d.model.flow.ema_model.EMAModel',
            **OmegaConf.to_container(cfg.ema, resolve=True)
        ),

        'checkpoint': OmegaConf.to_container(cfg.checkpoint, resolve=True),

        'logging': OmegaConf.to_container(cfg.logging, resolve=True),
    })
    return full


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Train FlowPolicy – config-driven")
    p.add_argument('--config', required=True,
                   help='Path to YAML config file (e.g. config/metaworld_drawer_open_v3.yaml)')
    p.add_argument('--zarr',       default=None, help='Override zarr_path from YAML')
    p.add_argument('--output',     default=None, help='Override output_dir from YAML')
    p.add_argument('--epochs',     type=int,   default=None, help='Override num_epochs')
    p.add_argument('--batch_size', type=int,   default=None, help='Override batch_size')
    p.add_argument('--device',     default=None, help='Override training device (cuda / cpu)')
    p.add_argument('--lr',         type=float, default=None, help='Override learning rate')
    return p.parse_args()


def main():
    args   = parse_args()
    cfg    = build_config(args)
    oc_cfg = cfg_to_omegaconf(cfg)

    output_dir = pathlib.Path(cfg.paths.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Task       : {cfg.task_name}")
    print(f"Zarr       : {cfg.paths.zarr_path}")
    print(f"Output     : {output_dir}")
    print(f"Epochs     : {cfg.training.num_epochs}")
    print(f"Batch size : {cfg.dataloader.batch_size}")
    print(f"Device     : {cfg.training.device}")
    print(f"Horizon    : {cfg.horizon}  n_obs={cfg.n_obs_steps}  n_act={cfg.n_action_steps}")
    print(f"shape_meta : {OmegaConf.to_yaml(OmegaConf.create(cfg.shape_meta))}")

    workspace = TrainFlowPolicyWorkspace(oc_cfg, output_dir=str(output_dir))
    workspace.run()


if __name__ == '__main__':
    main()
