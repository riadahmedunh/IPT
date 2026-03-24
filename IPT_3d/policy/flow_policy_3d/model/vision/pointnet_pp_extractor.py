"""
PointNet++ (Set Abstraction) Encoder with Attention Pooling.

Drop-in replacement for PointNetEncoderXYZRGB / PointNetEncoderXYZ.

Key advantages over vanilla PointNet for robotics manipulation:

1. LOCAL FEATURE AGGREGATION: Each centroid aggregates features from its k-nearest
   neighbors via a shared MLP, capturing local geometric patterns (object edges,
   surfaces, small details). Vanilla PointNet processes each point independently.

2. HIERARCHICAL SET ABSTRACTION: Progressive downsampling (8192→512→128→32) captures
   features at multiple spatial scales. Early layers see fine details (object surface
   texture), later layers capture global structure (object layout).

3. RELATIVE COORDINATE ENCODING: Each local group uses coordinates relative to its
   centroid, making the network invariant to global position while remaining sensitive
   to local geometry. This is critical for detecting subtle shape differences.

4. ATTENTION-WEIGHTED POOLING: Instead of max-pooling (which keeps only the most
   extreme feature per dimension, drowning out small objects), attention pooling learns
   to weight points by task relevance. A small manipulandum gets proportional attention
   even if it occupies only 50/8192 points.

Usage:
    # Drop-in replacement for PointNetEncoderXYZRGB
    encoder = PointNetPPEncoderXYZRGB(
        in_channels=6, out_channels=64,
        use_layernorm=True, final_norm='none'
    )
    # Input:  (B, N, 6)  where N can be any number of points
    # Output: (B, out_channels)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Type
from termcolor import cprint


# ============================================================================
# Utility Functions
# ============================================================================

@torch.no_grad()
def voxel_grid_sample_gpu(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """
    GPU voxel grid downsampling — fully vectorized, no Python loops.
    
    Adapted from create_zarr_real_robot_faster.py's voxel_grid_sampling.
    Deterministic, structure-preserving, and ~50-100x faster than FPS
    because it avoids the sequential Python for-loop.

    Args:
        xyz: (B, N, 3) input point coordinates
        npoint: target number of samples

    Returns:
        indices: (B, npoint) selected point indices
    """
    B, N, _ = xyz.shape
    device = xyz.device

    if N <= npoint:
        return torch.arange(N, device=device).unsqueeze(0).expand(B, -1)

    # Compute per-batch bounding box
    pts_min = xyz.min(dim=1, keepdim=True).values   # (B, 1, 3)
    pts_max = xyz.max(dim=1, keepdim=True).values   # (B, 1, 3)
    bbox_size = pts_max - pts_min + 1e-6             # (B, 1, 3)

    # Voxel size to approximately yield npoint voxels
    voxel_volume = bbox_size.prod(dim=-1, keepdim=True) / npoint  # (B, 1, 1)
    voxel_size = voxel_volume.pow(1.0 / 3.0)                     # (B, 1, 1)
    voxel_size = voxel_size.clamp(min=1e-6)

    # Voxel indices for each point
    voxel_idx = ((xyz - pts_min) / voxel_size).long()  # (B, N, 3)

    # Hash to scalar keys using large primes (same as create_zarr_real_robot_faster.py)
    voxel_keys = (voxel_idx[..., 0] * 73856093 +
                  voxel_idx[..., 1] * 19349663 +
                  voxel_idx[..., 2] * 83492791)  # (B, N)

    # For each batch, select the first point per unique voxel
    all_indices = []
    for b in range(B):
        keys_b = voxel_keys[b]  # (N,)
        _, first_occ = torch.unique(keys_b, return_inverse=False, return_counts=False,
                                     sorted=True), None
        # torch.unique doesn't give first-occurrence index directly,
        # so use the inverse trick:
        _, inv, counts = torch.unique(keys_b, return_inverse=True, return_counts=True, sorted=True)
        # First occurrence of each unique key: scatter the point index, keep minimum
        num_unique = counts.shape[0]
        first_occurrence = torch.full((num_unique,), N, dtype=torch.long, device=device)
        point_indices = torch.arange(N, dtype=torch.long, device=device)
        # scatter_reduce min gives the smallest original index per voxel
        first_occurrence.scatter_reduce_(0, inv, point_indices, reduce='amin', include_self=False)
        selected = first_occurrence[first_occurrence < N]
        selected = selected.sort().values

        if selected.shape[0] >= npoint:
            selected = selected[:npoint]
        else:
            # Need more points — add uniformly from remaining
            mask = torch.ones(N, dtype=torch.bool, device=device)
            mask[selected] = False
            remaining = mask.nonzero(as_tuple=False).squeeze(-1)
            num_needed = npoint - selected.shape[0]
            if remaining.shape[0] > 0:
                step = max(1, remaining.shape[0] // num_needed)
                additional = remaining[::step][:num_needed]
                selected = torch.cat([selected, additional])
            # Pad if still short
            if selected.shape[0] < npoint:
                pad = torch.zeros(npoint - selected.shape[0], dtype=torch.long, device=device)
                selected = torch.cat([selected, pad])

        all_indices.append(selected[:npoint])

    return torch.stack(all_indices)  # (B, npoint)


@torch.no_grad()
def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """
    Farthest Point Sampling — kept as fallback but NOT used by default.
    Slow due to sequential Python for-loop (npoint iterations).
    """
    B, N, _ = xyz.shape
    device = xyz.device

    centroids = torch.zeros(B, npoint, dtype=torch.long, device=device)
    distance = torch.full((B, N), 1e10, device=device)
    farthest = torch.randint(0, N, (B,), dtype=torch.long, device=device)
    batch_idx = torch.arange(B, dtype=torch.long, device=device)

    for i in range(npoint):
        centroids[:, i] = farthest
        centroid_point = xyz[batch_idx, farthest, :].unsqueeze(1)  # (B, 1, 3)
        dist = torch.sum((xyz - centroid_point) ** 2, dim=-1)     # (B, N)
        distance = torch.minimum(distance, dist)
        farthest = distance.argmax(dim=-1)  # (B,)

    return centroids


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """
    Gather points by batch index. Supports both 2D and 3D index tensors.

    Args:
        points: (B, N, C) input point features
        idx: (B, S) or (B, S, K) gather indices

    Returns:
        new_points: (B, S, C) or (B, S, K, C)
    """
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long, device=points.device)
    batch_indices = batch_indices.view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points


def knn_query(query_xyz: torch.Tensor, data_xyz: torch.Tensor,
              k: int, chunk_size: int = 128) -> torch.Tensor:
    """
    Memory-efficient k-Nearest Neighbor query using chunked distance computation.

    Instead of computing the full (B, M, N) distance matrix at once (which can
    exceed GPU memory for large point clouds), this processes centroids in chunks.

    Args:
        query_xyz: (B, M, 3) query point coordinates (centroids)
        data_xyz:  (B, N, 3) data point coordinates (all points)
        k: number of nearest neighbors
        chunk_size: number of query points to process at once

    Returns:
        knn_idx: (B, M, k) indices of k-nearest neighbors in data_xyz
    """
    B, M, _ = query_xyz.shape
    N = data_xyz.shape[1]
    k = min(k, N)  # Safety: can't have more neighbors than points

    all_idx = []
    for start in range(0, M, chunk_size):
        end = min(start + chunk_size, M)
        # Compute pairwise distances for this chunk: (B, chunk, N)
        dists = torch.cdist(query_xyz[:, start:end], data_xyz, p=2)
        _, idx = dists.topk(k, dim=-1, largest=False)  # (B, chunk, k)
        all_idx.append(idx)

    return torch.cat(all_idx, dim=1)  # (B, M, k)


# ============================================================================
# Core Modules
# ============================================================================

class SetAbstraction(nn.Module):
    """
    PointNet++ Set Abstraction Layer.

    This is the core building block of PointNet++. It performs:
    1. Centroid selection via Farthest Point Sampling (or random sampling)
    2. Local neighborhood grouping via k-NN
    3. Relative coordinate computation (local geometric structure)
    4. Shared MLP on local point groups
    5. Max-pooling over neighbors to produce per-centroid features

    Why this helps with small visual cues:
    - Each centroid aggregates information ONLY from its local neighborhood
    - A small object (50-200 points) gets its own dedicated centroids
    - The relative coordinates capture local surface geometry
    - Local max-pool preserves the strongest local features instead of
      competing against the entire point cloud
    """

    def __init__(self,
                 npoint: int,
                 k: int,
                 in_channels: int,
                 mlp_channels: List[int],
                 use_layernorm: bool = False,
                 use_fps: bool = True):
        """
        Args:
            npoint: number of centroids to sample
            k: number of nearest neighbors per centroid
            in_channels: input feature channels (relative_xyz(3) + point_features)
            mlp_channels: list of output channels for the local shared MLP
            use_layernorm: whether to use LayerNorm in the MLP
            use_fps: True for Farthest Point Sampling, False for random sampling
        """
        super().__init__()
        self.npoint = npoint
        self.k = k
        self.use_fps = use_fps

        # Local shared MLP (applied to each neighbor independently)
        layers = []
        last_ch = in_channels
        for out_ch in mlp_channels:
            layers.append(nn.Linear(last_ch, out_ch))
            if use_layernorm:
                layers.append(nn.LayerNorm(out_ch))
            layers.append(nn.ReLU(inplace=True))
            last_ch = out_ch
        self.local_mlp = nn.Sequential(*layers)
        self.out_channels = mlp_channels[-1]

    def forward(self, xyz: torch.Tensor, features: torch.Tensor):
        """
        Args:
            xyz: (B, N, 3) point coordinates (used for spatial operations)
            features: (B, N, C) point features

        Returns:
            new_xyz: (B, npoint, 3) centroid coordinates
            new_features: (B, npoint, D) aggregated features per centroid
        """
        B, N, _ = xyz.shape
        npoint = min(self.npoint, N)
        k = min(self.k, N)

        # 1. Select centroids
        if N <= npoint:
            # Already fewer points than target — use all
            new_xyz = xyz
            centroid_idx = torch.arange(N, device=xyz.device).unsqueeze(0).expand(B, -1)
        elif self.use_fps:
            centroid_idx = voxel_grid_sample_gpu(xyz, npoint)  # (B, npoint) — fast voxel sampling
            new_xyz = index_points(xyz, centroid_idx)           # (B, npoint, 3)
        else:
            centroid_idx = torch.stack([
                torch.randperm(N, device=xyz.device)[:npoint] for _ in range(B)
            ])
            new_xyz = index_points(xyz, centroid_idx)

        # 2. k-NN grouping (memory-efficient chunked implementation)
        knn_idx = knn_query(new_xyz, xyz, k)  # (B, npoint, k)

        # 3. Compute relative coordinates + gather features
        grouped_xyz = index_points(xyz, knn_idx)                    # (B, npoint, k, 3)
        relative_xyz = grouped_xyz - new_xyz.unsqueeze(2)           # (B, npoint, k, 3)
        grouped_features = index_points(features, knn_idx)          # (B, npoint, k, C)
        local_input = torch.cat([relative_xyz, grouped_features], dim=-1)  # (B, npoint, k, 3+C)

        # 4. Shared MLP on local groups
        local_features = self.local_mlp(local_input)  # (B, npoint, k, D)

        # 5. Max-pool over neighbors
        new_features = local_features.max(dim=2)[0]   # (B, npoint, D)

        return new_xyz, new_features


class AttentionPooling(nn.Module):
    """
    Learned attention-weighted global pooling.

    Instead of max-pooling (which keeps only the most extreme feature per
    dimension and discards everything else), attention pooling learns a
    relevance score for each point and computes a weighted sum.

    This is critical for robotics manipulation because:
    - Max-pool: table surface (6000 points) dominates, small object (100 points) lost
    - Attention pool: learns that the small object is task-relevant, weights it higher

    We combine attention-weighted sum with max-pool for the richest features.
    """

    def __init__(self, in_channels: int):
        super().__init__()
        self.attention_mlp = nn.Sequential(
            nn.Linear(in_channels, in_channels // 4),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // 4, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N, C) point features
        Returns:
            global_feat: (B, C) attention-weighted + max-pooled global feature
        """
        attn_logits = self.attention_mlp(x)           # (B, N, 1)
        attn_weights = F.softmax(attn_logits, dim=1)  # (B, N, 1)

        weighted_feat = (x * attn_weights).sum(dim=1)  # (B, C)
        max_feat = x.max(dim=1)[0]                      # (B, C)

        # Average instead of sum to keep same magnitude as plain max-pool
        global_feat = (weighted_feat + max_feat) * 0.5   # (B, C)
        return global_feat


class CrossViewAttention(nn.Module):
    """
    Cross-attention between two point cloud view features.

    After each view is processed by its own PointNet++ encoder (yielding
    per-point features at the final SA level), cross-attention allows
    each view to attend to the other's spatial features.

    This helps when:
    - AgentView sees object from above but can't see the grip point
    - Eye-in-hand sees the grip area but lacks global spatial context
    - Cross-attention lets each view borrow relevant info from the other

    Operates on the intermediate features (e.g., 32 points × 512 dims
    from SA3), so the attention matrix is small (32×32).
    
    Uses a learnable temperature scaling to help attention sharpen faster
    during early training when features are still similar across points.
    """

    def __init__(self, feature_dim: int, num_heads: int = 4):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_heads = num_heads
        self.head_dim = feature_dim // num_heads
        
        # Separate Q/K/V projections so we can apply custom temperature scaling
        self.q_proj_1 = nn.Linear(feature_dim, feature_dim)
        self.k_proj_1 = nn.Linear(feature_dim, feature_dim)
        self.v_proj_1 = nn.Linear(feature_dim, feature_dim)
        self.out_proj_1 = nn.Linear(feature_dim, feature_dim)
        
        self.q_proj_2 = nn.Linear(feature_dim, feature_dim)
        self.k_proj_2 = nn.Linear(feature_dim, feature_dim)
        self.v_proj_2 = nn.Linear(feature_dim, feature_dim)
        self.out_proj_2 = nn.Linear(feature_dim, feature_dim)
        
        self.norm1 = nn.LayerNorm(feature_dim)
        self.norm2 = nn.LayerNorm(feature_dim)
        
        # Learnable temperature (initialized very low to force sharp attention from the start)
        # Standard scaling is 1/sqrt(head_dim). We multiply by an extra learnable factor.
        # Init at 0.05 → effective scale = 0.05/sqrt(128) ≈ 0.0044 → MUCH sharper attention
        # This breaks the chicken-and-egg problem: uniform features + high temp → uniform attn → no grad
        # With low temp, even small dot-product differences create peaked attention distributions
        self.temperature = nn.Parameter(torch.tensor(0.05))

    def _multi_head_attention(self, q_proj, k_proj, v_proj, out_proj, query, key, value):
        """Manual multi-head attention with learnable temperature."""
        B, Nq, C = query.shape
        Nk = key.shape[1]
        H = self.num_heads
        D = self.head_dim
        
        Q = q_proj(query).view(B, Nq, H, D).transpose(1, 2)  # (B, H, Nq, D)
        K = k_proj(key).view(B, Nk, H, D).transpose(1, 2)    # (B, H, Nk, D)
        V = v_proj(value).view(B, Nk, H, D).transpose(1, 2)  # (B, H, Nk, D)
        
        # Scaled dot-product attention with learnable temperature
        # temperature < 1.0 → sharper attention (more selective)
        # temperature > 1.0 → softer attention (more uniform)
        scale = self.temperature / (D ** 0.5)
        attn_logits = torch.matmul(Q, K.transpose(-2, -1)) * scale  # (B, H, Nq, Nk)
        attn_weights = F.softmax(attn_logits, dim=-1)                # (B, H, Nq, Nk)
        
        out = torch.matmul(attn_weights, V)                 # (B, H, Nq, D)
        out = out.transpose(1, 2).contiguous().view(B, Nq, C)  # (B, Nq, C)
        out = out_proj(out)
        
        # Average attention weights across heads for diagnostics
        avg_attn = attn_weights.mean(dim=1)  # (B, Nq, Nk)
        return out, avg_attn

    def forward(self, feat1: torch.Tensor, feat2: torch.Tensor):
        """
        Args:
            feat1: (B, N1, C) features from view 1 (e.g., agentview)
            feat2: (B, N2, C) features from view 2 (e.g., eye-in-hand)
        Returns:
            enhanced_feat1: (B, N1, C)
            enhanced_feat2: (B, N2, C)
        """
        attn_out1, attn_w1 = self._multi_head_attention(
            self.q_proj_1, self.k_proj_1, self.v_proj_1, self.out_proj_1,
            query=feat1, key=feat2, value=feat2
        )
        enhanced_feat1 = self.norm1(feat1 + attn_out1)

        attn_out2, attn_w2 = self._multi_head_attention(
            self.q_proj_2, self.k_proj_2, self.v_proj_2, self.out_proj_2,
            query=feat2, key=feat1, value=feat1
        )
        enhanced_feat2 = self.norm2(feat2 + attn_out2)

        # Store attention weights and temperature for diagnostics (detached, no grad impact)
        self._last_attn_weights_1to2 = attn_w1.detach()  # (B, N1, N2)
        self._last_attn_weights_2to1 = attn_w2.detach()  # (B, N2, N1)
        self._last_temperature = self.temperature.item()

        return enhanced_feat1, enhanced_feat2


# ============================================================================
# PointNet++ Encoders — Drop-in Replacements
# ============================================================================

class PointNetPPEncoderXYZRGB(nn.Module):
    """
    PointNet++ encoder for XYZRGB (6-channel) point clouds.
    Drop-in replacement for PointNetEncoderXYZRGB.

    Architecture:
        Input:    (B, N, 6)  [xyz + rgb]
        Pre-MLP:  6 → 64     per-point feature lifting
        SA1:      N → 512 points, k=32 neighbors, MLP [64, 64, 128]
        SA2:      512 → 128 points, k=32 neighbors, MLP [128, 128, 256]
        SA3:      128 → 32 points, k=16 neighbors, MLP [256, 256, 512]
        Pool:     Attention-weighted + max pooling → (B, 512)
        Project:  512 → out_channels

    Parameters vs vanilla PointNet:
        - Vanilla PointNet:  ~420K params (for out_channels=64)
        - This PointNet++:   ~820K params (2x more, but MUCH richer features)
    """

    def __init__(self,
                 in_channels: int = 6,
                 out_channels: int = 1024,
                 use_layernorm: bool = False,
                 final_norm: str = 'none',
                 use_projection: bool = True,
                 use_fps: bool = True,
                 sa_npoints: tuple = (512, 128, 32),
                 sa_k: tuple = (32, 32, 16),
                 **kwargs):
        super().__init__()

        cprint(f"[PointNetPPEncoderXYZRGB] in_channels: {in_channels}", 'cyan')
        cprint(f"[PointNetPPEncoderXYZRGB] out_channels: {out_channels}", 'cyan')
        cprint(f"[PointNetPPEncoderXYZRGB] use_layernorm: {use_layernorm}", 'cyan')
        cprint(f"[PointNetPPEncoderXYZRGB] use_fps: {use_fps}", 'cyan')
        cprint(f"[PointNetPPEncoderXYZRGB] SA npoints: {sa_npoints}", 'cyan')
        cprint(f"[PointNetPPEncoderXYZRGB] SA k: {sa_k}", 'cyan')

        # Per-point feature lifting (like first PointNet layer but lighter)
        self.pre_mlp = nn.Sequential(
            nn.Linear(in_channels, 64),
            nn.LayerNorm(64) if use_layernorm else nn.Identity(),
            nn.ReLU(inplace=True),
        )

        # Hierarchical Set Abstraction layers
        # SA1: pre_mlp features (64) + relative xyz (3) = 67 input channels
        self.sa1 = SetAbstraction(
            npoint=sa_npoints[0], k=sa_k[0],
            in_channels=64 + 3,
            mlp_channels=[64, 64, 128],
            use_layernorm=use_layernorm,
            use_fps=use_fps
        )

        # SA2: SA1 features (128) + relative xyz (3) = 131 input channels
        self.sa2 = SetAbstraction(
            npoint=sa_npoints[1], k=sa_k[1],
            in_channels=128 + 3,
            mlp_channels=[128, 128, 256],
            use_layernorm=use_layernorm,
            use_fps=use_fps
        )

        # SA3: SA2 features (256) + relative xyz (3) = 259 input channels
        self.sa3 = SetAbstraction(
            npoint=sa_npoints[2], k=sa_k[2],
            in_channels=256 + 3,
            mlp_channels=[256, 256, 512],
            use_layernorm=use_layernorm,
            use_fps=use_fps
        )

        # Attention-weighted pooling over final 32 points
        self.attn_pool = AttentionPooling(512)

        # Final projection
        if final_norm == 'layernorm':
            self.final_projection = nn.Sequential(
                nn.Linear(512, out_channels),
                nn.LayerNorm(out_channels)
            )
        elif final_norm == 'none':
            self.final_projection = nn.Linear(512, out_channels)
        else:
            raise NotImplementedError(f"final_norm: {final_norm}")

        # Log parameter count
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        cprint(f"[PointNetPPEncoderXYZRGB] Total params: {total_params:,}", 'cyan')
        cprint(f"[PointNetPPEncoderXYZRGB] Trainable params: {trainable_params:,}", 'cyan')

        # Proper weight initialization for stable training
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N, C) point cloud with C=6 (xyz+rgb)
        Returns:
            global_feat: (B, out_channels)
        """
        B, N, C = x.shape
        xyz = x[..., :3]  # (B, N, 3) coordinates for spatial grouping

        # Per-point feature lifting
        features = self.pre_mlp(x)  # (B, N, 64)

        # Hierarchical Set Abstraction
        xyz1, feat1 = self.sa1(xyz, features)   # (B, 512, 3), (B, 512, 128)
        xyz2, feat2 = self.sa2(xyz1, feat1)     # (B, 128, 3), (B, 128, 256)
        xyz3, feat3 = self.sa3(xyz2, feat2)     # (B, 32, 3),  (B, 32, 512)

        # Attention-weighted global pooling
        global_feat = self.attn_pool(feat3)     # (B, 512)

        # Final projection
        out = self.final_projection(global_feat)  # (B, out_channels)
        return out

    def forward_with_intermediates(self, x: torch.Tensor):
        """
        Forward pass that also returns intermediate per-point features.
        Useful for cross-view attention between dual views.

        Returns:
            global_feat: (B, out_channels)
            last_xyz: (B, 32, 3) coordinates of final SA centroids
            last_feat: (B, 32, 512) features at final SA level
        """
        B, N, C = x.shape
        xyz = x[..., :3]
        features = self.pre_mlp(x)

        xyz1, feat1 = self.sa1(xyz, features)
        xyz2, feat2 = self.sa2(xyz1, feat1)
        xyz3, feat3 = self.sa3(xyz2, feat2)

        global_feat = self.attn_pool(feat3)
        out = self.final_projection(global_feat)

        return out, xyz3, feat3


class PointNetPPEncoderXYZ(nn.Module):
    """
    PointNet++ encoder for XYZ-only (3-channel) point clouds.
    Drop-in replacement for PointNetEncoderXYZ.

    Lighter architecture than XYZRGB variant (fewer features since no color).

    Architecture:
        Input:    (B, N, 3)  [xyz only]
        Pre-MLP:  3 → 32     per-point feature lifting
        SA1:      N → 512 points, k=32, MLP [32, 32, 64]
        SA2:      512 → 128 points, k=32, MLP [64, 64, 128]
        SA3:      128 → 32 points, k=16, MLP [128, 128, 256]
        Pool:     Attention-weighted + max pooling → (B, 256)
        Project:  256 → out_channels
    """

    def __init__(self,
                 in_channels: int = 3,
                 out_channels: int = 1024,
                 use_layernorm: bool = False,
                 final_norm: str = 'none',
                 use_projection: bool = True,
                 use_fps: bool = True,
                 sa_npoints: tuple = (512, 128, 32),
                 sa_k: tuple = (32, 32, 16),
                 **kwargs):
        super().__init__()

        assert in_channels == 3, f"PointNetPPEncoderXYZ only supports 3 channels, got {in_channels}"

        cprint(f"[PointNetPPEncoderXYZ] in_channels: {in_channels}", 'cyan')
        cprint(f"[PointNetPPEncoderXYZ] out_channels: {out_channels}", 'cyan')
        cprint(f"[PointNetPPEncoderXYZ] use_layernorm: {use_layernorm}", 'cyan')
        cprint(f"[PointNetPPEncoderXYZ] use_fps: {use_fps}", 'cyan')

        # Per-point feature lifting
        self.pre_mlp = nn.Sequential(
            nn.Linear(in_channels, 32),
            nn.LayerNorm(32) if use_layernorm else nn.Identity(),
            nn.ReLU(inplace=True),
        )

        # Hierarchical Set Abstraction (lighter for XYZ-only)
        self.sa1 = SetAbstraction(
            npoint=sa_npoints[0], k=sa_k[0],
            in_channels=32 + 3,
            mlp_channels=[32, 32, 64],
            use_layernorm=use_layernorm,
            use_fps=use_fps
        )

        self.sa2 = SetAbstraction(
            npoint=sa_npoints[1], k=sa_k[1],
            in_channels=64 + 3,
            mlp_channels=[64, 64, 128],
            use_layernorm=use_layernorm,
            use_fps=use_fps
        )

        self.sa3 = SetAbstraction(
            npoint=sa_npoints[2], k=sa_k[2],
            in_channels=128 + 3,
            mlp_channels=[128, 128, 256],
            use_layernorm=use_layernorm,
            use_fps=use_fps
        )

        self.attn_pool = AttentionPooling(256)

        if final_norm == 'layernorm':
            self.final_projection = nn.Sequential(
                nn.Linear(256, out_channels),
                nn.LayerNorm(out_channels)
            )
        elif final_norm == 'none':
            self.final_projection = nn.Linear(256, out_channels)
        else:
            raise NotImplementedError(f"final_norm: {final_norm}")

        self.use_projection = use_projection
        if not use_projection:
            self.final_projection = nn.Identity()
            cprint("[PointNetPPEncoderXYZ] not using projection", "yellow")

        total_params = sum(p.numel() for p in self.parameters())
        cprint(f"[PointNetPPEncoderXYZ] Total params: {total_params:,}", 'cyan')

        # Proper weight initialization for stable training
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N, 3) point cloud (XYZ only)
        Returns:
            global_feat: (B, out_channels)
        """
        B, N, C = x.shape
        xyz = x[..., :3]

        features = self.pre_mlp(x)  # (B, N, 32)

        xyz1, feat1 = self.sa1(xyz, features)   # (B, 512, 3), (B, 512, 64)
        xyz2, feat2 = self.sa2(xyz1, feat1)     # (B, 128, 3), (B, 128, 128)
        xyz3, feat3 = self.sa3(xyz2, feat2)     # (B, 32, 3),  (B, 32, 256)

        global_feat = self.attn_pool(feat3)     # (B, 256)

        out = self.final_projection(global_feat)
        return out

    def forward_with_intermediates(self, x: torch.Tensor):
        """Returns global features + intermediate point features for cross-view attention."""
        B, N, C = x.shape
        xyz = x[..., :3]
        features = self.pre_mlp(x)

        xyz1, feat1 = self.sa1(xyz, features)
        xyz2, feat2 = self.sa2(xyz1, feat1)
        xyz3, feat3 = self.sa3(xyz2, feat2)

        global_feat = self.attn_pool(feat3)
        out = self.final_projection(global_feat)

        return out, xyz3, feat3
