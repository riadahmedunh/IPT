"""
Top-K Sparse Autoencoder (SAE) for Mechanistic Interpretability
in Robotic Flow Matching Policies.

Architecture
------------
                     ┌──────────────────────────────────────────────────┐
  x (d_in=192) ─────►│  x_centered = x - pre_bias                       │
                     │  pre_acts   = W_enc · x_centered + b_enc          │
                     │  latents    = TopK(ReLU(pre_acts), k=32)          │  ← sparse!
                     │  x_hat      = W_dec · latents + pre_bias          │
                     └──────────────────────────────────────────────────┘

Key properties
--------------
* Exactly K neurons active per sample — guaranteed, not probabilistic.
* Decoder columns are kept at unit-norm (interpretable as "concept directions").
* Dead-neuron tracking + ghost-gradient auxiliary loss prevents neuron collapse.
* Steering port: pass a `steer_mask` tensor to zero/boost specific concepts at
  inference time without any retraining.

Usage
-----
>>> sae = TopKSAE(d_in=192, d_hidden=8192, k=32)
>>> x_hat, latents = sae(features)               # training / inference
>>> x_hat, latents = sae(features, steer_mask)   # causal intervention

Steering example
----------------
>>> mask = torch.full((8192,), float('nan'))   # NaN = leave as-is
>>> mask[45] = 0.0                             # zero out "Bowl" neuron
>>> mask[112] = 3.5                            # boost "Grasp" neuron
>>> x_hat, latents = sae(features, mask)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any


# ──────────────────────────────────────────────────────────────────────────────
# TopKSAE
# ──────────────────────────────────────────────────────────────────────────────

class TopKSAE(nn.Module):
    """
    Top-K Sparse Autoencoder.

    Args
    ----
    d_in:                  Dimension of the dense input vector (PointNet output).
    d_hidden:              Dimension of the high-dimensional sparse latent space.
                           Typically 16–64× d_in (e.g. 8192 or 16384 for d_in=192).
    k:                     Number of concepts allowed to be active per step.
                           Governs sparsity: smaller k → more interpretable,
                           larger k → better reconstruction.
    dead_neuron_threshold: A neuron is declared "dead" if it has not fired for
                           this many forward passes. Used in ghost-gradient loss.
    """

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        k: int,
        dead_neuron_threshold: int = 10_000,
    ) -> None:
        super().__init__()

        self.d_in = d_in
        self.d_hidden = d_hidden
        self.k = k
        self.dead_neuron_threshold = dead_neuron_threshold

        # ── Learned input centering ─────────────────────────────────────────
        self.pre_bias = nn.Parameter(torch.zeros(d_in))

        # ── Encoder: dense → high-dim concept space ─────────────────────────
        self.encoder = nn.Linear(d_in, d_hidden, bias=True)

        # ── Decoder: sparse concepts → dense reconstruction ─────────────────
        # No bias here: each column is a pure "concept direction" in input space.
        self.decoder = nn.Linear(d_hidden, d_in, bias=False)

        # ── Weight initialisation ────────────────────────────────────────────
        nn.init.kaiming_uniform_(self.encoder.weight, nonlinearity="relu")
        nn.init.zeros_(self.encoder.bias)
        with torch.no_grad():
            # Random orthogonal-ish decoder columns, then normalise to unit norm
            nn.init.kaiming_uniform_(self.decoder.weight)
            self._normalize_decoder()

        # ── Dead-neuron bookkeeping (not learned, not part of state_dict's
        #    grad flow, but saved with the checkpoint) ───────────────────────
        self.register_buffer(
            "steps_since_fired", torch.zeros(d_hidden, dtype=torch.long)
        )
        self.register_buffer("total_steps", torch.zeros(1, dtype=torch.long))

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def _normalize_decoder(self) -> None:
        """Clip each decoder column to unit L2-norm (called after every optimiser step)."""
        norms = self.decoder.weight.data.norm(dim=0, keepdim=True).clamp(min=1e-8)
        self.decoder.weight.data.div_(norms)

    # ──────────────────────────────────────────────────────────────────────────
    # Core operations
    # ──────────────────────────────────────────────────────────────────────────

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Map dense input to sparse concept activations.

        Parameters
        ----------
        x : (..., d_in)

        Returns
        -------
        latents   : (..., d_hidden) — sparse; exactly k non-zeros per row.
        topk_idx  : (..., k)        — indices of the k active concepts.
        """
        x_centered = x - self.pre_bias                        # re-centre input
        pre_acts = self.encoder(x_centered)                   # (..., d_hidden)

        # Select the k strongest neurons; apply ReLU so only positive fires count
        topk_vals, topk_idx = torch.topk(pre_acts, self.k, dim=-1)
        topk_vals = F.relu(topk_vals)

        # Scatter back into the full latent vector
        latents = torch.zeros_like(pre_acts)
        latents.scatter_(-1, topk_idx, topk_vals)

        return latents, topk_idx

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Reconstruct dense input from sparse latents."""
        return self.decoder(latents) + self.pre_bias

    def steer(
        self,
        latents: torch.Tensor,
        steer_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply causal neuron interventions to latent codes.

        Convention
        ----------
        * NaN  → leave that neuron's activation unchanged.
        * 0.0  → hard-zero the neuron (suppress the concept).
        * >0   → override with that value  (force the concept active).

        Parameters
        ----------
        latents    : (B, d_hidden)
        steer_mask : (d_hidden,) or (B, d_hidden)

        Returns
        -------
        Intervened latents with the same shape as `latents`.

        Example
        -------
        >>> mask = torch.full((sae.d_hidden,), float('nan'))
        >>> mask[45]  = 0.0   # suppress "Bowl detected"
        >>> mask[112] = 3.5   # activate "Grasp initiated"
        >>> steered = sae.steer(latents, mask)
        """
        latents = latents.clone()
        if steer_mask.dim() == 1:
            steer_mask = steer_mask.unsqueeze(0).expand_as(latents)
        valid = ~torch.isnan(steer_mask)
        latents[valid] = steer_mask[valid]
        return latents

    # ──────────────────────────────────────────────────────────────────────────
    # Forward
    # ──────────────────────────────────────────────────────────────────────────

    def forward(
        self,
        x: torch.Tensor,
        steer_mask: Optional[torch.Tensor] = None,
        track: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Full SAE forward: encode → (steer) → decode.

        Parameters
        ----------
        x          : (B, d_in)  — dense features from PointNet encoder.
        steer_mask : optional (d_hidden,) or (B, d_hidden) intervention mask.
        track      : if True, update `steps_since_fired` dead-neuron counters.
                     Set to True ONLY for the one canonical training call in
                     compute_loss.  All other forward passes (obs_encoder, aux
                     loss, multi-step loss, vel-reg loss) must pass track=False
                     to avoid 5× per-batch overcounting that prematurely marks
                     neurons as dead.

        Returns
        -------
        x_hat   : (B, d_in)     — reconstructed features passed to ConditionalUnet1D.
        latents : (B, d_hidden) — sparse concept activations (for logging/analysis).
        """
        latents, topk_idx = self.encode(x)

        # ── Track neuron health (only when explicitly requested) ──────────────
        # track=True should only be set by the dedicated SAE loss call inside
        # RealRobotFlowPolicy.compute_loss.  Every other path (SAEWrappedEncoder,
        # auxiliary_loss, multi-step loss, vel-reg loss) must use track=False.
        if track and self.training:
            with torch.no_grad():
                flat_idx = topk_idx.view(-1)                      # (B*k,)
                fired = torch.zeros(
                    self.d_hidden, dtype=torch.bool, device=x.device
                )
                fired.scatter_(0, flat_idx, True)
                self.steps_since_fired[fired] = 0
                self.steps_since_fired[~fired] += 1
                self.total_steps += 1

        # ── Optional causal steering ─────────────────────────────────────────
        if steer_mask is not None:
            latents = self.steer(latents, steer_mask)

        x_hat = self.decode(latents)
        return x_hat, latents

    # ──────────────────────────────────────────────────────────────────────────
    # Loss helpers
    # ──────────────────────────────────────────────────────────────────────────

    def reconstruction_loss(self, x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
        """
        Normalised MSE reconstruction loss.

        Measures how faithfully the k active concepts reproduce the full feature.
        """
        return F.mse_loss(x_hat, x)

    def auxiliary_loss(self, x: torch.Tensor) -> torch.Tensor:
        """
        Ghost-gradient auxiliary loss to prevent neuron death.

        For neurons that haven't fired in > `dead_neuron_threshold` steps,
        we route the reconstruction *residual* through them so they receive
        gradients and can recover.

        Reference: "Scaling and evaluating sparse autoencoders" (Anthropic, 2024).
        """
        if not self.training:
            return x.new_zeros(1).squeeze()

        dead_mask = self.get_dead_neuron_mask()
        if not dead_mask.any():
            return x.new_zeros(1).squeeze()

        # Residual: what the live neurons couldn't explain
        with torch.no_grad():
            x_hat, _ = self.forward(x, track=False)   # track=False: don't double-count
            residual = x - x_hat

        # Route residual error through dead neurons using exp(pre_acts) instead
        # of ReLU(pre_acts).  For truly dead neurons (pre_acts ≤ 0), ReLU returns
        # 0 and d(ReLU)/d(x) = 0 → NO gradient reaches encoder weights.
        # exp(pre_acts) is always positive AND always differentiable → gradients
        # flow even when pre_acts are deeply negative, pushing them upward until
        # the neuron eventually wins top-k again.
        # Clamp at 10 to prevent exp() overflow (exp(10) ≈ 22026, safe in fp32).
        # Reference: Anthropic "Scaling and evaluating sparse autoencoders" (2024).
        x_centered = x - self.pre_bias
        pre_acts   = self.encoder(x_centered)                     # (B, d_hidden)
        dead_acts  = torch.exp(pre_acts[:, dead_mask].clamp(max=10.0))  # (B, n_dead)
        dead_dec   = self.decoder.weight[:, dead_mask]            # (d_in, n_dead)
        ghost_recon = dead_acts @ dead_dec.T                      # (B, d_in)

        return F.mse_loss(ghost_recon, residual.detach())

    # ──────────────────────────────────────────────────────────────────────────
    # Diagnostics
    # ──────────────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def get_dead_neuron_mask(self) -> torch.Tensor:
        """Boolean mask — True where neuron hasn't fired recently."""
        return self.steps_since_fired > self.dead_neuron_threshold

    @torch.no_grad()
    def get_neuron_stats(self) -> Dict[str, Any]:
        """Diagnostic summary of neuron health."""
        dead = self.get_dead_neuron_mask()
        return {
            "n_dead_neurons": dead.sum().item(),
            "pct_dead_neurons": dead.float().mean().item() * 100.0,
            "n_live_neurons": (~dead).sum().item(),
            "total_steps": self.total_steps.item(),
            "k": self.k,
            "d_hidden": self.d_hidden,
            "d_in": self.d_in,
        }

    @torch.no_grad()
    def get_decoder_norms(self) -> torch.Tensor:
        """L2 norm of each decoder column — should be ~1.0 after normalisation."""
        return self.decoder.weight.norm(dim=0)

    @torch.no_grad()
    def reset_tracking_buffers(self, stagger: bool = True) -> None:
        """
        Zero out (or stagger) dead-neuron tracking state.

        Call this at the START of Stage-2 fine-tuning after loading the SAE
        checkpoint.

        Parameters
        ----------
        stagger : if True (default), initialise `steps_since_fired` to random
                  values in [0, threshold//2] instead of all-zeros.  This
                  spreads neuron death detection across batches and avoids a
                  sudden 0% → ~87% cliff when all inherited-zero counters cross
                  the threshold simultaneously at batch N=threshold.
        """
        if stagger:
            # Uniform random in [0, threshold//2]: neurons become detectable
            # one-by-one over the first ~threshold/2 training batches.
            half = self.dead_neuron_threshold // 2
            self.steps_since_fired.random_(0, max(half, 1))
        else:
            self.steps_since_fired.zero_()
        self.total_steps.zero_()

    @torch.no_grad()
    def reinit_dead_neurons(
        self,
        x: torch.Tensor,
        noise_scale: float = 0.01,
        max_reinit:  int   = 32,
    ) -> int:
        """
        Reinitialise a small batch of dead-neuron encoder / decoder weights.

        Key design choices
        ------------------
        * max_reinit (default 32) — never reinitialise more than this many
          neurons at once.  Reinitialising too many simultaneously causes a
          catastrophic loss spike because all fresh neurons have large pre_acts
          aligned with live activations and flood the top-k selection.
        * Negative initial encoder bias — set to −½·mean(pre_act) so
          reinitialised neurons start with below-average pre_acts and grow
          gradually rather than immediately dominating top-k.
        * Returns the number of neurons ACTUALLY reinitialised (not total dead).

        Parameters
        ----------
        x           : (N, d_in) — a batch of raw encoder feature vectors.
        noise_scale : small jitter to prevent identical directions.
        max_reinit  : cap on neurons reseeded per call.

        Returns
        -------
        Number of neurons reinitialised (0 if none are dead).
        """
        dead_mask = self.get_dead_neuron_mask()          # (d_hidden,) bool
        n_dead = int(dead_mask.sum().item())
        if n_dead == 0 or len(x) == 0:
            return 0

        # Limit reinit to avoid flooding top-k
        n_reinit = min(n_dead, len(x), max_reinit)
        dead_indices = dead_mask.nonzero(as_tuple=False).view(-1)[:n_reinit]

        # Seed directions: random input samples, centred and unit-normalised
        perm  = torch.randperm(len(x), device=x.device)[:n_reinit]
        seeds = x[perm] - self.pre_bias                            # (n_reinit, d_in)
        norms = seeds.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        seeds = seeds / norms                                      # unit vectors

        # ── Encoder rows ────────────────────────────────────────────────────
        jitter_enc = noise_scale * torch.randn_like(seeds)
        self.encoder.weight.data[dead_indices] = seeds + jitter_enc

        # Negative initial bias prevents reinit neurons from immediately
        # flooding top-k.  Estimate mean pre-activation magnitude on x, then
        # set bias to −half that value so they start below average.
        x_centered   = x - self.pre_bias
        all_pre_acts = (x_centered @ self.encoder.weight[dead_indices].T)  # (N, n_reinit)
        mean_pre_act = all_pre_acts.abs().mean().item()
        neg_bias     = -0.5 * mean_pre_act
        self.encoder.bias.data[dead_indices] = neg_bias

        # ── Decoder columns ─────────────────────────────────────────────────
        jitter_dec = noise_scale * torch.randn(self.d_in, n_reinit, device=x.device)
        self.decoder.weight.data[:, dead_indices] = seeds.T + jitter_dec
        self._normalize_decoder()

        # Reset firing counters for reinitialised neurons
        self.steps_since_fired[dead_indices] = 0

        return n_reinit    # return ACTUAL count, not total dead

    def extra_repr(self) -> str:
        return f"d_in={self.d_in}, d_hidden={self.d_hidden}, k={self.k}"


# ──────────────────────────────────────────────────────────────────────────────
# SAEWrappedEncoder
# ──────────────────────────────────────────────────────────────────────────────

class SAEWrappedEncoder(nn.Module):
    """
    Transparent wrapper that inserts a TopKSAE bottleneck between
    the observation encoder and the ConditionalUnet1D.

    Drop-in replacement for `self.obs_encoder` in `RealRobotFlowPolicy`.
    All downstream code that calls `self.obs_encoder(this_nobs)` will
    automatically pass features through the SAE without any other changes.

    Extra abilities
    ---------------
    * `set_steer_mask(mask)` — inject a causal intervention mask before
      the next forward pass(es). Call with `None` to clear.
    * `_last_latents` — detached sparse latents from the last forward pass,
      available for real-time logging and visualisation.
    * `output_shape()` — delegates to the inner encoder so nothing else breaks.

    Parameters
    ----------
    encoder : the original observation encoder (e.g. DualViewFlowPolicyEncoder).
    sae     : a TopKSAE instance.
    """

    def __init__(self, encoder: nn.Module, sae: TopKSAE) -> None:
        super().__init__()
        self.encoder = encoder
        self.sae = sae
        self._steer_mask: Optional[torch.Tensor] = None
        self._last_latents: Optional[torch.Tensor] = None

    # ── Steering API ─────────────────────────────────────────────────────────

    def set_steer_mask(self, mask: Optional[torch.Tensor]) -> None:
        """
        Set (or clear) the causal intervention mask.

        Call this before `predict_action` to steer the robot's "concepts".
        The mask is consumed every forward pass until you call `set_steer_mask(None)`.

        Parameters
        ----------
        mask : (d_hidden,) or (B, d_hidden) float tensor — NaN=keep, 0=zero, x=set.
               Pass `None` to disable steering.
        """
        self._steer_mask = mask

    # ── Core forward ─────────────────────────────────────────────────────────

    def forward(self, observations: dict) -> torch.Tensor:
        """
        Encode observations, pass through SAE, return reconstructed features.

        Shape: (B, obs_feature_dim) — identical to the original encoder output.

        track=False: dead-neuron step counting happens only in the explicit
        self.sae(raw_features, track=True) call inside compute_loss, not here.
        This prevents 5× overcounting from the multiple obs_encoder passes per
        training step (CFM loss, multi-step loss, vel-reg loss, action MSE).
        """
        features = self.encoder(observations)                        # (B, d_in)
        x_hat, latents = self.sae(features, steer_mask=self._steer_mask, track=False)
        self._last_latents = latents.detach()                        # cache for logging
        return x_hat

    def output_shape(self) -> int:
        """Delegates to inner encoder — no shape change from the SAE."""
        return self.encoder.output_shape()
