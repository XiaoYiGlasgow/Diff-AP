"""
The danger scene.Diffusion Generator

 Based on DDPM A denocous diffusion model for generating comparisons GT More dangerous trajectory..

 Core Component:
1. Sinusoidal Timestep Dock
2. Transformer-based Go to the Noise Network.
3.  Conditional Guide Generation
4. Danger Beyond sampling policy

 Training objectives:
-  Reconstruction GT Trajectory (learning basic trajectories))
- Danger Beyond (to generate trajectory)danger > GT It’s...danger)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Dict, Tuple, Optional
from dataclasses import dataclass

from svo_torch import (SvoTorchConfig, svo_dps_loss,
                                    compute_ego_svo_torch,
                                    compute_ego_svo_torch_timevarying,
                                    compute_svo_soft_cumulative_torch,
                                    default_svo_soft_cfg)
from bezier_torch_v6_0 import bezier_guidance_v6_0
from danger_score_torch import (lane_deviation_score_torch,
                                             compute_single_trajectory_danger_torch,
                                             DangerScoreConfigTorch)


# ============================================================
#  Configure Parameters
# ============================================================

@dataclass
class DiffusionConfig:
    """Diffusion Model Configuration"""

    #  Basic parameters
    condition_dim: int = 256        #  Conditional vector dimension
    trajectory_dim: int = 240       #  Track Dimension (60 Step × 4: ego dx/dy + agent dx/dy)
    num_steps: int = 60             #  Track time steps

    # Diffusion Parameters
    num_diffusion_steps: int = 100  # Noise.
    beta_start: float = 1e-4        # beta Start Value
    beta_end: float = 0.02          # beta End value
    beta_schedule: str = 'linear'   # beta Schedule Type: 'linear', 'cosine'

    # Noise Network Parameters
    denoiser_hidden_dim: int = 256
    denoiser_num_heads: int = 8
    denoiser_num_layers: int = 4
    denoiser_dropout: float = 0.1

    #  Conditional injection
    condition_injection: str = 'cross_attention'  # 'addition', 'concat', 'cross_attention'

    # Map conditioning
    use_map_conditioning: bool = False
    lane_encoder_out_dim: int = 256

    # Road boundary guidance(road-level Easier borders: All lanes combined, soft-bargained" Try to be on the road.",
    #  Allow small excesses.road_half_width = The greater the border, the more the traffic is, the more the traffic is going to be.)
    road_half_width: float = 3.0


# ============================================================
# Lane Encoder
# ============================================================

class LaneEncoder(nn.Module):
    """PointNet-style encoder for lane centerline segments.

    Input: [B, N, 4] padded ego-centric segments (x0,y0,x1,y1); N=900 in current data.
    Zero rows are padding — excluded via valid mask before pooling.
    Output: [B, out_dim] lane condition vector.
    """

    def __init__(self, out_dim: int = 256):
        super().__init__()
        self.seg_mlp = nn.Sequential(
            nn.Linear(4, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, out_dim),
        )
        self.out_proj = nn.Linear(out_dim, out_dim)

    def forward(self, lane_polylines: torch.Tensor) -> torch.Tensor:
        """
        Args:
            lane_polylines: [B, N, 4]
        Returns:
            [B, out_dim]
        """
        valid = lane_polylines.abs().sum(-1) > 0          # [B, N]
        seg_feat = self.seg_mlp(lane_polylines)            # [B, N, out_dim]
        valid_f = valid.float().unsqueeze(-1)              # [B, N, 1]
        pooled = (seg_feat * valid_f).sum(1) / valid_f.sum(1).clamp(min=1.0)  # [B, out_dim]
        return self.out_proj(pooled)


# ============================================================
#  Timestep Dock
# ============================================================

class SinusoidalPosEmb(nn.Module):
    """
    Sinusoidal Position Embedded -  Timestep encoding

     Timesteps t Encoding as vectors, similar to Transformer Location Encoding.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch]  Timestep index (0 to num_diffusion_steps-1)

        Returns:
            [batch, dim]  Timestep Dock
        """
        device = x.device
        half_dim = self.dim // 2

        #  Calculate embedded dimensions
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)

        # x [batch] -> [batch, half_dim]
        emb = x.unsqueeze(-1) * emb.unsqueeze(0)

        # Sinusoidal Encoding
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)

        return emb


class TimeStepMLP(nn.Module):
    """
     Timesteps MLP Encoder

     Will sinusoidal Embedded further encoded as high-dimensional vector.
    """

    def __init__(self, time_dim: int, output_dim: int):
        super().__init__()

        self.time_emb = SinusoidalPosEmb(time_dim)
        self.mlp = nn.Sequential(
            nn.Linear(time_dim, output_dim * 2),
            nn.LayerNorm(output_dim * 2),
            nn.ReLU(),
            nn.Linear(output_dim * 2, output_dim)
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: [batch]  Timestep index

        Returns:
            [batch, output_dim]  Timestep Dock
        """
        t_emb = self.time_emb(t)
        return self.mlp(t_emb)


# ============================================================
# Go to the Noise Network.
# ============================================================

class TrajectoryDenoiser(nn.Module):
    """
     Track to Noise Network

     Use Transformer Structure, receive noise-bearing tracks and conditions, predict noise.
     Support for multi-conditional injections.
    """

    def __init__(self, config: DiffusionConfig):
        super().__init__()

        self.config = config

        #  Timestep encoding
        self.time_encoder = TimeStepMLP(config.condition_dim, config.condition_dim)

        #  Trail Embedding
        #  Input: Track Increase [batch, 240] -> [batch, 60, hidden_dim]
        self.traj_embed = nn.Sequential(
            nn.Linear(4, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, config.denoiser_hidden_dim)
        )

        #  Conditional injection layer (based on injection mode))
        if config.condition_injection == 'cross_attention':
            # Cross-attention Injection
            self.condition_proj = nn.Linear(config.condition_dim, config.denoiser_hidden_dim)

            # Cross-attention Layer
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=config.denoiser_hidden_dim,
                num_heads=config.denoiser_num_heads // 2,
                batch_first=True
            )

        elif config.condition_injection == 'concat':
            # Scatter injection
            self.condition_proj = nn.Linear(config.condition_dim, config.denoiser_hidden_dim)
            #  Input dimensions become larger
            self.input_proj = nn.Linear(config.denoiser_hidden_dim * 2, config.denoiser_hidden_dim)

        else:  # 'addition'
            #  Added injection (simplified))
            self.condition_proj = nn.Linear(config.condition_dim, config.denoiser_hidden_dim)

        # Transformer To the Noise Layer.
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.denoiser_hidden_dim,
            nhead=config.denoiser_num_heads,
            dim_feedforward=config.denoiser_hidden_dim * 4,
            dropout=config.denoiser_dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=config.denoiser_num_layers)

        #  Output Layer
        #  Output: Predicted noise [batch, 240]
        self.output_proj = nn.Sequential(
            nn.Linear(config.denoiser_hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 4)
        )

        #  Final Output reshape
        self.final_proj = nn.Identity()  # To adjust dimensions

        print("[TrajectoryDenoiser] initialised")
        print(f"  - Hidden dim: {config.denoiser_hidden_dim}")
        print(f"  - Num heads: {config.denoiser_num_heads}")
        print(f"  - Num layers: {config.denoiser_num_layers}")
        print(f"  - Condition injection: {config.condition_injection}")

    def forward(
        self,
        noisy_traj: torch.Tensor,
        condition: torch.Tensor,
        t: torch.Tensor
    ) -> torch.Tensor:
        """
         Forward transmission: predicting noise

        Args:
            noisy_traj: [batch, 240] Noise-caught trajectory increment (ego_120 || agent_120 concatenated)
            condition: [batch, 256]  Condition vector
            t: [batch]  Timestep index

        Returns:
            [batch, 240]  Predicted noise (ego_120 || agent_120 concatenated)
        """
        batch_size = noisy_traj.size(0)
        device = noisy_traj.device

        # 1.  Timestep encoding
        time_embed = self.time_encoder(t)  # [batch, 256]

        # 2.  Trail Embedding
        #  Input Format: [batch, 240] = [ego_120 || agent_120] (concat)
        # Renumber as: [batch, 60, 4] = (ego_dx_t, ego_dy_t, agent_dx_t, agent_dy_t) per timestep
        ego_inc   = noisy_traj[:, :120].view(batch_size, self.config.num_steps, 2)
        agent_inc = noisy_traj[:, 120:].view(batch_size, self.config.num_steps, 2)
        traj_seq  = torch.cat([ego_inc, agent_inc], dim=-1)  # [batch, 60, 4] interleaved
        traj_embed = self.traj_embed(traj_seq)  # [batch, 60, hidden_dim]

        # 3.  Group Conditions
        #  Time Dock +  Condition vector
        combined_condition = condition + time_embed  # [batch, 256]
        condition_embed = self.condition_proj(combined_condition)  # [batch, hidden_dim]

        # 4.  Conditional Injection
        if self.config.condition_injection == 'cross_attention':
            # Cross-attention: condition As key/value
            condition_kv = condition_embed.unsqueeze(1).expand(-1, self.config.num_steps, -1)  # [batch, 60, hidden_dim]

            # Cross-attention
            traj_with_condition, _ = self.cross_attn(
                query=traj_embed,
                key=condition_kv,
                value=condition_kv
            )
            traj_input = traj_embed + traj_with_condition  #  Disabled connection

        elif self.config.condition_injection == 'concat':
            # Scatter injection
            condition_seq = condition_embed.unsqueeze(1).expand(-1, self.config.num_steps, -1)
            traj_input = torch.cat([traj_embed, condition_seq], dim=-1)  # [batch, 60, hidden_dim*2]
            traj_input = self.input_proj(traj_input)  # [batch, 60, hidden_dim]

        else:  # 'addition'
            #  Add injection: directly to every step of time
            condition_seq = condition_embed.unsqueeze(1)  # [batch, 1, hidden_dim]
            traj_input = traj_embed + condition_seq  # [batch, 60, hidden_dim]

        # 5. Transformer Go to Noise.
        denoised = self.transformer(traj_input)  # [batch, 60, hidden_dim]

        # 6.  Output predicts noise
        # [batch, 60, hidden_dim] -> [batch, 60, 4] interleaved -> [batch, 240] concat
        noise_pred = self.output_proj(denoised)  # [batch, 60, 4]
        # Rewind: interleaved (ego_dx_t, ego_dy_t, agent_dx_t, agent_dy_t) -> concat (ego_120 || agent_120)
        ego_out    = noise_pred[:, :, :2].reshape(batch_size, 120)
        agent_out  = noise_pred[:, :, 2:].reshape(batch_size, 120)
        noise_pred = torch.cat([ego_out, agent_out], dim=-1)  # [batch, 240]

        return noise_pred


# ============================================================
# Diffusion Main Model
# ============================================================

class DangerSceneDiffusion(nn.Module):
    """
    The danger scene.Diffusion Generator

     Based on DDPM A denocous diffusion model for generating comparisons GT More dangerous trajectory..

     Training process:
    1.  Random sampling time steps t
    2.  Add Noise:x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise
    3.  Predicting noise:noise_pred = denoiser(x_t, condition, t)
    4.  Calculate loss:MSE(noise_pred, noise)

     Generate Process:
    1.  Initialise pure noise x_T
    2.  Gradual denoise: from T Present.1
    3. ♪ Finally get x_0(The amount of trajectory increment generated)
    """

    def __init__(self, config: DiffusionConfig = None):
        super().__init__()

        if config is None:
            config = DiffusionConfig()

        self.config = config

        # Go to the Noise Network.
        self.denoiser = TrajectoryDenoiser(config)

        #  Registration Diffusion Parameters
        self._register_diffusion_params()

        print("[DangerSceneDiffusion] initialised")
        print(f"  - Num diffusion steps: {config.num_diffusion_steps}")
        print(f"  - Beta schedule: {config.beta_schedule}")
        print(f"  - Trajectory dim: {config.trajectory_dim}")

    def _register_diffusion_params(self):
        """ Registration DDPM It’s...beta, alpha Equal Parameters"""
        num_steps = self.config.num_diffusion_steps

        # Beta schedule
        if self.config.beta_schedule == 'linear':
            betas = torch.linspace(self.config.beta_start, self.config.beta_end, num_steps)
        elif self.config.beta_schedule == 'cosine':
            # Cosine schedule ( Smoother)
            betas = self._cosine_beta_schedule(num_steps)
        else:
            betas = torch.linspace(self.config.beta_start, self.config.beta_end, num_steps)

        #  Calculate alpha
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        alpha_bars_prev = torch.cat([torch.tensor([1.0]), alpha_bars[:-1]])

        #  Registration buffer(Do not participate in gradient calculation)
        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alpha_bars', alpha_bars)
        self.register_buffer('alpha_bars_prev', alpha_bars_prev)

        #  Calculates the after-scenes distribution parameters
        posterior_variance = betas * (1 - alpha_bars_prev) / (1 - alpha_bars)
        self.register_buffer('posterior_variance', posterior_variance)
        self.register_buffer('posterior_log_variance', torch.log(posterior_variance.clamp(min=1e-20)))
        self.register_buffer('posterior_mean_coef1', betas * torch.sqrt(alpha_bars_prev) / (1 - alpha_bars))
        self.register_buffer('posterior_mean_coef2', (1 - alpha_bars_prev) * torch.sqrt(alphas) / (1 - alpha_bars))

    def _cosine_beta_schedule(self, num_steps: int, s: float = 0.008) -> torch.Tensor:
        """
        Cosine beta schedule

         References:Improved DDPM (Nichol & Dhariwal, 2021)
        """
        steps = num_steps + 1
        x = torch.linspace(0, num_steps, steps)
        alphas_cumprod = torch.cos(((x / num_steps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)

    def add_noise(self, x_0: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
         Add Noise (Face Forward))

        Args:
            x_0: [batch, 120]  Original trajectory increment(GT)
            t: [batch]  Timestep index

        Returns:
            (x_t, noise): Noise-bearing tracks and actual additions of noise
        """
        batch_size = x_0.size(0)
        device = x_0.device

        #  Access alpha_bar_t
        alpha_bar_t = self.alpha_bars[t]  # [batch]

        #  Generate Noise
        noise = torch.randn_like(x_0)  # [batch, 120]

        #  Add Noise:x_t = sqrt(alpha_bar) * x_0 + sqrt(1 - alpha_bar) * noise
        x_t = alpha_bar_t.sqrt().unsqueeze(-1) * x_0 + \
              (1 - alpha_bar_t).sqrt().unsqueeze(-1) * noise

        return x_t, noise

    def denoise_step(
        self,
        x_t: torch.Tensor,
        condition: torch.Tensor,
        t: torch.Tensor
    ) -> torch.Tensor:
        """
         Step to Noise

        Args:
            x_t: [batch, 120]  Current Noise Track
            condition: [batch, 256]  Condition vector
            t: [batch]  Current Time Step

        Returns:
            [batch, 120] The trajectory after the noise.x_0)
        """
        #  Predicting noise
        noise_pred = self.denoiser(x_t, condition, t)

        #  Fetch Parameters
        alpha_bar_t = self.alpha_bars[t]
        alpha_t = self.alphas[t]

        #  From x_t And predict noise recovery.x_0
        # x_0 = (x_t - sqrt(1 - alpha_bar) * noise_pred) / sqrt(alpha_bar)
        x_0_pred = (x_t - (1 - alpha_bar_t).sqrt().unsqueeze(-1) * noise_pred) / \
                   alpha_bar_t.sqrt().unsqueeze(-1)

        return x_0_pred

    def sample_step(
        self,
        x_t: torch.Tensor,
        condition: torch.Tensor,
        t: int
    ) -> torch.Tensor:
        """
         Sample step (one step to noise when generated))

         Use DDPM Sample Formula:
        x_{t-1} = mean + sigma * noise

        Args:
            x_t: [batch, 120]
            condition: [batch, 256]
            t:  Current time step (integer number))

        Returns:
            [batch, 120] x_{t-1}
        """
        batch_size = x_t.size(0)
        device = x_t.device

        #  Timesteps tensor
        t_tensor = torch.full((batch_size,), t, device=device, dtype=torch.long)

        #  Predicting noise
        noise_pred = self.denoiser(x_t, condition, t_tensor)

        #  Calculates the post-validation average
        # mean = coef1 * x_0_pred + coef2 * x_t
        alpha_bar_t = self.alpha_bars[t]
        alpha_t = self.alphas[t]

        # x_0 Projections
        x_0_pred = (x_t - (1 - alpha_bar_t).sqrt() * noise_pred) / alpha_bar_t.sqrt()
        x_0_pred = torch.nan_to_num(x_0_pred, nan=0.0, posinf=4.0, neginf=-4.0)

        #  Postval Mean
        mean = self.posterior_mean_coef1[t] * x_0_pred + \
               self.posterior_mean_coef2[t] * x_t

        #  Add Noise (except for the last step))
        if t > 0:
            noise = torch.randn_like(x_t)
            sigma = self.posterior_variance[t].sqrt()
            x_t_minus_1 = mean + sigma * noise
        else:
            x_t_minus_1 = mean

        return x_t_minus_1

    def generate(
        self,
        condition: torch.Tensor,
        num_samples: int = 1,
        return_intermediate: bool = False
    ) -> torch.Tensor:
        """
         Generate a trajectory from noise (complete denocation process))

        Args:
            condition: [batch, 256]  Condition vector
            num_samples:  Number of samples generated per condition (used in diversity))
            return_intermediate: Whether to return intermediate steps (for analysis))

        Returns:
            [batch, 120] The amount of trajectory increment generated
             or [batch, T, 120]  If return_intermediate=True
        """
        batch_size = condition.size(0) if num_samples == 1 else condition.size(0) * num_samples
        device = condition.device

        #  If num_samples > 1, Extension condition
        if num_samples > 1:
            condition = condition.unsqueeze(1).expand(-1, num_samples, -1)
            condition = condition.view(batch_size, -1)

        #  Initialise pure noise
        x = torch.randn(batch_size, self.config.trajectory_dim, device=device)

        #  Record intermediate steps
        if return_intermediate:
            intermediate = torch.zeros(batch_size, self.config.num_diffusion_steps, self.config.trajectory_dim, device=device)

        #  Step by step, noise.
        for t in reversed(range(self.config.num_diffusion_steps)):
            x = self.sample_step(x, condition, t)

            if return_intermediate:
                intermediate[:, t] = x

        if return_intermediate:
            return x, intermediate

        # Guard against NaN/Inf; no kinematic clamp — model outputs (Δx,Δy) space
        x = torch.nan_to_num(x, nan=0.0, posinf=2.0, neginf=-2.0)
        return x

    def sdedit_generate(
        self,
        x_gt_kinematic: torch.Tensor,
        condition: torch.Tensor,
        k: int = 40,
        num_samples: int = 1,
    ) -> torch.Tensor:
        """[DEPRECATED] SDEdit for old kinematic (Δv,Δθ) parameterisation.

        Use DangerSceneGenerator._sdedit_with_guidance() instead — it works in
        (Δx,Δy) space and adds per-step danger gradient guidance.

        Args:
            x_gt_kinematic: [batch, 240] GT in kinematic (Δv,Δθ) space
            condition: [batch, 256] scene condition vector
            k: noise level (1..num_diffusion_steps-1); higher → more diverse, less GT-anchored
            num_samples: number of stochastic draws per batch item

        Returns:
            [batch*num_samples, 240] generated kinematic trajectories
        """
        batch_size = x_gt_kinematic.size(0)
        device = x_gt_kinematic.device

        if num_samples > 1:
            x_gt_kinematic = (
                x_gt_kinematic.unsqueeze(1)
                .expand(-1, num_samples, -1)
                .reshape(batch_size * num_samples, -1)
            )
            condition = (
                condition.unsqueeze(1)
                .expand(-1, num_samples, -1)
                .reshape(batch_size * num_samples, -1)
            )

        k = min(k, self.config.num_diffusion_steps - 1)
        effective_batch = x_gt_kinematic.size(0)

        # Forward: add partial noise at level k
        eps = torch.randn_like(x_gt_kinematic)
        alpha_bar_k = self.alpha_bars[k]
        x = alpha_bar_k.sqrt() * x_gt_kinematic + (1.0 - alpha_bar_k).sqrt() * eps

        # Reverse: denoise from k → 0
        for t in reversed(range(k)):
            x = self.sample_step(x, condition, t)

        # Cumulative kinematic clamp (same as generate())
        x = torch.nan_to_num(x, nan=0.0, posinf=2.0, neginf=0.0)
        x_view = x.view(effective_batch, 60, 4)
        x_view[:, :, 0].clamp_(0.0, 2.0)
        x_view[:, :, 1].clamp_(-math.pi, math.pi)
        x_view[:, :, 2].clamp_(0.0, 2.0)
        x_view[:, :, 3].clamp_(-math.pi, math.pi)
        return x_view.view(effective_batch, -1)

    def sdedit_generate_dx_dy(
        self,
        x_0: torch.Tensor,
        condition: torch.Tensor,
        k: int = 50,
        num_samples: int = 1,
    ) -> torch.Tensor:
        """SDEdit for (Δx,Δy) parameterization.

        Adds partial noise to a baseline trajectory at level k, then denoises
        back to 0 guided by condition. Lower k → stays closer to baseline;
        higher k → more freedom to deviate toward dangerous behaviour.

        Args:
            x_0: [batch, 240] baseline trajectory in (Δx,Δy) space (GT or predicted)
            condition: [batch, 256] scene condition vector
            k: noise level in [1, num_diffusion_steps-1]
            num_samples: stochastic draws per batch item

        Returns:
            [batch*num_samples, 240] generated trajectories
        """
        batch_size = x_0.size(0)
        device = x_0.device

        if num_samples > 1:
            x_0 = x_0.unsqueeze(1).expand(-1, num_samples, -1).reshape(batch_size * num_samples, -1)
            condition = condition.unsqueeze(1).expand(-1, num_samples, -1).reshape(batch_size * num_samples, -1)

        k = min(k, self.config.num_diffusion_steps - 1)

        eps = torch.randn_like(x_0)
        alpha_bar_k = self.alpha_bars[k]
        x = alpha_bar_k.sqrt() * x_0 + (1.0 - alpha_bar_k).sqrt() * eps

        for t in reversed(range(k)):
            x = self.sample_step(x, condition, t)

        x = torch.nan_to_num(x, nan=0.0, posinf=2.0, neginf=-2.0)
        return x

    # ── B2(v10 CFG):classifier-free guidance  Sample ──────────────────────────
    # Phase 0  Medical examination certificate v9 It’s... danger  Conditional ignored(conditioning collapse). Complement B1  Properties dropout
    #  After a retrainment,,danger Yes. cond/uncond The difference between the two paths is real. CFG Zoom in.:
    #   eps_cfg = eps_uncond + w * (eps_cond - eps_uncond)
    # cond_condition =  True danger_target It’s... condition;uncond_condition = force_null_danger It’s... condition
    # (scene/svo/agent The weight is the same, only danger  Set null)→ And the zoom in is..." Hazard Properties"This is freedom..
    def sample_step_cfg(
        self,
        x_t: torch.Tensor,
        cond_condition: torch.Tensor,
        uncond_condition: torch.Tensor,
        t: int,
        guidance_scale: float = 1.0,
    ) -> torch.Tensor:
        """CFG  Copy one step sample (replacement) sample_step It’s... noise  Projected CFG  Grouping, the formulae remains unchanged).

        Args:
            x_t:               [batch, trajectory_dim]
            cond_condition:    [batch, 256] danger= Real goal.
            uncond_condition:  [batch, 256] danger=null( Remaining Balances and cond  Same)
            t:                  Current time step (integer number))
            guidance_scale:    w.w=0 →  Pure uncond;w=1 →  Pure cond;w>1 →  Magnify Hazard Properties.
        """
        batch_size = x_t.size(0)
        device = x_t.device
        t_tensor = torch.full((batch_size,), t, device=device, dtype=torch.long)

        #  Two-way noise predictions. + CFG  Group
        noise_cond = self.denoiser(x_t, cond_condition, t_tensor)
        noise_uncond = self.denoiser(x_t, uncond_condition, t_tensor)
        noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)

        alpha_bar_t = self.alpha_bars[t]
        x_0_pred = (x_t - (1 - alpha_bar_t).sqrt() * noise_pred) / alpha_bar_t.sqrt()
        x_0_pred = torch.nan_to_num(x_0_pred, nan=0.0, posinf=4.0, neginf=-4.0)

        mean = self.posterior_mean_coef1[t] * x_0_pred + \
               self.posterior_mean_coef2[t] * x_t
        if t > 0:
            noise = torch.randn_like(x_t)
            sigma = self.posterior_variance[t].sqrt()
            x_t_minus_1 = mean + sigma * noise
        else:
            x_t_minus_1 = mean
        return x_t_minus_1

    @torch.no_grad()
    def generate_cfg(
        self,
        cond_condition: torch.Tensor,
        uncond_condition: torch.Tensor,
        guidance_scale: float = 1.0,
        x_0: Optional[torch.Tensor] = None,
        k: Optional[int] = None,
    ) -> torch.Tensor:
        """CFG  Generate, cover both starting points in one way or another (responses) Phase 0 It’s..." Down x0  Dependency" Decision):

        - x_0 is None      →  From pure noise to total noise (weakest) x0  Dependency,danger The condition is to carry all the information.);
        - x_0  Here. + k  Here.     → SDEdit:x_0 - Noise added. level k And then to the noise.(k The bigger the bigger the more the more the more the more the larger the larger the larger the larger the larger the larger the larger the larger the larger the larger the larger the larger the larger the larger the larger the larger the larger the larger the larger the larger the larger the larger the larger the larger the larger the larger the larger the larger the larger the larger the larger the larger the larger the more the larger the larger the larger the larger the larger the more the larger the more the larger the larger the more the larger the more the larger the larger the more the larger the more the larger the more the larger the more the larger the more the larger the more the larger the more the larger the more the larger the more the larger the more the larger the more the larger the more the larger the more the larger the more the larger the more the larger the more the more the larger the more the more the more the larger the more the more the more the more the more the more the larger the more the more the more the larger the more the more the more the more the more the more the more the more the more the more the more the more the more the more the more the more the more the more the more the more the more the more the more the more the more x0  Baseline).

        cond/uncond_condition  By encoder  Use True danger_target with force_null_danger=True  Build.
         Back [batch, trajectory_dim].
        """
        device = cond_condition.device
        batch_size = cond_condition.size(0)

        if x_0 is None:
            x = torch.randn(batch_size, self.config.trajectory_dim, device=device)
            t_start = self.config.num_diffusion_steps
        else:
            k = min(k if k is not None else self.config.num_diffusion_steps - 1,
                    self.config.num_diffusion_steps - 1)
            eps = torch.randn_like(x_0)
            alpha_bar_k = self.alpha_bars[k]
            x = alpha_bar_k.sqrt() * x_0 + (1.0 - alpha_bar_k).sqrt() * eps
            t_start = k

        for t in reversed(range(t_start)):
            x = self.sample_step_cfg(x, cond_condition, uncond_condition, t,
                                     guidance_scale=guidance_scale)

        x = torch.nan_to_num(x, nan=0.0, posinf=2.0, neginf=-2.0)
        return x

    def sdedit_with_svo_guidance(
        self,
        x_0: torch.Tensor,
        condition: torch.Tensor,
        ego_history: torch.Tensor,
        agent_history: Optional[torch.Tensor] = None,
        k: int = 50,
        svo_target_deg: float = -45.0,
        svo_guidance_scale: float = 1.0,
        svo_config: Optional[SvoTorchConfig] = None,
    ) -> torch.Tensor:
        """SDEdit with DPS-style SVO gradient guidance.

        Adds partial noise at level k, then denoises back to 0 while applying
        a per-step SVO gradient correction that steers the generated trajectory
        toward the target SVO angle (default -45°, maximally competitive/aggressive).

        The guidance uses the approximate DPS formulation: at each denoising step t,
        we compute x̂_0 from x_t (treating the noise prediction as a constant),
        evaluate the SVO loss on x̂_0, and correct x_t by the gradient scaled by
        sqrt(1-ᾱ_t) * svo_guidance_scale before computing x_{t-1}.

        Args:
            x_0: (B, 240) baseline trajectory in (dx, dy) space.
            condition: (B, 256) scene condition vector.
            ego_history: (B, T_hist, 5) or (T_hist, 5) ego historical trajectory.
            agent_history: (B, T_hist, 5) or (T_hist, 5) agent history, optional.
            k: SDEdit noise level in [1, num_diffusion_steps-1].
            svo_target_deg: target SVO angle in degrees. -45 = maximally competitive.
            svo_guidance_scale: DPS step size multiplier (larger = stronger guidance).
            svo_config: SvoTorchConfig, uses defaults if None.

        Returns:
            (B, 240) generated trajectories.
        """
        batch_size = x_0.size(0)
        device = x_0.device

        k = min(k, self.config.num_diffusion_steps - 1)
        if svo_config is None:
            svo_config = SvoTorchConfig()

        # ── SDEdit: add partial noise at level k ────────────────────────────
        eps = torch.randn_like(x_0)
        alpha_bar_k = self.alpha_bars[k]
        x = alpha_bar_k.sqrt() * x_0 + (1.0 - alpha_bar_k).sqrt() * eps

        # ── Denoising loop with SVO guidance ────────────────────────────────
        for t in reversed(range(k)):
            t_tensor = torch.full((batch_size,), t, device=device, dtype=torch.long)
            alpha_bar_t = self.alpha_bars[t]
            alpha_t = self.alphas[t]

            # Standard noise prediction (no grad through denoiser params)
            with torch.no_grad():
                noise_pred = self.denoiser(x, condition, t_tensor)

            # ── DPS guidance step ────────────────────────────────────────
            if svo_guidance_scale > 0.0:
                # Leaf tensor for gradient computation
                x_leaf = x.detach().requires_grad_(True)
                # Approximate x̂_0 (noise_pred treated as constant)
                x0_approx = (x_leaf - (1 - alpha_bar_t).sqrt() * noise_pred) / alpha_bar_t.sqrt()
                x0_approx = torch.nan_to_num(x0_approx, nan=0.0, posinf=4.0, neginf=-4.0)

                svo_loss = svo_dps_loss(
                    x0_approx, ego_history, agent_history,
                    target_svo_deg=svo_target_deg, config=svo_config
                )
                svo_grad = torch.autograd.grad(svo_loss, x_leaf)[0]  # (B, 240)

                # Normalize gradient to unit direction so svo_guidance_scale has
                # a consistent meaning (meters of displacement per step) regardless
                # of loss magnitude or noise level.
                g = svo_grad.detach()
                g_norm = g.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                guidance = svo_guidance_scale * (g / g_norm)
                x_corrected = x.detach() - guidance
            else:
                x_corrected = x

            # ── DDPM posterior step from corrected x_t ───────────────────
            x_0_pred = (x_corrected - (1 - alpha_bar_t).sqrt() * noise_pred) / alpha_bar_t.sqrt()
            x_0_pred = torch.nan_to_num(x_0_pred, nan=0.0, posinf=4.0, neginf=-4.0)

            mean = self.posterior_mean_coef1[t] * x_0_pred + \
                   self.posterior_mean_coef2[t] * x_corrected

            if t > 0:
                noise = torch.randn_like(x_corrected)
                sigma = self.posterior_variance[t].sqrt()
                x = mean + sigma * noise
            else:
                x = mean

        x = torch.nan_to_num(x, nan=0.0, posinf=2.0, neginf=-2.0)
        return x

    # ============================================================
    # [v6.0] Private helpers
    # ============================================================

    def _kinematic_realism_loss_v6_0(
        self,
        ego_dxdy_flat: torch.Tensor,
        v_max: float = 0.9,
        a_max: float = 0.06,
    ) -> torch.Tensor:
        """[v6.0] Penalise physically implausible ego speed and acceleration.

        NuPlan physical limits (dt=0.1s): v_max≈0.9 m/step (9 m/s),
        a_max≈0.06 m/step velocity change per step.

        Args:
            ego_dxdy_flat: (B, 120) ego future increments, retains grad.
            v_max: maximum plausible step displacement (m/step).
            a_max: maximum plausible speed change per step.

        Returns:
            Scalar penalty (differentiable).
        """
        B = ego_dxdy_flat.shape[0]
        ego_dxdy = ego_dxdy_flat.reshape(B, 60, 2)       # (B, 60, 2)
        step_norms = ego_dxdy.norm(dim=-1)                # (B, 60) m/step
        speed_penalty = F.relu(step_norms - v_max).pow(2).mean()
        speed_diff = step_norms.diff(dim=-1)              # (B, 59)
        accel_penalty = F.relu(speed_diff.abs() - a_max).pow(2).mean()
        return speed_penalty + accel_penalty

    def _kinematic_project(
        self,
        dxdy_flat: torch.Tensor,
        v_max: float = 0.9,
        a_max: float = 0.06,
    ) -> torch.Tensor:
        """[ Mode 2]  Hard projection of the incremental trajectory to the sports field: frame by frame speed≤v_max, Adjacent Frame |Δspeed|≤a_max.

         Only change in every step." Size",  Reservations" Orientation"(The collision gradient is where to gather and the projection is where to set the speed limit.),
         Instead of the old security clip.(g/g_norm+clip)To keep true -- to keep the big gradients moving, but not in physical space..
         Generate a post-simulate projector without gradient. Returns the homogeneity (B,120).

        Args:
            dxdy_flat: (B,120) ego  or agent  Future increments.
            v_max:  Maximum shift per step(m/step,9 m/s).
            a_max:  Maximum velocity change in the adjacent frame(m/step).
        """
        B = dxdy_flat.shape[0]
        dxdy = dxdy_flat.reshape(B, 60, 2)
        norms = dxdy.norm(dim=-1)                              # (B,60)  Size per step
        direction = dxdy / norms.clamp(min=1e-8).unsqueeze(-1)  #  Unit orientation (retention))
        #  Order Projection:t=0  First v_max;t≥1  Put the speed in. [prev-a_max, prev+a_max] and ≤v_max
        new_norms = norms.clone()
        new_norms[:, 0] = norms[:, 0].clamp(max=v_max)
        for t in range(1, 60):
            lo = (new_norms[:, t - 1] - a_max).clamp(min=0.0)
            hi = (new_norms[:, t - 1] + a_max).clamp(max=v_max)
            new_norms[:, t] = torch.min(torch.max(norms[:, t], lo), hi)
        projected = direction * new_norms.unsqueeze(-1)
        return projected.reshape(B, 120)

    def _lowpass_guidance_v6_0(
        self,
        guidance: torch.Tensor,
        cutoff_ratio: float = 0.3,
    ) -> torch.Tensor:
        """[v6.0] FFT temporal low-pass filter on guidance vector ( Six.A).

        Removes high-frequency artefacts from the gradient signal to improve
        temporal smoothness of guidance-induced trajectory changes.

        Args:
            guidance: (B, 240) raw guidance vector (same layout as trajectory).
            cutoff_ratio: fraction of temporal frequency bins to keep (0–1).

        Returns:
            (B, 240) filtered guidance.
        """
        B = guidance.shape[0]
        ego   = guidance[:, :120].reshape(B, 60, 2)
        agent = guidance[:, 120:].reshape(B, 60, 2)
        g_seq = torch.cat([ego, agent], dim=-1)           # (B, 60, 4)

        G = torch.fft.rfft(g_seq, dim=1)                  # (B, 31, 4) complex
        n_freq = G.shape[1]
        cutoff = max(1, int(cutoff_ratio * n_freq))
        G_f = G.clone()
        G_f[:, cutoff:, :] = 0.0
        g_out = torch.fft.irfft(G_f, n=60, dim=1)         # (B, 60, 4)

        ego_f   = g_out[:, :, :2].reshape(B, 120)
        agent_f = g_out[:, :, 2:].reshape(B, 120)
        return torch.cat([ego_f, agent_f], dim=-1)

    def _compute_baseline_svo_v6_0(
        self,
        x0_gt: torch.Tensor,
        ego_history: torch.Tensor,
        agent_history: Optional[torch.Tensor],
        svo_config: SvoTorchConfig,
    ) -> torch.Tensor:
        """[v6.0] Compute per-sample GT baseline SVO for relative target.

        Args:
            x0_gt: (B, 240) baseline trajectory in (dx, dy) space.
            ego_history: (B, T_hist, 5) or (T_hist, 5).
            agent_history: (B, T_hist, 5) or (T_hist, 5), optional.
            svo_config: SvoTorchConfig.

        Returns:
            (B,) SVO angles in degrees (no grad).
        """
        B = x0_gt.shape[0]
        ego_dxdy   = x0_gt[:, :120].detach().reshape(B, 60, 2)
        agent_dxdy = x0_gt[:, 120:].detach().reshape(B, 60, 2)

        svo_degs = []
        for i in range(B):
            hist_i = ego_history[i] if ego_history.dim() == 3 else ego_history
            agent_pos = None
            if agent_history is not None:
                ah_i = (agent_history[i]
                        if agent_history.dim() == 3 else agent_history)
                agent_last = ah_i[-1, :2].to(
                    dtype=x0_gt.dtype, device=x0_gt.device)
                agent_pos = (agent_last.unsqueeze(0)
                             + agent_dxdy[i].cumsum(dim=0))
            svo_degs.append(
                compute_ego_svo_torch(ego_dxdy[i], hist_i, agent_pos, svo_config)
            )
        return torch.stack(svo_degs)                      # (B,) degrees

    def sdedit_with_svo_guidance_v6_0(
        self,
        x_0: torch.Tensor,
        condition: torch.Tensor,
        ego_history: torch.Tensor,
        agent_history: Optional[torch.Tensor] = None,
        k: int = 50,
        svo_guidance_scale: float = 1.0,
        use_relative_target: bool = True,
        relative_delta_deg: float = 15.0,
        svo_target_deg: float = -45.0,
        svo_config: Optional[SvoTorchConfig] = None,
        lambda_kinematic: float = 0.3,
        time_varying_scale: bool = True,
        grad_clip_norm: float = 1.0,
        use_lowpass: bool = True,
        lowpass_cutoff_ratio: float = 0.3,
        use_bezier: bool = False,
        bezier_n_ctrl: int = 10,
        debug: bool = False,
    ) -> torch.Tensor:
        """[v6.0] SDEdit with joint SVO + kinematic DPS guidance.

        Research framing (v6.0):
        Goal — **bounded counterfactual editing near the GT trajectory**, not
        pushing SVO to an extreme absolute value.  The relative target
        (baseline_svo − delta) encodes "slightly more competitive than GT" and
        keeps generated scenarios interpretable and close to the data manifold.

        v6.0 improvements over v5.0:
        (1) Relative SVO target  — target = baseline_svo − relative_delta_deg
            (default δ=15°).  Keeps edits local to the GT; avoids OOD regime.
            Absolute target (use_relative_target=False, svo_target_deg=−45°)
            available for ablation — it exploits prior/guidance tension to
            produce near-misses but is not the primary research narrative.
        (2) Time-varying scale   — eff_scale(t) = scale × (t+1)/k; guidance
            is strongest when trajectory is malleable (high t), weak near t=0.
        (3) Joint loss           — L = L_SVO + lambda_kinematic × L_kinematic
            Kinematic realism term (ego speed + accel limits) is applied
            inside the guidance loop, not only at decode/eval time.
        (4) Gradient norm clip   — hard cap on per-step guidance magnitude.
        (5) FFT low-pass filter  — removes high-frequency gradient artefacts
            so guidance reflects smooth driving-style changes ( Six.A).
        (6) Bezier control-point smoothing — projects ego guidance through
            n_ctrl-DoF smooth-curve space before applying ( Six.B, optional).

        Known gap (next step — interaction realism):
        Current gradient only constrains ego kinematics.  Agent trajectory is
        passive: it does not respond to ego's modified behaviour.  A future
        L_interaction term should penalise physically implausible relative
        motion (e.g. impossible gap-closing, agent teleport) to produce
        genuine two-vehicle game scenarios rather than one-sided ego edits.

        Args:
            x_0: (B, 240) baseline trajectory in (dx, dy) space.
            condition: (B, 256) scene condition vector.
            ego_history: (B, T_hist, 5) or (T_hist, 5) [x,y,hdg,vx,vy].
            agent_history: (B, T_hist, 5) or (T_hist, 5), optional.
            k: SDEdit noise level in [1, num_diffusion_steps−1].
            svo_guidance_scale: physical step size (m/step) for guidance.
            use_relative_target: use baseline_svo − delta as SVO target.
            relative_delta_deg: SVO delta below baseline (degrees).
            svo_target_deg: absolute target (when use_relative_target=False).
            svo_config: SvoTorchConfig, uses defaults if None.
            lambda_kinematic: weight for kinematic realism loss.
            time_varying_scale: apply eff_scale(t) = scale × (t+1)/k.
            grad_clip_norm: maximum L2 norm of guidance per step (m/step).
            use_lowpass: apply FFT temporal low-pass to guidance.
            lowpass_cutoff_ratio: fraction of temporal frequencies to keep.
            use_bezier: project ego guidance through Bezier space ( Six.B).
            bezier_n_ctrl: number of Bezier control points (default 10).

        Returns:
            (B, 240) generated trajectories in (dx, dy) space.
        """
        batch_size = x_0.size(0)
        device     = x_0.device
        k = min(k, self.config.num_diffusion_steps - 1)

        if svo_config is None:
            svo_config = SvoTorchConfig()

        # [v6.0] Per-sample SVO target from GT baseline ──────────────────────
        if use_relative_target:
            with torch.no_grad():
                baseline_svo = self._compute_baseline_svo_v6_0(
                    x_0, ego_history, agent_history, svo_config)
            target_per_sample = (baseline_svo - relative_delta_deg).to(device)
        else:
            target_per_sample = torch.full(
                (batch_size,), svo_target_deg,
                device=device, dtype=x_0.dtype)

        # SDEdit: add partial noise at level k ────────────────────────────────
        eps         = torch.randn_like(x_0)
        alpha_bar_k = self.alpha_bars[k]
        x = alpha_bar_k.sqrt() * x_0 + (1.0 - alpha_bar_k).sqrt() * eps

        # [v6.0] Denoising loop with joint SVO + kinematic guidance ──────────
        _diag_steps: list = []
        for t in reversed(range(k)):
            t_tensor    = torch.full((batch_size,), t, device=device, dtype=torch.long)
            alpha_bar_t = self.alpha_bars[t]

            with torch.no_grad():
                noise_pred = self.denoiser(x, condition, t_tensor)

            if svo_guidance_scale > 0.0:
                x_leaf = x.detach().requires_grad_(True)
                x0_approx = (
                    x_leaf - (1 - alpha_bar_t).sqrt() * noise_pred
                ) / alpha_bar_t.sqrt()
                x0_approx = torch.nan_to_num(
                    x0_approx, nan=0.0, posinf=4.0, neginf=-4.0)

                B_inner = x0_approx.shape[0]
                ego_dxdy     = x0_approx[:, :120].reshape(B_inner, 60, 2)
                agent_dxdy_d = x0_approx[:, 120:].detach().reshape(B_inner, 60, 2)

                # Per-sample SVO with relative target ─────────────────────────
                svo_list = []
                for i in range(B_inner):
                    hist_i = (ego_history[i]
                              if ego_history.dim() == 3 else ego_history)
                    agent_pos = None
                    if agent_history is not None:
                        ah_i = (agent_history[i]
                                if agent_history.dim() == 3 else agent_history)
                        agent_last = ah_i[-1, :2].to(
                            dtype=x0_approx.dtype, device=device)
                        agent_pos = (agent_last.unsqueeze(0)
                                     + agent_dxdy_d[i].cumsum(dim=0))
                    svo_list.append(
                        compute_ego_svo_torch(
                            ego_dxdy[i], hist_i, agent_pos, svo_config))
                svo_batch = torch.stack(svo_list)          # (B,)

                # SVO loss: push below per-sample target ──────────────────────
                svo_loss   = F.relu(svo_batch - target_per_sample).mean()

                # [v6.0] Kinematic realism loss (ego only) ────────────────────
                kin_loss   = self._kinematic_realism_loss_v6_0(x0_approx[:, :120])
                total_loss = svo_loss + lambda_kinematic * kin_loss

                g = torch.autograd.grad(total_loss, x_leaf)[0].detach()

                # [v6.0] FFT low-pass filter ( Six.A) ────────────────────────────
                if use_lowpass:
                    g = self._lowpass_guidance_v6_0(
                        g, cutoff_ratio=lowpass_cutoff_ratio)

                # [v6.0] Bezier control-point smoothing on ego guidance ( Six.B) ──
                if use_bezier:
                    ego_g_smooth = bezier_guidance_v6_0(
                        g[:, :120], n_ctrl=bezier_n_ctrl)
                    g = torch.cat([ego_g_smooth, g[:, 120:]], dim=-1)

                # Normalise to unit direction ──────────────────────────────────
                g_norm = g.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                g_unit = g / g_norm

                # [v6.0] Time-varying scale ───────────────────────────────────
                eff_scale = (svo_guidance_scale * (t + 1) / k
                             if time_varying_scale else svo_guidance_scale)

                guidance = eff_scale * g_unit              # (B, 240)

                # [v6.0] Per-step norm clip ───────────────────────────────────
                gout_norm = guidance.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                guidance  = guidance * (gout_norm.clamp(max=grad_clip_norm)
                                        / gout_norm)

                if debug:
                    _diag_steps.append({
                        "t": t,
                        "svo_mean": svo_batch.mean().item(),
                        "svo_target": target_per_sample.mean().item(),
                        "g_raw_norm": g_norm.mean().item(),
                        "g_clip_norm": gout_norm.mean().item(),
                        "eff_scale": eff_scale,
                        "svo_loss": svo_loss.item(),
                        "kin_loss": kin_loss.item(),
                    })

                x_corrected = x.detach() - guidance
            else:
                x_corrected = x

            # DDPM posterior step ─────────────────────────────────────────────
            x_0_pred = (
                x_corrected - (1 - alpha_bar_t).sqrt() * noise_pred
            ) / alpha_bar_t.sqrt()
            x_0_pred = torch.nan_to_num(
                x_0_pred, nan=0.0, posinf=4.0, neginf=-4.0)

            mean = (self.posterior_mean_coef1[t] * x_0_pred
                    + self.posterior_mean_coef2[t] * x_corrected)

            if t > 0:
                noise = torch.randn_like(x_corrected)
                sigma = self.posterior_variance[t].sqrt()
                x     = mean + sigma * noise
            else:
                x = mean

        x = torch.nan_to_num(x, nan=0.0, posinf=2.0, neginf=-2.0)

        if debug and _diag_steps:
            print(f"\n[v6.0 diag] guidance loop (k={k}, every 5 steps shown)")
            print(f"{'t':>4}  {'svo_mean':>9}  {'target':>7}  {'g_raw':>7}  {'g_clip':>7}  "
                  f"{'eff_sc':>7}  {'L_svo':>7}  {'L_kin':>7}")
            for s in _diag_steps[::5]:
                print(f"{s['t']:>4}  {s['svo_mean']:>9.2f}°  {s['svo_target']:>6.2f}°  "
                      f"{s['g_raw_norm']:>7.4f}  {s['g_clip_norm']:>7.4f}  "
                      f"{s['eff_scale']:>7.4f}  {s['svo_loss']:>7.4f}  {s['kin_loss']:>7.4f}")
            # first vs last step SVO
            s0, sN = _diag_steps[-1], _diag_steps[0]
            print(f"\n[v6.0 diag] SVO drift: t={s0['t']} → t={sN['t']}  "
                  f"{s0['svo_mean']:.2f}° → {sN['svo_mean']:.2f}°  "
                  f"(target {sN['svo_target']:.2f}°)")
            # ego-agent min_dist in generated trajectory
            with torch.no_grad():
                ego_dxdy_out   = x[:, :120].reshape(batch_size, 60, 2)
                agent_dxdy_out = x[:, 120:].reshape(batch_size, 60, 2)
                if ego_history.dim() == 3:
                    ego_start   = ego_history[:, -1, :2].to(device=device, dtype=x.dtype)
                else:
                    ego_start   = ego_history[-1, :2].unsqueeze(0).expand(
                        batch_size, -1).to(device=device, dtype=x.dtype)
                ego_pos = ego_start.unsqueeze(1) + ego_dxdy_out.cumsum(dim=1)
                if agent_history is not None:
                    if agent_history.dim() == 3:
                        agent_start = agent_history[:, -1, :2].to(device=device, dtype=x.dtype)
                    else:
                        agent_start = agent_history[-1, :2].unsqueeze(0).expand(
                            batch_size, -1).to(device=device, dtype=x.dtype)
                    agent_pos  = agent_start.unsqueeze(1) + agent_dxdy_out.cumsum(dim=1)
                    dist       = (ego_pos - agent_pos).norm(dim=-1)   # (B, 60)
                    min_dist   = dist.min(dim=1).values                # (B,)
                    print(f"[v6.0 diag] ego-agent min_dist (generated): "
                          f"mean={min_dist.mean().item():.2f}m  "
                          f"min={min_dist.min().item():.2f}m  "
                          f"max={min_dist.max().item():.2f}m")
                else:
                    print("[v6.0 diag] agent_history=None, skip min_dist")

        return x

    def _compute_baseline_svo_pair_phase2(
        self,
        x0_gt: torch.Tensor,
        ego_history: torch.Tensor,
        agent_history: Optional[torch.Tensor],
        svo_config: SvoTorchConfig,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """[Phase2] GT baseline SVO for BOTH ego and agent (symmetric, no grad).

        ego SVO: ego trajectory is self, agent is fixed neighbour.
        agent SVO: agent trajectory is self, ego is fixed neighbour.
        Reuses compute_ego_svo_torch (which is really a "self-SVO") with the
        two roles swapped — no separate agent-SVO function needed.

        Returns:
            (ego_svo[B], agent_svo[B]) in degrees, detached.
        """
        B = x0_gt.shape[0]
        ego_dxdy   = x0_gt[:, :120].detach().reshape(B, 60, 2)
        agent_dxdy = x0_gt[:, 120:].detach().reshape(B, 60, 2)

        ego_svo_list, agent_svo_list = [], []
        for i in range(B):
            ego_hist_i = ego_history[i] if ego_history.dim() == 3 else ego_history
            ego_last   = ego_hist_i[-1, :2].to(dtype=x0_gt.dtype, device=x0_gt.device)
            ego_pos    = ego_last.unsqueeze(0) + ego_dxdy[i].cumsum(dim=0)   # (60, 2)

            agent_pos = None
            agent_hist_i = None
            if agent_history is not None:
                agent_hist_i = (agent_history[i]
                                if agent_history.dim() == 3 else agent_history)
                agent_last = agent_hist_i[-1, :2].to(
                    dtype=x0_gt.dtype, device=x0_gt.device)
                agent_pos  = agent_last.unsqueeze(0) + agent_dxdy[i].cumsum(dim=0)

            # ego self-SVO (agent neighbour)
            ego_svo_list.append(
                compute_ego_svo_torch(ego_dxdy[i], ego_hist_i, agent_pos, svo_config))
            # agent self-SVO (ego neighbour) — only if agent history available
            if agent_hist_i is not None:
                agent_svo_list.append(
                    compute_ego_svo_torch(agent_dxdy[i], agent_hist_i, ego_pos, svo_config))
            else:
                agent_svo_list.append(ego_dxdy.new_zeros(()))
        return torch.stack(ego_svo_list), torch.stack(agent_svo_list)

    @staticmethod
    def _grad_or_zeros_phase2(
        loss: torch.Tensor,
        leaf: torch.Tensor,
        retain_graph: bool,
    ) -> torch.Tensor:
        """[ Target angle guidance]  Please. d(loss)/d(leaf),loss with leaf  Returns all when unrelated (or without gradient) 0; Result detach.

         Only svo_step>0(SVO  Use the gradient to separate the rest of the items, the default path is not here.
        """
        if not (torch.is_tensor(loss) and loss.requires_grad):
            return torch.zeros_like(leaf).detach()
        grad = torch.autograd.grad(loss, leaf, retain_graph=retain_graph, allow_unused=True)[0]
        if grad is None:
            return torch.zeros_like(leaf).detach()
        return grad.detach()

    def sdedit_with_full_guidance_phase2(
        self,
        x_0: torch.Tensor,
        condition: torch.Tensor,
        ego_history: torch.Tensor,
        agent_history: Optional[torch.Tensor] = None,
        lane_polylines: Optional[torch.Tensor] = None,
        k: int = 50,
        svo_guidance_scale: float = 1.0,
        use_relative_target: bool = True,
        relative_delta_deg: float = 15.0,
        svo_target_deg: float = -45.0,
        svo_config: Optional[SvoTorchConfig] = None,
        svo_weight: float = 1.0,
        svo_timevarying: bool = True,   # True: It’s always changing. SVO( Distance drivers avoid the emergence of a new kind of a new kind of a new kind of a place.);False:  Total
        proximity_weight: float = 0.5,
        proximity_tau: float = 1.0,
        near_miss_target: float = 3.0,
        lane_weight: float = 1.0,
        lane_half_width: Optional[float] = None,   # None →  Use config.road_half_width( Default 3.0m Easier borders)
        lane_constrain_agent: bool = False,        # True → L_lane Concurrent binding agent  On the road. ego,Por S2 Revertible)
        lambda_kinematic: float = 0.3,
        kin_constrain_agent: bool = False,         # True →  Physical authenticity is also bound by it. agent( Default just ego;with lane_constrain_agent  Complement, make agent with ego Equivalent Real)
        time_varying_scale: bool = True,
        grad_clip_norm: float = 1.0,
        use_lowpass: bool = True,
        lowpass_cutoff_ratio: float = 0.3,
        use_bezier: bool = False,
        bezier_n_ctrl: int = 10,
        start_anchor_steps: int = 0,               # >0: Before generating N  Step increment mixed anchor to historical speed, eliminating starting point turn (default level, no move) eval)
        guidance_g_ref: float = 0.0,               # >0: Soft Normalization g/(|g|+g_ref),The binding will reduce the thrust when satisfied→0, Dismissed chattering # Shake(0= Old unit vector behaviour)
        guidance_stop_t: int = 0,                  # >0:t<The last steps of this value are pure noise and no slash. guidance, Let the tails smooth the tracks.(0= Full-time guidance.)
        # ──  Mode 2 (crash orientation) guidance) Switches: Default All False/0 = For now, Paul. S2/eval Revert ──
        collision_mode: bool = False,              # True:proximity  Objective→collision_target( Collision),proximity  Master Drive
        collision_target: float = 0.0,             # collision_mode  Down proximity  Pull to target distance.(0= Contact)
        disable_safety_clamp: bool = False,        # True: Skip g/g_norm  Unitization+clip, Let original gradient press eff_scale  Direct driver offset
        kinematic_projection: bool = False,        # True: Every step of the way. x0_pred It’s... ego/agent Incremental Script projection (replaces security clamps for authenticity))
        magnitude_cap: float = 0.0,                # >0: Maximum extenuating gradient (explosive insurance, much greater than old 1.0,No way to nail it.)
        # ── It’s a fine-tune way.①(b):closing-speed Weighted proximity  Target (Default) 'softmin' =  Old behavior)──
        # 'closing' = soft-min  Closeness (main drive, reservation) softmin  Pool)+ closing  Amendment (silence of close range)/ Spread out.)
        proximity_objective: str = 'softmin',      # 'softmin': Old soft-min  Distance target;'closing':softmin  Close. + closing  Amendments;'danger_score':softmin  Close. + maximize eval outcome_danger((c)  Close)
        closing_horizon: float = 20.0,             # closing A time weight scale for correction(step):w_t=exp(-t_idx/horizon), Early Sector (no distance) gate=No escape loopholes.)
        closing_margin: float = 0.1,               #  Minimum expectations closing  Speed(m/step);closing<margin( Stagnation/I’ll take it.
        closing_weight: float = 20.0,              # closing  Amendment relative soft-min Weights for close items (revision strength))
        closing_eps: float = 0.3,                  # closing  Mode r̂  Normalize the lower limit of distance(m), Contact point is going to explode.
        # ── It’s a fine-tune way.③(c):eval-closed It’s fine. danger_score  Objective('danger_score'  Mode)──
        danger_score_weight: float = 1.0,          # maximize(-outcome_danger)  Item Relative soft-min pull Weights
        danger_dt: float = 0.1,                    # vel=dxdy/danger_dt It’s... dt(with eval DT ♪ Unanimously, make ♪ TTC  Units= sec)
        danger_score_config: Optional["DangerScoreConfigTorch"] = None,  # None→DangerScoreConfigTorch()( Default is with eval numpy  Configure Same)
        # ── It’s a fine-tune way.②: Asymmetrical roles SVO(ego  Radical pursuer / agent  Light reactor)──
        ego_relative_delta_deg: Optional[float] = None,    # None→relative_delta_deg;The bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the bigger the the bigger the bigger the bigger the bigger the bigger the ego  More radical.(target=baseline−delta  More competition.)
        agent_relative_delta_deg: Optional[float] = None,  # None→relative_delta_deg;The smaller. agent - The more passive. joint A priori reactions)
        debug: bool = False,
        # ──  Target angle guidance  Switch: Default =  Current (several) with new parameters debug  After ──
        svo_measure: str = 'timevarying',          # 'timevarying': Old caliber (by svo_timevarying I’m gonna go through the frame by frame./ Sample);'soft_cumulative': Microsoft Plus SVO(Accumulation SVO Softener version of the definition)
        svo_soft_cfg: Optional[dict] = None,       #  Soft Add Parameters;None → default_svo_soft_cfg() = dict(dth=3, ath=2, sc=1.6, acc_smooth=5, seam_skip=4); Only the given key is overridden when given
        svo_loss_mode: str = 'relu',               # 'relu': Old Unidirectional relu(α−target).mean();'two_sided': Only the last frame. α(T),smooth_l1(beta=1°)  Two-way to target.
        svo_step: float = 0.0,                     # >0:SVO Severed Gradients from the rest of the items,lowpass  Then it’s unitized by sample,×svo_step×eff_scale  supersume(0 =  Old「A total gradient」 Path)
        agent_svo_target_deg: Optional[float] = None,  #  Only use_relative_target=False  Effective on time;None → agent with ego  Common svo_target_deg
    ) -> torch.Tensor:
        """[Phase2] SDEdit with full three-term DPS guidance.

        Extends the v6.0 SVO+kinematic guidance with three additions, for
        DIRECTION-ONLY verification on an old v5.0 checkpoint (not paper data):

        (1) Symmetric SVO — both ego AND agent are pushed toward a competitive
            (relative) SVO target.  Unlike v6.0 the agent trajectory is NOT
            detached, so gradient flows into the agent half (240D) too,
            producing a genuine two-vehicle game rather than a one-sided ego
            edit.  agent SVO reuses compute_ego_svo_torch with roles swapped.
        (2) Soft-min proximity — differentiable LogSumEx soft-min over time of
            ego-agent distance, pulled toward the near-miss band (~3m).
            Smoother gradient than hard-min argmax.
        (3) L_lane — lane deviation penalty (lane_deviation_score_torch) keeps
            the ego trajectory on-road.  min-over-segments makes lane-change
            free (penalises only when off ALL nearby lanes).

        Args mirror sdedit_with_svo_guidance_v6_0 plus:
            lane_polylines: (B, L, 4) padded ego-centric lane segments
                [x0,y0,x1,y1]; required for L_lane (else lane term skipped).
            svo_weight / proximity_weight / lane_weight: term weights.
            proximity_tau: LogSumExp temperature (smaller -> closer to hard-min).
            near_miss_target: target soft-min distance (m); proximity pulls
                ego-agent together when farther than this.
            lane_half_width: lane half-width threshold (m).

         Target angle guidance  Parameters (default value) =  Current as , no change):
            svo_measure: 'soft_cumulative'  Time SVO The measure should read compute_svo_soft_cumulative_torch
                (ego  Initial volume takes historical real-time hard count,agent  Initial 0;We’re all going to have to rely on our own speed.),
                 At this point, svo_timevarying / svo_config Not involved SVO  Item;use_relative_target=True  Time
                The baseline is also in the same soft-cum-cum-function x_0  Upper (Framework by Frame) (B,T),no_grad)And then... delta.
            svo_soft_cfg:  Soft Add Parameters(dth/ath/sc/acc_smooth/seam_skip),None  Take Default.
            svo_loss_mode: 'two_sided'  Time SVO loss = smooth_l1(α(T), target(T), beta=1°) It’s... batch  Mean,
                ego with agent( If yes) plus one at a time;'relu'  Continue relu(α−target).mean().
            svo_step: >0  Time SVO  Gradient g_svo = d(svo_weight·svo_loss)/dx  Separate request, the remaining gradient follows the same path
                (lowpass / bezier / The logic of the clamp branch is the same.);g_svo Do the same. lowpass((if available)
                ( Sample < 1e-8  Sample set 0), Multiply. svo_step·eff_scale  supersing guidance.
            agent_svo_target_deg:  Under Absolute Target Mode agent  Target angle;None  Time and ego  Same.

        Returns:
            (B, 240) generated trajectories in (dx, dy) space.

        Note (known limitation): svo_torch lateral terms are algebraically
        ~zero-gradient (heading from atan2(dy,dx)); dominant SVO gradient comes
        from longitudinal accel and social force.  This affects ego and agent
        SVO equally — verification checks DIRECTION, not magnitude.
        """
        batch_size = x_0.size(0)
        device     = x_0.device
        k = min(k, self.config.num_diffusion_steps - 1)

        #  Mode two: under collision mode proximity  Pull in.(collision_target, Default 0),Be the main driver.
        if collision_mode:
            near_miss_target = collision_target

        if svo_config is None:
            svo_config = SvoTorchConfig()
        #  Target angle guidance: New Switch Verify +  Soft-plus parameter resolution (spurified) Python,Do not include any block calculation when default)
        if svo_measure not in ('timevarying', 'soft_cumulative'):
            raise ValueError(f"svo_measure  shall be 'timevarying'  or 'soft_cumulative', Got it. {svo_measure!r}")
        if svo_loss_mode not in ('relu', 'two_sided'):
            raise ValueError(f"svo_loss_mode  shall be 'relu'  or 'two_sided', Got it. {svo_loss_mode!r}")
        _use_soft_svo = svo_measure == 'soft_cumulative'
        _soft_cfg = default_svo_soft_cfg()
        if svo_soft_cfg is not None:
            _soft_cfg.update(svo_soft_cfg)
        #  Mode 2(c): Parsing danger_score  Configure (Default and eval numpy DangerScoreConfig  Levels are consistent →  Close eval)
        _danger_cfg = danger_score_config if danger_score_config is not None else DangerScoreConfigTorch()
        if lane_half_width is None:
            lane_half_width = self.config.road_half_width   # Easier borders,config  Setable

        # [Phase2] Per-sample relative SVO targets for BOTH ego and agent ──────
        if use_relative_target:
            if _use_soft_svo:
                #  Target angle guidance: Baseline and guidance  Same caliber -- soft add-on function in x_0 The top of the line. α (B,T)(no_grad),And then... delta
                with torch.no_grad():
                    base_ego_svo = compute_svo_soft_cumulative_torch(
                        x_0[:, :120].detach().reshape(batch_size, 60, 2), ego_history, _soft_cfg)
                    if agent_history is not None:
                        base_agent_svo = compute_svo_soft_cumulative_torch(
                            x_0[:, 120:].detach().reshape(batch_size, 60, 2), None, _soft_cfg)
                    else:
                        base_agent_svo = torch.zeros_like(base_ego_svo)
            else:
                with torch.no_grad():
                    base_ego_svo, base_agent_svo = self._compute_baseline_svo_pair_phase2(
                        x_0, ego_history, agent_history, svo_config)
            #  Asymmetrical roles (excise)②):ego/agent  Each. delta,None  Time to come back to unification relative_delta_deg( Backward compatibility)
            _ego_delta   = (relative_delta_deg if ego_relative_delta_deg is None
                            else ego_relative_delta_deg)
            _agent_delta = (relative_delta_deg if agent_relative_delta_deg is None
                            else agent_relative_delta_deg)
            ego_target   = (base_ego_svo   - _ego_delta).to(device)
            agent_target = (base_agent_svo - _agent_delta).to(device)
        else:
            ego_target   = torch.full((batch_size,), svo_target_deg,
                                      device=device, dtype=x_0.dtype)
            if agent_svo_target_deg is None:
                agent_target = ego_target.clone()
            else:
                #  Target angle guidance:agent  Single absolute target angle
                agent_target = torch.full((batch_size,), agent_svo_target_deg,
                                          device=device, dtype=x_0.dtype)

        # Batched last positions (for ego/agent absolute position reconstruction)
        if ego_history.dim() == 3:
            ego_last_xy = ego_history[:, -1, :2].to(device=device, dtype=x_0.dtype)
        else:
            ego_last_xy = ego_history[-1, :2].unsqueeze(0).expand(
                batch_size, -1).to(device=device, dtype=x_0.dtype)
        agent_last_xy = None
        if agent_history is not None:
            if agent_history.dim() == 3:
                agent_last_xy = agent_history[:, -1, :2].to(device=device, dtype=x_0.dtype)
            else:
                agent_last_xy = agent_history[-1, :2].unsqueeze(0).expand(
                    batch_size, -1).to(device=device, dtype=x_0.dtype)

        # SDEdit: add partial noise at level k ────────────────────────────────
        eps         = torch.randn_like(x_0)
        alpha_bar_k = self.alpha_bars[k]
        x = alpha_bar_k.sqrt() * x_0 + (1.0 - alpha_bar_k).sqrt() * eps

        _diag_steps: list = []
        for t in reversed(range(k)):
            t_tensor    = torch.full((batch_size,), t, device=device, dtype=torch.long)
            alpha_bar_t = self.alpha_bars[t]

            with torch.no_grad():
                noise_pred = self.denoiser(x, condition, t_tensor)

            # The last part is pure noise.(t<guidance_stop_t): Endpoints only let denoiser  Stay low and don’t do anything. guidance,Smash the saloons.
            if svo_guidance_scale > 0.0 and t >= guidance_stop_t:
                x_leaf = x.detach().requires_grad_(True)
                x0_approx = (
                    x_leaf - (1 - alpha_bar_t).sqrt() * noise_pred
                ) / alpha_bar_t.sqrt()
                x0_approx = torch.nan_to_num(
                    x0_approx, nan=0.0, posinf=4.0, neginf=4.0 * -1)

                B_inner    = x0_approx.shape[0]
                ego_dxdy   = x0_approx[:, :120].reshape(B_inner, 60, 2)   # grad
                agent_dxdy = x0_approx[:, 120:].reshape(B_inner, 60, 2)   # grad (NOT detached)

                # Absolute positions (both retain grad) ───────────────────────
                ego_pos = ego_last_xy.unsqueeze(1) + ego_dxdy.cumsum(dim=1)   # (B,60,2)
                agent_pos = None
                if agent_last_xy is not None:
                    agent_pos = agent_last_xy.unsqueeze(1) + agent_dxdy.cumsum(dim=1)

                # (1) Symmetric SVO( Time change: fixed radical target +  Every moment. social force  Avoidance)─
                # target It’s a fixed radical deviation.(baseline−delta)=  Initial Radical Commitment;
                #  Time change SVO  Lee. social force  Auto-upplugs at close range SVO((And) the (received) target  Pull a saw.,
                #  Net effect" Far radical, near-concession." By ego-agent No hard-on-backs to distance decisions.
                if _use_soft_svo:
                    #  Target angle guidance: Soft add SVO (B,T).ego  Initial amount from historical hard count,agent  Initial 0;
                    # We’re all relying on our own speed. We don’t need each other’s position. → ego/agent  There’s no exchange. SVO  Gradient (with old caliber) detach The other side is in the same position.).
                    ego_svo_batch = compute_svo_soft_cumulative_torch(ego_dxdy, ego_history, _soft_cfg)
                    agent_svo_batch = (compute_svo_soft_cumulative_torch(agent_dxdy, None, _soft_cfg)
                                       if agent_history is not None else None)
                else:
                    _svo_fn = (compute_ego_svo_torch_timevarying if svo_timevarying
                               else compute_ego_svo_torch)
                    ego_svo_list, agent_svo_list = [], []
                    for i in range(B_inner):
                        ego_hist_i = (ego_history[i]
                                      if ego_history.dim() == 3 else ego_history)
                        a_pos_i = (agent_pos[i].detach() if agent_pos is not None else None)
                        ego_svo_list.append(_svo_fn(ego_dxdy[i], ego_hist_i, a_pos_i, svo_config))
                        if agent_history is not None:
                            agent_hist_i = (agent_history[i]
                                            if agent_history.dim() == 3 else agent_history)
                            agent_svo_list.append(
                                _svo_fn(agent_dxdy[i], agent_hist_i, ego_pos[i].detach(), svo_config))
                    ego_svo_batch = torch.stack(ego_svo_list)            # (B,) or (B,T)
                    agent_svo_batch = torch.stack(agent_svo_list) if agent_svo_list else None
                agent_svo_mean = float('nan')
                if svo_loss_mode == 'two_sided':
                    #  Target angle guidance: Only the last frame. α(T),smooth_l1(beta=1°)  Two-way to target.;ego with agent  One by one.(batch  Add
                    _ego_T = ego_svo_batch[:, -1] if ego_svo_batch.dim() == 2 else ego_svo_batch
                    _ego_tgt_T = ego_target[:, -1] if ego_target.dim() == 2 else ego_target
                    svo_loss = F.smooth_l1_loss(_ego_T, _ego_tgt_T, reduction='mean', beta=1.0)
                    if agent_svo_batch is not None:
                        _agent_T = (agent_svo_batch[:, -1] if agent_svo_batch.dim() == 2
                                    else agent_svo_batch)
                        _agent_tgt_T = agent_target[:, -1] if agent_target.dim() == 2 else agent_target
                        svo_loss = svo_loss + F.smooth_l1_loss(
                            _agent_T, _agent_tgt_T, reduction='mean', beta=1.0)
                        agent_svo_mean = agent_svo_batch.mean().item()
                else:
                    #  Old Unidirectional relu(target Yes (B,)  Time-to-time broadcast to frame-to-sequence; soft and cumulative relative target is itself (B,T), Directly frame-to-frame)
                    _ego_tgt = (ego_target.unsqueeze(1)
                                if ego_svo_batch.dim() == 2 and ego_target.dim() == 1 else ego_target)
                    svo_loss = F.relu(ego_svo_batch - _ego_tgt).mean()
                    if agent_svo_batch is not None:
                        _agent_tgt = (agent_target.unsqueeze(1)
                                      if agent_svo_batch.dim() == 2 and agent_target.dim() == 1
                                      else agent_target)
                        svo_loss = svo_loss + F.relu(agent_svo_batch - _agent_tgt).mean()
                        agent_svo_mean = agent_svo_batch.mean().item()

                # (2) Proximity / closing-speed objective ─────────────────────
                proximity_loss = x0_approx.new_zeros(())
                soft_min_mean  = float('nan')
                closing_mean   = float('nan')
                future_danger_mean = float('nan')
                if agent_pos is not None and proximity_weight > 0.0:
                    dist = (ego_pos - agent_pos).norm(dim=-1).clamp(min=1e-4)  # (B,60)
                    # soft-min over time = -tau * logsumexp(-dist/tau)(It’s always done.)
                    soft_min = -proximity_tau * torch.logsumexp(
                        -dist / proximity_tau, dim=1)                          # (B,)
                    soft_min_mean  = soft_min.mean().item()

                    if proximity_objective == 'closing':
                        # It’s a fine-tune way.①(b):soft-min  Closeness (main drive, reservation) softmin The power of the congregate.,
                        #  Name near_miss_target=0  Pull in.)+ closing  Time-weighted amendments (pull-to-real-receiving campaign)).
                        # closing[t] = -(r̂·v_rel),r=agent−ego,v_rel=agent_vel−ego_vel( Increase per Step dxdy);
                        # >0=It’s getting closer., <0=In the distance. Fix. =  Penalty"The early part is not close.":w_t=exp(−t_idx/horizon)(The early part is strong, the late part is loose.),
                        # closing<margin( Stop the crowding. closing≈0 /  Spread out. closing<0)I’m fine. I’m gonna keep moving on with the other side.;
                        #  Fixed time weights instead of distance gate—— Distance gate  Will be." Run away.→Zero."No time-weight gap in the drill.;
                        #  Nightweight=No punishment for the recent separation, Paul. near-miss  Form.
                        r       = agent_pos - ego_pos                          # (B,60,2) ego→agent
                        r_hat   = r / dist.unsqueeze(-1).clamp(min=closing_eps)
                        v_rel   = agent_dxdy - ego_dxdy                        # (B,60,2)  Increase per Step= Speed·dt
                        closing = -(r_hat * v_rel).sum(dim=-1)                # (B,60) >0  Close
                        t_idx   = torch.arange(closing.shape[1], device=closing.device,
                                               dtype=closing.dtype)
                        w_t     = torch.exp(-t_idx / closing_horizon)         # (60,)  Early stages strong (fixed, no escape))
                        closing_pen = (w_t * F.relu(closing_margin - closing)).mean()
                        pull = F.relu(soft_min - near_miss_target).mean()
                        proximity_loss = pull + closing_weight * closing_pen
                        closing_mean   = closing.mean().item()
                    elif proximity_objective == 'danger_score':
                        # It’s a fine-tune way.③(c):soft-min  Close. reach, Pull the distance in. 5m - Yeah.)
                        # + maximize eval ♪ The tiny ♪ outcome_danger(train/eval  Full closure.).
                        # outcome_danger = compute_single_trajectory_danger_torch(future)['total_score']
                        # = ttc_score + distance_score( Peak 3m  Tents) + velocity_score(closing gated dist<5m).
                        # vel=dxdy/danger_dt → m/s(TTC  Units= Seconds, close. eval); State Construct (B,60,4)=[x,y,vx,vy].
                        ego_vel   = ego_dxdy  / danger_dt                     # (B,60,2)
                        agent_vel = agent_dxdy / danger_dt
                        ego_traj   = torch.cat([ego_pos,   ego_vel],   dim=-1)  # (B,60,4)
                        agent_traj = torch.cat([agent_pos, agent_vel], dim=-1)
                        fut = compute_single_trajectory_danger_torch(
                            ego_traj, agent_traj, _danger_cfg, traj_type="future")
                        future_danger = fut['total_score']                   # (B,) = eval outcome_danger
                        pull = F.relu(soft_min - near_miss_target).mean()    #  Faraway. reach(near_miss_target=3)
                        proximity_loss = pull + danger_score_weight * (-future_danger).mean()
                        future_danger_mean = future_danger.mean().item()
                    else:
                        #  Old soft-min  Distance target (default, backward compatibility) S2/eval)
                        proximity_loss = F.relu(soft_min - near_miss_target).mean()

                # (3) L_lane (ego on-road; Optional simultaneous bounds agent) ─────────────────
                lane_loss = x0_approx.new_zeros(())
                if lane_polylines is not None and lane_weight > 0.0:
                    _lane_t = lane_polylines.to(device=device, dtype=x0_approx.dtype)
                    lane_loss = lane_deviation_score_torch(
                        ego_pos, _lane_t, lane_half_width).mean()
                    # benchmark  Use: Both agent  Pull back on the road (default only) ego;agent_pos - Yeah. grad)
                    if lane_constrain_agent and agent_pos is not None:
                        lane_loss = lane_loss + lane_deviation_score_torch(
                            agent_pos, _lane_t, lane_half_width).mean()

                # Kinematic realism( Default only ego;kin_constrain_agent And then you’re bound. agent, Make them real.)
                kin_loss = self._kinematic_realism_loss_v6_0(x0_approx[:, :120])
                if kin_constrain_agent and agent_pos is not None:
                    kin_loss = kin_loss + self._kinematic_realism_loss_v6_0(x0_approx[:, 120:])

                g_svo = None
                if svo_step > 0.0:
                    #  Target angle guidance:SVO  Gradients separated from the rest of the items to be applied - remaining gradients g  Take the original path below.),
                    # SVO  Gradient g_svo  Alone in the back. lowpass + We’re not getting any more. danger The whole gradient is cut off and flooded..
                    rest_loss = (proximity_weight * proximity_loss
                                 + lane_weight      * lane_loss
                                 + lambda_kinematic * kin_loss)
                    g = self._grad_or_zeros_phase2(rest_loss, x_leaf, retain_graph=True)
                    g_svo = self._grad_or_zeros_phase2(svo_weight * svo_loss, x_leaf, retain_graph=False)
                else:
                    total_loss = (svo_weight       * svo_loss
                                  + proximity_weight * proximity_loss
                                  + lane_weight      * lane_loss
                                  + lambda_kinematic * kin_loss)

                    g = torch.autograd.grad(total_loss, x_leaf)[0].detach()

                if use_lowpass:
                    g = self._lowpass_guidance_v6_0(g, cutoff_ratio=lowpass_cutoff_ratio)
                if use_bezier:
                    ego_g_smooth = bezier_guidance_v6_0(g[:, :120], n_ctrl=bezier_n_ctrl)
                    g = torch.cat([ego_g_smooth, g[:, 120:]], dim=-1)

                g_norm = g.norm(dim=-1, keepdim=True).clamp(min=1e-8)  #  Original gradient range(debug/It’s always done.)
                eff_scale = (svo_guidance_scale * (t + 1) / k
                             if time_varying_scale else svo_guidance_scale)
                if disable_safety_clamp:
                    #  Mode two: go to the safety trap - original(lowpass  later) & Gradient eff_scale  Driver Shift,
                    # Incorporated, no. clip To a fixed little step, the collision gradient really pulls two cars together..
                    #  Reality Changed kinematic_projection  Hard projector doorkeeper (see below));magnitude_cap  Only for blast insurance..
                    g_use = g
                    if magnitude_cap > 0.0:
                        g_use = g_use * (g_norm.clamp(max=magnitude_cap) / g_norm)
                    guidance = eff_scale * g_use
                else:
                    #  Old behaviour (decision tree) B  caliber, fully re-compatible: Unitization direction + clip  Present. grad_clip_norm.
                    #  Soft Normalization (Combating) chattering  Main causes A):g_ref>0  Time,|g|>>g_ref≈ Unit orientation (stability)),
                    # |g|<<g_ref() Push when bound to meet→0, Remove the equivalent of a unit vector near the best.;
                    # g_ref=0 Degraded to old unit vector behaviour (fully backward compatible without prejudice to existing) eval Revert).
                    if guidance_g_ref > 0.0:
                        g_dir = g / (g_norm + guidance_g_ref)
                    else:
                        g_dir = g / g_norm
                    guidance = eff_scale * g_dir
                    gout_norm = guidance.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    guidance  = guidance * (gout_norm.clamp(max=grad_clip_norm) / gout_norm)

                g_svo_norm_mean = float('nan')
                if g_svo is not None:
                    #  Target angle guidance:SVO  Push. = The same. lowpass( If it’s open,)→  Unitation by sample (model)<1e-8  Sample set 0)→ ×svo_step×eff_scale,
                    #  supersede「The rest of the items are cut off by the original path./ Scale」 After that. guidance Go, go, go!
                    if use_lowpass:
                        g_svo = self._lowpass_guidance_v6_0(g_svo, cutoff_ratio=lowpass_cutoff_ratio)
                    _svo_gn = g_svo.norm(dim=-1, keepdim=True)
                    g_svo_dir = torch.where(_svo_gn < 1e-8, torch.zeros_like(g_svo),
                                            g_svo / _svo_gn.clamp(min=1e-8))
                    guidance = guidance + (eff_scale * svo_step) * g_svo_dir
                    if debug:
                        g_svo_norm_mean = _svo_gn.mean().item()

                if debug:
                    #  Target angle guidance  Diagnosis: soft and end frame α(T)  Mean (only) soft_cumulative It’s worth it. The rest is worth it. nan)
                    _soft_ego_T = (ego_svo_batch[:, -1].mean().item() if _use_soft_svo else float('nan'))
                    _soft_agent_T = (agent_svo_batch[:, -1].mean().item()
                                     if (_use_soft_svo and agent_svo_batch is not None) else float('nan'))
                    _diag_steps.append({
                        "t": t,
                        "ego_svo": ego_svo_batch.mean().item(),
                        "agent_svo": agent_svo_mean,
                        "soft_min": soft_min_mean,
                        "closing": closing_mean,
                        "fut_danger": future_danger_mean,
                        "L_svo": svo_loss.item(),
                        "L_prox": float(proximity_loss),
                        "L_lane": float(lane_loss),
                        "L_kin": kin_loss.item(),
                        "eff_scale": eff_scale,
                        #  Evidence of the anti-earthquake mechanism:g_norm= range of original gradients (when bound to meet→ Small),
                        # guid_norm=clip The push that actually took place after that..g_ref>0  Time guid_norm - It should be. g_norm  Down
                        #  Faster decay (soft-substance integration effective));g_ref=0  Time guid_norm≈eff_scale( Unit vectors do not follow loss  Decline).
                        "g_norm": g_norm.mean().item(),
                        "guid_norm": guidance.norm(dim=-1).mean().item(),
                        #  Target angle guidance: Soft plus frame α(T)(ego/agent  Average) and SVO  Original Gradient Paradigm(svo_step>0  Time,lowpass  Before, before, before, before, before, before, before, before, before, before, before, before, before, before, before, before, before, before, before, before, before, before, before, before, before, before, before, before, before, before, before, before, before, before, before, before, before, before, before, before, after, before, before, before, before, before, before, after, after, before, before, before, before, after, before, before, when, when, before, before, when, when, when, when, when, when, when, when, when, when, when, when you are, you can be, you can be sure, you can be sure, you can be sure, you can be sure, you can be sure, you can be sure, you can be sure, you can be sure you’re right.)
                        "svo_soft_ego_T": _soft_ego_T,
                        "svo_soft_agent_T": _soft_agent_T,
                        "g_svo_norm": g_svo_norm_mean,
                    })

                x_corrected = x.detach() - guidance
            else:
                x_corrected = x

            # DDPM posterior step ─────────────────────────────────────────────
            x_0_pred = (
                x_corrected - (1 - alpha_bar_t).sqrt() * noise_pred
            ) / alpha_bar_t.sqrt()
            x_0_pred = torch.nan_to_num(x_0_pred, nan=0.0, posinf=4.0, neginf=-4.0)

            #  Mode two: gradual dynamic hard projection of clean trajectory estimates——posterior  By the feasible x0_pred  Build,
            #  Keep the whole noise process in a physical realm.(speed≤v_max/accel≤a_max), Instead of security to keep it real..
            if kinematic_projection:
                ego_proj = self._kinematic_project(x_0_pred[:, :120])
                agt_proj = self._kinematic_project(x_0_pred[:, 120:])
                x_0_pred = torch.cat([ego_proj, agt_proj], dim=-1)

            mean = (self.posterior_mean_coef1[t] * x_0_pred
                    + self.posterior_mean_coef2[t] * x_corrected)
            if t > 0:
                noise = torch.randn_like(x_corrected)
                sigma = self.posterior_variance[t].sqrt()
                x     = mean + sigma * noise
            else:
                x = mean

        x = torch.nan_to_num(x, nan=0.0, posinf=2.0, neginf=-2.0)

        #  Start velocity anchor (turning): The denoiser will allow the late-horizon period to be reduced agent  From the beginning. ego  Move!,
        #  Could be reverse. Here, after generation, put** Front start_anchor_steps  Step increment**In「 History End Speed×dt」 Mixed,
        # ramp 0→1(step0  Totally.= History speed, to the very end. N  Step in full.=) (Assumption) C1 ”Standing, turning.”.
        #  Default 0= Off, no matter. eval Revert;benchmark  Use build_benchmark Visible Open.
        if start_anchor_steps > 0:
            B_ = x.shape[0]
            n = min(start_anchor_steps, 60)
            w = torch.linspace(0.0, 1.0, n + 1, device=x.device, dtype=x.dtype)[1:]  # (n,) step0→1/n
            ego_v = (ego_history[..., -1, 3:5] if ego_history.dim() == 3
                     else ego_history[-1, 3:5].unsqueeze(0).expand(B_, 2)).to(x.device, x.dtype)
            ego_t = ego_v * 0.1                                    #  History End Speed×dt(0.1s,10Hz) → Incremental target (B,2)
            x = x.clone()
            ego = x[:, :120].reshape(B_, 60, 2).clone()   # .clone()  Protection B=1  Time view  Overlap of self-entitled memory
            ego[:, :n] = w.view(1, n, 1) * ego[:, :n] + (1 - w).view(1, n, 1) * ego_t.unsqueeze(1)
            x[:, :120] = ego.reshape(B_, 120)
            if agent_history is not None:
                ag_v = (agent_history[..., -1, 3:5] if agent_history.dim() == 3
                        else agent_history[-1, 3:5].unsqueeze(0).expand(B_, 2)).to(x.device, x.dtype)
                ag_t = ag_v * 0.1
                agt = x[:, 120:].reshape(B_, 60, 2).clone()   #  Ibid., protection against B=1  Memory Overlay
                agt[:, :n] = w.view(1, n, 1) * agt[:, :n] + (1 - w).view(1, n, 1) * ag_t.unsqueeze(1)
                x[:, 120:] = agt.reshape(B_, 120)

        if debug and _diag_steps:
            print(f"\n[Phase2 diag] full guidance loop (k={k}, every 5 steps)  "
                  f"[g_ref={guidance_g_ref}, stop_t={guidance_stop_t}, "
                  f"bezier={use_bezier}, tvs={time_varying_scale}]")
            print(f"{'t':>4}  {'ego_svo':>8}  {'agt_svo':>8}  {'soft_min':>8}  {'closing':>8}  {'futDang':>8}  "
                  f"{'L_svo':>7}  {'L_prox':>7}  {'L_lane':>7}  {'L_kin':>7}  "
                  f"{'g_norm':>8}  {'guid_norm':>9}")
            for s in _diag_steps[::5]:
                print(f"{s['t']:>4}  {s['ego_svo']:>7.2f}°  {s['agent_svo']:>7.2f}°  "
                      f"{s['soft_min']:>8.2f}  {s['closing']:>8.3f}  {s['fut_danger']:>8.3f}  "
                      f"{s['L_svo']:>7.4f}  {s['L_prox']:>7.4f}  "
                      f"{s['L_lane']:>7.4f}  {s['L_kin']:>7.4f}  "
                      f"{s['g_norm']:>8.4f}  {s['guid_norm']:>9.4f}")
            s0, sN = _diag_steps[-1], _diag_steps[0]
            print(f"[Phase2 diag] ego SVO drift: {sN['ego_svo']:.2f}° → {s0['ego_svo']:.2f}°  "
                  f"(ego_target≈{ego_target.mean().item():.2f}°)")
            print(f"[Phase2 diag] agent SVO drift: {sN['agent_svo']:.2f}° → {s0['agent_svo']:.2f}°  "
                  f"(agent_target≈{agent_target.mean().item():.2f}°)")
            if _use_soft_svo or svo_step > 0.0:
                _gsn = [d['g_svo_norm'] for d in _diag_steps if d['g_svo_norm'] == d['g_svo_norm']]
                _gsn_mean = sum(_gsn) / len(_gsn) if _gsn else float('nan')
                print(f"[Phase2 diag] target-angle SVO measure={svo_measure} loss={svo_loss_mode} svo_step={svo_step}  "
                      f"soft α(T) ego: {sN['svo_soft_ego_T']:.2f}° → {s0['svo_soft_ego_T']:.2f}°  "
                      f"agent: {sN['svo_soft_agent_T']:.2f}° → {s0['svo_soft_agent_T']:.2f}°  "
                      f"g_svo_norm(mean)={_gsn_mean:.4f}")

        return x

    def generate_with_danger_guidance(
        self,
        condition: torch.Tensor,
        danger_target: torch.Tensor,
        danger_fn: callable,
        num_samples: int = 4,
        select_best: bool = True
    ) -> Tuple[torch.Tensor, Dict]:
        """
        - Yeah.Danger Lead Generation

         Generate multiple candidate tracks, select the best match danger_target It’s....

        Args:
            condition: [batch, 256]  Condition vector
            danger_target: [batch]  Objective danger Value
            danger_fn:  Calculate danger function
            num_samples:  Candidates generated by each condition
            select_best:  Selection of the best candidate

        Returns:
            (best_trajectory, info_dict)
        """
        batch_size = condition.size(0)
        device = condition.device

        #  Generate multiple candidates
        candidates = []
        danger_scores = []

        for _ in range(num_samples):
            traj = self.generate(condition)  # [batch, 120]
            candidates.append(traj)

        # Stack All candidates:[batch, num_samples, 120]
        candidates = torch.stack(candidates, dim=1)

        #  Counts each candidate danger(Yes.danger_fn)
        if danger_fn is not None and select_best:
            #  Simplified processing here. Actual need to restore trajectory and calculate danger
            #  Select Nearest danger_target Candidates
            #  Random selection for the time being
            best_idx = torch.randint(0, num_samples, (batch_size,))
            best_traj = candidates[:, best_idx]  # [batch, 120]
        else:
            best_traj = candidates[:, 0]

        info = {
            'candidates': candidates,
            'num_samples': num_samples,
            'best_idx': best_idx if select_best else None
        }

        return best_traj, info

    def forward(
        self,
        x_0: torch.Tensor,
        condition: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict]:
        """
         Forward transmission during training

        Args:
            x_0: [batch, 120] GT Track increment
            condition: [batch, 256]  Condition vector

        Returns:
            (loss, info_dict)
        """
        batch_size = x_0.size(0)
        device = x_0.device

        #  Random sampling time steps
        t = torch.randint(0, self.config.num_diffusion_steps, (batch_size,), device=device)

        #  Add Noise
        x_t, noise = self.add_noise(x_0, t)

        #  Predicting noise
        noise_pred = self.denoiser(x_t, condition, t)

        #  Calculate loss
        loss = F.mse_loss(noise_pred, noise)

        info = {
            'loss': loss.item(),
            't_mean': t.float().mean().item()
        }

        return loss, info


# ============================================================
#  Simplified version Diffusion(For rapid experiments)
# ============================================================

class SimpleDiffusionGenerator(nn.Module):
    """
     Simplified version Diffusion Generator

     Less noise-steps, simpler networks for quick experiments.
    """

    def __init__(
        self,
        trajectory_dim: int = 120,
        condition_dim: int = 256,
        num_diffusion_steps: int = 50
    ):
        super().__init__()

        self.trajectory_dim = trajectory_dim
        self.condition_dim = condition_dim
        self.num_diffusion_steps = num_diffusion_steps

        #  Simple to the Noise Network
        self.denoiser = nn.Sequential(
            nn.Linear(trajectory_dim + condition_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, trajectory_dim)
        )

        #  Timestep encoding (simplified))
        self.time_embed = nn.Embedding(num_diffusion_steps, condition_dim)

        #  Registration Diffusion Parameters
        betas = torch.linspace(1e-4, 0.02, num_diffusion_steps)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alpha_bars', alpha_bars)

        print("[SimpleDiffusionGenerator] initialised")
        print(f"  - Trajectory dim: {trajectory_dim}")
        print(f"  - Num steps: {num_diffusion_steps}")

    def forward(self, x_0: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """ Pre-training dissemination"""
        batch_size = x_0.size(0)
        device = x_0.device

        #  Random Time Step
        t = torch.randint(0, self.num_diffusion_steps, (batch_size,), device=device)

        #  Add Noise
        alpha_bar = self.alpha_bars[t]
        noise = torch.randn_like(x_0)
        x_t = alpha_bar.sqrt().unsqueeze(-1) * x_0 + \
              (1 - alpha_bar).sqrt().unsqueeze(-1) * noise

        #  Time Dock
        time_emb = self.time_embed(t)  # [batch, condition_dim]

        #  Group Conditions
        combined = condition + time_emb

        #  Predicted noise (simplified: direct prediction)x_0)
        input_feat = torch.cat([x_t, combined], dim=-1)
        x_0_pred = self.denoiser(input_feat)

        # Loss
        loss = F.mse_loss(x_0_pred, x_0)

        return loss

    def generate(self, condition: torch.Tensor) -> torch.Tensor:
        """ Generate a trajectory"""
        batch_size = condition.size(0)
        device = condition.device

        #  Initialise Noise
        x = torch.randn(batch_size, self.trajectory_dim, device=device)

        #  Step by step, noise.
        for t in reversed(range(self.num_diffusion_steps)):
            #  Time Dock
            t_tensor = torch.full((batch_size,), t, device=device, dtype=torch.long)
            time_emb = self.time_embed(t_tensor)

            #  Group Conditions
            combined = condition + time_emb

            #  Projections x_0
            input_feat = torch.cat([x, combined], dim=-1)
            x_0_pred = self.denoiser(input_feat)

            # DDPM Sample
            alpha = self.alphas[t]
            alpha_bar = self.alpha_bars[t]

            if t > 0:
                noise = torch.randn_like(x)
                sigma = self.betas[t].sqrt()
            else:
                noise = 0
                sigma = 0

            #  Simplified sampling:x_{t-1} = alpha.sqrt() * x_0_pred + sigma * noise
            x = alpha.sqrt() * x_0_pred + sigma * noise

        return x


# ============================================================
#  Test Functions
# ============================================================

def test_diffusion():
    """ Test Diffusion Model"""
    print("Testing DangerSceneDiffusion...")

    batch_size = 4
    device = 'cpu'

    #  Create Profile
    config = DiffusionConfig(
        num_diffusion_steps=100,
        condition_dim=256,
        trajectory_dim=120
    )

    #  Create Model
    model = DangerSceneDiffusion(config)

    #  Test training for pre-dispersion
    print("\nTesting training forward pass...")
    x_0 = torch.randn(batch_size, 120, device=device)
    condition = torch.randn(batch_size, 256, device=device)

    loss, info = model(x_0, condition)
    print(f"  Loss: {loss.item():.4f}")
    print(f"  Mean t: {info['t_mean']:.1f}")

    #  Test Generation
    print("\nTesting generation...")
    generated = model.generate(condition)
    print(f"  Generated shape: {generated.shape}")
    print(f"  Generated mean: {generated.mean().item():.4f}")
    print(f"  Generated std: {generated.std().item():.4f}")

    #  Test the production of intermediate results in the belt
    print("\nTesting generation with intermediate...")
    generated, intermediate = model.generate(condition, return_intermediate=True)
    print(f"  Intermediate shape: {intermediate.shape}")

    print("\nTesting SimpleDiffusionGenerator...")
    simple_model = SimpleDiffusionGenerator()
    loss = simple_model(x_0, condition)
    print(f"  Simple loss: {loss.item():.4f}")

    generated_simple = simple_model.generate(condition)
    print(f"  Simple generated shape: {generated_simple.shape}")

    print("\nAll tests passed!")


if __name__ == "__main__":
    test_diffusion()
