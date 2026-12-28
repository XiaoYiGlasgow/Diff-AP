"""
Differentiable SVO (Social Value Orientation) estimator in PyTorch.

Mirrors compute_agent_svo() from danger_score.py with sigmoid soft approximations
replacing discrete counting, making the full computation graph differentiable
w.r.t. ego_future_dxdy for DPS-style gradient guidance.

Note on lateral speed: when heading is derived from atan2(dy, dx), the
perpendicular velocity component is identically zero. Lateral avoidance/approach
terms therefore do not contribute gradients in practice; the dominant gradient
sources are acceleration patterns (yield/aggressive) and social proximity force.
"""

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass
class SvoTorchConfig:
    """Mirrors DangerScoreConfig SVO fields."""
    dt: float = 0.1
    sigmoid_scale: float = 5.0          # steepness of soft threshold; higher -> closer to hard

    svo_decel_threshold: float = 3.0    # m/s^2
    svo_accel_threshold: float = 2.0    # m/s^2
    svo_lateral_speed_threshold: float = 0.5   # m/s
    svo_risk_distance_threshold: float = 8.0   # m

    svo_yield_delta_x: float = -0.10
    svo_yield_delta_y: float = +0.15
    svo_aggressive_delta_x: float = +0.15
    svo_aggressive_delta_y: float = -0.10
    svo_avoidance_delta_x: float = -0.08
    svo_avoidance_delta_y: float = +0.12
    svo_approach_delta_x: float = +0.05
    svo_approach_delta_y: float = -0.03
    svo_social_force_delta_y: float = +0.20

    svo_angle_min: float = -45.0
    svo_angle_max: float = 135.0


def compute_ego_svo_torch(
    ego_future_dxdy: torch.Tensor,
    ego_history: torch.Tensor,
    agent_future_pos: Optional[torch.Tensor] = None,
    config: Optional[SvoTorchConfig] = None,
) -> torch.Tensor:
    """Differentiable ego SVO angle estimator (scalar, degrees).

    Args:
        ego_future_dxdy: (T, 2) ego trajectory increments (dx, dy), typically
            requires_grad=True. Corresponds to x_0_pred[:120].reshape(60, 2).
        ego_history: (T_hist, 5) fixed historical trajectory [x, y, heading, vx, vy].
            Not differentiated.
        agent_future_pos: (T, 2) agent absolute positions in ego-centric frame,
            fixed (no grad). Derived from agent dxdy cumsum + agent_history[-1, :2].
            If None, social force and lateral detection are skipped.
        config: SvoTorchConfig, uses defaults if None.

    Returns:
        svo_deg: scalar tensor (degrees), differentiable w.r.t. ego_future_dxdy.
    """
    if config is None:
        config = SvoTorchConfig()

    device = ego_future_dxdy.device
    dtype = ego_future_dxdy.dtype
    T = ego_future_dxdy.shape[0]
    dt = config.dt
    sc = config.sigmoid_scale  # sigmoid steepness

    # ── Step 1: reconstruct ego future speeds ───────────────────────────────
    # speed[t] = ||dxdy[t]|| / dt
    speeds_future = ego_future_dxdy.norm(dim=-1) / dt  # (T,)

    # prepend history last-step speed for accel computation
    last_vx = ego_history[-1, 3].to(dtype=dtype, device=device)
    last_vy = ego_history[-1, 4].to(dtype=dtype, device=device)
    speed_last = (last_vx ** 2 + last_vy ** 2).sqrt()
    all_speeds = torch.cat([speed_last.unsqueeze(0), speeds_future], dim=0)  # (T+1,)
    accel = torch.diff(all_speeds) / dt  # (T,)

    # ── Step 2: longitudinal behaviour (soft yield / aggressive count) ──────
    yield_soft = torch.sigmoid((-accel - config.svo_decel_threshold) * sc).sum()
    aggressive_soft = torch.sigmoid((accel - config.svo_accel_threshold) * sc).sum()

    # ── Step 3: lateral behaviour (avoidance / approach) ───────────────────
    avoidance_soft = ego_future_dxdy.new_zeros(())
    approach_soft = ego_future_dxdy.new_zeros(())

    ego_future_pos: Optional[torch.Tensor] = None  # used also in Step 4

    if agent_future_pos is not None:
        # ego future absolute positions (ego-centric, origin = ego_history[-1, :2])
        ego_last = ego_history[-1, :2].to(dtype=dtype, device=device)
        ego_future_pos = ego_last.unsqueeze(0) + ego_future_dxdy.cumsum(dim=0)  # (T, 2)

        # heading from motion direction (lateral_speed will be ~0 algebraically,
        # but we include the path for correctness if histories provide independent heading)
        eps_norm = 1e-8
        heading = torch.atan2(
            ego_future_dxdy[:, 1],
            ego_future_dxdy[:, 0] + eps_norm,
        )  # (T,)
        vx = ego_future_dxdy[:, 0] / dt
        vy = ego_future_dxdy[:, 1] / dt
        lat_speed = -vx * heading.sin() + vy * heading.cos()  # (T,), ~0 in practice

        # neighbor lateral direction (sign of relative y-position), detached
        rel_pos = agent_future_pos.to(dtype=dtype, device=device) - ego_future_pos  # (T, 2)
        neighbor_lat_dir = rel_pos[:, 1].sign().detach()  # (T,)

        # distance weight: close neighbors weighted more
        dist = rel_pos.norm(dim=-1).clamp(min=0.1)  # (T,)
        dist_weight = torch.sigmoid((config.svo_risk_distance_threshold - dist) * sc)

        # speed above lateral threshold
        speed_weight = torch.sigmoid((lat_speed.abs() - config.svo_lateral_speed_threshold) * sc)

        # avoidance: moving away from neighbor (lat * dir < 0)
        avoidance_soft = (dist_weight * speed_weight
                          * torch.sigmoid(-lat_speed * neighbor_lat_dir * sc)).sum()
        approach_soft = (dist_weight * speed_weight
                         * torch.sigmoid(lat_speed * neighbor_lat_dir * sc)).sum()

    # ── Step 4: social force (proximity-weighted) ───────────────────────────
    social_force_soft = ego_future_dxdy.new_zeros(())

    if agent_future_pos is not None and ego_future_pos is not None:
        agent_pos = agent_future_pos.to(dtype=dtype, device=device)
        dists = (ego_future_pos - agent_pos).norm(dim=-1).clamp(min=0.1)  # (T,)
        avg_dist = dists.mean()
        # smooth relu: force = max(0, risk_dist - avg_dist) / risk_dist
        social_force_soft = F.relu(
            config.svo_risk_distance_threshold - avg_dist
        ) / config.svo_risk_distance_threshold

    # ── Step 5: accumulate SVO weights ─────────────────────────────────────
    x_raw = ego_future_dxdy.new_ones(())   # start at (1, 0) = 0° individualist
    y_raw = ego_future_dxdy.new_zeros(())

    x_raw = x_raw + config.svo_yield_delta_x * yield_soft
    y_raw = y_raw + config.svo_yield_delta_y * yield_soft

    x_raw = x_raw + config.svo_aggressive_delta_x * aggressive_soft
    y_raw = y_raw + config.svo_aggressive_delta_y * aggressive_soft

    x_raw = x_raw + config.svo_avoidance_delta_x * avoidance_soft
    y_raw = y_raw + config.svo_avoidance_delta_y * avoidance_soft

    x_raw = x_raw + config.svo_approach_delta_x * approach_soft
    y_raw = y_raw + config.svo_approach_delta_y * approach_soft

    y_raw = y_raw + config.svo_social_force_delta_y * social_force_soft

    x_raw = x_raw.clamp(min=0.1)  # differentiable min-clamp

    # ── Step 6: normalise to unit circle ───────────────────────────────────
    norm = (x_raw ** 2 + y_raw ** 2).sqrt().clamp(min=1e-8)
    x_unit = x_raw / norm
    y_unit = y_raw / norm

    # ── Step 7: SVO angle in degrees ───────────────────────────────────────
    svo_rad = torch.atan2(y_unit, x_unit)
    svo_deg = svo_rad * (180.0 / math.pi)
    svo_deg = svo_deg.clamp(config.svo_angle_min, config.svo_angle_max)

    return svo_deg


def compute_ego_svo_torch_timevarying(
    ego_future_dxdy: torch.Tensor,
    ego_history: torch.Tensor,
    agent_future_pos: Optional[torch.Tensor] = None,
    config: Optional[SvoTorchConfig] = None,
) -> torch.Tensor:
    """Time-varying ego SVO: per-step SVO angle (T,) in degrees.

    Same formulation as compute_ego_svo_torch, but every behaviour term keeps
    its per-step value (no sum/mean), and social force uses per-step dist[t]
    instead of avg_dist. Returns a (T,) SVO sequence rather than a scalar.

    Enables distance-driven time-varying guidance: when ego-agent distance is
    large, aggressive/longitudinal terms dominate (aggressive approach); when
    distance shrinks below svo_risk_distance_threshold, the per-step social
    force grows and pulls SVO toward yielding — avoidance emerges from distance,
    no hard time-window split needed.

    Args:
        ego_future_dxdy: (T, 2) ego trajectory increments, requires_grad for DPS.
        ego_history: (T_hist, 5) fixed history [x, y, heading, vx, vy].
        agent_future_pos: (T, 2) agent absolute positions (ego-centric), detached.
        config: SvoTorchConfig.

    Returns:
        svo_deg: (T,) per-step SVO angles in degrees, differentiable w.r.t.
            ego_future_dxdy.
    """
    if config is None:
        config = SvoTorchConfig()

    device = ego_future_dxdy.device
    dtype = ego_future_dxdy.dtype
    T = ego_future_dxdy.shape[0]
    dt = config.dt
    sc = config.sigmoid_scale

    # ── Step 1: ego future speeds + accel (T,) ──────────────────────────────
    speeds_future = ego_future_dxdy.norm(dim=-1) / dt
    last_vx = ego_history[-1, 3].to(dtype=dtype, device=device)
    last_vy = ego_history[-1, 4].to(dtype=dtype, device=device)
    speed_last = (last_vx ** 2 + last_vy ** 2).sqrt()
    all_speeds = torch.cat([speed_last.unsqueeze(0), speeds_future], dim=0)
    accel = torch.diff(all_speeds) / dt  # (T,)

    # ── Step 2: per-step longitudinal yield / aggressive (T,) — no sum ──────
    yield_t = torch.sigmoid((-accel - config.svo_decel_threshold) * sc)
    aggressive_t = torch.sigmoid((accel - config.svo_accel_threshold) * sc)

    # ── Step 3 + 4: per-step lateral + social force (T,) ────────────────────
    avoidance_t = ego_future_dxdy.new_zeros(T)
    approach_t = ego_future_dxdy.new_zeros(T)
    social_force_t = ego_future_dxdy.new_zeros(T)

    if agent_future_pos is not None:
        ego_last = ego_history[-1, :2].to(dtype=dtype, device=device)
        ego_future_pos = ego_last.unsqueeze(0) + ego_future_dxdy.cumsum(dim=0)  # (T, 2)
        heading = torch.atan2(ego_future_dxdy[:, 1], ego_future_dxdy[:, 0] + 1e-8)
        vx = ego_future_dxdy[:, 0] / dt
        vy = ego_future_dxdy[:, 1] / dt
        lat_speed = -vx * heading.sin() + vy * heading.cos()  # (T,) ~0 in practice

        rel_pos = agent_future_pos.to(dtype=dtype, device=device) - ego_future_pos  # (T, 2)
        neighbor_lat_dir = rel_pos[:, 1].sign().detach()  # (T,)
        dist = rel_pos.norm(dim=-1).clamp(min=0.1)  # (T,) per-step distance
        dist_weight = torch.sigmoid((config.svo_risk_distance_threshold - dist) * sc)
        speed_weight = torch.sigmoid((lat_speed.abs() - config.svo_lateral_speed_threshold) * sc)
        avoidance_t = dist_weight * speed_weight * torch.sigmoid(-lat_speed * neighbor_lat_dir * sc)
        approach_t = dist_weight * speed_weight * torch.sigmoid(lat_speed * neighbor_lat_dir * sc)

        # per-step social force: dist[t] (NOT avg) — distance-driven avoidance
        social_force_t = F.relu(
            config.svo_risk_distance_threshold - dist
        ) / config.svo_risk_distance_threshold  # (T,)

    # ── Step 5: per-step accumulate SVO weights (T,) ────────────────────────
    x_raw = ego_future_dxdy.new_ones(T)
    y_raw = ego_future_dxdy.new_zeros(T)
    x_raw = x_raw + config.svo_yield_delta_x * yield_t
    y_raw = y_raw + config.svo_yield_delta_y * yield_t
    x_raw = x_raw + config.svo_aggressive_delta_x * aggressive_t
    y_raw = y_raw + config.svo_aggressive_delta_y * aggressive_t
    x_raw = x_raw + config.svo_avoidance_delta_x * avoidance_t
    y_raw = y_raw + config.svo_avoidance_delta_y * avoidance_t
    x_raw = x_raw + config.svo_approach_delta_x * approach_t
    y_raw = y_raw + config.svo_approach_delta_y * approach_t
    y_raw = y_raw + config.svo_social_force_delta_y * social_force_t
    x_raw = x_raw.clamp(min=0.1)

    # ── Step 6-7: per-step SVO angle (T,) ───────────────────────────────────
    norm = (x_raw ** 2 + y_raw ** 2).sqrt().clamp(min=1e-8)
    x_unit = x_raw / norm
    y_unit = y_raw / norm
    svo_rad = torch.atan2(y_unit, x_unit)
    svo_deg = svo_rad * (180.0 / math.pi)
    svo_deg = svo_deg.clamp(config.svo_angle_min, config.svo_angle_max)
    return svo_deg  # (T,)


def compute_ego_svo_batch(
    ego_future_dxdy: torch.Tensor,
    ego_history: torch.Tensor,
    agent_future_pos: Optional[torch.Tensor] = None,
    config: Optional[SvoTorchConfig] = None,
) -> torch.Tensor:
    """Batched wrapper around compute_ego_svo_torch.

    Args:
        ego_future_dxdy: (B, T, 2) or (B, 120) flat; requires_grad for DPS.
        ego_history: (B, T_hist, 5) or (T_hist, 5) broadcast.
        agent_future_pos: (B, T, 2) or (T, 2) broadcast, optional.
        config: SvoTorchConfig.

    Returns:
        svo_deg: (B,) SVO angles in degrees.
    """
    if ego_future_dxdy.dim() == 2 and ego_future_dxdy.shape[-1] != 2:
        # flat (B, 120) → (B, 60, 2)
        B = ego_future_dxdy.shape[0]
        ego_future_dxdy = ego_future_dxdy.reshape(B, -1, 2)

    B = ego_future_dxdy.shape[0]
    results = []
    for i in range(B):
        hist_i = ego_history[i] if ego_history.dim() == 3 else ego_history
        agent_i = (agent_future_pos[i]
                   if agent_future_pos is not None and agent_future_pos.dim() == 3
                   else agent_future_pos)
        results.append(compute_ego_svo_torch(ego_future_dxdy[i], hist_i, agent_i, config))
    return torch.stack(results)  # (B,)


def svo_dps_loss(
    x0_pred: torch.Tensor,
    ego_history: torch.Tensor,
    agent_history: Optional[torch.Tensor] = None,
    target_svo_deg: float = -45.0,
    config: Optional[SvoTorchConfig] = None,
) -> torch.Tensor:
    """Compute DPS guidance loss for SVO-based trajectory guidance.

    Minimising this loss pushes ego SVO toward target_svo_deg (default -45°,
    maximally competitive), guiding the diffusion model toward aggressive behaviour.

    Args:
        x0_pred: (B, 240) predicted clean trajectory; first 120 = ego dx,dy (60 steps),
            last 120 = agent dx,dy (60 steps). Must retain grad graph.
        ego_history: (B, T_hist, 5) or (T_hist, 5).
        agent_history: (B, T_hist, 5) or (T_hist, 5), optional.
        target_svo_deg: desired SVO angle in degrees. Negative = competitive.
        config: SvoTorchConfig.

    Returns:
        loss: scalar, = mean(svo_deg - target_svo_deg) clamped so loss >= 0.
              When ego SVO > target, loss > 0, gradient pushes SVO down.
    """
    if config is None:
        config = SvoTorchConfig()

    B = x0_pred.shape[0]
    ego_dxdy_flat = x0_pred[:, :120]          # (B, 120)
    agent_dxdy_flat = x0_pred[:, 120:]        # (B, 120)

    ego_dxdy = ego_dxdy_flat.reshape(B, 60, 2)    # (B, 60, 2)
    agent_dxdy = agent_dxdy_flat.reshape(B, 60, 2)  # (B, 60, 2)

    # reconstruct agent future absolute positions (fixed, no grad)
    agent_future_pos_list = []
    for i in range(B):
        hist_i = agent_history[i] if (agent_history is not None and agent_history.dim() == 3) \
            else agent_history
        if hist_i is not None:
            agent_last = hist_i[-1, :2].to(dtype=x0_pred.dtype, device=x0_pred.device)
            apos = agent_last.unsqueeze(0) + agent_dxdy[i].detach().cumsum(dim=0)
        else:
            apos = None
        agent_future_pos_list.append(apos)

    svo_degs = []
    for i in range(B):
        hist_i = ego_history[i] if ego_history.dim() == 3 else ego_history
        svo = compute_ego_svo_torch(ego_dxdy[i], hist_i, agent_future_pos_list[i], config)
        svo_degs.append(svo)

    svo_batch = torch.stack(svo_degs)  # (B,)
    # loss = mean distance above target (push SVO down toward target)
    loss = F.relu(svo_batch - target_svo_deg).mean()
    return loss


# ─────────────────────────────────────────────────────────────────────────────
#  Microsoft Plus SVO ——  Time change when cumulative SVO Softener version of the definition.
# numpy  Reference (line by item)):utils/svo_readout.py It’s...
#   alpha_cumulative / smooth_trunc / _events / HIST_REAL_START。
#  With Up compute_ego_svo_torch_timevarying The difference.:
#   - The amount of behavior is cumulative by time.(α(t)  By「 History Initial +  Future 1..t  Frames Plus」No, not by frame.;
#   -  Centered average before acceleration cut window; future 0..seam_skip  Frame Event Settings 0(Suture after-suture);
#   -  Non-horizontal/social force  Subparagraph (This definition only contains vertical concessions)/The two types of robbery.).
#  Only for sdedit_with_full_guidance_phase2(svo_measure='soft_cumulative')  Use with offline readings,
# Do not change any existing functions above.
# ─────────────────────────────────────────────────────────────────────────────

SVO_SOFT_HIST_REAL_START = 20   # _full  Dataset history  Front 20  Frame is zero, only subsequent true segment (same) svo_readout.HIST_REAL_START)


def default_svo_soft_cfg() -> Dict[str, Any]:
    """ Soft add SVO  Default parameter (returns new each time) dict, Caller to change).

     Keys to Select:
        dth        :  Hard threshold for rows (lower) m/s², Speed up. < -dth  Make way for one time. alpha_cumulative  Default 3.0)
        ath        :  Rob (accelerated) hard threshold m/s², Speed up. > ath  One robbery in a row (same as the one in the last line of business) alpha_cumulative  Default 2.0)
        sc         : sigmoid  steepness;larger and closer to hard count(1.6 =  Transitional bandwidth matching the measured acceleration scale)
        acc_smooth :  An average window length slided by acceleration cut before counting (framework, odd);5 = 0.5 s;<=1 =  Unsmoking)
        seam_skip  :  Future 0..seam_skip  Frame Event Set 0(I’m not sure. 0 It’s a frame that’s not meant to be.)
     Optional keys (missive, i.e., values below, with alpha_cumulative  Unanimously.):
        dt=0.1, d_yield=(-0.10, 0.15), d_aggr=(0.15, -0.10), x_floor=0.1,
        hist_real_start=SVO_SOFT_HIST_REAL_START
    """
    return dict(dth=3.0, ath=2.0, sc=1.6, acc_smooth=5, seam_skip=4)


def _resolve_svo_soft_cfg(cfg: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """ Default Parameters +  Caller Overwrite (over only given keys), return new dict."""
    out = default_svo_soft_cfg()
    out.update(dict(dt=0.1, d_yield=(-0.10, 0.15), d_aggr=(0.15, -0.10), x_floor=0.1,
                    hist_real_start=SVO_SOFT_HIST_REAL_START))
    if cfg is not None:
        out.update(dict(cfg))
    return out


def smooth_trunc_torch(a: torch.Tensor, w: int) -> torch.Tensor:
    """ Equals slide average (micro), edge cut windows: average only for the frame actually in existence in the window, with no change in length.

     Item-by-line svo_readout.smooth_trunc:
        np.convolve(a, ones(w), 'same') / np.convolve(ones_like(a), ones(w), 'same')
    w For odd number 'same'  Centre, equal to each side w//2  individual 0  Summation, dividing the actual frame in the window.

    Args:
        a: (..., L) Sequence to smooth (with gradients)).
        w:  Window length (framework));w<=1  Back as it is..

    Returns:
        (..., L)  Smooth Post-Sequence.

    Raises:
        ValueError: w is even('same' Not in the middle, the event is half-framed) or L < w(with numpy The version is consistent.).
    """
    w = int(w)
    if w <= 1:
        return a
    if w % 2 != 1:
        raise ValueError(f'smooth_trunc_torch  Window must be odd, get {w}')
    length = a.shape[-1]
    if length < w:
        raise ValueError(f'Sequence Length {length}  Less than Window {w}')
    lead_shape = a.shape[:-1]
    flat = a.reshape(-1, 1, length)
    kernel = a.new_ones(1, 1, w)
    summed = F.conv1d(flat, kernel, padding=w // 2)                        #  Summation within window (cross-border supplement) 0)
    count = F.conv1d(a.new_ones(1, 1, length), kernel, padding=w // 2)     #  Actual frame numbers in windows
    return (summed / count).reshape(*lead_shape, length)


@torch.no_grad()
def svo_soft_initial_counts(
    hist: torch.Tensor,
    cfg: Optional[Mapping[str, Any]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """ Hard threshold event count for historical real period (initial cumulative) Y0, A0), Without Gradient.

     Item-by-line alpha_cumulative  Historical section:
        sp_h = hypot(hist[HIST_REAL_START:, 3], hist[HIST_REAL_START:, 4])
        acc_h = smooth_trunc(diff(sp_h) / dt, acc_smooth)
        Y0 = sum(acc_h < -dth)，A0 = sum(acc_h > ath)
     Speed and difference. hist  Self dtype  Lower (with) numpy Yeah. float32 The behaviour of the input is consistent) and smooth and count to float64.

    Args:
        hist: (T_hist, 5)  or (B, T_hist, 5)  History [x, y, heading, vx, vy].
        cfg:  Soft-plus parameters (see default_svo_soft_cfg), Only dt/dth/ath/acc_smooth/hist_real_start.

    Returns:
        (Y0, A0): Shape ()  or (B,),float64,with hist  Same device.
    """
    c = _resolve_svo_soft_cfg(cfg)
    h = hist.detach()[..., int(c['hist_real_start']):, :]
    sp = torch.hypot(h[..., 3], h[..., 4])                                 # (..., L_h)
    acc = torch.diff(sp, dim=-1) / float(c['dt'])
    acc = smooth_trunc_torch(acc.to(torch.float64), int(c['acc_smooth']))
    y0 = (acc < -float(c['dth'])).to(torch.float64).sum(dim=-1)
    a0 = (acc > float(c['ath'])).to(torch.float64).sum(dim=-1)
    return y0, a0


def compute_svo_soft_cumulative_torch(
    dxdy: torch.Tensor,
    hist: Optional[torch.Tensor] = None,
    cfg: Optional[Mapping[str, Any]] = None,
) -> torch.Tensor:
    """ Microsoft Plus SVO: Return Frame-by-Framework α(t)(- Apogee) - Yes. dxdy  Mayadable.

     Steps(dt=0.1):
      1) speeds = ||dxdy|| / dt;acc = [0, diff(speeds)/dt];acc[1:]  Centered average of slides in the cutout window (window long) acc_smooth);
      2)  Soft Events yield = sigmoid((−acc − dth)·sc),aggr = sigmoid((acc − ath)·sc),I’m not sure. 0..seam_skip  Frame 0;
      3)  Initial (Y0, A0):hist The number of the given values is measured by the historical hard-lines (without gradients, see svo_soft_initial_counts);
         hist=None  Time 0(agent  Take Initial 0);
      4) Y = Y0 + cumsum(yield)，A = A0 + cumsum(aggr)；
         x = max(1 − 0.10·Y + 0.15·A, 0.1)，y = 0.15·Y − 0.10·A，α = degrees(atan2(y, x))。
    sc → ∞  Time and「alpha_cumulative And then I’ll... yf/af I’m not sure. 0..seam_skip  Frame 0 Recosted after」 Unanimously..
    x  Minimum clamp:with np.maximum  Same value,x<0.1  Local gradient as 0.

    Args:
        dxdy: (T, 2)  or (B, T, 2)  Gradient increment (with gradient)).
        hist: (T_hist, 5)  or (B, T_hist, 5)  History [x, y, heading, vx, vy]((in the absence of guidance) or None( Initial 0).
        cfg:  Soft Add Parameters,None  or default keys to take default_svo_soft_cfg()  Value.

    Returns:
        α(t):(T,)  or (B, T), Unit,dtype/device  Same dxdy.
    """
    c = _resolve_svo_soft_cfg(cfg)
    squeeze = dxdy.dim() == 2
    d = dxdy.unsqueeze(0) if squeeze else dxdy                             # (B, T, 2)
    n_batch, n_t = d.shape[0], d.shape[1]
    dt = float(c['dt'])
    sc = float(c['sc'])

    # 1)  Speed and acceleration; 0  Frames are uncounted for stitches (set) 0),acc[1:]  Break Window Smooth
    speeds = d.norm(dim=-1) / dt                                           # (B, T)
    acc_tail = torch.diff(speeds, dim=-1) / dt                             # (B, T-1)
    acc_tail = smooth_trunc_torch(acc_tail, int(c['acc_smooth']))
    acc = torch.cat([acc_tail.new_zeros(n_batch, 1), acc_tail], dim=-1)   # (B, T)

    # 2)  Soft Events +  Skip No. 0..seam_skip  Frame
    yld = torch.sigmoid((-acc - float(c['dth'])) * sc)
    agg = torch.sigmoid((acc - float(c['ath'])) * sc)
    n_skip = min(max(int(c['seam_skip']), 0) + 1, n_t)
    keep = acc.new_ones(n_t)
    keep[:n_skip] = 0.0
    yld = yld * keep
    agg = agg * keep

    # 3)  Initial cumulative (historical hard count, no gradient))
    if hist is None:
        y0 = acc.new_zeros(n_batch)
        a0 = acc.new_zeros(n_batch)
    else:
        if hist.dim() == 3 and hist.shape[0] != n_batch:
            raise ValueError(f'hist batch {hist.shape[0]} with dxdy batch {n_batch} Inconsistencies')
        y0, a0 = svo_soft_initial_counts(hist, c)
        y0 = y0.to(dtype=acc.dtype, device=acc.device).expand(n_batch)
        a0 = a0.to(dtype=acc.dtype, device=acc.device).expand(n_batch)

    # 4)  Plus →  Angle
    y_cum = y0.unsqueeze(1) + torch.cumsum(yld, dim=-1)                    # (B, T)
    a_cum = a0.unsqueeze(1) + torch.cumsum(agg, dim=-1)
    d_yield, d_aggr = c['d_yield'], c['d_aggr']
    x = 1.0 + float(d_yield[0]) * y_cum + float(d_aggr[0]) * a_cum
    y = float(d_yield[1]) * y_cum + float(d_aggr[1]) * a_cum
    x = x.clamp(min=float(c['x_floor']))
    alpha = torch.rad2deg(torch.atan2(y, x))
    return alpha[0] if squeeze else alpha
