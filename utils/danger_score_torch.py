"""
 Risk scoring module - PyTorch Version

For Diffusion In training.danger loss Calculate.
 Will numpy Converts the core function of the version to PyTorch Block Operations, Support GPU Accelerating and Auto Gradients.

 Core Component:
1. TTC Calculation (vertical and horizontal))
2.  Distance hazard rating
3.  Collision detection
4.  Total risk rating

For training.danger_exceed_loss Calculate.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
from dataclasses import dataclass


# ============================================================
#  Configure Parameters (and numpy Version consistent)
# ============================================================

@dataclass
class DangerScoreConfigTorch:
    """ Hazard Rating Calculation Configuration - PyTorch Version"""

    # TTC Threshold
    ttc_critical: float = 1.0   #  Critical TTC( sec)
    ttc_warning: float = 3.0    #  Warning TTC( sec)
    ttc_max: float = 10.0       # The best consideration.TTC( sec)

    #  Distance threshold
    min_safe_distance: float = 5.0      #  Minimum safe distance (m))
    collision_distance: float = 2.0     #  Range of identified collision (m))
    near_miss_distance: float = 3.0     #  Close range threshold (m))

    #  Vehicle size (for collision detection))
    ego_length: float = 4.5
    ego_width: float = 2.0
    agent_length: float = 4.0
    agent_width: float = 2.0

    # Car lane-related parameters
    lane_width: float = 3.5
    same_lane_threshold: float = 1.75
    adjacent_lane_threshold: float = 5.25
    lane_change_vy_threshold: float = 0.5

    # Weights of different hazardous components
    weight_ttc_longitudinal: float = 1.0
    weight_ttc_lateral: float = 0.8
    weight_ttc_same_lane: float = 1.5
    weight_min_distance: float = 1.5
    weight_collision: float = 10.0
    weight_near_miss: float = 3.0
    weight_relative_velocity: float = 0.5
    weight_acceleration: float = 0.3
    weight_lane_change_conflict: float = 2.0

    #  Physical constraints
    max_acceleration: float = 3.0
    max_deceleration: float = 5.0
    max_lateral_accel: float = 2.0

    # SVO Parameters (simplified, mainly for reasoning))
    svo_angle_min: float = -45.0
    svo_angle_max: float = 135.0
    svo_decel_threshold: float = 3.0
    svo_accel_threshold: float = 2.0
    svo_lateral_speed_threshold: float = 0.5
    svo_risk_distance_threshold: float = 8.0
    weight_svo_agent: float = 0.5
    weight_svo_pair: float = 0.8


def get_default_config() -> DangerScoreConfigTorch:
    """ Get Default Configuration"""
    return DangerScoreConfigTorch()


# ============================================================
# Auxiliary Functions
# ============================================================

def compute_ttc_1d_torch(
    distance: torch.Tensor,
    relative_velocity: torch.Tensor,
    epsilon: float = 1e-6
) -> torch.Tensor:
    """
     Calculate 1-D TTC( Collision Time) - PyTorch Version

    Args:
        distance:  Distance between vehicles (positive value)) [batch]
        relative_velocity:  Relative velocity (negative value means close)) [batch]
        epsilon:  Avoid the small value of zero

    Returns:
        TTC Value (return if no collision occurs)inf)
    """
    # It’s far away. It won’t collide.
    no_collision = relative_velocity >= 0

    #  Overlayed
    already_overlap = distance <= 0

    #  Normal calculations
    ttc = distance / (-relative_velocity + epsilon)

    #  Addressing special situations
    ttc = torch.where(no_collision, torch.tensor(float('inf'), device=ttc.device), ttc)
    ttc = torch.where(already_overlap, torch.tensor(0.0, device=ttc.device), ttc)

    return ttc


def compute_relative_state_torch(
    ego_state: torch.Tensor,
    agent_state: torch.Tensor
) -> Dict[str, torch.Tensor]:
    """
     Calculate ego and agent Relative status of individual time steps - PyTorch Version

    Args:
        ego_state: [batch, 4]  or [batch, 5] - [x, y, heading, vx, vy]
        agent_state: [batch, 4]  or [batch, 5]

    Returns:
        Dictionary with relative status information
    """
    #  Ripping Location
    ego_x = ego_state[:, 0]
    ego_y = ego_state[:, 1]
    agent_x = agent_state[:, 0]
    agent_y = agent_state[:, 1]

    #  Extract speed (processing)4D and 5D Two formats)
    ego_vx = ego_state[:, -2]
    ego_vy = ego_state[:, -1]
    agent_vx = agent_state[:, -2]
    agent_vy = agent_state[:, -1]

    #  Relative position(ego Coordinate System)
    rel_x = agent_x - ego_x   #  Positive value [p] = agent- In front.
    rel_y = agent_y - ego_y   #  Positive value [p] = agent On the left.

    #  Relative speed
    rel_vx = agent_vx - ego_vx
    rel_vy = agent_vy - ego_vy

    #  Distance Count(+eps  When the two cars overlap. sqrt  Gradients to inf)
    longitudinal_dist = torch.abs(rel_x)
    lateral_dist = torch.abs(rel_y)
    euclidean_dist = torch.sqrt(rel_x**2 + rel_y**2 + 1e-8)

    #  Relative rate (target),+eps  Prevent zero vector sqrt  Gradients to inf)
    relative_speed = torch.sqrt(rel_vx**2 + rel_vy**2 + 1e-8)

    return {
        'rel_x': rel_x,
        'rel_y': rel_y,
        'rel_vx': rel_vx,
        'rel_vy': rel_vy,
        'longitudinal_dist': longitudinal_dist,
        'lateral_dist': lateral_dist,
        'euclidean_dist': euclidean_dist,
        'relative_speed': relative_speed
    }


def compute_ttc_at_timestep_torch(
    ego_state: torch.Tensor,
    agent_state: torch.Tensor,
    config: DangerScoreConfigTorch
) -> Dict[str, torch.Tensor]:
    """
     Calculates single time steps TTC Value - PyTorch Version

    Args:
        ego_state: [batch, D] ego Status
        agent_state: [batch, D] agent Status
        config:  Configure Parameters

    Returns:
         Organisation TTC A dictionary of value
    """
    rel_state = compute_relative_state_torch(ego_state, agent_state)

    #  Vertical TTC
    # Agent- In front.:rel_x > 0, If rel_vx < 0(agent♪ Slower ♪
    agent_front = rel_state['rel_x'] > 0
    lon_ttc_front = compute_ttc_1d_torch(
        rel_state['rel_x'],
        rel_state['rel_vx']
    )
    lon_ttc_back = compute_ttc_1d_torch(
        torch.abs(rel_state['rel_x']),
        -rel_state['rel_vx']
    )
    lon_ttc = torch.where(agent_front, lon_ttc_front, lon_ttc_back)

    #  Horizontal TTC
    agent_left = rel_state['rel_y'] > 0
    lat_ttc_left = compute_ttc_1d_torch(
        rel_state['rel_y'],
        rel_state['rel_vy']
    )
    lat_ttc_right = compute_ttc_1d_torch(
        torch.abs(rel_state['rel_y']),
        -rel_state['rel_vy']
    )
    lat_ttc = torch.where(agent_left, lat_ttc_left, lat_ttc_right)

    return {
        'lon_ttc': lon_ttc,
        'lat_ttc': lat_ttc,
        'euclidean_dist': rel_state['euclidean_dist'],
        'relative_speed': rel_state['relative_speed'],
        'rel_state': rel_state
    }


# ============================================================
#  Hazard scoring component - PyTorch Version
# ============================================================

def ttc_danger_score_torch(
    lon_ttc: torch.Tensor,
    lat_ttc: torch.Tensor,
    config: DangerScoreConfigTorch
) -> torch.Tensor:
    """
     Based on TTC Value calculated hazard rating - PyTorch Version

    Args:
        lon_ttc: [batch]  Vertical TTC
        lat_ttc: [batch]  Horizontal TTC
        config:  Configure Parameters

    Returns:
        [batch] TTC Relevant hazard rating
    """
    score = torch.zeros_like(lon_ttc)

    #  Vertical TTC Danger.
    critical_mask_lon = lon_ttc < config.ttc_critical
    warning_mask_lon = (lon_ttc >= config.ttc_critical) & (lon_ttc < config.ttc_warning)
    max_mask_lon = (lon_ttc >= config.ttc_warning) & (lon_ttc < config.ttc_max)

    score = score + torch.where(
        critical_mask_lon,
        config.weight_ttc_longitudinal * (config.ttc_critical - lon_ttc) * 2.0,
        torch.zeros_like(score)
    )
    score = score + torch.where(
        warning_mask_lon,
        config.weight_ttc_longitudinal * (config.ttc_warning - lon_ttc),
        torch.zeros_like(score)
    )
    score = score + torch.where(
        max_mask_lon,
        config.weight_ttc_longitudinal * (config.ttc_max - lon_ttc) * 0.1,
        torch.zeros_like(score)
    )

    #  Horizontal TTC Danger.
    critical_mask_lat = lat_ttc < config.ttc_critical
    warning_mask_lat = (lat_ttc >= config.ttc_critical) & (lat_ttc < config.ttc_warning)
    max_mask_lat = (lat_ttc >= config.ttc_warning) & (lat_ttc < config.ttc_max)

    score = score + torch.where(
        critical_mask_lat,
        config.weight_ttc_lateral * (config.ttc_critical - lat_ttc) * 2.0,
        torch.zeros_like(score)
    )
    score = score + torch.where(
        warning_mask_lat,
        config.weight_ttc_lateral * (config.ttc_warning - lat_ttc),
        torch.zeros_like(score)
    )
    score = score + torch.where(
        max_mask_lat,
        config.weight_ttc_lateral * (config.ttc_max - lat_ttc) * 0.1,
        torch.zeros_like(score)
    )

    return score


def distance_danger_score_torch(
    min_distance: torch.Tensor,
    config: DangerScoreConfigTorch
) -> torch.Tensor:
    """
     Hazard rating based on minimum distance - PyTorch Version(near-miss Paradigm)

     Tent function: peak in near_miss_distance(3m), Collision zone(<=2m) Back 0.
     Design basis:STRIVE near-miss The paradigm, no reward for collisions.,near-miss That’s the training target..

    Args:
        min_distance: [batch]  Minimum distance between vehicles
        config:  Configure Parameters

    Returns:
        [batch]  Hazard rating associated with distance
    """
    near_miss_peak = config.weight_near_miss  # 3.0

    score = torch.zeros_like(min_distance)

    #  Collision zone: return 0(No reward.)
    collision_mask = min_distance <= config.collision_distance

    #  Upside:collision_distance(2m) → near_miss_distance(3m),0 → peak
    near_miss_mask = (min_distance > config.collision_distance) & (min_distance <= config.near_miss_distance)
    near_miss_score = near_miss_peak * (min_distance - config.collision_distance) / \
                      (config.near_miss_distance - config.collision_distance)
    score = torch.where(near_miss_mask, near_miss_score, score)

    #  Fall side:near_miss_distance(3m) → min_safe_distance(5m),peak → 0
    safe_mask = (min_distance > config.near_miss_distance) & (min_distance <= config.min_safe_distance)
    safe_score = near_miss_peak * (config.min_safe_distance - min_distance) / \
                 (config.min_safe_distance - config.near_miss_distance)
    score = torch.where(safe_mask, safe_score, score)

    # collision_mask  Regional score  Already 0,No extra treatment required.
    _ = collision_mask  # Retain visible for subsequent debugging

    return score


def collision_detection_torch(
    ego_traj: torch.Tensor,
    agent_traj: torch.Tensor,
    config: DangerScoreConfigTorch
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
     Test ego and agent The collision between the tracks. - PyTorch Version

    Args:
        ego_traj: [batch, T, D] Ego Trajectory
        agent_traj: [batch, T, D] Agent Trajectory
        config:  Configure Parameters

    Returns:
        (has_collision, min_distance, collision_timestep)
        has_collision: [batch] bool
        min_distance: [batch] float
        collision_timestep: [batch] int
    """
    batch_size = ego_traj.size(0)
    T = ego_traj.size(1)
    device = ego_traj.device

    #  Calculate the distance of all time steps [batch, T]
    ego_x = ego_traj[:, :, 0]
    ego_y = ego_traj[:, :, 1]
    agent_x = agent_traj[:, :, 0]
    agent_y = agent_traj[:, :, 1]

    dist = torch.sqrt((ego_x - agent_x)**2 + (ego_y - agent_y)**2 + 1e-8)

    #  Minimum Distance [batch]
    min_distance = dist.min(dim=1)[0]

    #  Collision threshold
    collision_threshold = (config.ego_length + config.agent_length) / 4 + \
                          (config.ego_width + config.agent_width) / 4

    #  Collision detection [batch, T]
    collision_at_t = dist < collision_threshold

    #  Are there collisions? [batch]
    has_collision = collision_at_t.any(dim=1)

    #  Collision time step [batch]( Timescale of first collision)
    #  Find every one of them.batch First True Location
    collision_timestep = torch.zeros(batch_size, dtype=torch.long, device=device)
    for b in range(batch_size):
        if collision_at_t[b].any():
            collision_timestep[b] = collision_at_t[b].nonzero()[0, 0]
        else:
            collision_timestep[b] = -1  # No collisions.

    return has_collision, min_distance, collision_timestep


def relative_velocity_danger_score_torch(
    ego_traj: torch.Tensor,
    agent_traj: torch.Tensor,
    config: DangerScoreConfigTorch
) -> torch.Tensor:
    """
     Hazard rating based on relative speed - PyTorch Version

    Args:
        ego_traj: [batch, T, D] Ego Trajectory
        agent_traj: [batch, T, D] Agent Trajectory
        config:  Configure Parameters

    Returns:
        [batch]  Risk rating associated with speed
    """
    batch_size = ego_traj.size(0)
    T = ego_traj.size(1)
    device = ego_traj.device

    #  Calculate relative state
    ego_vx = ego_traj[:, :, -2]
    ego_vy = ego_traj[:, :, -1]
    agent_vx = agent_traj[:, :, -2]
    agent_vy = agent_traj[:, :, -1]

    rel_vx = agent_vx - ego_vx
    rel_vy = agent_vy - ego_vy

    ego_x = ego_traj[:, :, 0]
    ego_y = ego_traj[:, :, 1]
    agent_x = agent_traj[:, :, 0]
    agent_y = agent_traj[:, :, 1]
    euclidean_dist = torch.sqrt((ego_x - agent_x)**2 + (ego_y - agent_y)**2 + 1e-8)

    #  Approach speed.(closing speed):The relative speed is in the direction of the two-car connection.
    # dir:  From ego  Point agent , and then the & vector;closing_speed > 0 It means two cars are approaching.
    dir_x = (agent_x - ego_x) / euclidean_dist
    dir_y = (agent_y - ego_y) / euclidean_dist
    closing_speed = -(rel_vx * dir_x + rel_vy * dir_y)   #  Negative.: agent  Close ego  Time is right.
    closing_speed = torch.clamp(closing_speed, min=0.0)   # No points when departing

    #  Close + It’s getting close. It’s dangerous.
    near_mask = euclidean_dist < config.min_safe_distance
    very_near_mask = euclidean_dist < config.near_miss_distance

    speed_score = closing_speed * config.weight_relative_velocity
    speed_score = torch.where(very_near_mask, speed_score * 2.0, speed_score)
    speed_score = torch.where(near_mask, speed_score, torch.zeros_like(speed_score))

    #  Take each one of them.batch Maximum value
    max_score = speed_score.max(dim=1)[0]

    return max_score


# ============================================================
#  Main hazard rating function - PyTorch Version
# ============================================================

def compute_single_trajectory_danger_torch(
    ego_traj: torch.Tensor,
    agent_traj: torch.Tensor,
    config: DangerScoreConfigTorch,
    traj_type: str = "future"
) -> Dict[str, torch.Tensor]:
    """
     Calculate a hazard index for a single segment (historical or future) - PyTorch Version

    Args:
        ego_traj: [batch, T, D] Ego Trajectory
        agent_traj: [batch, T, D] Agent Trajectory
        config:  Hazard Rating Configuration
        traj_type: "history"  or "future"

    Returns:
        The hazard digitized graph for this trajectories
    """
    batch_size = ego_traj.size(0)
    T = ego_traj.size(1)
    device = ego_traj.device

    # TTC Analysis
    #  Calculates the time-steps of each step TTC [batch, T]
    ttc_scores = torch.zeros(batch_size, T, device=device)
    lon_ttc_seq = torch.zeros(batch_size, T, device=device)
    lat_ttc_seq = torch.zeros(batch_size, T, device=device)

    for t in range(T):
        ttc_result = compute_ttc_at_timestep_torch(ego_traj[:, t], agent_traj[:, t], config)
        lon_ttc_seq[:, t] = ttc_result['lon_ttc']
        lat_ttc_seq[:, t] = ttc_result['lat_ttc']
        ttc_scores[:, t] = ttc_danger_score_torch(
            ttc_result['lon_ttc'],
            ttc_result['lat_ttc'],
            config
        )

    #  Average TTC Hazard rating [batch]
    ttc_score = ttc_scores.mean(dim=1)

    #  Min TTC [batch]
    min_lon_ttc = lon_ttc_seq.min(dim=1)[0]
    min_lat_ttc = lat_ttc_seq.min(dim=1)[0]

    #  Collision detection
    has_collision, min_distance, collision_t = collision_detection_torch(ego_traj, agent_traj, config)

    #  Collision Rating [batch]
    collision_score = torch.where(
        has_collision,
        config.weight_collision * 10.0,
        torch.zeros(batch_size, device=device)
    )

    #  close scoring [batch]
    near_miss_score = torch.where(
        (min_distance > config.collision_distance) & (min_distance <= config.near_miss_distance) & ~has_collision,
        config.weight_near_miss * (config.near_miss_distance - min_distance) / \
        (config.near_miss_distance - config.collision_distance),
        torch.zeros(batch_size, device=device)
    )

    #  Distance Rating [batch]
    distance_score = distance_danger_score_torch(min_distance, config)

    #  Speed Rating [batch]
    velocity_score = relative_velocity_danger_score_torch(ego_traj, agent_traj, config)

    #  Calculate Total Score [batch]
    # collision_score / near_miss_score  Keep Returning Only dict For surveillance, not counting. total(distance_score  These two paragraphs are covered)
    total_score = ttc_score + distance_score + velocity_score

    return {
        'traj_type': traj_type,
        'total_score': total_score,
        'ttc_score': ttc_score,
        'distance_score': distance_score,
        'collision_score': collision_score,
        'velocity_score': velocity_score,
        'min_lon_ttc': min_lon_ttc,
        'min_lat_ttc': min_lat_ttc,
        'min_distance': min_distance,
        'has_collision': has_collision,
        'collision_timestep': collision_t
    }


def compute_danger_score_torch(
    ego_history: torch.Tensor,
    ego_future: torch.Tensor,
    agent_history: torch.Tensor,
    agent_future: torch.Tensor,
    config: DangerScoreConfigTorch = None,
    dt: float = 0.1
) -> Dict[str, torch.Tensor]:
    """
     Calculate ego-agent Integrated hazard rating of trajectory - PyTorch Version

    For Diffusion In training.danger loss Calculate.

    Args:
        ego_history: [batch, T_hist, D] Ego Historical Trails
        ego_future: [batch, T_future, D] Ego Future trajectory
        agent_history: [batch, T_hist, D] Agent Historical Trails
        agent_future: [batch, T_future, D] Agent Future trajectory
        config:  Hazard Rating Configuration
        dt:  Length of time (seconds))

    Returns:
        Dictionary contains:
        - inherent_danger:  Risk index for historical trajectory (inherent risk in scenes))[batch]
        - outcome_danger:  Risk index for future trajectory (result risk))[batch]
        - avoidance_quality:  Avoid quality [batch]
        - total_score:  Total risk rating [batch]
    """
    if config is None:
        config = get_default_config()

    # 1.  Hazard index for historical trajectory calculation (inherent risk in scenes))
    inherent_result = compute_single_trajectory_danger_torch(
        ego_history, agent_history, config, traj_type="history"
    )
    inherent_danger = inherent_result['total_score']

    # 2.  Hazard index for calculating future trajectory (outcome risk))
    outcome_result = compute_single_trajectory_danger_torch(
        ego_future, agent_future, config, traj_type="future"
    )
    outcome_danger = outcome_result['total_score']

    # 3.  Calculate the quality of the deviation
    #  Avoid quality = 1 - outcome_danger / inherent_danger( If history is at risk,)
    #  Use clamp Prevent the exclusion of zero
    inherent_safe = inherent_danger > 0
    avoidance_quality = torch.where(
        inherent_safe,
        1.0 - torch.clamp(outcome_danger / (inherent_danger + 1e-6), 0, 1),
        torch.where(
            outcome_danger > 0,
            -outcome_danger,  #  Negative values are a risk.
            torch.ones_like(outcome_danger)  # A risk-free and risk-free future.
        )
    )

    #  Total risk rating
    total_score = inherent_danger + outcome_danger

    return {
        'inherent_danger': inherent_danger,
        'outcome_danger': outcome_danger,
        'avoidance_quality': avoidance_quality,
        'total_score': total_score,
        'inherent_min_distance': inherent_result['min_distance'],
        'outcome_min_distance': outcome_result['min_distance'],
        'outcome_has_collision': outcome_result['has_collision'],
        'outcome_min_ttc': outcome_result['min_lon_ttc']
    }


# ============================================================
# SVO Auxiliary Functions - PyTorch Version
# ============================================================

def svo_angle_to_weights_torch(svo_angle_deg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
     From SVO  Angle the weight of the unit of measure - PyTorch Version

    Args:
        svo_angle_deg: [batch] SVO Angle (degrees))

    Returns:
        (x_weight, y_weight):  weight on a circle
    """
    svo_angle_rad = torch.deg2rad(svo_angle_deg)
    x_weight = torch.cos(svo_angle_rad)
    y_weight = torch.sin(svo_angle_rad)
    return x_weight, y_weight


def compute_svo_reward_torch(
    self_payoff: torch.Tensor,
    other_payoff: torch.Tensor,
    svo_angle_deg: torch.Tensor
) -> torch.Tensor:
    """
     Based on SVO  Angle Calculator reward - PyTorch Version

    Args:
        self_payoff: [batch]  Your own interests.
        other_payoff: [batch] The interests of others
        svo_angle_deg: [batch] SVO Angle (degrees))

    Returns:
        [batch] Weighted reward
    """
    x, y = svo_angle_to_weights_torch(svo_angle_deg)
    reward = x * self_payoff + y * other_payoff
    return reward


# ============================================================
# Diffusion Training-specific functions
# ============================================================

def recover_trajectory_from_increment(
    increments: torch.Tensor,
    last_pos: torch.Tensor,
    last_heading: torch.Tensor,
    last_vx: torch.Tensor,
    last_vy: torch.Tensor,
    dt: float = 0.1
) -> torch.Tensor:
    """
     Restore full trajectory from track increment - For Diffusion Calculating after Output danger

    Args:
        increments: [batch, 120]  Track increment (60 Step × 2 dx, dy)
        last_pos: [batch, 2]  Last stage of history (x, y)
        last_heading: [batch] The final frame of history.heading
        last_vx: [batch] The final frame of history.vx
        last_vy: [batch] The final frame of history.vy
        dt:  Long timescale

    Returns:
        [batch, 60, 5]  Restored trajectory [x, y, heading, vx, vy]
    """
    batch_size = increments.size(0)
    device = increments.device

    # Remodel As [batch, 60, 2]
    dx_dy = increments.view(batch_size, 60, 2)

    #  Initialise Trajectory
    trajectory = torch.zeros(batch_size, 60, 5, device=device)

    #  Position Cumulative
    positions = torch.zeros(batch_size, 60, 2, device=device)
    positions[:, 0] = last_pos + dx_dy[:, 0]  #  Step one.
    for t in range(1, 60):
        positions[:, t] = positions[:, t-1] + dx_dy[:, t]

    trajectory[:, :, 0:2] = positions

    # Heading estimate(t=0  History. heading, Avoid atan2(0,0) The resulting twilight of direction)
    for t in range(60):
        if t > 0:
            delta_x = positions[:, t, 0] - positions[:, t-1, 0]
            delta_y = positions[:, t, 1] - positions[:, t-1, 1]
            trajectory[:, t, 2] = torch.atan2(delta_y, delta_x)
        else:
            # inc[0] may be (0,0) for ego; inherit last_heading to preserve continuity
            trajectory[:, 0, 2] = last_heading

    #  Speed estimate(t=0  History. vx/vy, Avoid dx=(0,0)  Generate speed=0 The fake hair prick.)
    for t in range(60):
        if t > 0:
            vx = (positions[:, t, 0] - positions[:, t-1, 0]) / dt
            vy = (positions[:, t, 1] - positions[:, t-1, 1]) / dt
            trajectory[:, t, 3] = vx
            trajectory[:, t, 4] = vy
        else:
            # Use history velocity at t=0 (inc[0] is always 0 for ego in new pkls)
            trajectory[:, 0, 3] = last_vx
            trajectory[:, 0, 4] = last_vy

    return trajectory


def kinematic_decode_torch(
    kin_params: torch.Tensor,
    v0: torch.Tensor,
    theta0: torch.Tensor,
    last_pos: torch.Tensor,
    dt: float = 0.1,
    max_dv: float = 2.0,
    max_dtheta: float = 0.25,
) -> torch.Tensor:
    """
     Sports decode:(Δv, Δθ)  Parameters → [B, 60, 5]  Trajectory

    Args:
        kin_params:  [B, 120]  Intersect (Δv_0,Δθ_0, Δv_1,Δθ_1, ...)
        v0:          [B]  Initial Speed (m/s)
        theta0:      [B]  Initial turn-off (rad)
        last_pos:    [B, 2]  Initial Position (x, y)
        dt:           Long timescale (s)
        max_dv:       Maximum velocity change (m/s/ Step), Maximum acceleration against max_dv/dt
        max_dtheta:   Maximum trajectories (rad/ Step)
    Returns:
        [B, 60, 5]  Trajectory [x, y, heading, vx, vy]
    """
    B = kin_params.size(0)
    device = kin_params.device
    params = kin_params.view(B, 60, 2)
    delta_v     = params[:, :, 0].clamp(-max_dv,     max_dv)
    delta_theta = params[:, :, 1].clamp(-max_dtheta, max_dtheta)

    speeds   = (v0.unsqueeze(1) + torch.cumsum(delta_v,     dim=1)).clamp(0, 40)
    headings =  theta0.unsqueeze(1) + torch.cumsum(delta_theta, dim=1)

    dx = speeds * torch.cos(headings) * dt
    dy = speeds * torch.sin(headings) * dt
    positions = last_pos.unsqueeze(1) + torch.cumsum(
        torch.stack([dx, dy], dim=-1), dim=1)

    vx = speeds * torch.cos(headings)
    vy = speeds * torch.sin(headings)
    traj = torch.cat([
        positions,
        headings.unsqueeze(-1),
        vx.unsqueeze(-1),
        vy.unsqueeze(-1),
    ], dim=-1)
    return traj


def kinematic_cumulative_decode_torch(
    cum_params: torch.Tensor,
    last_pos: torch.Tensor,
    dt: float = 0.1,
    v_scale: float = 20.0,
    hard_clamp: bool = False,
) -> torch.Tensor:
    """Decode cumulative kinematic (v_norm, θ_abs) parameters → [B, 60, 5] trajectory.

    Inverse of gt_to_cumulative_kinematic_np.  No v0/θ0 needed because each frame
    already stores absolute speed and heading.

    Args:
        cum_params: [B, 120] interleaved (v_norm_0, θ_0, v_norm_1, θ_1, ...)
        last_pos:   [B, 2] position at end of history (x, y)
        dt:         timestep (s)
        v_scale:    must match training (default 20.0; v_abs = v_norm * v_scale)
        hard_clamp: if True, apply hard clamp(0, 40) on speed (inference); if False,
                    use F.relu for a soft non-negative lower bound that preserves
                    gradients at all v_norm values (training).
    Returns:
        [B, 60, 5] trajectory [x, y, heading, vx, vy]
    """
    B = cum_params.size(0)
    device = cum_params.device
    params = cum_params.view(B, 60, 2)
    raw_speed = params[:, :, 0] * v_scale
    if hard_clamp:
        speeds = raw_speed.clamp(0.0, 40.0)
    else:
        # F.relu is differentiable everywhere (gradient = v_scale for v_norm > 0,
        # = 0 for v_norm < 0).  Avoids killing gradients at the hard upper bound
        # (which happens when high-noise x_0_pred amplifies v_norm above 2.0).
        speeds = F.relu(raw_speed)
    headings = params[:, :, 1]

    dx = speeds * torch.cos(headings) * dt
    dy = speeds * torch.sin(headings) * dt
    positions = last_pos.unsqueeze(1) + torch.cumsum(
        torch.stack([dx, dy], dim=-1), dim=1
    )
    vx = speeds * torch.cos(headings)
    vy = speeds * torch.sin(headings)
    return torch.cat(
        [positions, headings.unsqueeze(-1), vx.unsqueeze(-1), vy.unsqueeze(-1)],
        dim=-1,
    )


def xy_displacement_decode_torch(
    xy_params: torch.Tensor,
    last_pos: torch.Tensor,
    dt: float = 0.1,
) -> torch.Tensor:
    """Decode (Δx, Δy) displacement [B, 120] → [B, 60, 5] trajectory.

    Inverse of gt_to_xy_displacement_np.

    Args:
        xy_params: [B, 120] interleaved [Δx₀, Δy₀, Δx₁, Δy₁, ...]
        last_pos:  [B, 2] position at end of history
        dt:        timestep (s)

    Returns:
        [B, 60, 5] trajectory [x, y, heading, vx, vy]
    """
    B = xy_params.size(0)
    params = xy_params.view(B, 60, 2)                             # [B, 60, 2]
    positions = last_pos.unsqueeze(1) + torch.cumsum(params, dim=1)  # [B, 60, 2]
    vx = params[:, :, 0] / dt                                    # [B, 60]
    vy = params[:, :, 1] / dt                                    # [B, 60]
    headings = torch.atan2(vy, vx)                               # [B, 60]
    return torch.cat(
        [positions, headings.unsqueeze(-1), vx.unsqueeze(-1), vy.unsqueeze(-1)],
        dim=-1,
    )


def bicycle_model_decode_torch(
    action_params: torch.Tensor,
    init_state: torch.Tensor,
    wheelbase: float = 2.8,
    dt: float = 0.1,
    a_max: float = 3.0,
    delta_max: float = 0.5,
) -> torch.Tensor:
    """Decode pre-activation bicycle actions [B,120] → [B,60,5] trajectory.

    action_params: [B,120] interleaved [raw_a₀, raw_δ₀, raw_a₁, raw_δ₁, ...]
    init_state:    [B,4]  [x0, y0, θ0, v0]

    tanh applied internally — physical constraints guaranteed:
      |a| ≤ a_max (3 m/s²), |δ| ≤ delta_max (0.5 rad), v ∈ [0, 40].
    No additional validity loss needed.
    """
    B = action_params.size(0)
    params = action_params.view(B, 60, 2)
    a     = a_max     * torch.tanh(params[:, :, 0])   # [B, 60]
    delta = delta_max * torch.tanh(params[:, :, 1])   # [B, 60]

    x     = init_state[:, 0:1]                         # [B, 1]
    y     = init_state[:, 1:2]
    theta = init_state[:, 2:3]
    v     = init_state[:, 3:4].clamp(0.0, 40.0)

    pos_list, hdg_list, vx_list, vy_list = [], [], [], []
    for t in range(60):
        v     = (v + a[:, t:t+1] * dt).clamp(0.0, 40.0)
        theta = theta + v * torch.tan(delta[:, t:t+1]) / wheelbase * dt
        x     = x + v * torch.cos(theta) * dt
        y     = y + v * torch.sin(theta) * dt
        pos_list.append(torch.cat([x, y], dim=1))
        hdg_list.append(theta)
        vx_list.append(v * torch.cos(theta))
        vy_list.append(v * torch.sin(theta))

    pos_t = torch.stack(pos_list, dim=1)   # [B, 60, 2]
    hdg_t = torch.stack(hdg_list, dim=1)   # [B, 60, 1]
    vx_t  = torch.stack(vx_list,  dim=1)   # [B, 60, 1]
    vy_t  = torch.stack(vy_list,  dim=1)   # [B, 60, 1]
    return torch.cat([pos_t, hdg_t, vx_t, vy_t], dim=-1)   # [B, 60, 5]


# ============================================================
#  Drive off the penalty.(lane deviation penalty)
# ============================================================

def lane_deviation_score_torch(
    traj_xy: torch.Tensor,
    lane_segs: torch.Tensor,
    half_width: float = 1.75,
) -> torch.Tensor:
    """Per-sample minimum distance from trajectory to nearest lane segment.

    Computes the mean excess distance (> half_width) over all trajectory timesteps,
    penalizing trajectories that leave the drivable lane region.

    Args:
        traj_xy:   [B, T, 2] trajectory (x, y) in ego-centric local frame
        lane_segs: [B, L, 4] padded lane segments (x_start, y_start, x_end, y_end)
                   zero-padded rows (all zeros) are treated as absent
        half_width: lane half-width threshold (m); deviation > this is penalized

    Returns:
        [B] mean per-step lane deviation loss (0 if within lane)
    """
    B, T, _ = traj_xy.shape
    L = lane_segs.shape[1]

    # Valid lane mask: a segment is real if its start != end (not all-zero padding)
    # shape [B, L]
    seg_len_sq = (lane_segs[:, :, 2] - lane_segs[:, :, 0]) ** 2 + \
                 (lane_segs[:, :, 3] - lane_segs[:, :, 1]) ** 2
    valid_mask = seg_len_sq > 1e-6   # [B, L]

    # If no valid lanes for a sample, return zero loss for that sample
    has_lane = valid_mask.any(dim=1)  # [B]

    # Expand for broadcasting: [B, T, L, 2]
    P  = traj_xy.unsqueeze(2).expand(B, T, L, 2)         # query points
    A  = lane_segs[:, :, :2].unsqueeze(1).expand(B, T, L, 2)   # segment starts
    B_ = lane_segs[:, :, 2:].unsqueeze(1).expand(B, T, L, 2)   # segment ends

    AB  = B_ - A                    # [B, T, L, 2]  segment vectors
    AP  = P  - A                    # [B, T, L, 2]  point - start
    ab2 = (AB * AB).sum(-1) + 1e-8  # [B, T, L]    |AB|^2

    # Projection parameter t ∈ [0, 1] → closest point on segment
    t = (AP * AB).sum(-1) / ab2     # [B, T, L]
    t = t.clamp(0.0, 1.0)

    # Closest point Q = A + t * AB
    Q    = A + t.unsqueeze(-1) * AB   # [B, T, L, 2]
    dist = (P - Q).pow(2).sum(-1).sqrt()  # [B, T, L]

    # Mask out padding segments: set their distance to +inf so min picks a real lane
    inf_mask = (~valid_mask).unsqueeze(1).expand(B, T, L)
    dist = dist.masked_fill(inf_mask, float('inf'))

    # Minimum distance to any lane segment per (batch, timestep)
    min_dist, _ = dist.min(dim=-1)   # [B, T]

    # If no valid lanes exist for a sample, min_dist will be inf — clamp to 0 to avoid NaN
    min_dist = torch.where(has_lane.unsqueeze(1).expand(B, T), min_dist, torch.zeros_like(min_dist))

    # Penalty: deviation beyond half_width, averaged over timesteps
    deviation = F.relu(min_dist - half_width)   # [B, T]
    return deviation.mean(dim=-1)               # [B]


# ============================================================
# Danger Beyond Loss( Core training Loss)
# ============================================================

class DangerExceedLoss(nn.Module):
    """
    Danger Beyond Loss — v3.16:(Δx,Δy)  Parameterisation + Invert punishment. + Jerk Constraints

    Loss Composition:
    1. recon_loss:              MSE(pred_inc, gt_inc)
    2. danger_exceed_loss:      ReLU(gt_danger - pred_danger + margin)
    3. proximity_loss:           Approach
    4. direction_reversal_loss: The punishment is a straight-speed angle. > 120°( Block zigzag  Hole)
    5. jerk_loss:                Punishment |jerk| > jerk_max( Block the high frequency oscillation hole.)
    """

    def __init__(
        self,
        recon_weight: float = 1.0,
        danger_weight: float = 2.0,
        danger_margin: float = 0.5,
        proximity_weight: float = 0.0,
        proximity_threshold: float = 8.0,
        direction_reversal_weight: float = 100.0,
        jerk_weight: float = 1e-5,
        cos_thresh: float = -0.5,
        jerk_max: float = 50.0,
        upper_bound_weight: float = 1.0,
        upper_bound_ratio: float = 2.0,
        lane_weight: float = 0.0,        # weight for lane deviation penalty
        lane_half_width: float = 1.75,   # lane half-width threshold (m)
        config: DangerScoreConfigTorch = None,
        use_kinematic_v6_0: bool = False,  # [v6.0]  Six.C: decode (Δv,Δθ) before danger computation
    ):
        super().__init__()
        self.recon_weight = recon_weight
        self.danger_weight = danger_weight
        self.use_kinematic_v6_0 = use_kinematic_v6_0  # [v6.0]
        self.danger_margin = danger_margin
        self.proximity_weight = proximity_weight
        self.proximity_threshold = proximity_threshold
        self.direction_reversal_weight = direction_reversal_weight
        self.jerk_weight = jerk_weight
        self.cos_thresh = cos_thresh
        self.jerk_max = jerk_max
        self.upper_bound_weight = upper_bound_weight
        self.upper_bound_ratio = upper_bound_ratio
        self.lane_weight = lane_weight
        self.lane_half_width = lane_half_width
        self.config = config if config is not None else get_default_config()

    def forward(
        self,
        pred_increments: torch.Tensor,
        gt_increments: torch.Tensor,
        ego_history: torch.Tensor,
        agent_history: torch.Tensor,
        ego_last_pos: torch.Tensor,
        ego_last_heading: torch.Tensor,
        ego_last_vx: torch.Tensor,
        ego_last_vy: torch.Tensor,
        gt_danger: torch.Tensor,
        svo_angle: Optional[torch.Tensor] = None,
        danger_target: Optional[torch.Tensor] = None,
        lane_polylines: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
         Calculate Diffusion Training loss((Δx,Δy)  Parameterisation,v3.16)

        Args:
            pred_increments: [B, 240]  Projected joint increments (ego 120 + agent 120)
            gt_increments:   [B, 240] GT Joint increment
            ego_history:     [B, T_hist, 5]
            agent_history:   [B, T_hist, 5]
            ego_last_pos:    [B, 2]
            ego_last_heading:[B]
            ego_last_vx:     [B]
            ego_last_vy:     [B]
            gt_danger:       [B]
            svo_angle:       [B] ( Optional)
            danger_target:   [B] ( Optional)
            lane_polylines:  [B, L, 4] padded lane segments ( Optional)
        """
        B = pred_increments.size(0)
        dt = 0.1

        # ── 1.  Split ego / agent Incremental ─────────────────────────────────────
        pred_ego_inc   = pred_increments[:, :120]    # [B, 120]
        pred_agent_inc = pred_increments[:, 120:]    # [B, 120]
        gt_ego_inc     = gt_increments[:, :120]
        gt_agent_inc   = gt_increments[:, 120:]

        # ── 2.  Reconstruction Loss(DDPM  Standard MSE)────────────────────────────────
        recon_loss = F.mse_loss(pred_ego_inc, gt_ego_inc) + \
                     F.mse_loss(pred_agent_inc, gt_agent_inc)

        # ── 3.  Decoding trajectory (same as training monitoring) decoder,t=0 To inherit the state of history)─────
        agent_last_pos_h     = agent_history[:, -1, :2]   # [B, 2]
        agent_last_heading_h = agent_history[:, -1, 2]    # [B]
        agent_last_vx_h      = agent_history[:, -1, 3]    # [B]
        agent_last_vy_h      = agent_history[:, -1, 4]    # [B]

        if self.use_kinematic_v6_0:
            # [v6.0]  Six.C: decode kinematic (Δv,Δθ) increments → trajectory
            ego_v0    = torch.sqrt(ego_last_vx ** 2 + ego_last_vy ** 2 + 1e-8)
            agent_v0  = torch.sqrt(agent_last_vx_h ** 2 + agent_last_vy_h ** 2 + 1e-8)
            ego_future_pred   = kinematic_decode_torch(
                pred_ego_inc, ego_v0, ego_last_heading, ego_last_pos, dt=dt)
            agent_future_pred = kinematic_decode_torch(
                pred_agent_inc, agent_v0, agent_last_heading_h, agent_last_pos_h, dt=dt)
        else:
            ego_future_pred   = recover_trajectory_from_increment(
                pred_ego_inc, ego_last_pos, ego_last_heading, ego_last_vx, ego_last_vy, dt=dt
            )  # [B, 60, 5]
            agent_future_pred = recover_trajectory_from_increment(
                pred_agent_inc, agent_last_pos_h, agent_last_heading_h,
                agent_last_vx_h, agent_last_vy_h, dt=dt
            )  # [B, 60, 5]

        # ── 4.  Hazard calculations ────────────────────────────────────────────────
        pred_danger_result = compute_danger_score_torch(
            ego_history, ego_future_pred,
            agent_history, agent_future_pred,
            self.config
        )
        pred_danger = pred_danger_result['outcome_danger']   # [B]

        # ── 5. Danger  Beyond Loss( Relative ratio, integrator [0,1])────────────────
        # danger_target  Prefer input values,fallback  Present. gt_danger + danger_margin
        if danger_target is not None:
            target = danger_target.squeeze(-1).clamp(min=1e-8)   # [B]
        else:
            target = (gt_danger + self.danger_margin).clamp(min=1e-8)

        #  Bottom:pred_danger Not achieved target  Sometimes. loss, Gradients are integrated to [0,1]
        danger_exceed_loss = F.relu(1.0 - pred_danger / target).mean()

        #  Upper Border:pred_danger  More than target * upper_bound_ratio It’s time to punish, to prevent the height.
        upper_bound_loss = F.relu(pred_danger / target - self.upper_bound_ratio).mean()

        # ── 6.  Geometric Consistency Loss ──────────────────────────────────────────────
        ego_xy   = ego_future_pred[:, :, :2]
        agent_xy = agent_future_pred[:, :, :2]
        dist     = torch.sqrt(((ego_xy - agent_xy) ** 2).sum(dim=-1) + 1e-8)
        min_dist = dist.min(dim=-1)[0]
        proximity_loss = F.relu(min_dist - self.proximity_threshold).clamp(max=50.0).mean()

        # ── 7.  Reverse direction punishment (prevention) zigzag)ego + agent  Average after each calculation ──────
        # cos_thresh = -0.5 →  Allow maximum 120°  Turn around.,180° (zigzag) - Call the police.
        def _dir_reversal_loss(inc_flat: torch.Tensor) -> torch.Tensor:
            incr = inc_flat.view(B, 60, 2)
            vx_ = incr[:, :, 0] / dt
            vy_ = incr[:, :, 1] / dt
            sp0_ = torch.sqrt(vx_[:, :-1]**2 + vy_[:, :-1]**2 + 1e-8)
            sp1_ = torch.sqrt(vx_[:, 1:]**2  + vy_[:, 1:]**2  + 1e-8)
            cos_ = (vx_[:, :-1]*vx_[:, 1:] + vy_[:, :-1]*vy_[:, 1:]) / (sp0_*sp1_ + 1e-8)
            return F.relu(self.cos_thresh - cos_).pow(2).mean()

        direction_reversal_loss = (_dir_reversal_loss(pred_ego_inc) +
                                   _dir_reversal_loss(pred_agent_inc)) / 2

        # ── 8. Jerk  Constraints (high frequency oscillation))ego + agent  Average after each calculation ──────
        def _jerk_loss(inc_flat: torch.Tensor) -> torch.Tensor:
            incr = inc_flat.view(B, 60, 2)
            vx_ = incr[:, :, 0] / dt
            vy_ = incr[:, :, 1] / dt
            ax_ = (vx_[:, 1:] - vx_[:, :-1]) / dt   # [B, 59] m/s²
            ay_ = (vy_[:, 1:] - vy_[:, :-1]) / dt
            jx_ = (ax_[:, 1:] - ax_[:, :-1]) / dt   # [B, 58] m/s³
            jy_ = (ay_[:, 1:] - ay_[:, :-1]) / dt
            return F.relu(torch.sqrt(jx_**2 + jy_**2 + 1e-8) - self.jerk_max).pow(2).mean()

        jerk_loss = (_jerk_loss(pred_ego_inc) + _jerk_loss(pred_agent_inc)) / 2

        # ── 9.  Drive off the penalty. ──────────────────────────────────────────────
        if self.lane_weight > 0.0 and lane_polylines is not None:
            ego_xy = ego_future_pred[:, :, :2]    # [B, T, 2]
            lane_deviation_loss = lane_deviation_score_torch(
                ego_xy, lane_polylines, self.lane_half_width
            ).mean()  # scalar
        else:
            lane_deviation_loss = torch.tensor(0.0, device=pred_increments.device)

        # ── 10.  Total Loss ───────────────────────────────────────────────────
        total_loss = (
            self.recon_weight              * recon_loss +
            self.danger_weight             * danger_exceed_loss +
            self.upper_bound_weight        * upper_bound_loss +
            self.proximity_weight          * proximity_loss +
            self.direction_reversal_weight * direction_reversal_loss +
            self.jerk_weight               * jerk_loss +
            self.lane_weight               * lane_deviation_loss
        )

        if svo_angle is not None:
            svo_consistency_loss = torch.where(
                svo_angle < 0,
                F.relu(pred_danger - gt_danger),
                torch.zeros_like(pred_danger)
            ).mean()
            total_loss = total_loss - 0.1 * svo_consistency_loss

        loss_dict = {
            'total_loss':              total_loss,
            'recon_loss':              recon_loss,
            'danger_exceed_loss':      danger_exceed_loss,
            'upper_bound_loss':        upper_bound_loss,
            'direction_reversal_loss': direction_reversal_loss,
            'jerk_loss':               jerk_loss,
            'proximity_loss':          proximity_loss,
            'lane_deviation_loss':     lane_deviation_loss,
            'min_dist_mean':           min_dist.mean().item(),
            'pred_danger':             pred_danger.mean().item(),
            'gt_danger':               gt_danger.mean().item(),
            'danger_target_mean':      target.mean().item(),
            'danger_margin_met':       (pred_danger >= target).float().mean().item()
        }

        return total_loss, loss_dict


# ============================================================
#  Test Functions
# ============================================================

def test_danger_score_torch():
    """ Test PyTorch Version danger score Calculate"""
    print("Testing danger_score_torch...")

    #  Create Test Data
    batch_size = 4
    T_hist = 20
    T_future = 30
    device = 'cpu'

    # Ego History: Straight-line travel
    ego_history = torch.zeros(batch_size, T_hist, 5, device=device)
    for t in range(T_hist):
        ego_history[:, t, 0] = t * 0.5  # x
        ego_history[:, t, 1] = 0.0  # y ( Stay in the driveway.)
        ego_history[:, t, 2] = 0.0  # heading
        ego_history[:, t, 3] = 5.0  # vx
        ego_history[:, t, 4] = 0.0  # vy

    # Agent History:ego Forward
    agent_history = torch.zeros(batch_size, T_hist, 5, device=device)
    for t in range(T_hist):
        agent_history[:, t, 0] = t * 0.5 + 10.0  # x ( Forward 10 Rice)
        agent_history[:, t, 1] = 0.0  # y ( Same driveway.)
        agent_history[:, t, 2] = 0.0  # heading
        agent_history[:, t, 3] = 3.0  # vx (- Yes.ego Slow)
        agent_history[:, t, 4] = 0.0  # vy

    # Ego Future: Keep moving
    ego_future = torch.zeros(batch_size, T_future, 5, device=device)
    for t in range(T_future):
        ego_future[:, t, 0] = (T_hist + t) * 0.5  # x
        ego_future[:, t, 1] = 0.0  # y
        ego_future[:, t, 2] = 0.0  # heading
        ego_future[:, t, 3] = 5.0  # vx
        ego_future[:, t, 4] = 0.0  # vy

    # Agent Future: slowing down (dangerous))
    agent_future = torch.zeros(batch_size, T_future, 5, device=device)
    for t in range(T_future):
        agent_future[:, t, 0] = (T_hist + t) * 0.3 + 10.0  # x ( Slow down.)
        agent_future[:, t, 1] = 0.0  # y
        agent_future[:, t, 2] = 0.0  # heading
        agent_future[:, t, 3] = 3.0 - t * 0.05  # vx ( Slow down.)
        agent_future[:, t, 4] = 0.0  # vy

    #  Calculate danger
    config = get_default_config()
    result = compute_danger_score_torch(ego_history, ego_future, agent_history, agent_future, config)

    print(f"Inherent danger: {result['inherent_danger']}")
    print(f"Outcome danger: {result['outcome_danger']}")
    print(f"Total score: {result['total_score']}")
    print(f"Min TTC: {result['outcome_min_ttc']}")
    print(f"Min distance: {result['outcome_min_distance']}")

    print("Test passed!")


if __name__ == "__main__":
    test_danger_score_torch()
