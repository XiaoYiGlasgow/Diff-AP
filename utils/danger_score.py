"""
 Risk scoring module - For trajectory generation

This module defines the calculator track pair(ego Vehicles and targets agent) Hazard Rating Function.
 Hazard rating for guidance diffusion Models generate more dangerous trajectories.

 Hazard scoring component:
1. TTC Hazard: Time of collision, vertical and horizontal
2.  Distance hazard: minimum distance between vehicles
3.  Collision indicator: Double-value collision detection
4. Quick-range indicator: non-crash but close
5.  Speed hazard: high relative speed scenario
6.  Roadway awareness: risk assessment for considering lane relationship
"""

import numpy as np
from typing import Dict, Tuple
from dataclasses import dataclass


# ============================================================
#  Configure Parameters
# ============================================================

@dataclass
class DangerScoreConfig:
    """ Hazard Rating Calculation Configuration"""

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
    lane_width: float = 3.5              #  Standard lane width (metres))
    same_lane_threshold: float = 1.75    # Contraway threshold (m) about half the width of the driveway
    adjacent_lane_threshold: float = 5.25  #  Next-of-a-track threshold (m), approximately 1.5 A driveway width
    lane_change_vy_threshold: float = 0.5  #  Transformer horizontal velocity threshold (m)/ sec)

    # Weights of different hazardous components
    weight_ttc_longitudinal: float = 1.0
    weight_ttc_lateral: float = 0.8
    weight_ttc_same_lane: float = 1.5    #  Same lane.TTC Weight Add
    weight_min_distance: float = 1.5
    weight_collision: float = 10.0
    weight_near_miss: float = 3.0
    weight_relative_velocity: float = 0.5
    weight_acceleration: float = 0.3
    weight_lane_change_conflict: float = 2.0  # Weights of diversional conflict

    #  Physical constraints
    max_acceleration: float = 3.0        #  Maximum acceleration (m)/ sec ²)
    max_deceleration: float = 5.0        #  Maximum reduction speed (m)/ sec ²)
    max_lateral_accel: float = 2.0       #  Maximum horizontal acceleration (m)/ sec ²)

    # SVO (Social Value Orientation)  Related Parameters -  Unit Round Plus Model
    # SVO  Angle range
    svo_angle_min: float = -45.0             #  Competition-oriented limit angle
    svo_angle_max: float = 135.0             # Littoral limit angle

    # SVO Incremental weighting parameters (weighting of human rights) x and collective weights y  Impact)
    # Achieving a less human rights-based approach and more collective weight
    svo_yield_delta_x: float = -0.1          # A further decline in the exercise of human rights
    svo_yield_delta_y: float = +0.15         # To increase the weight of collective power

    # The fight against the death of a human rights person: a human rights focus and a reduction in the collective weight
    svo_aggressive_delta_x: float = +0.15    # The struggle for the exercise of human rights has risen.
    svo_aggressive_delta_y: float = -0.1     # The seizure of collective weights has decreased

    #  Refusal: slightly reduced human rights weighting and increased collective weighting
    svo_avoidance_delta_x: float = -0.08     #  Avoiding a human rights decline
    svo_avoidance_delta_y: float = +0.12     #  Avoiding a collective weighting

    #  Closer: slightly increased human rights focus
    svo_approach_delta_x: float = +0.05      # The proximity has brought human rights to the top.
    svo_approach_delta_y: float = -0.03      # The proximity reduces the weight of the collective.

    #  Social force: increasing the collective weight
    svo_social_force_delta_y: float = +0.2   #  Social forces have increased the weight of the collective power.

    # SVO  Behaviour detection threshold
    svo_decel_threshold: float = 3.0         # Threshold for the speed of movement (m/s²)
    svo_accel_threshold: float = 2.0         # Rage acceleration threshold (m/s²)
    svo_lateral_speed_threshold: float = 0.5 #  Avoid horizontal speed threshold (m/s²)
    svo_risk_distance_threshold: float = 8.0 #  Collision risk distance threshold (m)

    # SVO Weights (for hazard scoring))
    weight_svo_agent: float = 0.5            # Agent SVO Weight
    weight_svo_pair: float = 0.8             # Pair SVO Weight


# ============================================================
#  Drive Visibility Functions
# ============================================================

def get_lane_index(y_position: float, lane_width: float = 3.5) -> int:
    """
     Based on Y Coordinates extrapolate the driveway index

     Assumptions ego Yes.Y=0 Drive (indexed to 0)
    Y > 0:  Left driveway (index) > 0)
    Y < 0:  Right Drive (index) < 0)

    Args:
        y_position: Y Coordinates (metres))
        lane_width:  Width of driveway (m))

    Returns:
         Road Index (integer number))
    """
    return int(round(y_position / lane_width))


def get_lane_relationship(
    ego_y: float,
    agent_y: float,
    config: DangerScoreConfig
) -> str:
    """
     Judgement agent relative ego♪ The driveway relationship ♪

    Args:
        ego_y: Ego It’s...Y Coordinates
        agent_y: Agent It’s...Y Coordinates
        config:  Configure Parameters

    Returns:
         Drive relations:'same_lane', 'adjacent_left', 'adjacent_right', 'far_left', 'far_right'
    """
    #  Calculate relative Y Coordinates
    rel_y = agent_y - ego_y
    abs_rel_y = abs(rel_y)

    if abs_rel_y < config.same_lane_threshold:
        return 'same_lane'
    elif abs_rel_y < config.adjacent_lane_threshold:
        if rel_y > 0:
            return 'adjacent_left'
        else:
            return 'adjacent_right'
    else:
        if rel_y > 0:
            return 'far_left'
        else:
            return 'far_right'


def detect_lane_change_intent(
    agent_vy: float,
    config: DangerScoreConfig
) -> Tuple[bool, str]:
    """
     Test agent Is there a diversion?

    Args:
        agent_vy: Agent Horizontal speed
        config:  Configure Parameters

    Returns:
        (Is there a diversion?, Diversion direction)
    """
    abs_vy = abs(agent_vy)

    if abs_vy < config.lane_change_vy_threshold:
        return False, 'none'

    if agent_vy > 0:
        return True, 'left'
    else:
        return True, 'right'


def compute_lane_aware_ttc_danger(
    lon_ttc: float,
    lat_ttc: float,
    lane_relationship: str,
    lane_change_intent: Tuple[bool, str],
    config: DangerScoreConfig
) -> float:
    """
     Consider the traffic.TTC Hazard rating

     Same lane: vertical TTC It’s the main danger.
    Adjacent lanes: Dangerous only when there is a diversion.
     Remote driveway: low risk

    Args:
        lon_ttc:  Vertical TTC
        lat_ttc:  Horizontal TTC
        lane_relationship:  Drive relations
        lane_change_intent: (Is there a diversion?,  Orientation)
        config:  Configure Parameters

    Returns:
        It’s a driveway sense.TTC Hazard rating
    """
    score = 0.0
    has_intent, intent_dir = lane_change_intent

    if lane_relationship == 'same_lane':
        #  Same lanes: main focus on vertical TTC,Weight Add
        if lon_ttc < config.ttc_critical:
            score += config.weight_ttc_same_lane * (config.ttc_critical - lon_ttc) * 2.0
        elif lon_ttc < config.ttc_warning:
            score += config.weight_ttc_same_lane * (config.ttc_warning - lon_ttc)
        elif lon_ttc < config.ttc_max:
            score += config.weight_ttc_same_lane * (config.ttc_max - lon_ttc) * 0.1

    elif lane_relationship in ['adjacent_left', 'adjacent_right']:
        # Adjacent driveway: Checking for diversional intent
        if has_intent:
            # Diversional intent: increased risk rating
            #  Vertical TTC It’s still important because it’s possible to follow the change.
            if lon_ttc < config.ttc_critical:
                score += config.weight_ttc_longitudinal * (config.ttc_critical - lon_ttc) * 1.5
            elif lon_ttc < config.ttc_warning:
                score += config.weight_ttc_longitudinal * (config.ttc_warning - lon_ttc) * 0.8

            #  Horizontal TTC It’s more important to alter the course of conflict.
            if lat_ttc < config.ttc_warning:
                score += config.weight_lane_change_conflict * (config.ttc_warning - lat_ttc)

    else:
        #  Remote driveway: low risk
        if lon_ttc < config.ttc_critical:
            score += config.weight_ttc_longitudinal * (config.ttc_critical - lon_ttc) * 0.3

    return score


# ============================================================
# SVO (Social Value Orientation)  Calculate -  Unit Round Plus Model
# ============================================================

def compute_agent_svo(
    agent_history: np.ndarray,
    agent_future: np.ndarray = None,
    neighbor_histories: Dict[int, np.ndarray] = None,
    config: DangerScoreConfig = None
) -> Dict:
    """
     Calculate individual agent It’s... SVO  Prefer (unit round-cum-plus model))

     On a Circle:
    - x Axis (human rights): degree of attention to their interests
    - y Axis (collective weight): to others/ Level of interest in collective interests
    - SVO  Angle θ = arctan2(y, x)

     Effect of conduct on weighting:
    - A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A. A.: A. A. A. A. A. A. A.: A. A. A. A. A. A. A. A. x, Increase in collective weights y( Cooperation tendencies)
    - The fight against terrorism: an additional human rights focus x, Reduction of collective weights y( Competition)
    - Deception: slightly reduced x, Increase y( Cooperation tendencies)
    -  Closer: slightly more x, Reduction y( Competition)
    -  Social force: increasing the collective weight y

    Args:
        agent_history: Agent  Historical Trails (T_hist, 5) [x, y, heading, vx, vy]
        agent_future: Agent  Future trajectory (T_future, 5), Optional
        neighbor_histories: A dictionaries of the history of the neighbour’s vehicle {neighbor_id: trajectory}
        config:  Hazard Rating Configuration

    Returns:
        {
            'svo_angle_deg': float,   # SVO  Angle
            'svo_type': str,          #  Disconnected type
            'x_weight': float,        #  Human rights
            'y_weight': float,        #  Collective weights
            'yield_count': int,       #  Number of rows allowed
            'aggressive_count': int,  #  Number of robberies
            'avoidance_count': int,   #  Number of waivers
            'approach_count': int,    #  Number of approaches
            'behavior_intensity': float,  #  Total behavioural intensity
            'social_force_magnitude': float  #  Social strength
        }
    """
    if config is None:
        config = DangerScoreConfig()

    # ==========  Merge Track ==========
    full_trajectory = agent_history
    if agent_future is not None:
        full_trajectory = np.concatenate([agent_history, agent_future], axis=0)

    dt = 0.1  #  Long timescale,10Hz

    # ==========  Part I: Vertical Behaviour Testing (Leave)/He’s a robber.)==========

    yield_count = 0
    aggressive_count = 0

    if full_trajectory.shape[0] >= 2:
        #  Calculate speed scale
        speeds = np.sqrt(full_trajectory[:, 3]**2 + full_trajectory[:, 4]**2)

        #  Calculate acceleration
        accel = np.diff(speeds) / dt

        #  Leave: Slowing above the threshold
        yield_count = int(np.sum(accel < -config.svo_decel_threshold))

        # Robbing: acceleration above threshold
        aggressive_count = int(np.sum(accel > config.svo_accel_threshold))

    # ==========  Part II: Horizontal Behaviour Testing (Role-outs)/ Come closer.)==========

    avoidance_count = 0
    approach_count = 0

    if full_trajectory.shape[0] >= 1 and neighbor_histories is not None and len(neighbor_histories) > 0:
        #  Calculate horizontal speed
        vx = full_trajectory[:, 3]
        vy = full_trajectory[:, 4]
        heading = full_trajectory[:, 2]

        lateral_speed = -vx * np.sin(heading) + vy * np.cos(heading)

        for neighbor_id, neighbor_traj in neighbor_histories.items():
            min_len = min(len(full_trajectory), len(neighbor_traj))

            for t in range(min_len):
                dist = np.sqrt(np.sum((full_trajectory[t, :2] - neighbor_traj[t, :2])**2))

                if dist < config.svo_risk_distance_threshold and dist > 0.1:
                    rel_pos = neighbor_traj[t, :2] - full_trajectory[t, :2]
                    neighbor_lateral_dir = np.sign(rel_pos[1])

                    if abs(lateral_speed[t]) > config.svo_lateral_speed_threshold:
                        if lateral_speed[t] * neighbor_lateral_dir < 0:
                            avoidance_count += 1
                        else:
                            approach_count += 1

    avoidance_count = int(avoidance_count)
    approach_count = int(approach_count)

    # ==========  Part III: Social capacity calculations (using average distance))==========

    social_force_magnitude = 0.0

    if neighbor_histories is not None and len(neighbor_histories) > 0:
        for neighbor_id, neighbor_traj in neighbor_histories.items():
            min_len = min(len(full_trajectory), len(neighbor_traj))

            distances = []
            for t in range(min_len):
                dist = np.sqrt(np.sum((full_trajectory[t, :2] - neighbor_traj[t, :2])**2))
                distances.append(dist)

            avg_dist = np.mean(distances)

            if avg_dist < config.svo_risk_distance_threshold and avg_dist > 0.1:
                force = (config.svo_risk_distance_threshold - avg_dist) / config.svo_risk_distance_threshold
                social_force_magnitude += force

    # ==========  Part IV:SVO Weighted plus ==========

    #  Initial Point:(1.0, 0.0) -  Personalism,θ = 0°
    x_raw = 1.0
    y_raw = 0.0

    #  Let behavior affect
    x_raw += config.svo_yield_delta_x * yield_count
    y_raw += config.svo_yield_delta_y * yield_count

    #  Impact of aggressive acceleration
    x_raw += config.svo_aggressive_delta_x * aggressive_count
    y_raw += config.svo_aggressive_delta_y * aggressive_count

    #  Avoiding behavioral influence
    x_raw += config.svo_avoidance_delta_x * avoidance_count
    y_raw += config.svo_avoidance_delta_y * avoidance_count

    #  Approaching behavioural effects
    x_raw += config.svo_approach_delta_x * approach_count
    y_raw += config.svo_approach_delta_y * approach_count

    #  Social power impacts (only collective weights))
    y_raw += config.svo_social_force_delta_y * social_force_magnitude

    #  Promise. x  There’s a minimum value.)
    x_raw = max(x_raw, 0.1)

    # ==========  Part V: Unitation to Circle ==========

    #  Normalization: Jean (x, y)  On a circle, satisfy ||(x, y)|| = 1
    # That’s a guarantee. x = cos(θ), y = sin(θ), Easy. diffusion  Centre Reverse Calculator
    norm = np.sqrt(x_raw**2 + y_raw**2)
    if norm > 1e-6:
        x_unit = x_raw / norm
        y_unit = y_raw / norm
    else:
        x_unit = 1.0
        y_unit = 0.0

    #  Calculate SVO  Angle
    #  On a Circle,θ = arctan2(y_unit, x_unit)
    # and x_unit = cos(θ), y_unit = sin(θ)
    svo_angle_rad = np.arctan2(y_unit, x_unit)
    svo_angle_deg = np.rad2deg(svo_angle_rad)

    #  Limit angle
    svo_angle_deg = np.clip(svo_angle_deg, config.svo_angle_min, config.svo_angle_max)

    # ==========  Part VI: Classification of discrete types ==========

    if svo_angle_deg < -15:
        svo_type = 'competitive'
    elif svo_angle_deg < 22.5:
        svo_type = 'individualistic'
    elif svo_angle_deg < 57.5:
        svo_type = 'prosocial'
    else:
        svo_type = 'altruistic'

    behavior_intensity = float(yield_count + aggressive_count + avoidance_count + approach_count)

    return {
        # SVO  Angle (for diffusion and reward  Function)
        'svo_angle_deg': float(svo_angle_deg),
        'svo_angle_rad': float(svo_angle_rad),
        'svo_type': svo_type,

        #  weight on a circle (for reward  Function:x = cos(θ), y = sin(θ))
        'x_weight': float(x_unit),  # = cos(θ)
        'y_weight': float(y_unit),  # = sin(θ)

        #  Original cumulative value (retains strength information for analysis))
        'x_raw': float(x_raw),
        'y_raw': float(y_raw),
        'norm': float(norm),  #  Length of cumulative vector (resistence of behaviour))

        #  Behaviour statistics
        'yield_count': yield_count,
        'aggressive_count': aggressive_count,
        'avoidance_count': avoidance_count,
        'approach_count': approach_count,
        'behavior_intensity': behavior_intensity,
        'social_force_magnitude': float(social_force_magnitude)
    }


def compute_pair_svo(
    ego_history: np.ndarray,
    ego_future: np.ndarray,
    agent_history: np.ndarray,
    agent_future: np.ndarray,
    config: DangerScoreConfig = None
) -> Dict:
    """
     Calculate ego-agent pair  Interacting SVO( Simplified version)

     Based on SVO  Direct calculation of interactive indicators at angles, modified the interactive type judgement logic.

    Args:
        ego_history: Ego  Historical Trails (T_hist, 5)
        ego_future: Ego  Future trajectory (T_future, 5)
        agent_history: Agent  Historical Trails (T_hist, 5)
        agent_future: Agent  Future trajectory (T_future, 5)
        config:  Hazard Rating Configuration

    Returns:
        {
            'ego_svo_angle_deg': float,
            'agent_svo_angle_deg': float,
            'svo_angle_diff': float,
            'cooperation_score': float,      #  Normalized cooperation score
            'conflict_tendency': float,      #  Conflict tendencies
            'conflict_intensity': float,
            'interaction_type': str,         #  Interactive Type
            'ego_svo_type': str,
            'agent_svo_type': str,
            'ego_svo': Dict,
            'agent_svo': Dict,
            'min_distance': float,
            'approach_speed': float
        }
    """
    if config is None:
        config = DangerScoreConfig()

    # ==========  Count your own. SVO ==========
    #  Passing into each other’s tracks for use in avoiding detection.
    ego_svo = compute_agent_svo(ego_history, ego_future, {'agent': agent_history}, config)
    agent_svo = compute_agent_svo(agent_history, agent_future, {'ego': ego_history}, config)

    # ==========  Counting of continuous variables ==========

    ego_angle = ego_svo['svo_angle_deg']
    agent_angle = agent_svo['svo_angle_deg']

    # SVO Aerometrically poor
    svo_angle_diff = abs(ego_angle - agent_angle)

    #  Cooperation points: based on the parties SVO  Angle
    # The higher the angle, the more cooperative, the more it is. [-1, 1]
    #  Use 67.5°  As a neutral point (cooperative and altruistic middle))
    cooperation_score = (ego_angle + agent_angle) / 2 / 67.5
    cooperation_score = np.clip(cooperation_score, -1, 1)

    #  Conflict orientation: based on the degree of competition between the parties
    #  When both sides are negative (competitive), the conflict tends to be high.
    conflict_tendency = 0.0
    if ego_angle < 0 and agent_angle < 0:
        #  Both sides are competitive.
        conflict_tendency = abs(ego_angle) + abs(agent_angle) / 90.0
    elif ego_angle < 0 or agent_angle < 0:
        #  Competing type of party
        conflict_tendency = abs(min(ego_angle, agent_angle)) / 90.0
    conflict_tendency = np.clip(conflict_tendency, 0, 1)

    # ==========  Conflict intensity calculations ==========

    #  Merge Track
    ego_full = np.concatenate([ego_history, ego_future], axis=0)
    agent_full = np.concatenate([agent_history, agent_future], axis=0)

    min_len = min(len(ego_full), len(agent_full))

    min_distance = float('inf')
    approach_speed = 0.0

    for t in range(min_len):
        ego_pos = ego_full[t, :2]
        agent_pos = agent_full[t, :2]

        dist = np.sqrt(np.sum((ego_pos - agent_pos) ** 2))
        min_distance = min(min_distance, dist)

        #  Calculating Approach Speed
        if t > 0:
            ego_vel = ego_full[t, 3:5]
            agent_vel = agent_full[t, 3:5]

            rel_vel = agent_vel - ego_vel
            rel_pos = agent_pos - ego_pos

            if np.linalg.norm(rel_pos) > 0.1:
                approach = np.dot(rel_vel, rel_pos) / np.linalg.norm(rel_pos)
                if approach > 0:
                    approach_speed = max(approach_speed, approach)

    #  Normalization of the intensity of conflict
    distance_factor = np.clip(1 - min_distance / config.svo_risk_distance_threshold, 0, 1)
    speed_factor = np.clip(approach_speed / 10.0, 0, 1)

    conflict_intensity = (distance_factor + speed_factor) / 2

    #  If both sides are competitive, it increases the intensity of the conflict.
    if ego_angle < 0 and agent_angle < 0:
        conflict_intensity *= 1.5

    # ==========  Interactive type classification (amended version))==========

    avg_angle = (ego_angle + agent_angle) / 2

    if avg_angle >= 22.5:
        #  Average angle of cooperation threshold reached
        interaction_type = 'cooperative'
    elif ego_angle < -15 and agent_angle < -15:
        #  Both sides are competitive.
        interaction_type = 'conflict'
    elif svo_angle_diff > 45:
        # The angles vary widely, one partner competes
        interaction_type = 'avoidance'
    else:
        interaction_type = 'mixed'

    #  Disperse SVO  Type
    ego_svo_type = ego_svo['svo_type']
    agent_svo_type = agent_svo['svo_type']

    return {
        #  Continuous Variables
        'ego_svo_angle_deg': ego_angle,
        'agent_svo_angle_deg': agent_angle,
        'svo_angle_diff': svo_angle_diff,
        'cooperation_score': float(cooperation_score),
        'conflict_tendency': float(conflict_tendency),
        'conflict_intensity': float(conflict_intensity),

        #  Disconnected type
        'interaction_type': interaction_type,
        'ego_svo_type': ego_svo_type,
        'agent_svo_type': agent_svo_type,

        #  Detail
        'ego_svo': ego_svo,
        'agent_svo': agent_svo,
        'min_distance': float(min_distance),
        'approach_speed': float(approach_speed)
    }


# ============================================================
#  Core TTC Calculate
# ============================================================

def compute_ttc_1d(
    distance: float,
    relative_velocity: float,
    epsilon: float = 1e-6
) -> float:
    """
     Calculate 1-D TTC( Collision Time)

    Args:
        distance:  Distance between vehicles (positive value))
        relative_velocity:  Relative velocity (negative value means close))
        epsilon:  Avoid the small value of zero

    Returns:
        TTC Value (return if no collision occurs)inf)
    """
    if relative_velocity >= 0:
        # It’s far away. It won’t collide.
        return np.inf

    if distance <= 0:
        #  Overlayed
        return 0.0

    return distance / (-relative_velocity + epsilon)


def compute_relative_state(
    ego_state: np.ndarray,
    agent_state: np.ndarray
) -> Dict[str, float]:
    """
     Calculate ego and agent Relative status of individual time steps

    Args:
        ego_state: [x, y, vx, vy]  or [x, y, heading, vx, vy]
        agent_state: with ego_state Same Format

    Returns:
        Dictionary with relative status information
    """
    #  Ripping Location
    ego_x, ego_y = ego_state[0], ego_state[1]
    agent_x, agent_y = agent_state[0], agent_state[1]

    #  Extract speed (processing)4D and 5D Two formats)
    if len(ego_state) >= 4:
        ego_vx, ego_vy = ego_state[-2], ego_state[-1]
        agent_vx, agent_vy = agent_state[-2], agent_state[-1]
    else:
        ego_vx, ego_vy = 0.0, 0.0
        agent_vx, agent_vy = 0.0, 0.0

    #  Relative position(ego Coordinate System)
    rel_x = agent_x - ego_x   #  Positive value [p] = agent- In front.
    rel_y = agent_y - ego_y   #  Positive value [p] = agent On the left.

    #  Relative speed
    rel_vx = agent_vx - ego_vx
    rel_vy = agent_vy - ego_vy

    #  Distance Count
    longitudinal_dist = abs(rel_x)
    lateral_dist = abs(rel_y)
    euclidean_dist = np.sqrt(rel_x**2 + rel_y**2)

    #  Approach speed.(closing speed): Relative speed in the direction of the two-car connection, positive when approaching.
    if euclidean_dist > 1e-6:
        dir_x = rel_x / euclidean_dist
        dir_y = rel_y / euclidean_dist
        closing_speed = -(rel_vx * dir_x + rel_vy * dir_y)
        closing_speed = max(closing_speed, 0.0)
    else:
        closing_speed = 0.0

    return {
        'rel_x': rel_x,
        'rel_y': rel_y,
        'rel_vx': rel_vx,
        'rel_vy': rel_vy,
        'longitudinal_dist': longitudinal_dist,
        'lateral_dist': lateral_dist,
        'euclidean_dist': euclidean_dist,
        'relative_speed': closing_speed   #  Reservations key  Name, semantics read closing_speed
    }


def compute_ttc_at_timestep(
    ego_state: np.ndarray,
    agent_state: np.ndarray,
    config: DangerScoreConfig
) -> Dict[str, float]:
    """
     Calculates single time steps TTC Value

    Args:
        ego_state: It’s time to move.ego Status
        agent_state: It’s time to move.agent Status
        config:  Hazard Rating Configuration

    Returns:
         Organisation TTC A dictionary of value
    """
    rel_state = compute_relative_state(ego_state, agent_state)

    #  Vertical TTC
    # Agent- In front.:rel_x > 0, If rel_vx < 0(agent♪ Slower ♪
    # Agent Behind:rel_x < 0, If rel_vx > 0(agent♪ And faster ♪
    if rel_state['rel_x'] > 0:
        # Agent- In front. - ego Approaching.
        lon_ttc = compute_ttc_1d(
            rel_state['rel_x'],
            rel_state['rel_vx']  #  Negative value ego Faster. =  Approaching.
        )
    else:
        # Agent Behind -  Inspection agent Is it coming?ego
        lon_ttc = compute_ttc_1d(
            abs(rel_state['rel_x']),
            -rel_state['rel_vx']  #  Symbol Reverse
        )

    #  Horizontal TTC
    if rel_state['rel_y'] > 0:
        # Agent On the left.
        lat_ttc = compute_ttc_1d(
            rel_state['rel_y'],
            rel_state['rel_vy']
        )
    else:
        # Agent On the right.
        lat_ttc = compute_ttc_1d(
            abs(rel_state['rel_y']),
            -rel_state['rel_vy']
        )

    #  Drive relations
    lane_rel = get_lane_relationship(ego_state[1], agent_state[1], config)

    # Diversional intent
    agent_vy = agent_state[-1] if len(agent_state) >= 4 else 0.0
    lane_change = detect_lane_change_intent(agent_vy, config)

    return {
        'lon_ttc': lon_ttc,
        'lat_ttc': lat_ttc,
        'euclidean_dist': rel_state['euclidean_dist'],
        'relative_speed': rel_state['relative_speed'],
        'rel_state': rel_state,
        'lane_relationship': lane_rel,
        'lane_change_intent': lane_change
    }


# ============================================================
#  Hazard scoring component
# ============================================================

def ttc_danger_score(
    lon_ttc: float,
    lat_ttc: float,
    config: DangerScoreConfig
) -> float:
    """
     Based on TTC Value calculated hazard rating

    TTC The lower the lower = The more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more dangerous the more the more dangerous the more dangerous the more dangerous the more the more dangerous the more the more dangerous the more the more the more the more the more the more the more the more the more the more the more the more dangerous the more the more the more the more the more the more dangerous the more the more the more the more the more the more the more the more the more the more the more the more the more the more the more the more the more the more the more the

    Args:
        lon_ttc:  Vertical TTC
        lat_ttc:  Horizontal TTC
        config:  Configure Parameters

    Returns:
        TTC Relevant hazard rating
    """
    score = 0.0

    #  Vertical TTC Danger.
    if lon_ttc < config.ttc_critical:
        score += config.weight_ttc_longitudinal * (config.ttc_critical - lon_ttc) * 2.0
    elif lon_ttc < config.ttc_warning:
        score += config.weight_ttc_longitudinal * (config.ttc_warning - lon_ttc)
    elif lon_ttc < config.ttc_max:
        score += config.weight_ttc_longitudinal * (config.ttc_max - lon_ttc) * 0.1

    #  Horizontal TTC Danger.
    if lat_ttc < config.ttc_critical:
        score += config.weight_ttc_lateral * (config.ttc_critical - lat_ttc) * 2.0
    elif lat_ttc < config.ttc_warning:
        score += config.weight_ttc_lateral * (config.ttc_warning - lat_ttc)
    elif lat_ttc < config.ttc_max:
        score += config.weight_ttc_lateral * (config.ttc_max - lat_ttc) * 0.1

    return score


def distance_danger_score(
    min_distance: float,
    config: DangerScoreConfig
) -> float:
    """
     Hazard rating based on minimum distance(near-miss Paradigm)

     Use tent function(tent function):The peak is in near_miss_distance(3m),
    We’re going to slow down to collision and safety.0.
     Collision(dist <= collision_distance) Back 0,No reward..

     Design basis:STRIVE (NVIDIA, CVPR 2022) —— "effective safety-critical scenario =
    inducing small TTC WITHOUT causing collision; minSTTC < 3s = near-miss."
     Collision is a useless result.(terminal state,The tracks are not real.),near-miss That’s the training target..

    Args:
        min_distance:  Minimum distance between vehicles
        config:  Configure Parameters

    Returns:
         Hazard rating associated with distance
    """
    near_miss_peak = config.weight_near_miss  # 3.0,The peak is in near_miss_distance

    #  Collision zone: no incentives to avoid model targeting collisions
    if min_distance <= config.collision_distance:
        return 0.0

    #  Upside:collision_distance(2m) → near_miss_distance(3m), From 0 Raise to peak
    if min_distance <= config.near_miss_distance:
        return near_miss_peak * (min_distance - config.collision_distance) / \
               (config.near_miss_distance - config.collision_distance)

    #  Fall side:near_miss_distance(3m) → min_safe_distance(5m), From peak Down to 0
    if min_distance <= config.min_safe_distance:
        return near_miss_peak * (config.min_safe_distance - min_distance) / \
               (config.min_safe_distance - config.near_miss_distance)

    return 0.0


def close_contact_proxy_threshold(config: DangerScoreConfig) -> float:
    """Centre-distance threshold used by the historical NumPy evaluator."""
    return ((config.ego_length + config.agent_length) / 4
            + (config.ego_width + config.agent_width) / 4)


def collision_detection(
    ego_traj: np.ndarray,
    agent_traj: np.ndarray,
    config: DangerScoreConfig
) -> Tuple[bool, float, int]:
    """
     Test ego and agent The collision between the tracks.

     Use simple AABB Distance detection (modifiable as OBB)

    Args:
        ego_traj: Ego Trajectory (T, 3)  or (T, 5) - [x, y, heading, ...]
        agent_traj: Agent Trajectory (T, 3)  or (T, 5)
        config:  Configure Parameters

    Returns:
        (Whether or not to collide,  Minimum Distance,  Collision time step)
    """
    has_collision = False
    min_distance = np.inf
    collision_timestep = -1

    collision_threshold = close_contact_proxy_threshold(config)

    for t in range(len(ego_traj)):
        ego_x, ego_y = ego_traj[t, 0], ego_traj[t, 1]
        agent_x, agent_y = agent_traj[t, 0], agent_traj[t, 1]

        #  Simple O’Shea distance.)
        dist = np.sqrt((ego_x - agent_x)**2 + (ego_y - agent_y)**2)

        if dist < min_distance:
            min_distance = dist

        if dist < collision_threshold and not has_collision:
            has_collision = True
            collision_timestep = t

    return has_collision, min_distance, collision_timestep


def relative_velocity_danger_score(
    ego_traj: np.ndarray,
    agent_traj: np.ndarray,
    config: DangerScoreConfig
) -> float:
    """
     Hazard rating based on relative speed

     High relative speed is more dangerous at close range.

    Args:
        ego_traj: Ego Trajectory
        agent_traj: Agent Trajectory
        config:  Configure Parameters

    Returns:
         Risk rating associated with speed
    """
    max_score = 0.0

    for t in range(len(ego_traj)):
        ttc_result = compute_ttc_at_timestep(ego_traj[t], agent_traj[t], config)

        # The closeness is very high relative speed.
        if ttc_result['euclidean_dist'] < config.min_safe_distance:
            speed_score = ttc_result['relative_speed'] * config.weight_relative_velocity
            # - Double it very recently.
            if ttc_result['euclidean_dist'] < config.near_miss_distance:
                speed_score *= 2.0
            max_score = max(max_score, speed_score)

    return max_score


def acceleration_danger_score(
    ego_traj: np.ndarray,
    agent_traj: np.ndarray,
    dt: float,
    config: DangerScoreConfig
) -> float:
    """
     Hazard rating based on acceleration mode

    The crashing of the immediate brakes or the rapid turn is dangerous.

    Args:
        ego_traj: Ego Trajectory
        agent_traj: Agent Trajectory
        dt:  Long timescale
        config:  Configure Parameters

    Returns:
         Risk rating associated with speed increase
    """
    score = 0.0

    if len(ego_traj) < 3:
        return 0.0

    for t in range(1, len(ego_traj) - 1):
        #  Check the distance of the time step
        dist = np.sqrt(
            (ego_traj[t, 0] - agent_traj[t, 0])**2 +
            (ego_traj[t, 1] - agent_traj[t, 1])**2
        )

        if dist > config.min_safe_distance:
            continue

        #  Calculate ego Speed up.
        if ego_traj.shape[1] >= 4:
            ego_ax = (ego_traj[t+1, -2] - ego_traj[t-1, -2]) / (2 * dt)
            ego_ay = (ego_traj[t+1, -1] - ego_traj[t-1, -1]) / (2 * dt)
            ego_accel = np.sqrt(ego_ax**2 + ego_ay**2)

            #  High acceleration near the collision is dangerous.
            if ego_accel > config.max_acceleration:
                score += config.weight_acceleration * (ego_accel - config.max_acceleration)

    return score


def lane_change_conflict_score(
    ego_traj: np.ndarray,
    agent_traj: np.ndarray,
    config: DangerScoreConfig
) -> float:
    """
     Calculating the Diversion Risk Rating

     Check if the two cars have any intention of changing course to the same lane.

    Args:
        ego_traj: Ego Trajectory
        agent_traj: Agent Trajectory

    Returns:
        Diversion hazard rating
    """
    score = 0.0

    for t in range(len(ego_traj)):
        ego_y = ego_traj[t, 1]
        agent_y = agent_traj[t, 1]

        ego_vy = ego_traj[t, -1] if ego_traj.shape[1] >= 4 else 0.0
        agent_vy = agent_traj[t, -1] if agent_traj.shape[1] >= 4 else 0.0

        #  Test the intent.
        ego_intent, ego_dir = detect_lane_change_intent(ego_vy, config)
        agent_intent, agent_dir = detect_lane_change_intent(agent_vy, config)

        #  If both cars have a diversional intent,
        if ego_intent and agent_intent:
            #  Check for diversion to the same lane.)
            if ego_dir != agent_dir:
                #  Calculate Distance
                dist = abs(ego_y - agent_y)
                if dist < config.adjacent_lane_threshold:
                    # It’s dangerous to change lanes in the same lane.
                    score += config.weight_lane_change_conflict

    return score


# ============================================================
# Auxiliary function: Hazard index for calculating a single segment trajectory
# ============================================================

def compute_single_trajectory_danger(
    ego_traj: np.ndarray,
    agent_traj: np.ndarray,
    config: DangerScoreConfig,
    traj_type: str = "future"
) -> Dict:
    """
     Calculate a hazard index for a single segment (historical or future)

    Args:
        ego_traj: Ego Trajectory (T, D)
        agent_traj: Agent Trajectory (T, D)
        config:  Hazard Rating Configuration
        traj_type: "history"  or "future",For marking

    Returns:
        The hazard digitized graph for this trajectories
    """
    #  Initialize component score (with torch  Version canonical 5  Balance Alignment)
    component_scores = {
        'ttc_score': 0.0,
        'distance_score': 0.0,
        'collision_score': 0.0,    #  Monitor only, not counted total(distance_score  Overwrite)
        'near_miss_score': 0.0,    #  Monitor only, not counted total
        'velocity_score': 0.0,
    }

    # TTC Analysis
    ttc_info = {
        'min_lon_ttc': np.inf,
        'min_lat_ttc': np.inf,
        'lon_ttc_sequence': [],
        'lat_ttc_sequence': [],
        'critical_timestep': -1
    }

    lane_info = {
        'lane_relationships': [],
        'lane_change_intents': [],
        'dominant_lane_rel': None
    }
    lane_rel_counts = {}

    for t in range(len(ego_traj)):
        ttc_result = compute_ttc_at_timestep(ego_traj[t], agent_traj[t], config)

        ttc_info['lon_ttc_sequence'].append(ttc_result['lon_ttc'])
        ttc_info['lat_ttc_sequence'].append(ttc_result['lat_ttc'])

        if ttc_result['lon_ttc'] < ttc_info['min_lon_ttc']:
            ttc_info['min_lon_ttc'] = ttc_result['lon_ttc']
            ttc_info['critical_timestep'] = t

        if ttc_result['lat_ttc'] < ttc_info['min_lat_ttc']:
            ttc_info['min_lat_ttc'] = ttc_result['lat_ttc']

        #  Cumulative TTC Hazard rating
        component_scores['ttc_score'] += ttc_danger_score(
            ttc_result['lon_ttc'],
            ttc_result['lat_ttc'],
            config
        ) / len(ego_traj)

        lane_rel = ttc_result['lane_relationship']
        lane_info['lane_relationships'].append(lane_rel)
        lane_rel_counts[lane_rel] = lane_rel_counts.get(lane_rel, 0) + 1
        lane_info['lane_change_intents'].append(ttc_result['lane_change_intent'])

    if lane_rel_counts:
        lane_info['dominant_lane_rel'] = max(lane_rel_counts, key=lane_rel_counts.get)

    #  Collision detection
    has_collision, min_distance, collision_t = collision_detection(
        ego_traj, agent_traj, config
    )

    collision_info = {
        'has_collision': has_collision,
        'min_distance': min_distance,
        'collision_timestep': collision_t
    }

    if has_collision:
        component_scores['collision_score'] = config.weight_collision * 10.0
    elif min_distance < config.near_miss_distance:
        component_scores['near_miss_score'] = config.weight_near_miss * \
            (config.near_miss_distance - min_distance) / \
            (config.near_miss_distance - config.collision_distance)

    component_scores['distance_score'] = distance_danger_score(min_distance, config)

    #  Speed is dangerous.
    component_scores['velocity_score'] = relative_velocity_danger_score(
        ego_traj, agent_traj, config
    )

    #  Calculate total points (and torch  Same version.:ttc + distance + velocity,collision/near_miss  Monitor only)
    total_score = (component_scores['ttc_score'] +
                   component_scores['distance_score'] +
                   component_scores['velocity_score'])

    return {
        'traj_type': traj_type,
        'total_score': total_score,
        'component_scores': component_scores,
        'ttc_info': ttc_info,
        'collision_info': collision_info,
        'lane_info': lane_info,
        'danger_level': classify_danger_level(total_score, config)
    }


# ============================================================
#  Main hazard rating function
# ============================================================

def compute_danger_score(
    ego_history: np.ndarray,
    ego_future: np.ndarray,
    agent_history: np.ndarray,
    agent_future: np.ndarray,
    config: DangerScoreConfig = None,
    dt: float = 0.1,
    verbose: bool = False
) -> Dict:
    """
     Calculate ego-agent Integrated hazard rating against trajectory, separation of history and future indicators

    This is...diffusion Primary function in training and reasoning.

    Args:
        ego_history: Ego Historical Trails (T_hist, D)
        ego_future:  Pending evaluation Ego Future trajectory (T_future, D)
        agent_history: Agent Historical Trails (T_hist, D)
        agent_future:  Pending evaluation Agent Future trajectory (T_future, D)
        config:  Hazard Rating Configuration
        dt:  Length of time (seconds))
        verbose: Whether to print a detailed rating

    Returns:
        Dictionary contains:
        - inherent_danger:  Risk index for historical trajectory (inherent risk in scenes))
        - outcome_danger:  Risk index for future trajectory (result risk))
        - svo_info: SVO Interactive analysis
        - avoidance_quality:  Avoid quality
    """
    if config is None:
        config = DangerScoreConfig()

    # 1.  Hazard index for historical trajectory calculation (inherent risk in scenes))
    inherent_danger = compute_single_trajectory_danger(
        ego_history, agent_history, config, traj_type="history"
    )

    # 2.  Hazard index for calculating future trajectory (outcome risk))
    outcome_danger = compute_single_trajectory_danger(
        ego_future, agent_future, config, traj_type="future"
    )

    # 3.  Calculate the quality of the deviation
    #  Avoid quality = 1 - outcome_danger / inherent_danger( If history is at risk,)
    if inherent_danger['total_score'] > 0:
        avoidance_quality = 1.0 - np.clip(
            outcome_danger['total_score'] / inherent_danger['total_score'],
            0, 1
        )
    else:
        #  History is not risky, and quality is the same if there is no risk in the future 1, Otherwise, it’s negative.
        if outcome_danger['total_score'] > 0:
            avoidance_quality = -outcome_danger['total_score']  #  Negative values are a risk.
        else:
            avoidance_quality = 1.0

    # 4. SVO  Interactive analysis (based on history)+ Future)
    svo_info = compute_pair_svo(
        ego_history, ego_future,
        agent_history, agent_future,
        config
    )

    #  Prepare results
    result = {
        #  Dissociating hazard index
        'inherent_danger': inherent_danger,
        'outcome_danger': outcome_danger,
        'avoidance_quality': avoidance_quality,

        # SVO  Information
        'svo_info': svo_info,

        # Simplification of total points (optional, for quick comparison))
        'total_score': inherent_danger['total_score'] + outcome_danger['total_score'],

        #  Hazard level based on historical risk (situation per se level of risk))
        'danger_level': inherent_danger['danger_level'],

        #  Merge information for past code compatibility
        'ttc_info': outcome_danger['ttc_info'],
        'collision_info': outcome_danger['collision_info'],
        'lane_info': outcome_danger['lane_info'],
        'component_scores': {
            'inherent_ttc': inherent_danger['component_scores']['ttc_score'],
            'outcome_ttc': outcome_danger['component_scores']['ttc_score'],
            'inherent_distance': inherent_danger['component_scores']['distance_score'],
            'outcome_distance': outcome_danger['component_scores']['distance_score'],
        }
    }

    if verbose:
        print_danger_score_report(result)

    return result


def classify_danger_level(score: float, config: DangerScoreConfig) -> str:
    """
     Classification of hazard rating as discrete

    Args:
        score:  Total risk rating
        config:  Configure Parameters

    Returns:
         Hazard Class String
    """
    # Threshold based on near-miss  Actual score range under the paradigm(max ~10)
    if score >= 6.0:
        return 'critical'
    elif score >= 3.0:
        return 'high'
    elif score >= 1.0:
        return 'medium'
    elif score > 0:
        return 'low'
    else:
        return 'safe'


def print_danger_score_report(result: Dict):
    """ Print detailed hazard rating report (separate history and future))"""
    print('\n' + '='*60)
    print(' Hazard rating report')
    print('='*60)

    #  Show hazard index for separation
    print('\n===  Hazard index decomposition ===')
    inherent = result['inherent_danger']
    outcome = result['outcome_danger']

    print(f'\n[ Historical trajectory hazard index (inherent_danger)]')
    print(f'   Total: {inherent["total_score"]:.2f}')
    print(f'   Hazard level: {inherent["danger_level"].upper()}')
    print(f'   Minimum Distance: {inherent["collision_info"]["min_distance"]:.2f}m')
    print(f'  TTC Analysis:')
    print(f'    -  Minimum Vertical TTC: {inherent["ttc_info"]["min_lon_ttc"]:.2f}s')
    print(f'    -  Minimum Horizontal TTC: {inherent["ttc_info"]["min_lat_ttc"]:.2f}s')

    print(f'\n[ Future trajectory hazard index (outcome_danger)]')
    print(f'   Total: {outcome["total_score"]:.2f}')
    print(f'   Hazard level: {outcome["danger_level"].upper()}')
    print(f'   Minimum Distance: {outcome["collision_info"]["min_distance"]:.2f}m')
    print(f'  TTC Analysis:')
    print(f'    -  Minimum Vertical TTC: {outcome["ttc_info"]["min_lon_ttc"]:.2f}s')
    print(f'    -  Minimum Horizontal TTC: {outcome["ttc_info"]["min_lat_ttc"]:.2f}s')
    if outcome["collision_info"]["has_collision"]:
        print(f'    -  Collision time step: {outcome["collision_info"]["collision_timestep"]}')

    print(f'\n[ Avoid quality]')
    print(f'  avoidance_quality: {result["avoidance_quality"]:.3f}')
    print(f'  (1.0 =  Perfectly avoided., 0.0 = Not improved, <0 =  Creating risk)')

    #  Component Score
    print('\n---  Component scoring ---')
    print('\n History Component:')
    for name, score in inherent['component_scores'].items():
        if score > 0:
            print(f'  {name}: {score:.2f}')
    print('\n Future Component:')
    for name, score in outcome['component_scores'].items():
        if score > 0:
            print(f'  {name}: {score:.2f}')

    # SVO  Analysis
    if 'svo_info' in result:
        print('\n--- SVO  Analysis (unit round-cum-segregation model))---')
        svo = result['svo_info']

        # SVO  Angles and Types
        print(f'  Ego SVO  Angle: {svo["ego_svo_angle_deg"]:.1f}° ({svo["ego_svo_type"]})')
        print(f'  Agent SVO  Angle: {svo["agent_svo_angle_deg"]:.1f}° ({svo["agent_svo_type"]})')
        print(f'  SVO Aerometrically poor: {svo["svo_angle_diff"]:.1f}°')

        #  Behaviour statistics
        ego_svo = svo['ego_svo']
        agent_svo = svo['agent_svo']

        print(f'\n  Ego  Behaviour statistics:')
        print(f'    -  Unit weight: x={ego_svo["x_weight"]:.3f}, y={ego_svo["y_weight"]:.3f}')
        print(f'    -  Original cumulative value: x_raw={ego_svo["x_raw"]:.2f}, y_raw={ego_svo["y_raw"]:.2f}')
        print(f'    -  Behavioural intensity(norm): {ego_svo["norm"]:.2f}')
        print(f'    -  Number of rows allowed: {ego_svo["yield_count"]}')
        print(f'    -  Number of robberies: {ego_svo["aggressive_count"]}')
        print(f'    -  Number of waivers: {ego_svo["avoidance_count"]}')
        print(f'    -  Social force: {ego_svo["social_force_magnitude"]:.2f}')

        print(f'\n  Agent  Behaviour statistics:')
        print(f'    -  Unit weight: x={agent_svo["x_weight"]:.3f}, y={agent_svo["y_weight"]:.3f}')
        print(f'    -  Original cumulative value: x_raw={agent_svo["x_raw"]:.2f}, y_raw={agent_svo["y_raw"]:.2f}')
        print(f'    -  Behavioural intensity(norm): {agent_svo["norm"]:.2f}')
        print(f'    -  Number of rows allowed: {agent_svo["yield_count"]}')
        print(f'    -  Number of robberies: {agent_svo["aggressive_count"]}')
        print(f'    -  Number of waivers: {agent_svo["avoidance_count"]}')
        print(f'    -  Social force: {agent_svo["social_force_magnitude"]:.2f}')

        #  Interactive indicators
        print(f'\n   Interactive indicators:')
        print(f'    -  Cooperation scores: {svo["cooperation_score"]:.3f}')
        print(f'    -  Conflict tendencies: {svo["conflict_tendency"]:.3f}')
        print(f'    -  Conflict intensity: {svo["conflict_intensity"]:.3f}')
        print(f'    -  Interactive Type: {svo["interaction_type"]}')


# ============================================================
# Diffusion Guide Tool Functions
# ============================================================

def svo_angle_to_weights(svo_angle_deg: float) -> Tuple[float, float]:
    """
     From SVO  Angle the weight of the unit of measure

     On a circle, natural satisfaction.:
    - x = cos(θ)
    - y = sin(θ)

    This function is used for diffusion  Medium:
    1.  Adjust angle θ_new = θ + Δθ
    2.  Use this function to get new weights (x_new, y_new)
    3. Weighted reward

    Args:
        svo_angle_deg: SVO  Angle (degrees))

    Returns:
        (x_weight, y_weight):  weight on a circle
    """
    svo_angle_rad = np.deg2rad(svo_angle_deg)
    x_weight = np.cos(svo_angle_rad)
    y_weight = np.sin(svo_angle_rad)
    return x_weight, y_weight


def compute_svo_reward(
    self_payoff: float,
    other_payoff: float,
    svo_angle_deg: float
) -> float:
    """
     Based on SVO  Angle Calculator reward

    Reward = x × self_payoff + y × other_payoff
    of which x = cos(θ), y = sin(θ)

    Args:
        self_payoff:  Self-interest (e.g. speed, comfort))
        other_payoff: The interests of others (e.g., the safety of others, the comfort of others))
        svo_angle_deg: SVO  Angle (degrees))

    Returns:
        Weighted reward
    """
    x, y = svo_angle_to_weights(svo_angle_deg)
    reward = x * self_payoff + y * other_payoff
    return reward


def compute_danger_gradient(
    ego_future: np.ndarray,
    agent_future: np.ndarray,
    ego_history: np.ndarray,
    agent_history: np.ndarray,
    config: DangerScoreConfig = None,
    epsilon: float = 0.1
) -> Tuple[np.ndarray, np.ndarray]:
    """
     Calculates the gradient of the hazard rating to the trajectory position

    For diffusion Model’s Catalog Guide.

    Args:
        ego_future: Ego Future trajectory (T, D)
        agent_future: Agent Future trajectory (T, D)
        ego_history: Ego Historical trajectory (for context))
        agent_history: Agent Historical trajectory (for context))
        config:  Configure Parameters
        epsilon:  Limited difference in step

    Returns:
        (ego Gradient, agent Gradient)
    """
    if config is None:
        config = DangerScoreConfig()

    ego_gradient = np.zeros_like(ego_future[:, :2])  #  Only x, y
    agent_gradient = np.zeros_like(agent_future[:, :2])

    #  Calculate base rating
    base_result = compute_danger_score(
        ego_history, ego_future, agent_history, agent_future, config
    )
    base_score = base_result['total_score']

    #  Calculate ego Trail Gradient
    for t in range(len(ego_future)):
        for dim in range(2):  # x, y
            #  Disturbing position
            ego_perturbed = ego_future.copy()
            ego_perturbed[t, dim] += epsilon

            #  Calculating New Ratings
            new_result = compute_danger_score(
                ego_history, ego_perturbed, agent_history, agent_future, config
            )

            #  Gradient = ( New Rating -  Basic Rating) / epsilon
            ego_gradient[t, dim] = (new_result['total_score'] - base_score) / epsilon

    #  Calculate agent Trail Gradient
    for t in range(len(agent_future)):
        for dim in range(2):  # x, y
            agent_perturbed = agent_future.copy()
            agent_perturbed[t, dim] += epsilon

            new_result = compute_danger_score(
                ego_history, ego_future, agent_history, agent_perturbed, config
            )

            agent_gradient[t, dim] = (new_result['total_score'] - base_score) / epsilon

    return ego_gradient, agent_gradient


def batch_compute_danger_scores(
    ego_futures: np.ndarray,
    agent_futures: np.ndarray,
    ego_history: np.ndarray,
    agent_history: np.ndarray,
    config: DangerScoreConfig = None
) -> np.ndarray:
    """
     Batch calculation trajectory hazard rating

    For reward of weighted regression or filtering.

    Args:
        ego_futures: Ego Batch of future tracks (B, T, D)
        agent_futures: Agent Batch of future tracks (B, T, D)
        ego_history:  Single Ego Historical Trails (T_hist, D)
        agent_history:  Single Agent Historical Trails (T_hist, D)
        config:  Configure Parameters

    Returns:
         Hazard Rating Group (B,)
    """
    if config is None:
        config = DangerScoreConfig()

    batch_size = len(ego_futures)
    scores = np.zeros(batch_size)

    for i in range(batch_size):
        result = compute_danger_score(
            ego_history, ego_futures[i],
            agent_history, agent_futures[i],
            config
        )
        scores[i] = result['total_score']

    return scores


# ============================================================
#  Test Functions
# ============================================================

def test_danger_score():
    """ Test hazard rating calculation"""
    print(" Testing hazard scoring module...")

    config = DangerScoreConfig()

    #  Create Test Tray
    # Ego: We’re moving at constant speed.
    ego_hist = np.zeros((20, 5))
    ego_hist[:, 0] = np.linspace(-20, 0, 20)  # x: -20  Present. 0
    ego_hist[:, 3] = 10.0  # vx = 10 m/s

    ego_fut = np.zeros((30, 5))
    ego_fut[:, 0] = np.linspace(0, 30, 30)  # x: 0  Present. 30
    ego_fut[:, 3] = 10.0  # vx = 10 m/s

    # Agent:  Forward, slower.)
    agent_hist = np.zeros((20, 5))
    agent_hist[:, 0] = np.linspace(0, 20, 20)  # x: 0  Present. 20
    agent_hist[:, 3] = 8.0  # vx = 8 m/s

    agent_fut = np.zeros((30, 5))
    agent_fut[:, 0] = np.linspace(20, 44, 30)  # x: 20  Present. 44
    agent_fut[:, 3] = 8.0  # vx = 8 m/s

    print("\n===  Test scene 1: Ego Getting closer to the slower.agent( Same lane.)===")
    result = compute_danger_score(
        ego_hist, ego_fut, agent_hist, agent_fut, config, verbose=True
    )

    #  Test collision scene
    print("\n===  Test scene 2:  Collision trajectory ===")
    agent_fut_collision = np.zeros((30, 5))
    agent_fut_collision[:, 0] = np.linspace(20, 25, 30)  # x: 20  Present. 25( Slower)
    agent_fut_collision[:, 1] = np.linspace(0, 0, 30)    # y: 0( Same lane.)

    result = compute_danger_score(
        ego_hist, ego_fut, agent_hist, agent_fut_collision, config, verbose=True
    )

    #  Test the next-door scene.
    print("\n===  Test scene 3: Adjacent lane (inverted intent))===")
    agent_fut_adjacent = np.zeros((30, 5))
    agent_fut_adjacent[:, 0] = np.linspace(20, 50, 30)
    agent_fut_adjacent[:, 1] = np.linspace(3.5, 3.5, 30)  # y: 3.5m Offset (near lanes))
    agent_fut_adjacent[:, 3] = 10.0  # vx = 10 m/s
    agent_fut_adjacent[:, 4] = 0.0   # vy = 0(No horizontal speed)

    result = compute_danger_score(
        ego_hist, ego_fut, agent_hist, agent_fut_adjacent, config, verbose=True
    )

    #  Test the scene of the alternation conflict
    print("\n===  Test scene 4:  Conflict of diversion ===")
    agent_fut_lanechange = np.zeros((30, 5))
    agent_fut_lanechange[:, 0] = np.linspace(20, 50, 30)
    agent_fut_lanechange[:, 1] = np.linspace(3.5, -1.0, 30)  # y:  From left to left.ego Drive
    agent_fut_lanechange[:, 3] = 10.0
    agent_fut_lanechange[:, 4] = -0.8  # vy:  Right-Directed Diverse

    result = compute_danger_score(
        ego_hist, ego_fut, agent_hist, agent_fut_lanechange, config, verbose=True
    )

    print("\n===  Test Gradient Calculation ===")
    ego_grad, agent_grad = compute_danger_gradient(
        ego_fut, agent_fut_collision, ego_hist, agent_hist, config
    )
    print(f"Ego Gradient Shape: {ego_grad.shape}")
    print(f"Ego Maximum gradient: {np.abs(ego_grad).max():.2f}")
    print(f"Agent Gradient Shape: {agent_grad.shape}")
    print(f"Agent Maximum gradient: {np.abs(agent_grad).max():.2f}")

    print("\n All tests completed.!")


if __name__ == "__main__":
    test_danger_score()
