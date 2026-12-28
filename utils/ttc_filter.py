"""
TTC (Time To Collision)  Filter Module

 Used to screen around vehicles with collision risk.
 Calculate Horizontal TTC and vertically TTC, Filter side vehicles according to the filter logic.

 Description of data format (based on 12D Characteristics):
- pkl File DataFrame Organisation:
  - POLYLINE_FEATURES: shape=(N, 12)  Characteristics of all nodes
    - [0:2] x_start, y_start - segment Start
    - [2:4] x_end, y_end - segment End of the line.
    - [4] heading_start
    - [5] heading_end
    - [6] normalized_timestamp
    - [7] v_start -  Start speed
    - [8] v_end -  End speed
    - [9] subgraph_ID
    - [10] start_time
    - [11] end_time
  - TRAJ_ID_TO_INDICES: Dictionary, Trail ID Map to Node Index (ID=0 Yes.ego,ID>=1 Yes.agents)
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List, Dict, Optional, Union

_THIS_FILE = Path(os.path.abspath(__file__))
_GNN_ROOT = next(
    (parent for parent in _THIS_FILE.parents if (parent / "config.py").exists()),
    _THIS_FILE.parent,
)

import sys
if str(_GNN_ROOT) not in sys.path:
    sys.path.insert(0, str(_GNN_ROOT))

import config

# Danger score import — used for gt_future_danger filtering at dataset build time
try:
    from danger_score import compute_danger_score as _compute_danger_score
    DANGER_SCORE_AVAILABLE = True
except ImportError:
    try:
        from danger_score import compute_danger_score as _compute_danger_score
        DANGER_SCORE_AVAILABLE = True
    except ImportError:
        _compute_danger_score = None
        DANGER_SCORE_AVAILABLE = False

# NuPlan imports for agent future extraction
try:
    from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
    from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
    NUPLAN_AVAILABLE = True
except ImportError as e:
    print(f"[INFO] NuPlan scenario builder not available: {e}")
    print("[INFO] Agent futures will not be extracted from NuPlan. Using None instead.")
    NUPLAN_AVAILABLE = False


# ============================================================
#  Configure Parameters
# ============================================================

class TTCConfig:
    """TTC Filter Configuration Parameters"""

    #  Vertical TTC Threshold (sec))
    #  Beyond this value, longitudinal distance is considered sufficiently long to be without collision risk
    LONGITUDINAL_TTC_THRESHOLD: float = 5.0

    #  Horizontal TTC Threshold (sec))
    #  Beyond this value is considered long enough to have a long horizontal distance and no collision risk
    LATERAL_TTC_THRESHOLD: float = 2.0

    #  Consideration of vehicle sizes
    # True:  Calculate using vehicle boundary frames
    # False:  Calculate using a physical distance
    CONSIDER_VEHICLE_SIZE: bool = False

    #  Vehicle-sized buffer zone (m))
    #  Calculating TTC Add a safe margin between times
    VEHICLE_SIZE_BUFFER: float = 0.5


class TimeWindowConfig:
    """ Time window configuration parameters"""

    #  Frame Rate (Hz)
    DISCRETE_SIZE: int = 10

    #  Historical Time Window ( sec)
    PAST_TIME_HORIZON: float = 4.0

    #  Future Time Window ( sec)
    FUTURE_TIME_HORIZON: float = 6.0

    #  History frame
    NUM_PAST_POSES: int = 40  # 4s * 10Hz

    #  Future Frames
    NUM_FUTURE_POSES: int = 60  # 6s * 10Hz


# ============================================================
#  Site Selection Configuration -  Modify the scene here to handle
# ============================================================

class ScenarioConfig:
    """ Site Selection Configuration"""

    #  Data Directory -  Pointing to official processed_data
    DATA_DIR: str = config.PROCESSED_DATA_DIR

    #  Single scene file name (set as None handles the entire directory)
    #  Modify here to switch different scenes
    SINGLE_FILE: Optional[str] = None

    #  Output Directory (Save txt Outcome document)
    OUTPUT_DIR: str = config.TTC_FILTER_RESULTS_DIR

    #  Select pair Data Output Directory (to save for diffusion Trained.pkl Documentation)
    SELECTED_PAIR_DIR: str = config.DANGER_PAIR_SCENARIOS_DIR

    #  Maximum number of files processed(None Means All Processing)
    MAX_FILES: Optional[int] = None


# ============================================================
#  Data Load
# ============================================================

def load_feature_file(file_path: Union[str, Path]) -> pd.DataFrame:
    """ Load single feature file"""
    return pd.read_pickle(file_path)


def get_available_scenarios(data_dir: str) -> List[str]:
    """ Get all available scene files in the data directory"""
    data_dir = Path(data_dir)
    pkl_files = sorted([f.name for f in data_dir.glob("*.pkl")])
    return pkl_files


def extract_trajectory_from_polyline(
    polyline_features: np.ndarray,
    start_idx: int,
    end_idx: int
) -> np.ndarray:
    """
     From polyline Extract track point in feature

    Args:
        polyline_features: shape=(N, 12) , and then click the
        start_idx:  Initial Index
        end_idx:  End Index

    Returns:
        trajectory: shape=(num_points, 2)  Track array
    """
    nodes = polyline_features[start_idx:end_idx + 1]
    #  Every node is segment, Need to re-establish trajectory points
    x_coords = np.concatenate([nodes[:, 0], [nodes[-1, 2]]])
    y_coords = np.concatenate([nodes[:, 1], [nodes[-1, 3]]])
    return np.stack([x_coords, y_coords], axis=1)


def extract_speed_from_polyline(
    polyline_features: np.ndarray,
    start_idx: int,
    end_idx: int,
    trajectory: np.ndarray
) -> np.ndarray:
    """
     From polyline Specially extract speed and convert to speed vector

    Args:
        polyline_features: shape=(N, 12) , and then click the
        start_idx:  Initial Index
        end_idx:  End Index
        trajectory:  Corresponding track point arrays

    Returns:
        velocities: shape=(num_points, 2)  Speed vector array
    """
    nodes = polyline_features[start_idx:end_idx + 1]
    v_start = nodes[:, 7]
    v_end = nodes[:, 8]
    speeds = np.concatenate([[v_start[0]], v_end])

    #  Calculate speed direction
    if len(trajectory) > 1:
        dx = np.diff(trajectory[:, 0], prepend=trajectory[0, 0])
        dy = np.diff(trajectory[:, 1], prepend=trajectory[0, 1])
        direction = np.arctan2(dy, dx)
        vx = speeds * np.cos(direction)
        vy = speeds * np.sin(direction)
    else:
        vx = np.zeros(len(speeds))
        vy = np.zeros(len(speeds))

    return np.stack([vx, vy], axis=1)


def load_and_prepare_data(file_path: str) -> Dict:
    """
     Load data and prepare TTC Format required for calculation

    Args:
        file_path: pkl File Path

    Returns:
         Organisation ego_data, agents_data, num_frames Dictionary for information
    """
    df = load_feature_file(file_path)
    polyline_features = df.iloc[0]['POLYLINE_FEATURES']
    traj_indices = df.iloc[0]['TRAJ_ID_TO_INDICES']

    #  Ripping ego Trajectory (ID=0)
    ego_start, ego_end = traj_indices[0]
    ego_traj = extract_trajectory_from_polyline(polyline_features, ego_start, ego_end)
    ego_vel = extract_speed_from_polyline(polyline_features, ego_start, ego_end, ego_traj)
    num_frames = len(ego_traj)

    #  Calculate ego heading
    dx = np.diff(ego_traj[:, 0], prepend=ego_traj[0, 0])
    dy = np.diff(ego_traj[:, 1], prepend=ego_traj[0, 1])
    ego_heading = np.arctan2(dy, dx)

    ego_data = np.stack([
        ego_traj[:, 0], ego_traj[:, 1],
        ego_heading,
        ego_vel[:, 0], ego_vel[:, 1]
    ], axis=1)

    #  Ripping agents Trajectory (ID >= 1)
    agent_ids = sorted([k for k in traj_indices.keys() if k > 0])
    agents_data = []
    agent_valid_ids = []

    for aid in agent_ids:
        start, end = traj_indices[aid]
        traj = extract_trajectory_from_polyline(polyline_features, start, end)

        if len(traj) != num_frames:
            continue

        vel = extract_speed_from_polyline(polyline_features, start, end, traj)

        dx = np.diff(traj[:, 0], prepend=traj[0, 0])
        dy = np.diff(traj[:, 1], prepend=traj[0, 1])
        heading = np.arctan2(dy, dx)

        agent_data = np.stack([
            traj[:, 0], traj[:, 1],
            heading,
            vel[:, 0], vel[:, 1]
        ], axis=1)

        agents_data.append(agent_data)
        agent_valid_ids.append(aid)

    return {
        'ego_data': ego_data,
        'agents_data': agents_data,
        'agent_ids': agent_valid_ids,
        'num_frames': num_frames,
        'file_name': Path(file_path).name
    }


# ============================================================
# TTC  Calculate
# ============================================================

def compute_ttc_1d(distance: float, relative_velocity: float) -> float:
    """
     Calculate 1-D TTC

    Args:
        distance:  Distance
        relative_velocity:  Relative speed (departure is positive, close to negative))

    Returns:
        TTC Value,inf It means it won’t crash.
    """
    if relative_velocity >= 0:
        return np.inf
    return abs(distance / relative_velocity)


def compute_longitudinal_lateral_ttc(
    agent_x: float,
    agent_y: float,
    agent_vx: float,
    agent_vy: float,
    ego_vx: float = 0.0,
    ego_vy: float = 0.0,
    consider_size: bool = False,
    agent_length: float = 4.0,
    agent_width: float = 2.0,
    ego_length: float = 4.5,
    ego_width: float = 2.0,
    buffer: float = 0.0
) -> Tuple[float, float]:
    """
     Calculate the vertical of the single frame TTC and horizontal TTC

     Coordinate System:ego Coordinate System,X Axe Finger Forward,Y Axes to the left
    """
    rel_vx = agent_vx - ego_vx
    rel_vy = agent_vy - ego_vy

    if consider_size:
        ego_front = ego_length / 2 + buffer
        ego_rear = -ego_length / 2 - buffer
        ego_left = ego_width / 2 + buffer
        ego_right = -ego_width / 2 - buffer

        agent_front = agent_x + agent_length / 2
        agent_rear = agent_x - agent_length / 2
        agent_left = agent_y + agent_width / 2
        agent_right = agent_y - agent_width / 2

        if agent_rear > ego_front:
            longitudinal_dist = agent_rear - ego_front
        elif agent_front < ego_rear:
            longitudinal_dist = ego_rear - agent_front
        else:
            longitudinal_dist = 0.0

        if agent_right > ego_left:
            lateral_dist = agent_right - ego_left
        elif agent_left < ego_right:
            lateral_dist = ego_right - agent_left
        else:
            lateral_dist = 0.0
    else:
        longitudinal_dist = agent_x
        lateral_dist = agent_y

    #  Vertical TTC
    if longitudinal_dist > 0:
        longitudinal_ttc = compute_ttc_1d(longitudinal_dist, rel_vx)
    elif longitudinal_dist < 0:
        longitudinal_ttc = compute_ttc_1d(abs(longitudinal_dist), -rel_vx)
    else:
        longitudinal_ttc = 0.0

    #  Horizontal TTC
    if lateral_dist > 0:
        lateral_ttc = compute_ttc_1d(lateral_dist, rel_vy)
    elif lateral_dist < 0:
        lateral_ttc = compute_ttc_1d(abs(lateral_dist), -rel_vy)
    else:
        lateral_ttc = 0.0

    return longitudinal_ttc, lateral_ttc


def compute_agent_ttc_sequence(
    agent_data: np.ndarray,
    ego_data: np.ndarray,
    config: TTCConfig
) -> Tuple[np.ndarray, np.ndarray]:
    """
     Calculate individual agent In all the frames.TTC Sequence

    Args:
        agent_data: shape=(num_frames, 5) [x, y, heading, vx, vy]
        ego_data: shape=(num_frames, 5)
        config: TTC Configure

    Returns:
        (longitudinal_ttc_seq, lateral_ttc_seq)
    """
    num_frames = agent_data.shape[0]
    lon_ttc_seq = np.zeros(num_frames)
    lat_ttc_seq = np.zeros(num_frames)

    for t in range(num_frames):
        lon_ttc, lat_ttc = compute_longitudinal_lateral_ttc(
            agent_data[t, 0], agent_data[t, 1],
            agent_data[t, 3], agent_data[t, 4],
            ego_data[t, 3], ego_data[t, 4],
            consider_size=config.CONSIDER_VEHICLE_SIZE,
            buffer=config.VEHICLE_SIZE_BUFFER
        )
        lon_ttc_seq[t] = lon_ttc
        lat_ttc_seq[t] = lat_ttc

    return lon_ttc_seq, lat_ttc_seq


# ============================================================
#  Filter Logic
# ============================================================

def is_monotonic_increasing(arr: np.ndarray) -> bool:
    """To determine whether the array is not strictly monotronized"""
    if len(arr) <= 1:
        return True
    if np.all(np.isinf(arr)):
        return True
    return np.all(np.diff(arr) >= 0)


def check_dimension_risk(ttc_seq: np.ndarray, threshold: float) -> bool:
    """
     Check for a dimension.TTC Existence of risk

     Filter Logic:
    -  Logic one: All TTC > Threshold → No risk
    -  Logic II:TTC Unstrictly single-tone incremental → No risk

    Returns:
        True Indicate risk,False Means no risk
    """
    all_above_threshold = np.all(ttc_seq > threshold)
    monotonic_increasing = is_monotonic_increasing(ttc_seq)
    no_risk = all_above_threshold or monotonic_increasing
    return not no_risk


# ============================================================
#  Chile Agent Select Logic
# ============================================================

class PairSelectionConfig:
    """ Chile agent pair Select Configuration"""

    #  Improvised vehicle speed threshold (m/s)
    #  Less than this rate is considered to be static and not subject to research
    STATIC_SPEED_THRESHOLD: float = 0.5

    # Ego Geostationary velocity threshold (m/s)
    #  Less than this rate ego We’re approaching static in our time window, skipping the scene.
    #  Reason:TTC Filter Only Check agent Speed, no check.ego Speed;ego When I’m still danger_scale
    #  Conditional encoder output is severely out of line with training distribution, producing poor results
    EGO_STATIC_SPEED_THRESHOLD: float = 0.5

    # GT Risk threshold for future trajectory(tent score  Mark)
    #  Description below this value ego Yes.GT The future is a safe sample of the risk that has been successfully averted and should not be included in the training set
    #  Reason:TTC The selection is based on historical proximity, not guaranteed.GT The future is dangerous; a lot of samples GT danger Close 0
    #
    # ⚠️ tent score  Annotations(v4.0+):
    #   -  Old score: Collision=100,The collision was a very high score. → Threshold required 15.0
    #   - tent score: Collision=0,near-miss(3m)=3.0, Highest 8 → The threshold value should read 0.5
    #    Use old threshold 15.0 It’s gonna cause... tent score  All samples below have been rejected..
    MIN_GT_FUTURE_DANGER: float = 0.5

    #  Definition of the front area (m)
    # X > This value is considered to be ahead agent
    FRONT_REGION_THRESHOLD: float = 0.0

    # TTC Frame range to be used in calculating
    #  Select Last N The smallest frame TTC As an indicator of urgency
    TTC_EVAL_FRAMES: int = 10

    # Yeah, right on the driveway.:heading angle threshold (deg) and minimum front distance (m)
    # In ego-centric frame ego heading≈0; opposite-lane oncoming agents have heading≈π.
    # Agents with |rel_heading| > ONCOMING_HEADING_THRESHOLD_DEG AND x > ONCOMING_MIN_FRONT_DIST
    # are excluded — they are normal oncoming traffic, not same-lane danger scenarios.
    ONCOMING_HEADING_THRESHOLD_DEG: float = 150.0
    ONCOMING_MIN_FRONT_DIST: float = 3.0


def compute_agent_metrics(result: Dict, ego_data: np.ndarray, config: PairSelectionConfig) -> Dict:
    """
     Calculate for agent Selected indicators

    Args:
        result:  Single agent It’s...TTC Calculate results
        ego_data: ego Vehicle data
        config: pair Select Configuration

    Returns:
        Dictionary containing indicators
    """
    agent_data = result['agent_data']
    lon_ttc = result['lon_ttc']
    lat_ttc = result['lat_ttc']

    #  Calculate agent Average speed
    vx_mean = np.mean(np.abs(agent_data[:, 3]))
    vy_mean = np.mean(np.abs(agent_data[:, 4]))
    total_speed = np.sqrt(vx_mean**2 + vy_mean**2)
    is_static = total_speed < config.STATIC_SPEED_THRESHOLD

    #  Calculate agent Position (Final Frame))
    final_x = agent_data[-1, 0]
    final_y = agent_data[-1, 1]
    is_front = final_x > config.FRONT_REGION_THRESHOLD

    # - Check the driveway.:ego-centric frame Medium ego heading≈0,Yes, the car.heading≈π
    agent_heading_last = float(agent_data[-1, 2])
    rel_heading_abs = abs(agent_heading_last) % (2 * np.pi)
    if rel_heading_abs > np.pi:
        rel_heading_abs = 2 * np.pi - rel_heading_abs  # normalize to [0, π]
    is_oncoming_opposite = (
        rel_heading_abs > np.deg2rad(config.ONCOMING_HEADING_THRESHOLD_DEG)
        and final_x > config.ONCOMING_MIN_FRONT_DIST
    )

    #  Calculate Minimum TTC( Within the evaluation frame)
    eval_start = max(0, len(lon_ttc) - config.TTC_EVAL_FRAMES)
    lon_ttc_eval = lon_ttc[eval_start:]
    lat_ttc_eval = lat_ttc[eval_start:]

    lon_ttc_min = np.min(lon_ttc_eval[np.isfinite(lon_ttc_eval)]) if np.any(np.isfinite(lon_ttc_eval)) else np.inf
    lat_ttc_min = np.min(lat_ttc_eval[np.isfinite(lat_ttc_eval)]) if np.any(np.isfinite(lat_ttc_eval)) else np.inf

    #  Synthesis TTC Indicator (maximized value of two dimensions))
    combined_ttc = min(lon_ttc_min, lat_ttc_min)

    #  Double risk marker
    dual_risk = result['lon_risk'] and result['lat_risk']

    return {
        'agent_id': result['agent_id'],
        'is_static': is_static,
        'is_front': is_front,
        'is_oncoming_opposite': is_oncoming_opposite,
        'lon_ttc_min': lon_ttc_min,
        'lat_ttc_min': lat_ttc_min,
        'combined_ttc': combined_ttc,
        'dual_risk': dual_risk,
        'total_speed': total_speed,
        'final_x': final_x,
        'final_y': final_y
    }


def _compute_gt_future_danger(
    scenario_result: Dict,
    original_df: pd.DataFrame,
    selected_agent_data: np.ndarray,
    time_window_config: 'TimeWindowConfig' = None,
    dt: float = 0.1
) -> float:
    """
     Calculate ego GT Future Tracks Check agent Hazard score for filtering low-quality samples during data set construction.

     Original read in this function GROUND_TRUTH It’s a frame-by-frame shift. (dx, dy),It’s up below. cumsum Revert absolute coordinates.
    (Be careful with the distinction.:save_selected_pair_data The one who dropped the plate. danger_pair['ego_future_gt']  Already.** Absolute location** (T,5),
     The incremental is the source data form here..)
    agent_future  Could not access existing data, instead of a constant-speed extrapolation as a approximation.

    ⚠️  Known close error:agent The actual brakes or shifts, and the constant-speed push overestimates the hazard (i.e. predicts collision but
    GT  Actually, near-miss). Add alternative judgment to this: if constant speed push leads to collision(min_dist < 2m),
     Change min_dist ∈ [1.0, 6.0m]  As a condition for adoption, not as a direct refusal.

    Returns:
        outcome_danger['total_score'], Returns when calculation failed 0.0
    """
    if not DANGER_SCORE_AVAILABLE:
        return 0.0

    if time_window_config is None:
        time_window_config = TimeWindowConfig()

    try:
        ground_truth = original_df.iloc[0].get('GROUND_TRUTH') if 'GROUND_TRUTH' in original_df.columns else None
        if ground_truth is None:
            return 0.0

        gt_2d = ground_truth[0] if ground_truth.ndim == 3 else ground_truth
        n_future = time_window_config.NUM_FUTURE_POSES
        if len(gt_2d) < n_future:
            pad = np.zeros((n_future - len(gt_2d), 2))
            gt_2d = np.concatenate([gt_2d, pad], axis=0)
        else:
            gt_2d = gt_2d[:n_future]

        # ego_history  Take the last NUM_PAST_POSES  Frame
        ego_data = scenario_result['ego_data']
        n_past = time_window_config.NUM_PAST_POSES
        ego_hist = ego_data[-n_past:] if len(ego_data) >= n_past else ego_data

        # Revert ego  Absolute position (accumulation of increments))
        start_pos = ego_hist[-1, :2]
        ego_future_abs = np.zeros((n_future, 5))
        ego_future_abs[0, :2] = start_pos + gt_2d[0]
        for t in range(1, n_future):
            ego_future_abs[t, :2] = ego_future_abs[t - 1, :2] + gt_2d[t]

        dx = np.diff(ego_future_abs[:, 0], prepend=ego_hist[-1, 0])
        dy = np.diff(ego_future_abs[:, 1], prepend=ego_hist[-1, 1])
        ego_future_abs[:, 2] = np.arctan2(dy, dx)
        ego_future_abs[:, 3] = dx / dt
        ego_future_abs[:, 4] = dy / dt

        # agent  History takes the last NUM_PAST_POSES  Frame
        agent_hist = selected_agent_data[-n_past:] if len(selected_agent_data) >= n_past else selected_agent_data

        # Heat-out. agent  Future trajectory
        last = agent_hist[-1]  # [x, y, heading, vx, vy]
        agent_future = np.zeros((n_future, 5))
        for t in range(n_future):
            agent_future[t, 0] = last[0] + last[3] * (t + 1) * dt
            agent_future[t, 1] = last[1] + last[4] * (t + 1) * dt
            agent_future[t, 2] = last[2]
            agent_future[t, 3] = last[3]
            agent_future[t, 4] = last[4]

        #  Calculate min_dist( Alternative judgement)
        ego_xy   = ego_future_abs[:, :2]
        agent_xy = agent_future[:, :2]
        min_dist = float(np.linalg.norm(ego_xy - agent_xy, axis=1).min())

        #  If constant speed pushes off and results in collisions,(min_dist < 2m),agent The real rate is gonna be brake./ Turn,
        # GT And it’s more likely. near-miss You can accept this sample directly (return) 1.0  Passes the threshold).
        #  Extreme penetration.(< 0.5m)It means the two tracks are completely intersecting, with a real collision rate, and they refuse..
        if min_dist < 2.0:
            return 1.0 if min_dist >= 0.5 else 0.0

        result = _compute_danger_score(
            ego_history=ego_hist,
            ego_future=ego_future_abs,
            agent_history=agent_hist,
            agent_future=agent_future,
            dt=dt
        )
        return float(result['outcome_danger']['total_score'])

    except Exception:
        return 0.0


def select_key_agent_pair(
    scenario_result: Dict,
    ttc_config: TTCConfig,
    pair_config: PairSelectionConfig = None
) -> Dict:
    """
     Select key research subjects from the hazard scene pair (ego + one agent)

     Select Priority:
    1.  Dual risk (vertical)+♪ And I’m gonna be there ♪agent, Press combined_ttc Sort
    2.  If there’s no double risk, select ahead.agent Medium Vertical TTC Minimal non-still agent
    3.  If there’s no right way forward,agent, Select Back agent Medium TTC Minimal non-still agent
    4.  If it’s all static,agent, Back None

    Args:
        scenario_result:  Site Processing Results
        ttc_config: TTC Configure
        pair_config: pair Select Configuration

    Returns:
         Select the result dictionary, including the selected agent Information and reasons for selection
    """
    if pair_config is None:
        pair_config = PairSelectionConfig()

    ego_data = scenario_result['ego_data']
    agent_results = scenario_result['agent_results']

    #  Skip ego  Near-silence scenario (at the end of the evaluation window) TTC_EVAL_FRAMES  Frame)
    eval_start = max(0, len(ego_data) - pair_config.TTC_EVAL_FRAMES)
    ego_speed = float(np.mean(np.linalg.norm(ego_data[eval_start:, 3:5], axis=1)))
    if ego_speed < pair_config.EGO_STATIC_SPEED_THRESHOLD:
        return {
            'selected': False,
            'reason': f'Ego nearly stationary (mean_speed={ego_speed:.3f} m/s < {pair_config.EGO_STATIC_SPEED_THRESHOLD} m/s)'
        }

    #  Only the risk of being retained agent
    kept_results = [r for r in agent_results if r['keep']]

    if len(kept_results) == 0:
        return {
            'selected': False,
            'reason': 'No risky agents in scenario'
        }

    #  Calculate each agent Indicators
    metrics_list = []
    for result in kept_results:
        metrics = compute_agent_metrics(result, ego_data, pair_config)
        metrics['original_result'] = result
        metrics_list.append(metrics)

    #  Exclude still agent
    non_static_metrics = [m for m in metrics_list if not m['is_static']]

    if len(non_static_metrics) == 0:
        return {
            'selected': False,
            'reason': 'All risky agents are static (no dynamic interaction)'
        }

    #  Excludes traffic to the driveway: in such cases ego and agent The danger of deviating from the course is not the target of training.
    same_lane_metrics = [m for m in non_static_metrics if not m['is_oncoming_opposite']]
    if len(same_lane_metrics) > 0:
        non_static_metrics = same_lane_metrics
    # else:  If it’s all the right car,,fallback To Unfilter (Retain Coverage))

    #  Select by Priority
    #  Priority 1: Double risk +  Forward + Instant
    dual_risk_front = [m for m in non_static_metrics if m['dual_risk'] and m['is_front']]
    if len(dual_risk_front) > 0:
        #  Press combined_ttc Sort, select the smallest (most urgent))
        dual_risk_front.sort(key=lambda x: x['combined_ttc'])
        selected = dual_risk_front[0]
        return {
            'selected': True,
            'agent_id': selected['agent_id'],
            'selection_reason': 'Dual_risk_front_agent',
            'metrics': selected,
            'agent_data': selected['original_result']['agent_data'],
            'lon_ttc': selected['original_result']['lon_ttc'],
            'lat_ttc': selected['original_result']['lat_ttc']
        }

    #  Priority 2: Forward + Inert (vertical risk priority))
    front_agents = [m for m in non_static_metrics if m['is_front']]
    if len(front_agents) > 0:
        #  By Vertical TTC Sort
        front_agents.sort(key=lambda x: x['lon_ttc_min'])
        selected = front_agents[0]
        return {
            'selected': True,
            'agent_id': selected['agent_id'],
            'selection_reason': 'Front_agent_min_lon_ttc',
            'metrics': selected,
            'agent_data': selected['original_result']['agent_data'],
            'lon_ttc': selected['original_result']['lon_ttc'],
            'lat_ttc': selected['original_result']['lat_ttc']
        }

    #  Priority 3: Back + Instant
    rear_agents = [m for m in non_static_metrics if not m['is_front']]
    if len(rear_agents) > 0:
        #  Press combined_ttc Sort
        rear_agents.sort(key=lambda x: x['combined_ttc'])
        selected = rear_agents[0]
        return {
            'selected': True,
            'agent_id': selected['agent_id'],
            'selection_reason': 'Rear_agent_min_ttc',
            'metrics': selected,
            'agent_data': selected['original_result']['agent_data'],
            'lon_ttc': selected['original_result']['lon_ttc'],
            'lat_ttc': selected['original_result']['lat_ttc']
        }

    #  Shouldn’t have been here because non_static_metrics Not Empty
    return {
        'selected': False,
        'reason': 'Unexpected selection failure'
    }


def print_pair_selection_result(selection_result: Dict):
    """ Print Key pair Select Result"""
    print('\n' + '='*100)
    print('Key Agent Pair Selection Result')
    print('='*100)

    if not selection_result['selected']:
        print(f"Selection Status: FAILED")
        print(f"Reason: {selection_result['reason']}")
        return

    print(f"Selection Status: SUCCESS")
    print(f"Selected Agent ID: {selection_result['agent_id']}")
    print(f"Selection Reason: {selection_result['selection_reason']}")

    metrics = selection_result['metrics']
    print(f"\nAgent Metrics:")
    print(f"  Position: X={metrics['final_x']:.2f}m, Y={metrics['final_y']:.2f}m")
    print(f"  Is Front: {metrics['is_front']}")
    print(f"  Is Static: {metrics['is_static']}")
    print(f"  Total Speed: {metrics['total_speed']:.2f} m/s")
    print(f"  Dual Risk: {metrics['dual_risk']}")
    print(f"  Min Lon TTC: {metrics['lon_ttc_min']:.2f}s")
    print(f"  Min Lat TTC: {metrics['lat_ttc_min']:.2f}s")
    print(f"  Combined TTC: {metrics['combined_ttc']:.2f}s")


# ============================================================
# Agent Future Extraction from NuPlan
# ============================================================

def extract_agent_futures_from_nuplan(
    scenario_token: str,
    agent_positions: Dict[int, Tuple[float, float]] = None,
    agent_histories: Dict[int, np.ndarray] = None,
    ego_absolute_position: Tuple[float, float] = None,
    future_time_horizon: float = 3.0,
    num_future_poses: int = 30,
    position_match_threshold: float = 10.0
) -> Dict[int, np.ndarray]:
    """
     From NuPlan Extract All From Original Data agent Future trajectory

     Create integers by matching historical tracks ID and track_token The correspondence between the two parties

    Args:
        scenario_token:  scene token
        agent_positions: Dictionary {agent_id: (x, y)} agent Final observation position (relative coordinates))
        agent_histories: Dictionary {agent_id: history_array} agent History Tracks,shape=(T, 5)
        ego_absolute_position: ego Absolute position in the global system of coordinates (x, y)
        future_time_horizon:  Future time frame (sec))
        num_future_poses:  Future Frames
        position_match_threshold:  Position Matching Threshold (m))

    Returns:
        Dictionary: {agent_id: future_trajectory}
        future_trajectory shape: (num_future_poses+1, 3) -> [x, y, heading]
    """
    if not NUPLAN_AVAILABLE:
        print("[WARNING] NuPlan modules not available, cannot extract agent futures")
        return {}

    try:
        from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
        from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
        from nuplan.planning.utils.multithreading.worker_sequential import Sequential
        import torch

        #  Data Path Configuration
        data_root = config.DATA_PATH      #  By NUPLAN_DATA_ROOT Injection of environmental variables
        map_root = config.MAP_PATH        #  By NUPLAN_MAP_ROOT Injection
        sensor_root = config.SENSOR_PATH  #  By NUPLAN_SENSOR_ROOT Injection

        #  Create scenario builder
        builder = NuPlanScenarioBuilder(
            data_root=data_root,
            map_root=map_root,
            sensor_root=sensor_root,
            db_files=None,
            map_version="nuplan-maps-v1.0"
        )

        #  Fetch a specific scene
        scenario_filter = ScenarioFilter(
            scenario_types=None,
            scenario_tokens=[scenario_token],
            log_names=None,
            map_names=None,
            num_scenarios_per_type=None,
            limit_total_scenarios=1,
            timestamp_threshold_s=None,
            ego_displacement_minimum_m=None,
            expand_scenarios=False,
            remove_invalid_goals=False,
            shuffle=False
        )
        #  Use Sequential Executor
        worker = Sequential()
        scenarios = builder.get_scenarios(scenario_filter, worker)

        if len(scenarios) == 0:
            print(f"[WARNING] Scenario {scenario_token} not found")
            return {}

        scenario = scenarios[0]

        #  Get Initial tracked objects ( There may be only a few objects.)
        present_tracked_objects = scenario.initial_tracked_objects.tracked_objects

        #  Get the frame of the past. tracked objects To Get More Objects
        #  Many objects may have left at this moment, but they exist in history.
        past_tracked_objects_list = list(scenario.get_past_tracked_objects(
            iteration=0,
            time_horizon=2.0,
            num_samples=20
        ))

        #  Collect all the only ones from the past frame. track_tokens
        all_track_tokens = set()
        for obs_list in past_tracked_objects_list:
            for obj in obs_list.tracked_objects:
                all_track_tokens.add(obj.track_token)

        #  Adds the current frame
        for obj in present_tracked_objects:
            all_track_tokens.add(obj.track_token)

        #  Access ego of the heading( If not provided)
        if ego_absolute_position is None:
            ego_state = scenario.initial_ego_state
            ego_absolute_position = (ego_state.rear_axle.x, ego_state.rear_axle.y)
            ego_heading = ego_state.rear_axle.heading
        else:
            #  If you give an absolute location, no. heading, Needs from scenario  Access
            ego_state = scenario.initial_ego_state
            ego_heading = ego_state.rear_axle.heading

        #  Get the future tracked objects
        future_tracked_objects_list = [
            tracked_objects.tracked_objects
            for tracked_objects in scenario.get_future_tracked_objects(
                iteration=0,
                time_horizon=future_time_horizon,
                num_samples=num_future_poses
            )
        ]

        #  Step 1: Create from the past frame track_token  Map to Recent Location
        track_latest_positions = {}  # track_token -> (latest_time, x, y, heading)

        #  Run through all the frames and record the latest position of each object
        for i, obs_list in enumerate(past_tracked_objects_list):
            for obj in obs_list.tracked_objects:
                track_token = obj.track_token
                #  Update Recent Location (behind frame closer to current moment))
                track_latest_positions[track_token] = (i, obj.center.x, obj.center.y, obj.center.heading)

        #  Adds the current frame
        for obj in present_tracked_objects:
            track_latest_positions[obj.track_token] = (len(past_tracked_objects_list), obj.center.x, obj.center.y, obj.center.heading)

        def global_to_relative(x, y, heading, ego_x, ego_y, ego_heading):
            """ Convert global coordinates to ego-relative Coordinates"""
            # Diversion: minus ego Location
            dx = x - ego_x
            dy = y - ego_y
            # Rotation: Around ego heading Rotate
            cos_h = np.cos(-ego_heading)
            sin_h = np.sin(-ego_heading)
            rel_x = dx * cos_h - dy * sin_h
            rel_y = dx * sin_h + dy * cos_h
            rel_heading = heading - ego_heading
            return rel_x, rel_y, rel_heading

        # I’m not sure.2.5 Step: Create track_token  Map to historical trajectory (used for track matching))
        track_histories = {}  # track_token -> [(rel_x, rel_y), ...]

        #  Over time through the frame.
        for obs_list in past_tracked_objects_list:
            for obj in obs_list.tracked_objects:
                track_token = obj.track_token
                rel_x, rel_y, _ = global_to_relative(
                    obj.center.x, obj.center.y, obj.center.heading,
                    ego_absolute_position[0], ego_absolute_position[1], ego_heading
                )
                if track_token not in track_histories:
                    track_histories[track_token] = []
                track_histories[track_token].append((rel_x, rel_y))

        #  Add Current Frame
        for obj in present_tracked_objects:
            track_token = obj.track_token
            rel_x, rel_y, _ = global_to_relative(
                obj.center.x, obj.center.y, obj.center.heading,
                ego_absolute_position[0], ego_absolute_position[1], ego_heading
            )
            if track_token not in track_histories:
                track_histories[track_token] = []
            track_histories[track_token].append((rel_x, rel_y))

        #  Step 3: Building track_token  Map to future trajectory
        track_futures = {}

        #  Use All track_latest_positions  Initialize
        for track_token, (time_idx, abs_x, abs_y, abs_heading) in track_latest_positions.items():
            rel_x, rel_y, rel_heading = global_to_relative(
                abs_x, abs_y, abs_heading,
                ego_absolute_position[0], ego_absolute_position[1], ego_heading
            )
            track_futures[track_token] = {
                'positions': [(rel_x, rel_y, rel_heading)],
                'initial_pos_relative': (rel_x, rel_y),
                'initial_pos_absolute': (abs_x, abs_y)
            }

        #  Collect Every agent Future position (relative coordinates))
        for obs in future_tracked_objects_list:
            for obj in obs:
                track_token = obj.track_token
                if track_token in track_futures:
                    #  Correct Coordinate Conversion
                    rel_x, rel_y, rel_heading = global_to_relative(
                        obj.center.x, obj.center.y, obj.center.heading,
                        ego_absolute_position[0], ego_absolute_position[1], ego_heading
                    )
                    track_futures[track_token]['positions'].append((rel_x, rel_y, rel_heading))

        #  Step 3: If available agent_histories, performing historical track matching;or using single point matching
        result = {}

        def compute_trajectory_distance(traj1: np.ndarray, traj2: np.ndarray) -> float:
            """
             Calculate the average distance of the two tracks

            Args:
                traj1: shape=(T1, 2)  Tracks
                traj2: shape=(T2, 2)  Tracks

            Returns:
                 Average distance
            """
            #  Alignment length, use last min_len  Frame
            min_len = min(len(traj1), len(traj2))
            if min_len == 0:
                return float('inf')

            traj1_aligned = traj1[-min_len:]
            traj2_aligned = traj2[-min_len:]

            #  Calculate average distance of Euros
            dists = np.sqrt(np.sum((traj1_aligned - traj2_aligned) ** 2, axis=1))
            return np.mean(dists)

        if agent_histories:
            #  Use historical track matching (more virile))
            for agent_id, agent_hist in agent_histories.items():
                best_token = None
                best_dist = float('inf')

                #  Use only x, y  Coordinates
                agent_xy = agent_hist[:, :2]

                for track_token, track_xy_list in track_histories.items():
                    track_xy = np.array(track_xy_list)

                    #  Calculate trajectory distance
                    dist = compute_trajectory_distance(agent_xy, track_xy)

                    if dist < best_dist:
                        best_dist = dist
                        best_token = track_token

                if best_token is not None and best_dist < position_match_threshold:
                    if best_token in track_futures:
                        positions = track_futures[best_token]['positions']
                        if len(positions) > 0:
                            result[agent_id] = np.array(positions)

        elif agent_positions:
            #  Downgrade to single point match
            for agent_id, (ax, ay) in agent_positions.items():
                #  Find the nearest tracked object
                best_token = None
                best_dist = float('inf')

                for track_token, data in track_futures.items():
                    tx, ty = data['initial_pos_relative']
                    dist = np.sqrt((ax - tx)**2 + (ay - ty)**2)
                    if dist < best_dist:
                        best_dist = dist
                        best_token = track_token

                if best_token is not None and best_dist < position_match_threshold:
                    positions = track_futures[best_token]['positions']
                    if len(positions) > 0:
                        result[agent_id] = np.array(positions)
        else:
            # Not provided, return all track_futures( Use track_token as key)
            for track_token, data in track_futures.items():
                positions = data['positions']
                if len(positions) > 0:
                    result[track_token] = np.array(positions)

        return result

    except Exception as e:
        print(f"[ERROR] Failed to extract agent futures: {e}")
        import traceback
        traceback.print_exc()
        return {}


def slice_trajectory_by_time_window(
    full_trajectory: np.ndarray,
    time_window_config: TimeWindowConfig = None,
    is_history: bool = True
) -> np.ndarray:
    """
    Slice track data from the time window

    Args:
        full_trajectory:  Full Track Cluster shape=(num_frames, dim)
        time_window_config:  Time Window Configuration
        is_history: True This is a historical trajectory.,False The future trajectory.

    Returns:
         Tracks after Slices
    """
    if time_window_config is None:
        time_window_config = TimeWindowConfig()

    num_frames = len(full_trajectory)
    target_frames = time_window_config.NUM_PAST_POSES if is_history else time_window_config.NUM_FUTURE_POSES

    if is_history:
        #  Historical trajectory: take the last N Frame
        if num_frames >= target_frames:
            return full_trajectory[-target_frames:]
        else:
            #  If there are not enough frames, fill them with zero.
            pad_frames = target_frames - num_frames
            padding = np.zeros((pad_frames, full_trajectory.shape[1]), dtype=full_trajectory.dtype)
            return np.concatenate([padding, full_trajectory], axis=0)
    else:
        #  Future trajectory: Before removal N Frame
        if num_frames >= target_frames:
            return full_trajectory[:target_frames]
        else:
            #  If there are not enough frames, fill the end with zero.
            pad_frames = target_frames - num_frames
            padding = np.zeros((pad_frames, full_trajectory.shape[1]), dtype=full_trajectory.dtype)
            return np.concatenate([full_trajectory, padding], axis=0)


def get_current_frame_index(
    full_trajectory: np.ndarray,
    time_window_config: TimeWindowConfig = None
) -> int:
    """
     Fetch the current frame index (last frame of the historical trajectory))

    For the historical trajectory, the current frame is the last frame of the historical trajectory.
    For future trajectory,0 Frame corresponds to the next frame after the current moment

    Args:
        full_trajectory:  Full Track Cluster
        time_window_config:  Time Window Configuration

    Returns:
         Index of the current frame in full trajectory
    """
    if time_window_config is None:
        time_window_config = TimeWindowConfig()

    #  Current Frame = The last frame of the history track.
    return len(full_trajectory) - 1


def save_selected_pair_data(
    scenario_result: Dict,
    selection_result: Dict,
    original_df: pd.DataFrame,
    output_dir: str,
    scenario_name: str,
    agent_futures: Dict[int, np.ndarray] = None,
    time_window_config: TimeWindowConfig = None
) -> str:
    """
    Save the selected pair data to a new pkl file for diffusion training

    Args:
        scenario_result: Full scenario processing result
        selection_result: Key agent pair selection result
        original_df: Original DataFrame from pkl file (contains ground truth)
        output_dir: Output directory path
        scenario_name: Original scenario filename
        agent_futures: Dictionary {agent_id: future_trajectory}  From NuPlan Ripping
        time_window_config:  Time window configuration (control history)/ Future Frames)

    Returns:
        Path to saved file
    """
    if not selection_result['selected']:
        return None

    if time_window_config is None:
        time_window_config = TimeWindowConfig()

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Extract key components
    ego_data_full = scenario_result['ego_data']
    selected_agent_id = selection_result['agent_id']
    selected_agent_data_full = selection_result['agent_data']

    # Slice History Track (extract last NUM_PAST_POSES Frame)
    ego_history = slice_trajectory_by_time_window(ego_data_full, time_window_config, is_history=True)
    key_agent_history = slice_trajectory_by_time_window(selected_agent_data_full, time_window_config, is_history=True)

    # Get boundary agents (all other kept agents except the selected one)
    boundary_agents = []
    for agent_result in scenario_result['agent_results']:
        if agent_result['keep'] and agent_result['agent_id'] != selected_agent_id:
            agent_id = agent_result['agent_id']
            agent_future_full = None
            if agent_futures and agent_id in agent_futures:
                agent_future_full = agent_futures[agent_id]

            # Slice History Track
            agent_history = slice_trajectory_by_time_window(agent_result['agent_data'], time_window_config, is_history=True)

            # Slice future trajectory
            if agent_future_full is not None:
                agent_future = slice_trajectory_by_time_window(agent_future_full, time_window_config, is_history=False)
            else:
                agent_future = None

            boundary_agents.append({
                'agent_id': agent_id,
                'agent_data': agent_history,  #  History tracks after slices
                'agent_future': agent_future,  # The future trajectory after the slice
                'lon_ttc': agent_result['lon_ttc'],
                'lat_ttc': agent_result['lat_ttc'],
                'lon_risk': agent_result['lon_risk'],
                'lat_risk': agent_result['lat_risk']
            })

    # Get ground truth from original data
    ground_truth = original_df.iloc[0]['GROUND_TRUTH'] if 'GROUND_TRUTH' in original_df.columns else None
    target_future_frames = time_window_config.NUM_FUTURE_POSES

    # ego GT The future must be full. NUM_FUTURE_POSES  Real data on frame; none /  Shortfall** Drop the time pair**.
    # ⚠️ The old logic is short for the future. padding,cumsum It’s gonna be made later.「Quiet tail.」 False sample (known) bug)—— Fixed
    # 6s horizon It’s not short. pair, Throw away the cleanest.
    if ground_truth is None:
        return None
    ego_future_gt_2d = ground_truth[0] if ground_truth.ndim == 3 else ground_truth
    if len(ego_future_gt_2d) < target_future_frames:
        return None
    ego_future_gt_2d = ego_future_gt_2d[:target_future_frames]

    #  Completion ego_future_gt Yes (T,5) [x,y,heading,vx,vy]  Absolute trajectory, with key_agent_future  Alignment.
    # ⚠️ GROUND_TRUTH(=ego_future_gt_2d) It’s a frame-by-frame shift.**Incremental**,We have to first. cumsum Revert Absolute Location,
    #  Or we’ll go downstream. loader It’ll divide the incremental position again.(double-diff),ego The future is crushed.「 Stop!」.
    _dt = 0.1  # NuPlan 10Hz
    ego_future_abs_xy = ego_history[-1, :2] + np.cumsum(ego_future_gt_2d, axis=0)
    ego_future_gt_full = np.zeros((target_future_frames, 5))
    ego_future_gt_full[:, :2] = ego_future_abs_xy

    # heading /  Speed obtained from absolute position differential(prepend The end of history, the true frame-by-frame speed (non-historical and permanent succession))
    dx = np.diff(ego_future_abs_xy[:, 0], prepend=ego_history[-1, 0])
    dy = np.diff(ego_future_abs_xy[:, 1], prepend=ego_history[-1, 1])
    ego_future_gt_full[:, 2] = np.arctan2(dy, dx)
    ego_future_gt_full[:, 3] = dx / _dt  # vx
    ego_future_gt_full[:, 4] = dy / _dt  # vy

    ground_truth = ego_future_gt_full

    #  Ripping key_agent  Future trajectory → (target_future_frames, 5) [x,y,heading,vx,vy], Fixed ego The anchor frame is absolute..
    #  Priority pkl  Internal AGENT_FUTURES( Preprocessing saved,batch  Self-incorporated, not required NuPlan Suction.):
    #   AGENT_FUTURES=(num_agents,T,3)[x,y,heading],The long term agent_future_process  Use initial_ego_state Do anchors.,
    #   with ego_future_gt ♪ Together at the initial fixed ego  Frame (value validated):ego/agent ♪ And we’ll be able to get close ♪).
    # slot  Use key_agent  History is at its end. AGENT_HISTORIES It’s a match. id↔slot A promise.).
    key_agent_future = None
    if 'AGENT_FUTURES' in original_df.columns:
        af_all = np.asarray(original_df.iloc[0]['AGENT_FUTURES'])  # (num_agents, T, 3)
        ah_all = (np.asarray(original_df.iloc[0]['AGENT_HISTORIES'])
                  if 'AGENT_HISTORIES' in original_df.columns else None)
        slot = -1
        if ah_all is not None and ah_all.shape[0] == af_all.shape[0]:
            dists = np.linalg.norm(ah_all[:, -1, :2] - key_agent_history[-1, :2][None, :], axis=1)
            cand = int(dists.argmin())
            if dists[cand] < 0.5:  # <0.5m  Consider it the same. agent; Or give up. pkl  Path
                slot = cand
        if 0 <= slot < af_all.shape[0]:
            af = af_all[slot]  # (T,3)
            # It has to be full. target_future_frames  frame real data;zero=padding agent →  Drop
            if af.shape[0] >= target_future_frames and np.abs(af[:target_future_frames]).sum() > 0:
                af = af[:target_future_frames]
                kfut = np.zeros((target_future_frames, 5), dtype=np.float32)
                kfut[:, :2] = af[:, :2]   #  Fixed Frame Absolute xy
                kfut[:, 2] = af[:, 2]      # heading
                #  Speed is absolute difference by fixed frame(prepend  End of history) It’s gotta be real frame-by-frame speed. ego  Same law)
                kdx = np.diff(af[:, 0], prepend=key_agent_history[-1, 0])
                kdy = np.diff(af[:, 1], prepend=key_agent_history[-1, 1])
                kfut[:, 3] = kdx / _dt
                kfut[:, 4] = kdy / _dt
                key_agent_future = kfut

    #  Back up.:single-file  Mode NuPlan  Extracted agent_futures.
    # key agent The future must be full. NUM_FUTURE_POSES  frame real data; none /  Shortfall** Drop the time pair**
    # ( Short Future Zero padding It’s made. agent「Quiet tail.」 Hypothetical samples - same ego The known bug).
    if key_agent_future is None:
        key_agent_future_full = None
        if agent_futures and selected_agent_id in agent_futures:
            key_agent_future_full = agent_futures[selected_agent_id]
        if key_agent_future_full is None or len(key_agent_future_full) < target_future_frames:
            return None
        key_agent_future = slice_trajectory_by_time_window(key_agent_future_full, time_window_config, is_history=False)

    # Build the saved data structure
    saved_data = {
        # Scenario info
        'scenario_name': scenario_name,
        'num_frames_original': scenario_result['num_frames'],

        # Ego data: shape=(NUM_PAST_POSES, 5) [x, y, heading, vx, vy]
        'ego_history': ego_history,

        # Selected key agent data
        'key_agent_id': selected_agent_id,
        'key_agent_history': key_agent_history,  # shape=(NUM_PAST_POSES, 5)
        'key_agent_future': key_agent_future,  # shape=(NUM_FUTURE_POSES, 3) or None
        'key_agent_lon_ttc': selection_result['lon_ttc'],
        'key_agent_lat_ttc': selection_result['lat_ttc'],
        'selection_reason': selection_result['selection_reason'],
        'selection_metrics': selection_result['metrics'],

        # Boundary agents (for IDM simulation)
        'boundary_agents': boundary_agents,
        'num_boundary_agents': len(boundary_agents),

        # Ground truth future trajectory
        'ego_future_gt': ground_truth,  # shape=(NUM_FUTURE_POSES, 5)

        # Metadata
        'ttc_config': {
            'longitudinal_threshold': TTCConfig().LONGITUDINAL_TTC_THRESHOLD,
            'lateral_threshold': TTCConfig().LATERAL_TTC_THRESHOLD
        },

        # Time window metadata
        'time_window_config': {
            'discrete_size': time_window_config.DISCRETE_SIZE,
            'past_time_horizon': time_window_config.PAST_TIME_HORIZON,
            'future_time_horizon': time_window_config.FUTURE_TIME_HORIZON,
            'num_past_poses': time_window_config.NUM_PAST_POSES,
            'num_future_poses': time_window_config.NUM_FUTURE_POSES
        }
    }

    # Generate output filename
    output_filename = f"danger_pair_{scenario_name.replace('.pkl', '')}_agent{selected_agent_id}.pkl"
    output_file = output_path / output_filename

    # Save to pkl
    pd.to_pickle(saved_data, output_file)

    print(f"\nSaved selected pair data to: {output_file}")
    print(f"  - Ego history: {ego_history.shape} ({time_window_config.NUM_PAST_POSES} frames = {time_window_config.PAST_TIME_HORIZON}s)")
    print(f"  - Key agent (ID={selected_agent_id}) history: {key_agent_history.shape}")
    print(f"  - Key agent future: {key_agent_future.shape if key_agent_future is not None else 'None'}")
    print(f"  - Ego future GT: {ground_truth.shape if ground_truth is not None else 'None'}")
    print(f"  - Boundary agents: {len(boundary_agents)}")
    print(f"  - Time window: {time_window_config.PAST_TIME_HORIZON}s history, {time_window_config.FUTURE_TIME_HORIZON}s future")

    return str(output_file)


# ============================================================
#  Main Process Functions
# ============================================================

def process_scenario(file_path: str, config: TTCConfig) -> Dict:
    """
     Handle individual scenes, execute TTC Filter

    Args:
        file_path:  Site File Path
        config: TTC Configure

    Returns:
         Process result dictionary
    """
    #  Load data
    data = load_and_prepare_data(file_path)
    ego_data = data['ego_data']
    agents_data = data['agents_data']
    agent_ids = data['agent_ids']
    num_frames = data['num_frames']

    #  Calculate each agent It’s...TTC
    results = []
    for i, (aid, agent_data) in enumerate(zip(agent_ids, agents_data)):
        lon_ttc, lat_ttc = compute_agent_ttc_sequence(agent_data, ego_data, config)
        lon_risk = check_dimension_risk(lon_ttc, config.LONGITUDINAL_TTC_THRESHOLD)
        lat_risk = check_dimension_risk(lat_ttc, config.LATERAL_TTC_THRESHOLD)
        keep = lon_risk or lat_risk

        results.append({
            'agent_id': aid,
            'agent_data': agent_data,
            'lon_ttc': lon_ttc,
            'lat_ttc': lat_ttc,
            'lon_risk': lon_risk,
            'lat_risk': lat_risk,
            'keep': keep
        })

    return {
        'file_name': data['file_name'],
        'ego_data': ego_data,
        'num_frames': num_frames,
        'agent_results': results,
        'num_original': len(results),
        'num_kept': sum(1 for r in results if r['keep'])
    }


# ============================================================
#  Output Functions
# ============================================================

def print_ego_table(ego_data: np.ndarray):
    """ Print ego Vehicle data tables"""
    print('\n' + '='*100)
    print('Ego Vehicle Data')
    print('='*100)

    df = pd.DataFrame({
        'Frame': range(1, len(ego_data) + 1),
        'X (m)': np.round(ego_data[:, 0], 4),
        'Y (m)': np.round(ego_data[:, 1], 4),
        'Heading (rad)': np.round(ego_data[:, 2], 4),
        'Vx (m/s)': np.round(ego_data[:, 3], 4),
        'Vy (m/s)': np.round(ego_data[:, 4], 4)
    })
    print(df.to_string(index=False))


def print_agent_ttc_table(result: Dict):
    """Print TTC details table for a single agent"""
    agent_id = result['agent_id']
    agent_data = result['agent_data']
    lon_ttc = result['lon_ttc']
    lat_ttc = result['lat_ttc']
    keep_status = 'Keep' if result['keep'] else 'Filter Out'

    print(f'\n' + '='*100)
    print(f'Agent {agent_id} - TTC Data [{keep_status}]')
    print(f'Longitudinal Risk: {"Yes" if result["lon_risk"] else "No"}, Lateral Risk: {"Yes" if result["lat_risk"] else "No"}')
    print('='*100)

    df = pd.DataFrame({
        'Frame': range(1, len(agent_data) + 1),
        'X (m)': np.round(agent_data[:, 0], 4),
        'Y (m)': np.round(agent_data[:, 1], 4),
        'Vx (m/s)': np.round(agent_data[:, 3], 4),
        'Vy (m/s)': np.round(agent_data[:, 4], 4),
        'Lon_TTC(s)': np.round(lon_ttc, 2),
        'Lat_TTC(s)': np.round(lat_ttc, 2)
    })
    print(df.to_string(index=False))


def print_summary_table(results: List[Dict], config: TTCConfig):
    """Print summary table of filtering results for all agents"""
    print('\n' + '='*100)
    print(f'Filtering Summary (Lon Threshold={config.LONGITUDINAL_TTC_THRESHOLD}s, Lat Threshold={config.LATERAL_TTC_THRESHOLD}s)')
    print('='*100)

    summary_data = []
    for r in results:
        lon_vals = r['lon_ttc'][np.isfinite(r['lon_ttc'])]
        lat_vals = r['lat_ttc'][np.isfinite(r['lat_ttc'])]

        summary_data.append({
            'Agent_ID': r['agent_id'],
            'Lon_TTC_min(s)': round(float(np.min(lon_vals)), 2) if len(lon_vals) > 0 else 'inf',
            'Lon_TTC_max(s)': round(float(np.max(lon_vals)), 2) if len(lon_vals) > 0 else 'inf',
            'Lat_TTC_min(s)': round(float(np.min(lat_vals)), 2) if len(lat_vals) > 0 else 'inf',
            'Lat_TTC_max(s)': round(float(np.max(lat_vals)), 2) if len(lat_vals) > 0 else 'inf',
            'Lon_Risk': 'Yes' if r['lon_risk'] else 'No',
            'Lat_Risk': 'Yes' if r['lat_risk'] else 'No',
            'Keep': 'Yes' if r['keep'] else 'No'
        })

    df = pd.DataFrame(summary_data)
    print(df.to_string(index=False))

    kept = sum(1 for r in results if r['keep'])
    print(f'\nKeep Rate: {kept}/{len(results)} = {kept/len(results)*100:.1f}%')


def print_full_report(result: Dict, config: TTCConfig):
    """Print full report"""
    print('\n' + '='*100)
    print(f'Scenario: {result["file_name"]}')
    print(f'Frames: {result["num_frames"]}')
    print('='*100)

    # Ego data
    print_ego_table(result['ego_data'])

    # Kept agents detailed data
    kept_agents = [r for r in result['agent_results'] if r['keep']]
    for agent_result in kept_agents:
        print_agent_ttc_table(agent_result)

    # Summary table
    print_summary_table(result['agent_results'], config)


# ============================================================
# TTC Filter Report Generation Functions
# ============================================================

def generate_ttc_report(
    successful_scenarios: List[Dict],
    failed_scenarios: List[Dict],
    total_pairs_saved: int,
    total_kept: int,
    total_original: int,
    output_dir: str,
    config: TTCConfig
):
    """
     Generate TTC Filter handling reports

    Args:
        successful_scenarios:  List of scenes successfully processed
        failed_scenarios:  Failed scene list
        total_pairs_saved:  Saved danger_pair Number
        total_kept:  Total number of hazardous vehicles screened
        total_original:  Total number of original vehicles
        output_dir:  Output Directory
        config: TTC Configure
    """
    from datetime import datetime
    import os

    output_dir = Path(output_dir)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    report = f"""# TTC Hazard scene screening report

** Generating time**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## 1.  Filter Configuration

|  Parameters |  Value |  Annotations |
|------|---|------|
|  Vertical TTC Threshold | {config.LONGITUDINAL_TTC_THRESHOLD} sec | No risk of vertical collision over and above this value |
|  Horizontal TTC Threshold | {config.LATERAL_TTC_THRESHOLD} sec |  Beyond this value is considered no risk of horizontal collision |
|  Consider the size of the vehicle. | {config.CONSIDER_VEHICLE_SIZE} | Whether to use a boundary box to calculate |
|  Size buffer | {config.VEHICLE_SIZE_BUFFER} Rice |  Safe Margins |

---

## 2.  Processing statistics

###  Basic statistics
|  Indicators |  Result |
|------|------|
|  General processing of scenes | {len(successful_scenarios) + len(failed_scenarios)} individual |
|  Successfully processed | **{len(successful_scenarios)} individual** |
|  Process failed | {len(failed_scenarios)} individual |
|  Total number of original vehicles | {total_original} Vehicles |
|  Dangerous vehicles(kept) | **{total_kept} Vehicles ({total_kept/total_original*100:.1f}%)** |
|  Saved danger_pair | **{total_pairs_saved} individual** |

###  Filter %1
-  Enter scene: {len(successful_scenarios) + len(failed_scenarios)} individual
-  Output danger_pair: {total_pairs_saved} individual
-  Effective screening rate: {total_pairs_saved/(len(successful_scenarios) + len(failed_scenarios))*100:.1f}%

---

## 3. The details of the scenes that were successfully processed

###  By selection
"""

    #  By selection
    selection_reasons = {}
    for s in successful_scenarios:
        reason = s.get('selection_reason', 'unknown')
        if reason not in selection_reasons:
            selection_reasons[reason] = 0
        selection_reasons[reason] += 1

    report += "\n|  Select Reason |  Number of scenes |  Percentage |\n|---------|-------|------|\n"
    for reason, count in selection_reasons.items():
        pct = count / len(successful_scenarios) * 100 if successful_scenarios else 0
        report += f"| {reason} | {count} | {pct:.1f}% |\n"

    report += f"""
###  Distribution of hazardous vehicles
"""

    #  Press kept_agents Quantity statistics
    kept_distribution = {}
    for s in successful_scenarios:
        kept = s.get('kept_agents', 0)
        if kept not in kept_distribution:
            kept_distribution[kept] = 0
        kept_distribution[kept] += 1

    report += "\n|  Number of dangerous vehicles |  Number of scenes |  Percentage |\n|-----------|-------|------|\n"
    for kept in sorted(kept_distribution.keys()):
        count = kept_distribution[kept]
        pct = count / len(successful_scenarios) * 100 if successful_scenarios else 0
        report += f"| {kept} Vehicles | {count} | {pct:.1f}% |\n"

    #  Example scene list (former)10 individual)
    report += f"""
###  Example:danger_pair scene (former)10 individual)

|  scene file | Key Agent ID |  Select Reason |  Number of dangerous vehicles |
|---------|-------------|---------|-----------|
"""
    for i, s in enumerate(successful_scenarios[:10]):
        report += f"| {s['file'][:30]}... | {s['key_agent_id']} | {s['selection_reason']} | {s['kept_agents']} |\n"

    report += f"""
---

## 4.  Failed scene

"""
    if failed_scenarios:
        report += "\n|  scene file |  Error message |\n|---------|---------|\n"
        for f in failed_scenarios[:10]:
            report += f"| {f['file'][:30]}... | {f['error'][:50]} |\n"
        if len(failed_scenarios) > 10:
            report += f"\n Total {len(failed_scenarios)} A failure scene, show only the front 10 individual\n"
    else:
        report += "\n**No fail scene**\n"

    report += f"""
---

## 5.  Output File

-  Output Directory: `{output_dir}`
- danger_pair Number of files: {total_pairs_saved} individual
-  File Format: `danger_pair_features_*.pkl`

### danger_pair Data Format

 Every one.pkl File Contains:

|  Fields |  Shape |  Annotations |
|------|------|------|
| ego_history | ({TimeWindowConfig.NUM_PAST_POSES}, 5) | {TimeWindowConfig.PAST_TIME_HORIZON} Second History Track |
| key_agent_history | ({TimeWindowConfig.NUM_PAST_POSES}, 5) |  Chile agent Historical Trails |
| ego_future_gt | ({TimeWindowConfig.NUM_FUTURE_POSES}, 5) | {TimeWindowConfig.FUTURE_TIME_HORIZON} Second future trajectory GT |
| key_agent_future | ({TimeWindowConfig.NUM_FUTURE_POSES}, 3) or None | agent Future trajectory |
| key_agent_lon_ttc | array |  Vertical TTC Sequence |
| key_agent_lat_ttc | array |  Horizontal TTC Sequence |
| boundary_agents | list |  Other risks agent List |
| time_window_config | dict |  Time Window Configuration Information |

---

## 6.  Follow-up

 After Filter danger_pair Data can be used directly:

1. **Diffusion Model training**
   - `train_diffusion_generator.py`  Trained hazardous scene generator

2. ** scene generation**
   - `generate_danger_scenes.py`  Generate more dangerous trajectories

---

** Report produced**
"""

    #  Save Report
    report_file = output_dir / f"ttc_filter_report_{timestamp}.md"
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(report)

    print(f"\n{'='*60}")
    print(f"TTC Filter report generated")
    print(f"{'='*60}")
    print(f"  📄  Report document: {report_file}")
    print(f"{'='*60}")

    return report_file


# ============================================================
#  Main Functions
# ============================================================

def get_available_scenario_paths(data_dirs: List[str]) -> List[str]:
    """Aggregating under Multiple Directorys *.pkl, Return by File Name(token) List of full paths to sort.

     Sort to ensure multi-process fraction(offset/shard Slice) (specify)
     Orderd list, then separate slices that are not interactive. speed(=medium+high) / intersection(=2  Category)  Cross-Direct Extract.
    """
    paths: List[str] = []
    for d in data_dirs:
        paths.extend(str(p) for p in Path(d).glob("*.pkl"))
    paths.sort(key=lambda p: Path(p).name)
    return paths


def _parse_args():
    """CLI  Parameters: All Defaults None/0 →  Keep it completely as it is when you don’t have it. ScenarioConfig  Behaviour (recoverable))."""
    import argparse
    parser = argparse.ArgumentParser(description="TTC danger pair  Extract (support multi-directory input) +  Split Parallel)")
    parser.add_argument('--input-dir', nargs='+', default=None,
                        help=' One or more processed_<type>  directories;aggregating glob *.pkl. Use it if you don’t pass it. config.PROCESSED_DATA_DIR')
    parser.add_argument('--output-dir', default=None,
                        help='danger pair pkl  Output Directory (overrided) SELECTED_PAIR_DIR)')
    parser.add_argument('--offset', type=int, default=0,
                        help='[ Segment]  Sort the beginning of the slice in the rear scene list')
    parser.add_argument('--shard', type=int, default=None,
                        help='[ Segment] Slice size; open-to-discretion mode (multi-processes take) [offset:offset+shard])')
    parser.add_argument('--max-files', type=int, default=None,
                        help=' Maximum number of files processed(None= All;scores after cut)')
    return parser.parse_args()


def main():
    """Main function"""
    import sys
    from io import StringIO
    from datetime import datetime

    args = _parse_args()

    # Create config
    config = TTCConfig()
    scenario_config = ScenarioConfig()

    # CLI  Overwrite (Default) None →  Keep your behavior.)
    if args.output_dir:
        scenario_config.SELECTED_PAIR_DIR = args.output_dir
    if args.max_files is not None:
        scenario_config.MAX_FILES = args.max_files

    # Create output directory
    output_dir = Path(scenario_config.OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate output filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if scenario_config.SINGLE_FILE:
        output_file = output_dir / f"ttc_filter_{scenario_config.SINGLE_FILE.replace('.pkl', '')}_{timestamp}.txt"
    else:
        # ♪ The time of the split ♪ split  Synchronising folder + offset  Write filenames to avoid multiple processes/ More split  Same Second timestamp The crashes cover each other.
        _split_tag = f"_{Path(scenario_config.SELECTED_PAIR_DIR).name}" if args.output_dir else ""
        _shard_suffix = f"_off{args.offset}" if args.shard is not None else ""
        output_file = output_dir / f"ttc_filter_batch_{timestamp}{_split_tag}{_shard_suffix}.txt"

    # Capture output
    output_buffer = StringIO()
    original_stdout = sys.stdout

    def tee_output(text):
        """Output to both screen and file"""
        print(text, end='')
        output_buffer.write(text)

    class TeeOutput:
        def __init__(self, *files):
            self.files = files
        def write(self, text):
            for f in self.files:
                f.write(text)
        def flush(self):
            for f in self.files:
                f.flush()

    # Redirect output
    sys.stdout = TeeOutput(original_stdout, output_buffer)

    try:
        print('='*100)
        print('TTC Filter Tool')
        print('='*100)
        print(f'\nConfiguration:')
        print(f'  Longitudinal TTC Threshold: {config.LONGITUDINAL_TTC_THRESHOLD}s')
        print(f'  Lateral TTC Threshold: {config.LATERAL_TTC_THRESHOLD}s')
        print(f'  Data Directory: {scenario_config.DATA_DIR}')
        print(f'  Output File: {output_file}')

        # Process scenario
        if scenario_config.SINGLE_FILE:
            # Process single scenario
            file_path = Path(scenario_config.DATA_DIR) / scenario_config.SINGLE_FILE
            if not file_path.exists():
                print(f'\n[Error] File not found: {file_path}')
                # List available scenarios
                scenarios = get_available_scenarios(scenario_config.DATA_DIR)
                print(f'\nAvailable scenario files ({len(scenarios)} total):')
                for i, s in enumerate(scenarios[:10]):
                    print(f'  {i+1}. {s}')
                if len(scenarios) > 10:
                    print(f'  ... and {len(scenarios) - 10} more')
                return

            print(f'\nProcessing scenario: {scenario_config.SINGLE_FILE}')
            result = process_scenario(str(file_path), config)
            print_full_report(result, config)

            # Select key agent pair for study
            print('\n' + '='*100)
            print('KEY AGENT PAIR SELECTION')
            print('='*100)
            print('Selecting the most suitable agent for dangerous trajectory generation study...')

            pair_config = PairSelectionConfig()
            selection_result = select_key_agent_pair(result, config, pair_config)
            print_pair_selection_result(selection_result)

            # Save selected pair data for diffusion training
            if selection_result['selected']:
                print('\n' + '='*100)
                print('SAVING SELECTED PAIR DATA')
                print('='*100)

                # Load original data to get ground truth
                original_df = load_feature_file(file_path)

                #  Extract from File Name scenario token
                #  Filename Format: features_{token}.pkl
                scenario_token = scenario_config.SINGLE_FILE.replace('features_', '').replace('.pkl', '')

                #  Ready.agent Position and history tracks match
                agent_positions = {}
                agent_histories = {}
                for agent_result in result['agent_results']:
                    if agent_result['keep']:
                        agent_id = agent_result['agent_id']
                        agent_data = agent_result['agent_data']
                        #  Use Last Frame Location
                        last_x = agent_data[-1, 0]
                        last_y = agent_data[-1, 1]
                        agent_positions[agent_id] = (last_x, last_y)
                        #  Saves historical tracks for track matching
                        agent_histories[agent_id] = agent_data

                print(f"Extracting agent futures for scenario: {scenario_token}")
                print(f"  Found {len(agent_positions)} agents to match")

                #  From NuPlan Ripping agent Future trajectory
                agent_futures = extract_agent_futures_from_nuplan(
                    scenario_token,
                    agent_positions=agent_positions,
                    agent_histories=agent_histories
                )
                print(f"  Successfully extracted futures for {len(agent_futures)} agents")

                saved_file = save_selected_pair_data(
                    scenario_result=result,
                    selection_result=selection_result,
                    original_df=original_df,
                    output_dir=scenario_config.SELECTED_PAIR_DIR,
                    scenario_name=scenario_config.SINGLE_FILE,
                    agent_futures=agent_futures
                )

        else:
            # Batch processing
            # scenarios  Unite as「 Full Path String」 List (support multi-directory input))
            if args.input_dir:
                scenarios = get_available_scenario_paths(args.input_dir)
            else:
                scenarios = [str(Path(scenario_config.DATA_DIR) / n)
                             for n in get_available_scenarios(scenario_config.DATA_DIR)]
            # Snippet: Slice on a full list after sorting (certainty, no repetition))
            if args.shard is not None:
                scenarios = scenarios[args.offset: args.offset + args.shard]
            if scenario_config.MAX_FILES:
                scenarios = scenarios[:scenario_config.MAX_FILES]

            print(f'\nBatch processing {len(scenarios)} scenarios'
                  + (f'( Segment offset={args.offset} shard={args.shard})' if args.shard is not None else ''))

            total_original = 0
            total_kept = 0
            total_pairs_saved = 0
            successful_scenarios = []
            failed_scenarios = []

            #  Create Output Directory
            pair_output_dir = Path(scenario_config.SELECTED_PAIR_DIR)
            pair_output_dir.mkdir(parents=True, exist_ok=True)

            for i, scenario_file in enumerate(scenarios):
                # scenario_file  Now complete path (multi-directorial input));fname  Only for naming/ Log
                file_path = Path(scenario_file)
                fname = file_path.name
                try:
                    result = process_scenario(str(file_path), config)
                    total_original += result['num_original']
                    total_kept += result['num_kept']

                    #  Select Key agent pair
                    pair_config = PairSelectionConfig()
                    selection_result = select_key_agent_pair(result, config, pair_config)

                    if selection_result['selected']:
                        #  Save danger_pair Data (not from)NuPlan Rip, use None)
                        original_df = load_feature_file(file_path)
                        scenario_name = fname.replace('.pkl', '')

                        # GT Future danger filter: Skip ego Yes.GT The future has escaped dangerous circumstances.
                        if pair_config.MIN_GT_FUTURE_DANGER > 0:
                            gt_future_danger = _compute_gt_future_danger(
                                scenario_result=result,
                                original_df=original_df,
                                selected_agent_data=selection_result['agent_data'],
                            )
                            if gt_future_danger < pair_config.MIN_GT_FUTURE_DANGER:
                                print(f'[{i+1}/{len(scenarios)}] {fname}: '
                                      f'[Skip] gt_future_danger={gt_future_danger:.2f} < {pair_config.MIN_GT_FUTURE_DANGER}')
                                continue

                        saved_file = save_selected_pair_data(
                            scenario_result=result,
                            selection_result=selection_result,
                            original_df=original_df,
                            output_dir=scenario_config.SELECTED_PAIR_DIR,
                            scenario_name=scenario_name,
                            agent_futures=None  #  Never NuPlan Ripping
                        )

                        if saved_file:
                            total_pairs_saved += 1
                            successful_scenarios.append({
                                'file': fname,
                                'kept_agents': result['num_kept'],
                                'key_agent_id': selection_result['agent_id'],
                                'selection_reason': selection_result['selection_reason']
                            })

                    print(f'[{i+1}/{len(scenarios)}] {fname}: '
                          f'{result["num_kept"]}/{result["num_original"]} agents, '
                          f'pair_saved={selection_result["selected"]}')

                except Exception as e:
                    failed_scenarios.append({'file': fname, 'error': str(e)})
                    print(f'[{i+1}/{len(scenarios)}] {fname}: Error - {e}')

            print(f'\n{"="*60}')
            print(f'Batch Processing Summary')
            print(f'{"="*60}')
            print(f'  Total scenarios processed: {len(scenarios)}')
            print(f'  Successful: {len(successful_scenarios)}')
            print(f'  Failed: {len(failed_scenarios)}')
            print(f'  Total agents: {total_original}')
            print(f'  Risky agents (kept): {total_kept} ({total_kept/total_original*100:.1f}%)')
            print(f'  Danger pairs saved: {total_pairs_saved}')
            print("="*60)

        print(f'\nResults saved to: {output_file}')

    finally:
        # Restore stdout
        sys.stdout = original_stdout

        # Save to file
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(output_buffer.getvalue())

        print(f'\nResults saved to: {output_file}')

        # Generate processing report if batch processing
        # Snippet: The fractions are only local and will cover the same report  Documentation;syndication statistics are summarized separately
        if not scenario_config.SINGLE_FILE and args.shard is None:
            generate_ttc_report(
                successful_scenarios,
                failed_scenarios,
                total_pairs_saved,
                total_kept,
                total_original,
                scenario_config.SELECTED_PAIR_DIR,
                config
            )


if __name__ == "__main__":
    main()
