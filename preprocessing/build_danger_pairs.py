#!/usr/bin/env python3
"""
Danger pair preprocessing from raw NuPlan Pittsburgh data.

Writes schema-versioned pairs with ego/key histories ending at the recorded
anchor and complete 60-frame futures. All states use five columns
[x, y, heading, vx, vy] in the anchor ego frame.

Usage from the repository root:
    python preprocessing/build_danger_pairs.py --n_scenarios 100 --output data/danger_pairs_speed_full
    python preprocessing/build_danger_pairs.py --all --output data/danger_pairs_speed_full
"""

import sys
import argparse
import pickle
import random
import logging
from pathlib import Path
from typing import Optional

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO, _REPO / 'models', _REPO / 'utils', _REPO / 'preprocessing'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import config as _C  # noqa: E402
if _C.NUPLAN_DEVKIT_ROOT not in sys.path:
    sys.path.append(_C.NUPLAN_DEVKIT_ROOT)

from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
from nuplan.planning.utils.multithreading.worker_sequential import Sequential
from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter

from ttc_filter import (
    TTCConfig,
    PairSelectionConfig,
    compute_agent_ttc_sequence,
    check_dimension_risk,
    select_key_agent_pair,
)
from trajectory_utils import (
    global_to_ego_centric,
    build_agent_future_5col,
)

logger = logging.getLogger(__name__)

# ─── constants ───────────────────────────────────────────────────────────────

DATA_ROOT = _C.DATA_PATH   #  By NUPLAN_DATA_ROOT Injection of environmental variables
MAP_ROOT  = _C.MAP_PATH    #  By NUPLAN_MAP_ROOT Injection
MAP_VER   = "nuplan-maps-v1.0"

N_PAST   = 40   # 4 s @ 10 Hz
N_FUTURE = 60   # 6 s @ 10 Hz
DT       = 0.1  # s

OUTPUT_DIR = Path(__file__).parent / "danger_pairs"


# ─── ego extraction ───────────────────────────────────────────────────────────

def _ego_states_to_5col(states: list, ref_x: float, ref_y: float, ref_h: float) -> np.ndarray:
    """Convert a list of NuPlan EgoState objects → (T, 5) ego-centric array.

    NuPlan's rear_axle_velocity_2d is in the vehicle's OWN local frame at that
    historical time (x = forward, y = left).  To bring it into the reference
    ego-centric frame we must compose:
        R(hist_heading) [local→global]  then  R(-ref_heading) [global→ego-centric]
    = R(hist_heading - ref_heading) applied to the local velocity vector.
    """
    out = np.zeros((len(states), 5), dtype=np.float32)
    for t, s in enumerate(states):
        rx, ry, rh = global_to_ego_centric(
            s.rear_axle.x, s.rear_axle.y, s.rear_axle.heading,
            ref_x, ref_y, ref_h,
        )
        spd = s.dynamic_car_state.rear_axle_velocity_2d
        lvx, lvy = spd.x, spd.y            # vehicle-local (forward, left)
        rel_h = s.rear_axle.heading - ref_h  # heading relative to reference frame
        rvx = lvx * np.cos(rel_h) - lvy * np.sin(rel_h)
        rvy = lvx * np.sin(rel_h) + lvy * np.cos(rel_h)
        out[t] = [rx, ry, rh, rvx, rvy]
    return out


def extract_ego_history(scenario, ref_x: float, ref_y: float, ref_h: float) -> np.ndarray:
    """Return ego history (N_PAST, 5) in ego-centric absolute coordinates."""
    states = list(scenario.get_ego_past_trajectory(
        iteration=0, num_samples=N_PAST, time_horizon=N_PAST * DT
    ))
    # The nuPlan past iterator excludes the anchor. Both histories end at t=0.
    states.append(scenario.initial_ego_state)
    if len(states) < N_PAST:
        return None
    return _ego_states_to_5col(states[-N_PAST:], ref_x, ref_y, ref_h)


def extract_ego_future(scenario, ref_x: float, ref_y: float, ref_h: float):
    """Return future ego states (x, y, heading, vx, vy), in the anchor frame."""
    states = list(scenario.get_ego_future_trajectory(
        iteration=0, num_samples=N_FUTURE, time_horizon=N_FUTURE * DT
    ))
    if len(states) != N_FUTURE:
        return None
    return _ego_states_to_5col(states, ref_x, ref_y, ref_h)


# ─── agent extraction ────────────────────────────────────────────────────────

def _build_agent_lookup(past_obj_lists: list, present_objs, ref_x, ref_y, ref_h):
    """Build {track_token: [(t, rx, ry, rh, speed)]} from NuPlan tracked objects."""
    lookup: dict[str, list] = {}
    all_frames = list(past_obj_lists) + [present_objs]
    for t_idx, frame in enumerate(all_frames):
        objs = frame.tracked_objects if hasattr(frame, 'tracked_objects') else frame
        for obj in objs:
            tok = obj.track_token
            rx, ry, rh = global_to_ego_centric(
                obj.center.x, obj.center.y, obj.center.heading, ref_x, ref_y, ref_h
            )
            spd = obj.velocity
            gvx = spd.x if hasattr(spd, 'x') else 0.0
            gvy = spd.y if hasattr(spd, 'y') else 0.0
            cos_h = np.cos(-ref_h)
            sin_h = np.sin(-ref_h)
            rvx = gvx * cos_h - gvy * sin_h
            rvy = gvx * sin_h + gvy * cos_h
            if tok not in lookup:
                lookup[tok] = []
            lookup[tok].append((t_idx, rx, ry, rh, rvx, rvy))
    return lookup


def extract_agent_histories(scenario, ref_x, ref_y, ref_h) -> dict[str, np.ndarray]:
    """Return {track_token: (N_PAST, 5)} for agents with complete history."""
    past_lists = list(scenario.get_past_tracked_objects(
        iteration=0, time_horizon=N_PAST * DT, num_samples=N_PAST
    ))
    present = scenario.initial_tracked_objects
    lookup = _build_agent_lookup(past_lists, present, ref_x, ref_y, ref_h)

    result = {}
    anchor_index = len(past_lists)
    expected = list(range(anchor_index + 1 - N_PAST, anchor_index + 1))
    for tok, frames in lookup.items():
        frames = frames[-N_PAST:]
        if [frame[0] for frame in frames] != expected:
            continue
        arr = np.array([[r, ry, rh, rvx, rvy] for (_, r, ry, rh, rvx, rvy) in frames],
                       dtype=np.float32)
        result[tok] = arr
    return result


def extract_agent_futures(scenario, agent_histories: dict, ref_x, ref_y, ref_h) -> dict[str, np.ndarray]:
    """Return {track_token: (N_FUTURE, 5)} for agents that appear in future frames."""
    future_lists = list(scenario.get_future_tracked_objects(
        iteration=0, time_horizon=N_FUTURE * DT, num_samples=N_FUTURE
    ))

    # A complete track has exactly one observation at each future timestamp.
    # Dropping missing frames or filling them at the tail would shift the trajectory.
    future_pos: dict[str, list] = {}
    for frame in future_lists:
        objs = frame.tracked_objects if hasattr(frame, 'tracked_objects') else frame
        positions = {
            obj.track_token: global_to_ego_centric(
                obj.center.x, obj.center.y, obj.center.heading, ref_x, ref_y, ref_h
            )
            for obj in objs if obj.track_token in agent_histories
        }
        for token, pose in positions.items():
            future_pos.setdefault(token, []).append(pose)

    return {
        token: build_agent_future_5col(np.asarray(poses, dtype=np.float32),
                                      agent_histories[token][-1, :2], dt=DT)
        for token, poses in future_pos.items()
        if len(future_lists) == len(poses) == N_FUTURE
    }


# ─── TTC + pair selection bridge ─────────────────────────────────────────────

def _tokens_to_int_ids(agent_histories: dict) -> tuple[dict, dict]:
    """Assign integer IDs to track tokens for compatibility with ttc_filter."""
    token_to_id = {tok: i + 1 for i, tok in enumerate(sorted(agent_histories))}
    id_to_token = {v: k for k, v in token_to_id.items()}
    return token_to_id, id_to_token


def run_ttc_analysis(ego_history: np.ndarray, agent_histories: dict) -> dict:
    """Run TTC analysis on ego vs all agents. Returns scenario_result dict."""
    ttc_cfg = TTCConfig()
    token_to_id, id_to_token = _tokens_to_int_ids(agent_histories)

    agent_results = []
    for tok, hist in agent_histories.items():
        aid = token_to_id[tok]
        lon_ttc, lat_ttc = compute_agent_ttc_sequence(hist, ego_history, ttc_cfg)
        lon_risk = check_dimension_risk(lon_ttc, ttc_cfg.LONGITUDINAL_TTC_THRESHOLD)
        lat_risk = check_dimension_risk(lat_ttc, ttc_cfg.LATERAL_TTC_THRESHOLD)
        agent_results.append({
            'agent_id': aid,
            'track_token': tok,
            'agent_data': hist,
            'lon_ttc': lon_ttc,
            'lat_ttc': lat_ttc,
            'lon_risk': lon_risk,
            'lat_risk': lat_risk,
            'keep': lon_risk or lat_risk,
        })

    return {
        'ego_data': ego_history,
        'agent_results': agent_results,
        'num_frames': len(ego_history),
        'file_name': '',
    }


# ─── boundary agents ─────────────────────────────────────────────────────────

BOUNDARY_RADIUS = 50.0  # metres: include agents within this distance of ego

def build_boundary_agents(
    scenario_result: dict,
    key_agent_tok: str,
    agent_hists: dict,
    agent_futs: dict,
) -> list:
    """Collect all agents except the key agent as boundary agents.

    Includes all agents that either (a) have TTC risk, or (b) are within
    BOUNDARY_RADIUS of ego at the last history frame.  Their histories are
    always stored; futures are included when available.

    Returns:
        List of dicts compatible with generate_danger_scenes.py IDM code:
        [{agent_id, agent_data (N_past,5), agent_future (N_fut,5) or None,
          lon_ttc, lat_ttc, lon_risk, lat_risk}]
    """
    boundary = []
    for r in scenario_result['agent_results']:
        tok = r['track_token']
        if tok == key_agent_tok:
            continue

        hist = agent_hists[tok]  # (N_past, 5)

        # distance filter: use last history position
        dist = float(np.linalg.norm(hist[-1, :2]))
        if not r['keep'] and dist > BOUNDARY_RADIUS:
            continue

        boundary.append({
            'agent_id':     r['agent_id'],
            'track_token':  tok,
            'agent_data':   hist,                     # (N_past, 5) history
            'agent_future': agent_futs.get(tok),      # (N_fut, 5) or None
            'lon_ttc':      r['lon_ttc'],
            'lat_ttc':      r['lat_ttc'],
            'lon_risk':     r['lon_risk'],
            'lat_risk':     r['lat_risk'],
        })

    return boundary


# ─── save ────────────────────────────────────────────────────────────────────

def save_danger_pair(
    scenario_name: str,
    ego_history: np.ndarray,
    ego_future_gt: np.ndarray,
    agent_history: np.ndarray,
    agent_future: np.ndarray,
    boundary_agents: list,
    selection_result: dict,
    gt_danger: float,
    output_dir: Path,
) -> Path:
    """Save a correctly formatted danger pair pkl."""
    output_dir.mkdir(parents=True, exist_ok=True)
    agent_id = selection_result['agent_id']
    out_path = output_dir / f"danger_pair_{scenario_name}_agent{agent_id}.pkl"

    data = {
        'pair_schema_version': _C.PAIR_SCHEMA_VERSION,
        'scenario_name':       scenario_name,
        'ego_history':         ego_history,       # (N_past, 5) ego-centric abs
        'ego_future_gt':       ego_future_gt,      # (N_fut, 5) ego-centric abs
        'key_agent_id':        agent_id,
        'key_agent_history':   agent_history,      # (N_past, 5) ego-centric abs
        'key_agent_future':    agent_future,       # (N_fut, 5) ego-centric abs
        'gt_danger':           gt_danger,
        'key_agent_lon_ttc':   selection_result['lon_ttc'],
        'key_agent_lat_ttc':   selection_result['lat_ttc'],
        'selection_reason':    selection_result.get('selection_reason', 'ttc'),
        # boundary agents: histories for GNN context + IDM reactive simulation
        'boundary_agents':     boundary_agents,   # list of dicts
        'num_boundary_agents': len(boundary_agents),
    }
    with open(out_path, 'wb') as f:
        pickle.dump(data, f, protocol=4)
    return out_path


# ─── per-scenario pipeline ────────────────────────────────────────────────────

def _compute_gt_danger(ego_future, agent_future):
    """Score the same absolute trajectories that are saved for training."""
    import torch
    from danger_score_torch import compute_single_trajectory_danger_torch, DangerScoreConfigTorch

    ego = torch.from_numpy(ego_future).unsqueeze(0)
    agent = torch.from_numpy(agent_future).unsqueeze(0)
    result = compute_single_trajectory_danger_torch(ego, agent, DangerScoreConfigTorch())
    return float(result['total_score'].item())


def process_scenario(scenario, output_dir: Path) -> Optional[Path]:
    """Full pipeline for one NuPlan scenario. Returns saved path or None."""
    name = scenario.scenario_name

    # reference pose = current ego state
    ref = scenario.initial_ego_state.rear_axle
    ref_x, ref_y, ref_h = ref.x, ref.y, ref.heading

    ego_hist = extract_ego_history(scenario, ref_x, ref_y, ref_h)
    if ego_hist is None:
        return None

    ego_fut = extract_ego_future(scenario, ref_x, ref_y, ref_h)
    if ego_fut is None:
        return None

    agent_hists = extract_agent_histories(scenario, ref_x, ref_y, ref_h)
    if not agent_hists:
        return None

    agent_futs = extract_agent_futures(scenario, agent_hists, ref_x, ref_y, ref_h)

    scenario_result = run_ttc_analysis(ego_hist, agent_hists)

    ttc_cfg  = TTCConfig()
    sel_cfg  = PairSelectionConfig()
    selection = select_key_agent_pair(scenario_result, ttc_cfg, sel_cfg)

    if not selection.get('selected', False):
        return None

    tok = next(
        r['track_token'] for r in scenario_result['agent_results']
        if r['agent_id'] == selection['agent_id']
    )

    agt_hist = agent_hists[tok]
    agt_fut  = agent_futs.get(tok)
    if agt_fut is None:
        return None  # A recorded six-second key-agent future is required.

    boundary_agents = build_boundary_agents(scenario_result, tok, agent_hists, agent_futs)

    gt_danger = _compute_gt_danger(ego_fut, agt_fut)

    return save_danger_pair(
        scenario_name=name,
        ego_history=ego_hist,
        ego_future_gt=ego_fut,
        agent_history=agt_hist,
        agent_future=agt_fut,
        boundary_agents=boundary_agents,
        selection_result=selection,
        gt_danger=gt_danger,
        output_dir=output_dir,
    )


# ─── main ────────────────────────────────────────────────────────────────────

def build_scenarios(n_scenarios: Optional[int] = None, scenario_types: Optional[list] = None):
    builder = NuPlanScenarioBuilder(
        data_root=DATA_ROOT,
        map_root=MAP_ROOT,
        sensor_root=None,
        db_files=None,
        map_version=MAP_VER,
    )
    sf = ScenarioFilter(
        scenario_types=scenario_types,
        scenario_tokens=None,
        log_names=None,
        map_names=None,
        num_scenarios_per_type=None,
        limit_total_scenarios=n_scenarios,
        timestamp_threshold_s=None,
        ego_displacement_minimum_m=10.0,  # skip near-static scenes
        expand_scenarios=False,
        remove_invalid_goals=False,
        shuffle=True,
    )
    worker = Sequential()
    return builder.get_scenarios(sf, worker)


def run(n_scenarios: Optional[int], output_dir: Path, skip_existing: bool = False,
        scenario_types: Optional[list] = None, seed: int = 42):
    random.seed(seed)
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build set of already-processed scenario names for fast lookup
    existing: set = set()
    if skip_existing:
        for p in output_dir.glob("danger_pair_*.pkl"):
            # filename: danger_pair_{scenario_name}_agent{id}.pkl
            parts = p.stem.split('_agent')[0]  # "danger_pair_{name}"
            sc_name = parts[len("danger_pair_"):]
            existing.add(sc_name)
        logger.info(f"Skipping {len(existing)} already-processed scenarios")

    scenarios = build_scenarios(n_scenarios, scenario_types=scenario_types)
    total = len(scenarios)
    logger.info(f"Processing {total} scenarios → {output_dir}")

    saved, failed, skipped = 0, 0, 0
    for i, sc in enumerate(scenarios, 1):
        if skip_existing and sc.scenario_name in existing:
            skipped += 1
            logger.debug(f"[{i}/{total}] skip (exists): {sc.scenario_name}")
            continue
        try:
            path = process_scenario(sc, output_dir)
            if path:
                saved += 1
                logger.info(f"[{i}/{total}] saved: {path.name}")
            else:
                logger.debug(f"[{i}/{total}] no dangerous pair: {sc.scenario_name}")
        except Exception as e:
            failed += 1
            logger.warning(f"[{i}/{total}] failed {sc.scenario_name}: {e}")

    logger.info(
        f"Done. Saved {saved} new danger pairs, {skipped} skipped, "
        f"{failed} failures out of {total} scenarios."
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--n_scenarios', type=int, help='Number of scenarios to process')
    group.add_argument('--all', action='store_true', help='Process all Pittsburgh scenarios')
    parser.add_argument('--seed', type=int, default=42, help='Seed for nuPlan scenario selection')
    parser.add_argument('--output', type=str, default=str(OUTPUT_DIR))
    parser.add_argument('--skip_existing', action='store_true',
                        help='Skip scenarios whose danger_pair pkl already exists')
    parser.add_argument('--scenario_types', type=str, default=None,
                        help='Comma-separated NuPlan scenario types to filter, e.g. '
                             'traversing_intersection,traversing_traffic_light_intersection')
    args = parser.parse_args()

    n = None if args.all else args.n_scenarios
    types = [t.strip() for t in args.scenario_types.split(',')] if args.scenario_types else None
    run(n, Path(args.output), skip_existing=args.skip_existing, scenario_types=types, seed=args.seed)
