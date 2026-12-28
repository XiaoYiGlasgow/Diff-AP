#!/usr/bin/env python3

"""
nuPlan Data processing is as 12 Wee Feature Vector
 Complete data-processing process
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
from pathlib import Path

# Repository Roots with nuplan-devkit  Add sys.path
_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO, _REPO / 'models', _REPO / 'utils', _REPO / 'preprocessing'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import config as dm_config

if dm_config.NUPLAN_DEVKIT_ROOT not in sys.path:
    sys.path.append(dm_config.NUPLAN_DEVKIT_ROOT)

from data_utils import (
    sampled_past_ego_states_to_tensor,
    sampled_past_timestamps_to_tensor,
    sampled_tracked_objects_to_tensor_list,
    agent_past_process,
    agent_future_process,
    get_neighbor_vector_set_map,
    map_process,
    encoding_vectornet_features,
    get_route_lane_progress,
    build_route_channels,
    reorder_lane_ids
)

from nuplan.planning.training.preprocessing.feature_builders.vector_builder_utils import VectorFeatureLayer
from nuplan.common.actor_state.state_representation import Point2D


def process_nuplan_scenario_to_12d_features(scenario, config):
    """
     Will be Single nuPlan The scene is processed as 12 Wee Feature Vector

    Args:
        scenario: nuPlan scene object
        config:  Configure Parameters

    Returns:
        feature_df:  Organisation 12 The D-Female vector DataFrame
    """

    print(f" Handle scenes: {scenario.scenario_name}")

    # 1.  Ripping ego Historical Trails
    # 19 The frame is real. + The current frame, the anchors are down. t0.
    print("1.  Ripping ego Historical Trails...")
    n_past = config['num_past_poses']
    past_dt = float(config['past_time_horizon']) / n_past
    ego_states = list(scenario.get_ego_past_trajectory(
        iteration=0,
        num_samples=n_past - 1,
        time_horizon=(n_past - 1) * past_dt
    )) + [scenario.initial_ego_state]

    past_ego_states = sampled_past_ego_states_to_tensor(ego_states)
    past_timestamps = sampled_past_timestamps_to_tensor(ego_states)

    print(f"   Ego Historical Trails: {past_ego_states.shape}")

    # 2.  Ripping ego Future trajectory (used for ground truth)
    print("2.  Ripping ego Future trajectory...")
    ego_future_states = scenario.get_ego_future_trajectory(
        iteration=0,
        num_samples=config['num_future_poses'],
        time_horizon=config['future_time_horizon']
    )

    ego_future_states_list = list(ego_future_states)

    if not ego_future_states_list:
        raise ValueError("The future trajectory is empty.")

    #  Local reference bit position is current ego(t0).
    ref_state = scenario.initial_ego_state
    current_x = ref_state.rear_axle.x
    current_y = ref_state.rear_axle.y
    current_heading = ref_state.rear_axle.heading

    #  Save ego- The absolute position, before the coordinates are converted.
    ego_last_absolute_position = np.array([current_x, current_y], dtype=np.float32)
    print(f"    Save ego Absolute location: [{ego_last_absolute_position[0]:.4f}, {ego_last_absolute_position[1]:.4f}]")

    #  Restoration of coordinates system: conversion of global coordinate increments to vehicle local coordinate increments
    # Consistency with the reasoning phase:X Axes point to the front of the vehicle.,Y Axes point to the left side of the vehicle.
    cos_h = np.cos(current_heading)
    sin_h = np.sin(current_heading)

    ego_future_increments = []

    # I’m not sure.0 Increases to 0 ( Keep at start position)
    ego_future_increments.append([0.0, 0.0])

    #  From the 1 Starts the calculation of incremental and conversion to a local coordinate system for vehicles
    for i in range(1, len(ego_future_states_list)):
        prev_state = ego_future_states_list[i-1]
        curr_state = ego_future_states_list[i]

        #  Calculates the increment under the global coordinate system
        global_dx = curr_state.rear_axle.x - prev_state.rear_axle.x
        global_dy = curr_state.rear_axle.y - prev_state.rear_axle.y

        #  Converted to local coordinates of vehicles (global) →  Local reverse transformation)
        #  Local Coordinate System:X Axes point to the front of the vehicle.,Y Axes point to the left side of the vehicle.
        local_dx = global_dx * cos_h + global_dy * sin_h
        local_dy = -global_dx * sin_h + global_dy * cos_h

        ego_future_increments.append([local_dx, local_dy])

    ego_future = np.array(ego_future_increments, dtype=np.float32)

    #  Decision-making D:EGO_HISTORY  Save [20,2]  Local coordinates of vehicles are frame-by-frame increments
    # with ego_future  Agreement, same orientation for reference current_heading( Future 0 Points=t=0  Current ego)
    ego_history_increments = [[0.0, 0.0]]
    for i in range(1, len(ego_states)):
        g_dx = ego_states[i].rear_axle.x - ego_states[i-1].rear_axle.x
        g_dy = ego_states[i].rear_axle.y - ego_states[i-1].rear_axle.y
        ego_history_increments.append([
            g_dx * cos_h + g_dy * sin_h,     # local_dx( Forward)
            -g_dx * sin_h + g_dy * cos_h,    # local_dy( Left)
        ])
    ego_history_local = torch.from_numpy(np.array(ego_history_increments, dtype=np.float32))  # [20,2]

    print(f"   ✅ Ego Future trajectory (local coordinates of vehicles)): {ego_future.shape}")
    print(f"   📊  Local Coordinate Range: x[{ego_future[:, 0].min():.2f}, {ego_future[:, 0].max():.2f}], y[{ego_future[:, 1].min():.2f}, {ego_future[:, 1].max():.2f}]")
    print(f"   🧭  Vehicle heading towards: {current_heading:.4f} rad ({np.degrees(current_heading):.1f}°)")

    # 3.  Extracting other vehicle tracks
    # The other vehicles are the same. 19 The frame is real. +  Current Frame.
    print("3.  Extracting other vehicle tracks...")
    past_tracked_objects = list(scenario.get_past_tracked_objects(
        iteration=0,
        time_horizon=(n_past - 1) * past_dt,
        num_samples=n_past - 1
    )) + [scenario.initial_tracked_objects]

    tracked_objects_tensor_list, tracked_objects_types = sampled_tracked_objects_to_tensor_list(
        past_tracked_objects
    )

    #  Process agent Data
    ego_past, agents_past, agent_indices = agent_past_process(
        past_ego_states,
        past_timestamps,
        tracked_objects_tensor_list,
        tracked_objects_types,
        config['num_agents']
    )

    print(f"   ✅  Other vehicle tracks: {len(agents_past)} 1 vehicle")

    # 4.  Extract future tracks of other vehicles
    print("4.  Extract future tracks of other vehicles...")
    present_tracked_objects = scenario.initial_tracked_objects
    future_tracked_objects = [
        tracked_objects
        for tracked_objects in scenario.get_future_tracked_objects(
            iteration=0,
            time_horizon=config['future_time_horizon'],
            num_samples=config['num_future_poses']
        )
    ]
    sampled_future_observations = [present_tracked_objects] + future_tracked_objects
    future_tracked_objects_tensor_list, _ = sampled_tracked_objects_to_tensor_list(
        sampled_future_observations
    )
    agents_future = agent_future_process(
        scenario.initial_ego_state,
        future_tracked_objects_tensor_list,
        config['num_agents'],
        agent_indices
    )

    # 5.  Extract Map Information
    print("4.  Extract Map Information...")
    current_ego_state = ego_states[-1]
    ego_position = Point2D(current_ego_state.rear_axle.x, current_ego_state.rear_axle.y)

    #  Fetch Map Features(D1-2 route  Contract: Fax route_roadblock_ids + Sequence lane_ids)
    route_roadblock_ids = scenario.get_route_roadblock_ids() or []
    coords, traffic_light_data, lane_ids = get_neighbor_vector_set_map(
        scenario.map_api,
        config['map_features'],
        ego_position,
        config['map_radius'],
        route_roadblock_ids,
        [],  # traffic_light_status_data, Add as you want.
        return_lane_ids=True
    )
    route_lane_progress = get_route_lane_progress(
        scenario.map_api, ego_position, config['map_radius'], route_roadblock_ids
    )

    #  Processing of map data (retribution) selected_indices:lane The only source of the truth in the sort.)
    vector_map, selected_indices = map_process(
        current_ego_state.rear_axle,
        coords,
        traffic_light_data,
        config['map_features'],
        config['max_elements'],
        config['max_points'],
        config['interpolation_method'],
        return_selected_indices=True
    )
    # route The three-way must be in place. map_process  Then, and then, and then, and then, and then, and then, and then, and then, and then, and then, and then, and then, and then, and then, and then, and then, and then, and then, and then, and then, and then, and then, and then, and then, and then, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, and, lane  Order Construct
    if config.get('route_mode', 'none') == 'three_channel':
        ordered_lane_ids = reorder_lane_ids(lane_ids, selected_indices.get('LANE', []))
        lane_route_channels = build_route_channels(
            ordered_lane_ids, vector_map['lanes'],
            route_lane_progress, config['max_elements']['LANE'], config['map_radius']
        )
    else:
        lane_route_channels = None   # route_mode='none' -> col6/7/8  Keep All 0

    print(f"   ✅  Map Information: {len(vector_map['lanes'])} A driveway.")

    # 6.  Generate 12 Wee Feature Vector
    print("5.  Generate 12 Wee Feature Vector...")

    #  Access to reference time
    T_ref = past_timestamps[-1].item()

    #  Call Encoding Functions Generation 12 V-Demex
    feature_df = encoding_vectornet_features(
        agents_past,
        agents_future,
        ego_past,
        ego_future,
        vector_map,
        past_timestamps,
        T_ref,
        ego_history=ego_history_local,  # [20,2]  Local increment (decision-making)D)
        lane_route_channels=lane_route_channels,  # route  Three. -> lane col6/col7/col8
        # D3(08-06):config I’m not giving this key until... True ⇒ The same bytes as the caller
        drop_static=config.get('drop_static', True)
    )

    # ✅  Critical fix: Manually set right ego Absolute location
    feature_df.at[0, 'EGO_LAST_POS'] = ego_last_absolute_position.tolist()
    print(f"    Manual Settings EGO_LAST_POS: [{ego_last_absolute_position[0]:.4f}, {ego_last_absolute_position[1]:.4f}]")

    print(f"   12 Weight feature vector generation complete")
    print(f"    Characteristic Matrix Shape: {feature_df.iloc[0]['POLYLINE_FEATURES'].shape}")

    return feature_df


def process_nuplan_scenario_to_12d_features_silent(scenario, config):
    """
    Quietly handle individual nuPlan The scene is 12 DV vector (no output at all))
    """
    import sys
    import os
    from io import StringIO

    # Redirect all outputs to empty
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    sys.stdout = StringIO()
    sys.stderr = StringIO()

    try:
        # 1.  Ripping ego Historical Trails
        # 19 The frame is real. +  Current frame, anchor ego_states[-1] = t0.
        n_past = config['num_past_poses']
        past_dt = float(config['past_time_horizon']) / n_past
        ego_states = list(scenario.get_ego_past_trajectory(
            iteration=0,
            num_samples=n_past - 1,
            time_horizon=(n_past - 1) * past_dt
        )) + [scenario.initial_ego_state]
        past_ego_states = sampled_past_ego_states_to_tensor(ego_states)
        past_timestamps = sampled_past_timestamps_to_tensor(ego_states)

        # 2.  Ripping ego Future trajectory
        ego_future_states = scenario.get_ego_future_trajectory(
            iteration=0,
            num_samples=config['num_future_poses'],
            time_horizon=config['future_time_horizon']
        )

        ego_future_states_list = list(ego_future_states)

        if not ego_future_states_list:
            raise ValueError("The future trajectory is empty.")

        #  Local reference bit position is current ego(t0);increments[0]=[0,0],cumsum[i]  Overwrite i·dt  Organisation.
        ref_state = scenario.initial_ego_state
        current_x = ref_state.rear_axle.x
        current_y = ref_state.rear_axle.y
        current_heading = ref_state.rear_axle.heading

        #  Save ego- The absolute position, before the coordinates are converted.
        ego_last_absolute_position = np.array([current_x, current_y], dtype=np.float32)

        #  Restoration of coordinates system: conversion of global coordinate increments to vehicle local coordinate increments
        # Consistency with the reasoning phase:X Axes point to the front of the vehicle.,Y Axes point to the left side of the vehicle.
        cos_h = np.cos(current_heading)
        sin_h = np.sin(current_heading)

        ego_future_increments = []

        # I’m not sure.0 Increases to 0 ( Keep at start position)
        ego_future_increments.append([0.0, 0.0])

        #  From the 1 Starts the calculation of incremental and conversion to a local coordinate system for vehicles
        for i in range(1, len(ego_future_states_list)):
            prev_state = ego_future_states_list[i-1]
            curr_state = ego_future_states_list[i]

            #  Calculates the increment under the global coordinate system
            global_dx = curr_state.rear_axle.x - prev_state.rear_axle.x
            global_dy = curr_state.rear_axle.y - prev_state.rear_axle.y

            #  Converted to local coordinates of vehicles (global) →  Local reverse transformation)
            #  Local Coordinate System:X Axes point to the front of the vehicle.,Y Axes point to the left side of the vehicle.
            local_dx = global_dx * cos_h + global_dy * sin_h
            local_dy = -global_dx * sin_h + global_dy * cos_h

            ego_future_increments.append([local_dx, local_dy])

        ego_future = np.array(ego_future_increments, dtype=np.float32)

        #  Decision-making D:EGO_HISTORY  Save [20,2]  Local coordinates of vehicles are frame-by-frame increments
        # with ego_future  Agreement, same orientation for reference current_heading( Future 0 Points=t=0  Current ego)
        ego_history_increments = [[0.0, 0.0]]
        for i in range(1, len(ego_states)):
            g_dx = ego_states[i].rear_axle.x - ego_states[i-1].rear_axle.x
            g_dy = ego_states[i].rear_axle.y - ego_states[i-1].rear_axle.y
            ego_history_increments.append([
                g_dx * cos_h + g_dy * sin_h,     # local_dx( Forward)
                -g_dx * sin_h + g_dy * cos_h,    # local_dy( Left)
            ])
        ego_history_local = torch.from_numpy(np.array(ego_history_increments, dtype=np.float32))  # [20,2]

        # 3.  Extracting other vehicle tracks
        # 19 The frame is real.(10 Hz)+  Current Frame.
        past_tracked_objects = list(scenario.get_past_tracked_objects(
            iteration=0,
            time_horizon=(n_past - 1) * past_dt,
            num_samples=n_past - 1
        )) + [scenario.initial_tracked_objects]

        tracked_objects_tensor_list, tracked_objects_types = sampled_tracked_objects_to_tensor_list(
            past_tracked_objects
        )

        ego_past, agents_past, agent_indices = agent_past_process(
            past_ego_states,
            past_timestamps,
            tracked_objects_tensor_list,
            tracked_objects_types,
            config['num_agents']
        )

        # 4.  Extract future tracks of other vehicles
        present_tracked_objects = scenario.initial_tracked_objects
        future_tracked_objects = [
            tracked_objects
            for tracked_objects in scenario.get_future_tracked_objects(
                iteration=0,
                time_horizon=config['future_time_horizon'],
                num_samples=config['num_future_poses']
            )
        ]
        sampled_future_observations = [present_tracked_objects] + future_tracked_objects
        future_tracked_objects_tensor_list, _ = sampled_tracked_objects_to_tensor_list(
            sampled_future_observations
        )
        agents_future = agent_future_process(
            scenario.initial_ego_state,
            future_tracked_objects_tensor_list,
            config['num_agents'],
            agent_indices
        )

        # 5.  Extract Map Information
        current_ego_state = ego_states[-1]
        ego_position = Point2D(current_ego_state.rear_axle.x, current_ego_state.rear_axle.y)

        # D1-2 route The contract: the truth. route_roadblock_ids + with coords['LANE']  Same-sequenced lane_ids
        route_roadblock_ids = scenario.get_route_roadblock_ids() or []
        coords, traffic_light_data, lane_ids = get_neighbor_vector_set_map(
            scenario.map_api,
            config['map_features'],
            ego_position,
            config['map_radius'],
            route_roadblock_ids,
            [],
            return_lane_ids=True
        )
        route_lane_progress = get_route_lane_progress(
            scenario.map_api, ego_position, config['map_radius'], route_roadblock_ids
        )

        vector_map, selected_indices = map_process(
            current_ego_state.rear_axle,
            coords,
            traffic_light_data,
            config['map_features'],
            config['max_elements'],
            config['max_points'],
            config['interpolation_method'],
            return_selected_indices=True
        )
        if config.get('route_mode', 'none') == 'three_channel':
            ordered_lane_ids = reorder_lane_ids(lane_ids, selected_indices.get('LANE', []))
            lane_route_channels = build_route_channels(
                ordered_lane_ids, vector_map['lanes'],
                route_lane_progress, config['max_elements']['LANE'], config['map_radius']
            )
        else:
            lane_route_channels = None   # route_mode='none' -> col6/7/8  Keep All 0

        # 6.  Generate 12 Wee Feature Vector
        T_ref = past_timestamps[-1].item()
        feature_df = encoding_vectornet_features(
            agents_past,
            agents_future,
            ego_past,
            ego_future,
            vector_map,
            past_timestamps,
            T_ref,
            ego_history=ego_history_local,  # [20,2]  Local increment (decision-making)D)
            lane_route_channels=lane_route_channels,  # route  Three. -> lane col6/col7/col8
            # D3(08-06):config I’m not giving this key until... True ⇒ The same bytes as the caller
            drop_static=config.get('drop_static', True)
        )

        # ✅  Critical fix: Manually set right ego Absolute location
        feature_df.at[0, 'EGO_LAST_POS'] = ego_last_absolute_position.tolist()

        return feature_df

    finally:
        #  Restore Output
        sys.stdout = old_stdout
        sys.stderr = old_stderr


def batch_process_nuplan_data(scenario_list, config, output_dir):
    """
     Batch processing multiple nuPlan scene

    Args:
        scenario_list: nuPlan scene list
        config:  Configure Parameters
        output_dir:  Output Directory
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    total_scenarios = len(scenario_list)
    print(f"🚀  Start Batch Processing {total_scenarios} A scene.")
    print(f"📁  Output Directory: {output_dir}")

    processed_count = 0
    failed_count = 0

    # E1(log-disjoint):  Sidewalk. manifest, Recording successful disk samples. token→log_name(No change. pkl schema)
    log_manifest = []

    #  Add progress bar and time estimate
    import time
    start_time = time.time()

    for i, scenario in enumerate(scenario_list):
        try:
            #  Calculated progress as a percentage
            progress = (i + 1) / total_scenarios * 100

            #  Estimated remaining time
            if i > 0:
                elapsed_time = time.time() - start_time
                avg_time_per_scenario = elapsed_time / i
                remaining_scenarios = total_scenarios - i
                estimated_remaining_time = avg_time_per_scenario * remaining_scenarios

                print(f"\n📊  Processing progress: {i+1}/{total_scenarios} ({progress:.1f}%)")
                print(f"⏰  Time used: {elapsed_time/60:.1f} min")
                print(f"⏳  Projected balance: {estimated_remaining_time/60:.1f} min")
                print(f"🎯  Handle scenes: {scenario.scenario_name}")
            else:
                print(f"\n📊  Processing progress: {i+1}/{total_scenarios} ({progress:.1f}%)")
                print(f"🎯  Handle scenes: {scenario.scenario_name}")

            #  Handle individual scenes
            feature_df = process_nuplan_scenario_to_12d_features(scenario, config)

            #  Save Results
            scenario_name = scenario.scenario_name
            output_file = output_dir / f"features_{scenario_name}.pkl"
            feature_df.to_pickle(output_file)

            # E1(log-disjoint): The record is only made after the record is made. Promise. manifest  Lines pkl The file is one-on-one.
            log_manifest.append({"token": scenario_name, "log_name": scenario.log_name})

            print(f"✅  scene {scenario_name}  Processing completed")
            processed_count += 1

        except Exception as e:
            print(f"❌  scene {scenario.scenario_name}  Process failed: {e}")
            failed_count += 1
            continue

    #  Final statistics
    total_time = time.time() - start_time
    print(f"\n📊  Batch processing completed:")
    print(f"   ✅  Successfully processed: {processed_count} A scene.")
    print(f"   ❌  Process failed: {failed_count} A scene.")
    print(f"   ⏰  Total time: {total_time/60:.1f} min")
    print(f"   📁  Saves the result in: {output_dir}")

    # E1(log-disjoint):  End of batch token→log_name  Sidewalk. manifest,For split_log_disjoint.py  Press log  Group
    import json
    manifest_path = output_dir / "log_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(log_manifest, f, ensure_ascii=False, indent=2)
    print(f"   🗂  log manifest  Write: {manifest_path}({len(log_manifest)}  Article)")


def create_default_config():
    """ Create Default Configuration Parameters (Sole Source)=config.py, Decision-making C; Map LANE-only, Decision-making A)"""
    return {
        #  Time-related parameters (reading) config.py)
        'num_past_poses': dm_config.NUM_PAST_POSES,          # 20
        'num_future_poses': dm_config.NUM_FUTURE_POSES,      # 60
        'past_time_horizon': float(dm_config.PAST_TIME_HORIZON),     # 2.0
        'future_time_horizon': float(dm_config.FUTURE_TIME_HORIZON), # 6.0

        #  Vehicle-related parameters
        'num_agents': dm_config.NUM_AGENTS,                  # 20

        #  Map-related parameters(LANE-only, Decision-making A)
        'map_features': dm_config.MAP_FEATURES,              # ["LANE"]
        'map_radius': float(dm_config.MAP_RADIUS),           # 50.0
        'max_elements': dm_config.MAX_ELEMENTS,              # {"LANE": 40}
        'max_points': dm_config.MAX_POINTS,                  # {"LANE": 50}
        'interpolation_method': dm_config.INTERPOLATION,     # "linear"

        # route Injection mode:'none'= Three-way zero.;
        # 'three_channel'= Enable proximity/progress/is_on_route. Default none.
        'route_mode': getattr(dm_config, 'ROUTE_MODE', 'none')
    }


def create_full_retention_config():
    """ Optional configuration: Maintaining and recording static vehicles label,agent  Upper limit 64, lane  Upper limit 68,  Map Radius 50 m."""
    cfg = create_default_config()
    cfg['num_agents'] = 64
    cfg['max_elements'] = {**cfg['max_elements'], 'LANE': 68}
    cfg['drop_static'] = False
    return cfg


def demo_process_single_scenario():
    """ Shows how to handle individual scenes"""

    print("🧪  Presentation: Handle individual nuPlan The scene is 12 Wee Feature Vector")

    #  Import nuPlan Related Modules
    from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
    from nuplan.planning.utils.multithreading.worker_sequential import Sequential
    from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter

    try:
        #  Create scene builder -  Use mini Dataset
        data_root = os.environ.get("NUPLAN_MINI_ROOT", dm_config.DATA_PATH)
        scenario_builder = NuPlanScenarioBuilder(
            data_root=data_root,
            map_root=dm_config.MAP_PATH,
            sensor_root=dm_config.SENSOR_PATH,
            db_files=None,
            map_version="nuplan-maps-v1.0"
        )

        #  Create scene filter
        scenario_filter = ScenarioFilter(
            scenario_types=None,
            scenario_tokens=None,
            log_names=None,
            map_names=None,
            num_scenarios_per_type=None,
            limit_total_scenarios=1,  #  Only���1 A scene for a demonstration
            timestamp_threshold_s=None,
            ego_displacement_minimum_m=None,
            expand_scenarios=False,
            remove_invalid_goals=False,
            shuffle=False
        )
        
        #  Use Sequential Executor
        worker = Sequential()
        scenarios = scenario_builder.get_scenarios(scenario_filter, worker)

        if scenarios:
            scenario = scenarios[0]  #  Use First scene
            print(f" Use scene: {scenario.scenario_name}")
            config = create_default_config()

            #  Handle scenes
            feature_df = process_nuplan_scenario_to_12d_features(scenario, config)

            #  Analysis
            polyline_features = feature_df.iloc[0]['POLYLINE_FEATURES']

            print(f"\n📊  Processing results analysis:")
            print(f"    Characteristic Matrix Shape: {polyline_features.shape}")
            print(f"   12 VIDS CONTAIN:")
            print(f"     [0:2] x_start, y_start")
            print(f"     [2:4] x_end, y_end")
            print(f"     [4]   heading_start")
            print(f"     [5]   heading_end")
            print(f"     [6]   normalized_timestamp")
            print(f"     [7]   v_start")
            print(f"     [8]   v_end")
            print(f"     [9]   subgraph_ID")
            print(f"     [10]  start_time")
            print(f"     [11]  end_time")

            #  Save Example Results
            output_dir = Path(dm_config.PROCESSED_DATA_DIR)  # Remedial dict `config` It’s dark. AttributeError
            output_dir.mkdir(parents=True, exist_ok=True)
            output_file = output_dir / "demo_12d_features.pkl"
            feature_df.to_pickle(output_file)

            print(f"\n✅  Demonstration complete! Save result to: {output_file}")
            return True

        else:
            print("❌ No test scene found")
            return False

    except Exception as e:
        print(f"❌  Presentation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='nuPlan Data processing is as 12 Wee Feature Vector')
    parser.add_argument('--demo', action='store_true', help=' Run a demo')
    parser.add_argument('--batch', type=str, help=' Batch processing, specify output directories')

    parser.add_argument('--pair-dir', type=Path, help='Build features for the scene tokens in this danger-pair directory')
    args = parser.parse_args()
    if args.pair_dir is not None and not args.batch:
        parser.error('--pair-dir requires --batch')
    tokens = None
    if args.pair_dir is not None:
        tokens = sorted({p.stem.removeprefix('danger_pair_').removeprefix('features_').split('_agent', 1)[0]
                         for p in args.pair_dir.glob('danger_pair_*.pkl')})
        if not tokens:
            parser.error(f'No danger-pair files in {args.pair_dir}')

    if args.demo:
        print("🎯  Presentation Mode")
        success = demo_process_single_scenario()
        exit(0 if success else 1)
    elif args.batch:
        print("🎯  Batch Mode")
        output_dir = args.batch

        #  Import nuPlan Related Modules
        from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
        from nuplan.planning.utils.multithreading.worker_sequential import Sequential
        from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter

        try:
            #  Create scene builder -  Use complete dataset
            data_root = dm_config.DATA_PATH
            scenario_builder = NuPlanScenarioBuilder(
                data_root=data_root,
                map_root=dm_config.MAP_PATH,
                sensor_root=dm_config.SENSOR_PATH,
                db_files=None,
                map_version="nuplan-maps-v1.0"
            )

            #  Create scene filter - We’ll handle a few scenes first.
            scenario_filter = ScenarioFilter(
                scenario_types=None,
                scenario_tokens=tokens,
                log_names=None,
                map_names=None,
                num_scenarios_per_type=None,
                limit_total_scenarios=10000 if tokens is None else None,
                timestamp_threshold_s=None,
                ego_displacement_minimum_m=None,
                expand_scenarios=False,
                remove_invalid_goals=False,
                shuffle=tokens is None
            )

            #  Use Sequential Executor
            worker = Sequential()
            scenarios = scenario_builder.get_scenarios(scenario_filter, worker)

            config = create_default_config()

            #  Batch all scenes
            batch_process_nuplan_data(scenarios, config, output_dir)

        except Exception as e:
            print(f"❌  Batch processing failed: {e}")
            import traceback
            traceback.print_exc()
            exit(1)

    else:
        print("""
🔧 nuPlan Data processing is as 12 Wee Feature Vector

 Usage method:
1.  Run a demo:
   python process_nuplan_to_12d.py --demo

2.  Batch processing:
   python process_nuplan_to_12d.py --batch /path/to/output

12 Wear-specific vector format:
[x_start, y_start, x_end, y_end, heading_start, heading_end, 
 normalized_timestamp, v_start, v_end, subgraph_ID, start_time, end_time]
""")

        #  Default Run Presentation
        print(" Default Run Presentation...")
        demo_process_single_scenario()
