import os
import torch
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt


import config
from gnn_module import subgraph_pooling


from nuplan.database.nuplan_db.nuplan_scenario_queries import *
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import NuPlanScenario
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import ScenarioExtractionInfo
from nuplan.common.actor_state.state_representation import Point2D, StateSE2
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.geometry.torch_geometry import vector_set_coordinates_to_local_frame
from nuplan.common.geometry.torch_geometry import global_state_se2_tensor_to_local
from nuplan.planning.training.preprocessing.features.agents import Agents
from nuplan.planning.training.preprocessing.features.trajectory_utils import convert_absolute_to_relative_poses
from nuplan.planning.training.preprocessing.feature_builders.vector_builder_utils import *
from nuplan.planning.training.preprocessing.utils.vector_preprocessing import interpolate_points
from nuplan.planning.training.preprocessing.utils.agents_preprocessing import (
    AgentInternalIndex,
    EgoInternalIndex,
    sampled_past_ego_states_to_tensor,
    sampled_past_timestamps_to_tensor,
    compute_yaw_rate_from_state_tensors,
    filter_agents_tensor,
    pack_agents_tensor,
    pad_agent_states
)


def _extract_agent_tensor(tracked_objects, track_token_ids, object_types):
    """
    Extracts the relevant data from the agents present in a past detection into a tensor.
    Only objects of specified type will be transformed. Others will be ignored.
    The output is a tensor as described in AgentInternalIndex
    :param tracked_objects: The tracked objects to turn into a tensor.
    :track_token_ids: A dictionary used to assign track tokens to integer IDs.
    :object_type: TrackedObjectType to filter agents by.
    :return: The generated tensor and the updated track_token_ids dict.
    """
    #  Repair: Check the type of object and correct access method
    if hasattr(tracked_objects, 'tracked_objects'):
        #  If DetectionsTracks  object, use it tracked_objects  Properties
        tracked_objects_instance = tracked_objects.tracked_objects
    else:
        #  If it’s already been TrackedObjects  Object, Direct Use
        tracked_objects_instance = tracked_objects

    #  Process multiple object types
    agents = []
    for object_type in object_types:
        agents.extend(tracked_objects_instance.get_tracked_objects_of_type(object_type))

    output = torch.zeros((len(agents), AgentInternalIndex.dim()), dtype=torch.float32)
    max_agent_id = len(track_token_ids)
    agent_types = []  #  Repair: Initialization agent_types  List

    for idx, agent in enumerate(agents):
        if agent.track_token not in track_token_ids:
            track_token_ids[agent.track_token] = max_agent_id
            max_agent_id += 1
        track_token_int = track_token_ids[agent.track_token]

        output[idx, AgentInternalIndex.track_token()] = float(track_token_int)
        output[idx, AgentInternalIndex.vx()] = agent.velocity.x
        output[idx, AgentInternalIndex.vy()] = agent.velocity.y
        output[idx, AgentInternalIndex.heading()] = agent.center.heading
        output[idx, AgentInternalIndex.width()] = agent.box.width
        output[idx, AgentInternalIndex.length()] = agent.box.length
        output[idx, AgentInternalIndex.x()] = agent.center.x
        output[idx, AgentInternalIndex.y()] = agent.center.y
        agent_types.append(agent.tracked_object_type)

    return output, track_token_ids, agent_types


def sampled_tracked_objects_to_tensor_list(past_tracked_objects):
    """
    Tensorizes the agents features from the provided past detections.
    For N past detections, output is a list of length N, with each tensor as described in `_extract_agent_tensor()`.
    :param past_tracked_objects: The tracked objects to tensorize.
    :return: The tensorized objects.
    """
    object_types = [TrackedObjectType.VEHICLE]
    output = []
    output_types = []
    track_token_ids = {}

    for i in range(len(past_tracked_objects)):
        tensorized, track_token_ids, agent_types = _extract_agent_tensor(past_tracked_objects[i], track_token_ids,
                                                                         object_types)
        output.append(tensorized)
        output_types.append(agent_types)

    return output, output_types


def global_velocity_to_local(velocity, anchor_heading):
    velocity_x = velocity[:, 0] * torch.cos(anchor_heading) + velocity[:, 1] * torch.sin(anchor_heading)
    velocity_y = velocity[:, 1] * torch.cos(anchor_heading) - velocity[:, 0] * torch.sin(anchor_heading)

    return torch.stack([velocity_x, velocity_y], dim=-1)


def convert_absolute_quantities_to_relative(agent_state, ego_state, agent_type='ego'):
    """
    Converts the agent' poses and relative velocities from absolute to ego-relative coordinates.
    :param agent_state: The agent states to convert, in the AgentInternalIndex schema.
    :param ego_state: The ego state to convert, in the EgoInternalIndex schema.
    :return: The converted states, in AgentInternalIndex schema.
    """
    ego_pose = torch.tensor(
        [
            float(ego_state[EgoInternalIndex.x()].item()),
            float(ego_state[EgoInternalIndex.y()].item()),
            float(ego_state[EgoInternalIndex.heading()].item()),
        ],
        dtype=torch.float64,
    )

    if agent_type == 'ego':
        agent_global_poses = agent_state[:, [EgoInternalIndex.x(), EgoInternalIndex.y(), EgoInternalIndex.heading()]]
        transformed_poses = global_state_se2_tensor_to_local(agent_global_poses, ego_pose, precision=torch.float64)
        agent_state[:, EgoInternalIndex.x()] = transformed_poses[:, 0].float()
        agent_state[:, EgoInternalIndex.y()] = transformed_poses[:, 1].float()
        agent_state[:, EgoInternalIndex.heading()] = transformed_poses[:, 2].float()
    else:
        agent_global_poses = agent_state[:,
                             [AgentInternalIndex.x(), AgentInternalIndex.y(), AgentInternalIndex.heading()]]
        agent_global_velocities = agent_state[:, [AgentInternalIndex.vx(), AgentInternalIndex.vy()]]
        transformed_poses = global_state_se2_tensor_to_local(agent_global_poses, ego_pose, precision=torch.float64)
        transformed_velocities = global_velocity_to_local(agent_global_velocities, ego_pose[-1])
        agent_state[:, AgentInternalIndex.x()] = transformed_poses[:, 0].float()
        agent_state[:, AgentInternalIndex.y()] = transformed_poses[:, 1].float()
        agent_state[:, AgentInternalIndex.heading()] = transformed_poses[:, 2].float()
        agent_state[:, AgentInternalIndex.vx()] = transformed_velocities[:, 0].float()
        agent_state[:, AgentInternalIndex.vy()] = transformed_velocities[:, 1].float()

    return agent_state


def agent_past_process(past_ego_states, past_time_stamps, past_tracked_objects, tracked_objects_types, num_agents):
    """
    This function process the data from the raw agent data.
    :param past_ego_states: The input tensor data of the ego past.
    :param past_time_stamps: The input tensor data of the past timestamps.
    :param past_time_stamps: The input tensor data of other agents in the past.
    :return: ego_agent_array, other_agents_array.
    """
    agents_states_dim = Agents.agents_states_dim()
    ego_history = past_ego_states
    time_stamps = past_time_stamps
    agents = past_tracked_objects

    anchor_ego_state = ego_history[-1, :].squeeze().clone()
    ego_tensor = convert_absolute_quantities_to_relative(ego_history, anchor_ego_state)
    agent_history = filter_agents_tensor(agents, reverse=True)
    agent_types = tracked_objects_types[-1]

    if agent_history[-1].shape[0] == 0:
        agents_tensor = torch.zeros((len(agent_history), 0, agents_states_dim)).float()
        agent_types = []
    else:
        local_coords_agent_states = []
        padded_agent_states = pad_agent_states(agent_history, reverse=True)

        for agent_state in padded_agent_states:
            local_coords_agent_states.append(
                convert_absolute_quantities_to_relative(agent_state, anchor_ego_state, 'agent'))

        yaw_rate_horizon = compute_yaw_rate_from_state_tensors(padded_agent_states, time_stamps)
        agents_tensor = pack_agents_tensor(local_coords_agent_states, yaw_rate_horizon)

    agents = np.zeros(shape=(num_agents, agents_tensor.shape[0], agents_tensor.shape[-1] + 3), dtype=np.float32)

    if agents_tensor.shape[1] > 0:
        distance_to_ego = torch.norm(agents_tensor[-1, :, :2], dim=-1)
        indices = list(torch.argsort(distance_to_ego).numpy())[:num_agents]

        for i, j in enumerate(indices):
            agents[i, :, :agents_tensor.shape[-1]] = agents_tensor[:, j, :agents_tensor.shape[-1]].numpy()
            if j < len(agent_types):
                if agent_types[j] == TrackedObjectType.VEHICLE:
                    agents[i, :, agents_tensor.shape[-1]:] = [1, 0, 0]
                elif agent_types[j] == TrackedObjectType.PEDESTRIAN:
                    agents[i, :, agents_tensor.shape[-1]:] = [0, 1, 0]
                else:
                    agents[i, :, agents_tensor.shape[-1]:] = [0, 0, 1]

    print(f"[AGENT INFO] Extracted {agents.shape[0]} agents, tensor shape = {agents.shape}")
    return ego_tensor.numpy().astype(np.float32), agents, indices if agents_tensor.shape[1] > 0 else list(
        range(num_agents))


def agent_future_process(anchor_ego_state, future_tracked_objects, num_agents, agent_index):
    anchor_ego_state = torch.tensor([
        anchor_ego_state.rear_axle.x,
        anchor_ego_state.rear_axle.y,
        anchor_ego_state.rear_axle.heading,
        anchor_ego_state.dynamic_car_state.rear_axle_velocity_2d.x,
        anchor_ego_state.dynamic_car_state.rear_axle_velocity_2d.y,
        anchor_ego_state.dynamic_car_state.rear_axle_acceleration_2d.x,
        anchor_ego_state.dynamic_car_state.rear_axle_acceleration_2d.y
    ])

    agent_future = filter_agents_tensor(future_tracked_objects)

    if not agent_future or agent_future[0].shape[0] == 0:
        print("[SKIP] No future tracked agents available")
        return np.zeros((num_agents, 29, 3), dtype=np.float32)

    local_coords_agent_states = []
    for agent_state in agent_future:
        local_coords_agent_states.append(
            convert_absolute_quantities_to_relative(
                agent_state,
                anchor_ego_state,
                'agent'
            )
        )

    padded_agent_states = pad_agent_states_with_zeros(local_coords_agent_states)

    # fill agent features into the array
    agent_futures = np.zeros(
        shape=(num_agents, padded_agent_states.shape[0] - 1, 3),
        dtype=np.float32
    )

    for i, j in enumerate(agent_index):
        if j >= padded_agent_states.shape[1]:
            print(f"[SKIP] Future agent index {j} out of range (max={padded_agent_states.shape[1] - 1})")
            continue

        agent_futures[i] = padded_agent_states[
            1:,
            j,
            [
                AgentInternalIndex.x(),
                AgentInternalIndex.y(),
                AgentInternalIndex.heading()
            ]
        ].numpy()

    return agent_futures


def pad_agent_states_with_zeros(agent_trajectories):
    key_frame = agent_trajectories[0]
    track_id_idx = AgentInternalIndex.track_token()

    pad_agent_trajectories = torch.zeros((len(agent_trajectories), key_frame.shape[0], key_frame.shape[1]),
                                         dtype=torch.float32)
    for idx in range(len(agent_trajectories)):
        frame = agent_trajectories[idx]
        mapped_rows = frame[:, track_id_idx]

        for row_idx in range(key_frame.shape[0]):
            if row_idx in mapped_rows:
                pad_agent_trajectories[idx, row_idx] = frame[frame[:, track_id_idx] == row_idx]

    return pad_agent_trajectories


def convert_feature_layer_to_fixed_size(ego_pose, feature_coords, feature_tl_data, max_elements, max_points,
                                        traffic_light_encoding_dim, interpolation,
                                        return_selected_indices=False):
    """
    Converts variable sized map features to fixed size tensors. Map elements are padded/trimmed to max_elements size.
        Points per feature are interpolated to maintain max_points size.
    :param ego_pose: the current pose of the ego vehicle.
    :param feature_coords: Vector set of coordinates for collection of elements in map layer.
        [num_elements, num_points_in_element (variable size), 2]
    :param feature_tl_data: Optional traffic light status corresponding to map elements at given index in coords.
        [num_elements, traffic_light_encoding_dim (4)]
    :param max_elements: Number of elements to pad/trim to.
    :param max_points: Number of points to interpolate or pad/trim to.
    :param traffic_light_encoding_dim: Dimensionality of traffic light data.
    :param interpolation: Optional interpolation mode for maintaining fixed number of points per element.
        None indicates trimming and zero-padding to take place in lieu of interpolation. Interpolation options: 'linear' and 'area'.
    :param return_selected_indices:  If True, Extraback This Function** Actual original element  Index List**
        `selected_indices`, Satisfy `coords_tensor[i] == f(feature_coords[selected_indices[i]])`.

        ⚠️ This function** Pressed ego The minimum distance is right. element Renumber and cut.**( Bottom `sorted(...)`),
        with devkit  Synonym Functions(`nuplan/.../vector_preprocessing.py`,(a) Conduct of the conduct of the person in strict order** Different.**,
        This is the copy of the document. lane  Bypass feature in sequence
        ( Like route  Three.)**I have to.** Take this return value,**I can’t.** Copy this sorting formula elsewhere.
    :return
        coords_tensor: The converted coords tensor.
        tl_data_tensor: The converted traffic light data tensor (if available).
        avails_tensor: Availabilities tensor identifying real vs zero-padded data in coords_tensor and tl_data_tensor.
        selected_indices ( Optional): List[int], Length = min(len(feature_coords), max_elements).
    :raise ValueError: If coordinates and traffic light data size do not match.
    """
    if feature_tl_data is not None and len(feature_coords) != len(feature_tl_data):
        raise ValueError(
            f"Size between feature coords and traffic light data inconsistent: {len(feature_coords)}, {len(feature_tl_data)}")

    # trim or zero-pad elements to maintain fixed size
    coords_tensor = torch.zeros((max_elements, max_points, 2), dtype=torch.float32)
    avails_tensor = torch.zeros((max_elements, max_points), dtype=torch.bool)
    tl_data_tensor = (
        torch.zeros((max_elements, max_points, traffic_light_encoding_dim), dtype=torch.float32)
        if feature_tl_data is not None else None
    )

    # get elements according to the mean distance to the ego pose
    mapping = {}
    for i, e in enumerate(feature_coords):
        dist = torch.norm(e - ego_pose[None, :2], dim=-1).min()
        mapping[i] = dist

    mapping = sorted(mapping.items(), key=lambda item: item[1])
    sorted_elements = mapping[:max_elements]

    #  Original used in this function element  Order (sole source of truth; supply) route  Wait for the bypass to be aligned. See you. docstring)
    selected_indices = [int(element_idx[0]) for element_idx in sorted_elements]

    # pad or trim waypoints in a map element
    for idx, element_idx in enumerate(sorted_elements):
        element_coords = feature_coords[element_idx[0]]

        # interpolate to maintain fixed size if the number of points is not enough
        element_coords = interpolate_points(element_coords, max_points, interpolation=interpolation)
        coords_tensor[idx] = element_coords
        avails_tensor[idx] = True  # specify real vs zero-padded data

        if tl_data_tensor is not None and feature_tl_data is not None:
            tl_data_tensor[idx] = feature_tl_data[element_idx[0]]

    if return_selected_indices:
        return coords_tensor, tl_data_tensor, avails_tensor, selected_indices
    return coords_tensor, tl_data_tensor, avails_tensor


def get_neighbor_vector_set_map(
        map_api: AbstractMap,
        map_features: List[str],
        point: Point2D,
        radius: float,
        route_roadblock_ids: List[str],
        traffic_light_status_data: List[TrafficLightStatusData],
        return_lane_ids: bool = False,
) -> Tuple[Dict[str, MapObjectPolylines], Dict[str, LaneSegmentTrafficLightData]]:
    """
    Extract neighbor vector set map information around ego vehicle.
    :param map_api: map to perform extraction on.
    :param map_features: Name of map features to extract.
    :param point: [m] x, y coordinates in global frame.
    :param radius: [m] floating number about vector map query range.
    :param route_roadblock_ids: List of ids of roadblocks/roadblock connectors (lane groups) within goal route.
    :param traffic_light_status_data: A list of all available data at the current time step.
    :return:
        coords: Dictionary mapping feature name to polyline vector sets.
        traffic_light_data: Dictionary mapping feature name to traffic light info corresponding to map elements
            in coords.
    :raise ValueError: if provided feature_name is not a valid VectorFeatureLayer.
    """
    coords: Dict[str, MapObjectPolylines] = {}
    traffic_light_data: Dict[str, LaneSegmentTrafficLightData] = {}
    feature_layers: List[VectorFeatureLayer] = []
    _extracted_lane_ids: List[str] = []  # with coords['LANE'] In the same order, for the return_lane_ids  Use

    for feature_name in map_features:
        try:
            feature_layers.append(VectorFeatureLayer[feature_name])
        except KeyError:
            raise ValueError(f"Object representation for layer: {feature_name} is unavailable")

    # extract lanes
    if VectorFeatureLayer.LANE in feature_layers:
        lanes_mid, lanes_left, lanes_right, lane_ids = get_lane_polylines(map_api, point, radius)

        # lane baseline paths
        coords[VectorFeatureLayer.LANE.name] = lanes_mid

        # with lanes_mid  Strictly in the same order. lane id(For build_route_channels  Make exact on-route  Match)
        _extracted_lane_ids = list(lane_ids.lane_ids)

        # lane traffic light data
        traffic_light_data[VectorFeatureLayer.LANE.name] = get_traffic_light_encoding(
            lane_ids, traffic_light_status_data
        )

        # lane boundaries
        if VectorFeatureLayer.LEFT_BOUNDARY in feature_layers:
            coords[VectorFeatureLayer.LEFT_BOUNDARY.name] = MapObjectPolylines(lanes_left.polylines)
        if VectorFeatureLayer.RIGHT_BOUNDARY in feature_layers:
            coords[VectorFeatureLayer.RIGHT_BOUNDARY.name] = MapObjectPolylines(lanes_right.polylines)

    # extract route
    if VectorFeatureLayer.ROUTE_LANES in feature_layers:
        route_polylines = get_route_lane_polylines_from_roadblock_ids(map_api, point, radius, route_roadblock_ids)
        coords[VectorFeatureLayer.ROUTE_LANES.name] = route_polylines

    # extract generic map objects
    for feature_layer in feature_layers:
        if feature_layer in VectorFeatureLayerMapping.available_polygon_layers():
            polygons = get_map_object_polygons(
                map_api, point, radius, VectorFeatureLayerMapping.semantic_map_layer(feature_layer)
            )
            coords[feature_layer.name] = polygons

    if return_lane_ids:
        return coords, traffic_light_data, _extracted_lane_ids
    return coords, traffic_light_data


def get_route_lane_progress(map_api, point, radius, route_roadblock_ids) -> dict:
    """ Back {route  Top lane id ->  Along route , and then then you can see the following: ∈ [0,1]}.

    `route_roadblock_ids` It’s the way it is.** Orderly along the way.**It’s...(devkit A promise.),`prune_route_by_connectivity`
     Precise and cut. k  individual roadblock The progress of the project k/(K-1):0=route  Start in Radius(≈ego  Current),
    1= Radius route The end. The same. roadblock  Multiple parallels lane  Share the same progress value.

     Back dict Not set,It’s about keeping it together. col7( Progress channel) col8(is_on_route);
     Because `lid in dict` with `lid in set` Semantics are consistent and can be replaced directly by the caller as a member ’ s judgement.

    :return: {lane_id: progress};route  Back as empty {}.
    """
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer
    from nuplan.planning.training.preprocessing.feature_builders.vector_builder_utils import (
        prune_route_by_connectivity,
    )

    if not route_roadblock_ids:
        return {}

    layer_names = [SemanticMapLayer.ROADBLOCK, SemanticMapLayer.ROADBLOCK_CONNECTOR]
    layers = map_api.get_proximal_map_objects(point, radius, layer_names)

    roadblock_ids: set = set()
    for layer_name in layer_names:
        roadblock_ids = roadblock_ids.union({map_object.id for map_object in layers[layer_name]})

    pruned_ids = prune_route_by_connectivity(route_roadblock_ids, roadblock_ids)
    if not pruned_ids:
        return {}

    denom = max(len(pruned_ids) - 1, 1)
    progress: dict = {}
    for k, route_roadblock_id in enumerate(pruned_ids):
        roadblock_obj = map_api.get_map_object(route_roadblock_id, SemanticMapLayer.ROADBLOCK)
        if not roadblock_obj:
            roadblock_obj = map_api.get_map_object(route_roadblock_id, SemanticMapLayer.ROADBLOCK_CONNECTOR)
        if roadblock_obj:
            p = float(k) / denom
            for edge in roadblock_obj.interior_edges:
                #  Same lane  If multiple roadblock Quoted, the reservation is more forward (closer) ego) Progress
                if edge.id not in progress:
                    progress[edge.id] = p

    return progress


def reorder_lane_ids(lane_ids, selected_indices):
    """ Press map_process  Actual selected_indices Reorder lane_ids, Make it with `vector_map['lanes']` In the same order.

    This is... lane  Sorted** Only Alignment Entry**: Callers should not copy themselves
    `convert_feature_layer_to_fixed_size` . The distance sort formula in.

    :param lane_ids: `get_neighbor_vector_set_map(..., return_lane_ids=True)`  Original order of return id  List.
    :param selected_indices: `map_process(..., return_selected_indices=True)`  Returned `[...]['LANE']`.
    :return: List[str],I’m not sure. i The final one. i  Article lane It’s... id.
    """
    return [lane_ids[i] for i in selected_indices if 0 <= i < len(lane_ids)]


def build_route_channels(ordered_lane_ids, ordered_lane_polylines, route_lane_progress,
                         max_lanes, map_radius) -> np.ndarray:
    """ Construct and `vector_map['lanes']` **In the same order**It’s... route  Three-channel feature. (max_lanes, 3).

    Semantics of Columns (Reflection) lane Node col6 / col7 / col8):
      [:, 0] route Periphery = clip(1 - d/map_radius, 0, 1),d = The lane The center is up to date. on-route lane
              Distance from centre.on-route lane  Constant 1.0; Off route The further away, the closer. 0 ——  Jean. off-route lane - Yeah.
              Continuous gradient, not only 0/1  Hard Tags.
      [:, 1]  Along route  Normalization progress ∈ [0,1];off-route lane = 0.
      [:, 2] is_on_route ∈ {0,1}。

    route ♪ Is empty (situated) 11.8%  All of them. devkit `prune_route_by_connectivity`  Radius connectivity
     Crop) 3-way 0,with「 None route  Information」Semantic Unity.

    ⚠️ ** Order contract**:This function**Do Not Sort any**, Request for caller to transfer
    `ordered_lane_ids` / `ordered_lane_polylines` It’s already been done. `map_process`  Final order of output
    ( Use `reorder_lane_ids(lane_ids, selected_indices['LANE'])`  Got it.).
    In force `convert_feature_layer_to_fixed_size` I’ll press it. ego ♪ The distance is re-aligned and cut ♪,
     If you follow the original here `lane_ids`  Order,route The label will be wrong. lane Go, go, go!.

    :param ordered_lane_ids:  Final order lane id  List (Longer) ≤ max_lanes).
    :param ordered_lane_polylines:  Final order lane  origami, like `vector_map['lanes']`
        ((N, P, >=2), Local coordinates) or equivalent list; Only the first two-dimensional centre point. Distance is a transmutation.,
        So we’re using local coordinates at the same price as the global coordinates..
    :param route_lane_progress: `get_route_lane_progress`  Outputs {lane_id:  Progress}.
    :param max_lanes:  Alignment config.LANE_NUM  Number of output lines.
    :param map_radius:  Scale for aggregating proximity(config.MAP_RADIUS).
    """
    out = np.zeros((max_lanes, 3), dtype=np.float32)
    if not route_lane_progress or len(ordered_lane_ids) == 0:
        return out

    n = min(len(ordered_lane_ids), max_lanes, len(ordered_lane_polylines))
    if n <= 0:
        return out

    centers = np.full((n, 2), np.nan, dtype=np.float64)
    for i in range(n):
        poly = np.asarray(ordered_lane_polylines[i], dtype=np.float64)
        if poly.ndim == 2 and poly.shape[0] > 0 and poly.shape[1] >= 2:
            pts = poly[:, :2]
            # padding  All out of zero. lane No participation in centre-point calculations avail=False)
            nz = pts[np.any(pts != 0.0, axis=1)]
            if nz.shape[0] > 0:
                centers[i] = nz.mean(axis=0)

    on_route_mask = np.array(
        [ordered_lane_ids[i] in route_lane_progress for i in range(n)], dtype=bool
    )
    if not on_route_mask.any():
        # route  There’s a thing, but... lane  All of them are in the final selection. max_lanes  Outside (actual) 3000  Only in the sample 1  Example)
        return out

    out[:n, 2] = on_route_mask.astype(np.float32)
    out[:n, 1] = np.array(
        [route_lane_progress.get(ordered_lane_ids[i], 0.0) for i in range(n)], dtype=np.float32
    )

    ref = centers[on_route_mask]                                          # (m,2)
    d = np.linalg.norm(centers[:, None, :] - ref[None, :, :], axis=-1)    # (n,m)
    with np.errstate(invalid="ignore"):
        d_min = np.nanmin(d, axis=1)
    d_min = np.where(np.isfinite(d_min), d_min, map_radius)
    out[:n, 0] = np.clip(1.0 - d_min / float(map_radius), 0.0, 1.0).astype(np.float32)
    # on-route lane To the distance of the 0 -> Periphery 1( Hide visible when centre is missing 1,It’s the same language.)
    out[:n, 0] = np.where(on_route_mask, 1.0, out[:n, 0]).astype(np.float32)

    return out


def get_route_lane_ids(map_api, point, radius, route_roadblock_ids) -> set:
    """ returns the query radius, in ego  Navigation route  Top lane / lane_connector id  Gather..

    Reset devkit `get_route_lane_polylines_from_roadblock_ids`(vector_builder_utils.py:386)It’s...
     Object count logic, but only take `map_obj.id` , without construction polyline —— We just need to... id  Gather for the... LANE  Fight!
    on-route  Tag (programmes)B),route  Geometry itself is not on the map, so I skip. polyline  Construct a cost.

    The two sides of the object are the same source.(roadblock/roadblock_connector It’s... interior_edges  Name lane/lane_connector,
    with `get_lane_polylines` Quantified. LANE/LANE_CONNECTOR  Layer Same Object, Same id  Space),
    So it’s possible.** Exact id  Match**,No geometry..

    :param map_api: nuPlan AbstractMap。
    :param point: [m] ego  Global (x, y).
    :param radius: [m] Query radius (with get_lane_polylines  Same value).
    :param route_roadblock_ids: scenario I gave it to you. route roadblock id  lists; empty lists →  Return empty collection.
    :return: route  Top lane id  Gather.(str).

     Keep As `get_route_lane_progress` : This function is used only when members judge (e.g., coverage statistics),
     Directly when progress channel is required `get_route_lane_progress`.
    """
    return set(get_route_lane_progress(map_api, point, radius, route_roadblock_ids).keys())


def build_lane_on_route_flags(lane_ids, route_lane_ids, max_lanes=None) -> np.ndarray:
    """- Put it on. lane id Sequence + route lane id  Gather. → ** Participation `lane_ids` In the same order**It’s... 0/1 Array.

    ⚠️ ** Output of this function and `vector_map['lanes']`  Unmatched**, Only with the ones that came in. `lane_ids` In the same order.

    :func:`convert_feature_layer_to_fixed_size` ** Pressed ego The minimum distance is to be re-scheduled and cut.**,
    with devkit  Different functions for strict sequencing.

     Needs and the finality lane The only way to get through is to get it right. :func:`reorder_lane_ids`:

        vector_map, sel = map_process(..., return_selected_indices=True)
        ordered = reorder_lane_ids(lane_ids, sel['LANE'])
        flags = build_lane_on_route_flags(ordered, route_lane_ids, max_lanes)

    This function** Still directly available for use in aggregate-level statistics**( Like `stat_route_coverage.py`  Number on-route lane  Number of bars /
    Quit route)——  Counts don’t depend on order. There’s no need to reschedule..

    :param lane_ids:  Consistent with the order of the required output lane id  list. To align `vector_map['lanes']`
        We have to go first. `reorder_lane_ids`; Pass it directly. `get_neighbor_vector_set_map(return_lane_ids=True)`
         Original sequence only applies to statistics that are not in order.
    :param route_lane_ids: get_route_lane_ids  Returning the assembly.
    :param max_lanes:  Optional, cut./ Fill Zero to this length (Cortain) config.LANE_NUM, Ham padding lane  Remember 0).
    :return: float32 Array,1.0=The lane Yes. route Go, go, go!.
    """
    flags = np.array([1.0 if lid in route_lane_ids else 0.0 for lid in lane_ids], dtype=np.float32)
    if max_lanes is not None:
        out = np.zeros(max_lanes, dtype=np.float32)
        n = min(len(flags), max_lanes)
        out[:n] = flags[:n]
        return out
    return flags


def map_process(anchor_state, coords, traffic_light_data, map_features, max_elements, max_points,
                interpolation_method, return_selected_indices=False):
    """
    This function process the data from the raw vector set map data.
    :param anchor_state: The current state of the ego vehicle.
    :param coords: The input data of the vectorized map coordinates.
    :param traffic_light_data: The input data of the traffic light data.
    :return: dict of the map elements.
    """

    # convert data to tensor list
    anchor_state_tensor = torch.tensor([anchor_state.x, anchor_state.y, anchor_state.heading], dtype=torch.float32)
    list_tensor_data = {}

    for feature_name, feature_coords in coords.items():
        list_feature_coords = []

        # Pack coords into tensor list
        for element_coords in feature_coords.to_vector():
            list_feature_coords.append(torch.tensor(element_coords, dtype=torch.float32))
        list_tensor_data[f"coords.{feature_name}"] = list_feature_coords

        # Pack traffic light data into tensor list if it exists
        if feature_name in traffic_light_data:
            list_feature_tl_data = []

            for element_tl_data in traffic_light_data[feature_name].to_vector():
                list_feature_tl_data.append(torch.tensor(element_tl_data, dtype=torch.float32))
            list_tensor_data[f"traffic_light_data.{feature_name}"] = list_feature_tl_data

    """
    Vector set map data structure, including:
    coords: Dict[str, List[<np.ndarray: num_elements, num_points, 2>]].
            The (x, y) coordinates of each point in a map element across map elements per sample.
    traffic_light_data: Dict[str, List[<np.ndarray: num_elements, num_points, 4>]].
            One-hot encoding of traffic light status for each point in a map element across map elements per sample.
            Encoding: green [1, 0, 0, 0] yellow [0, 1, 0, 0], red [0, 0, 1, 0], unknown [0, 0, 0, 1]
    availabilities: Dict[str, List[<np.ndarray: num_elements, num_points>]].
            Boolean indicator of whether feature data is available for point at given index or if it is zero-padded.
    """

    tensor_output = {}
    selected_indices_out = {}   # {feature_name: List[int]},The only source of truth, for route  Wait for the sidelines to be aligned.
    traffic_light_encoding_dim = LaneSegmentTrafficLightData.encoding_dim()

    for feature_name in map_features:
        if f"coords.{feature_name}" in list_tensor_data:
            feature_coords = list_tensor_data[f"coords.{feature_name}"]

            feature_tl_data = (
                list_tensor_data[f"traffic_light_data.{feature_name}"]
                if f"traffic_light_data.{feature_name}" in list_tensor_data
                else None
            )

            coords, tl_data, avails, _sel_idx = convert_feature_layer_to_fixed_size(
                anchor_state_tensor,
                feature_coords,
                feature_tl_data,
                max_elements[feature_name],
                max_points[feature_name],
                traffic_light_encoding_dim,
                interpolation=interpolation_method  # apply interpolation only for lane features
                if feature_name
                   in [
                       VectorFeatureLayer.LANE.name,
                       VectorFeatureLayer.LEFT_BOUNDARY.name,
                       VectorFeatureLayer.RIGHT_BOUNDARY.name,
                       VectorFeatureLayer.ROUTE_LANES.name,
                       VectorFeatureLayer.CROSSWALK.name
                   ]
                else None,
                return_selected_indices=True,
            )

            selected_indices_out[feature_name] = _sel_idx

            coords = vector_set_coordinates_to_local_frame(coords, avails, anchor_state_tensor)

            tensor_output[f"vector_set_map.coords.{feature_name}"] = coords
            tensor_output[f"vector_set_map.availabilities.{feature_name}"] = avails

            if tl_data is not None:
                tensor_output[f"vector_set_map.traffic_light_data.{feature_name}"] = tl_data

    """
    Post-precoss the map elements to different map types. Each map type is a array with the following shape.
    N: number of map elements (fixed for a given map feature)
    P: number of points (fixed for a given map feature)
    F: number of features
    """

    # LANE-only( Decision-making A): Pre-initiation of three types of packaging, avoiding only LANE  End-of-time assembly vector_map_output  Trigger NameError
    vector_map_lanes = []
    vector_map_crosswalks = []
    vector_map_route_lanes = []

    for feature_name in map_features:
        if feature_name == "LANE":
            polylines = tensor_output[f'vector_set_map.coords.{feature_name}'].numpy()
            traffic_light_state = tensor_output[f'vector_set_map.traffic_light_data.{feature_name}'].numpy()
            avails = tensor_output[f'vector_set_map.availabilities.{feature_name}'].numpy()
            vector_map_lanes = polyline_process(polylines, avails, traffic_light_state)

        elif feature_name == "CROSSWALK":
            polylines = tensor_output[f'vector_set_map.coords.{feature_name}'].numpy()
            avails = tensor_output[f'vector_set_map.availabilities.{feature_name}'].numpy()
            vector_map_crosswalks = polyline_process(polylines, avails)

        elif feature_name == "ROUTE_LANES":
            polylines = tensor_output[f'vector_set_map.coords.{feature_name}'].numpy()
            avails = tensor_output[f'vector_set_map.availabilities.{feature_name}'].numpy()
            vector_map_route_lanes = polyline_process(polylines, avails)

        else:
            pass

    vector_map_output = {'lanes': vector_map_lanes, 'crosswalks': vector_map_crosswalks,
                         'route_lanes': vector_map_route_lanes}

    if return_selected_indices:
        return vector_map_output, selected_indices_out
    return vector_map_output


def polyline_process(polylines, avails, traffic_light=None):
    dim = 3 if traffic_light is None else 7
    new_polylines = np.zeros(shape=(polylines.shape[0], polylines.shape[1], dim), dtype=np.float32)

    for i in range(polylines.shape[0]):
        if avails[i][0]:
            polyline = polylines[i]
            polyline_heading = wrap_to_pi(
                np.arctan2(polyline[1:, 1] - polyline[:-1, 1], polyline[1:, 0] - polyline[:-1, 0]))
            polyline_heading = np.insert(polyline_heading, -1, polyline_heading[-1])[:, np.newaxis]
            if traffic_light is None:
                new_polylines[i] = np.concatenate([polyline, polyline_heading], axis=-1)
            else:
                new_polylines[i] = np.concatenate([polyline, polyline_heading, traffic_light[i]], axis=-1)

    return new_polylines


def agent_ground_truth_traj_to_increments(last_observed_agent, agent_future):
    agent_increments = np.zeros_like(agent_future[:, 0:2])

    agent_increments[1:] = agent_future[1:, 0:2] - agent_future[:-1, 0:2]
    agent_increments[0] = agent_future[0, 0:2] - last_observed_agent

    return agent_increments


def restore_agent_traj_from_increments(origin, increments):
    """
    Restore the full trajectory of an agent from incremental changes.

    :param origin: The starting absolute position (x, y) of the agent.
    :param increments: A numpy array of incremental changes (delta_x, delta_y).
    :return: A numpy array representing the absolute trajectory (x, y) of the agent.
    """
    #  Create an array to store the restored track point, starting with the original point
    trajectory = np.zeros_like(increments)
    trajectory[0] = origin + increments[0]

    # Accumulation, restore the full trajectory
    for i in range(1, len(increments)):
        trajectory[i] = trajectory[i - 1] + increments[i]

    return trajectory


# TODO: 1. Representing trajectories and maps,
def encoding_vectornet_features(
    agents_past,
    agents_future,
    ego_past,
    ego_future,
    vector_map,
    time_stamps_past,  # ✅  Absolute time-tamp array(torch tensor, Unit seconds)
    T_ref,             # ✅  Reference Absolute Time(float, Unit seconds)
    ego_history=None,        # ✅  Add Parameters:ego Historical trajectory data
    lane_route_channels=None,# with vector_map['lanes']  Same-sequenced route  Three.(Diff-SVO Do Not Use,ROUTE_MODE='none')
    drop_static=True         # False =  Keep Full +  Fight! label
):
    """:param lane_route_channels:  Optional, shape (≥len(vector_map['lanes']), 3)  array, by
    `build_route_channels`  Generate, sequence with map_process It’s... coords['LANE']  Strictly consistent..
     Three rows written in turn lane Node col6/col7/col8( These three pairs are right. lane  Original 0  Placed):
    route Periphery /  Along route  Normalization progress / is_on_route.
     Pass None  Time3List All 0,with route  Output by bytes prior to introduction.

    :param drop_static:
        ``True``( Default)=  Old behavior,`avg_speed < 0.01` It’s... agent  Left behind before building the map,
        ** Output is consistent with the byte before the introduction of this parameter and no new columns are added**(That’s what the price is for.).
        ``False`` =  Full retention: still car chart and** Independent field** ``SUBGRAPH_ID_TO_LABEL``
         Each one of them. agent  Subtract input side label(For the definition, see `agent_labels.py`).

        🔴 ** Column changes only occur ``drop_static=False``**:That one’s the one that’s going to add up.
        ``SUBGRAPH_ID_TO_LABEL``  One row. Default slot DataFrame The column is a whole word.
        ——  Otherwise...「 New products mask It’s the same bytes as the old product when it’s done.」 There’s no way this door can be talked about.."""
    import numpy as np

    # ✅  Critical fixation: Save before coordinates are converted ego Absolute location of vehicles
    ego_last_absolute_position = ego_past[-1, :2].copy()  #  Save Absolute Coordinates

    #  Every subgraph. ID
    subgraph_ID = 0
    trajectory_ID_to_indices = {}
    map_ID_to_indices = {}
    subgraph_ID_to_type = {}  # ✅  Record the type of each subgraph

    #  Empty track and map sub-graphs (per line)12 V)
    trajectory_subgraph = np.empty((0, 12))
    map_subgraph        = np.empty((0, 12))

    # Ego  Past Track Point
    N = len(ego_past)

    # ——  New: ND: ND: Progress timestamp_list,For model input ——
    timestamp_list = np.linspace(0, 1, num=(N - 1), endpoint=False)

    # ——  New: Before extraction N  An absolute time, minus T_ref →  Relative seconds offset ——
    ego_timestamps     = time_stamps_past[:N].cpu().numpy().astype(np.float64) - T_ref
    ego_segment_start  = ego_timestamps[:-1]
    ego_segment_end    = ego_timestamps[1:]
    print("DEBUG ego_segment_end[:5] =", ego_segment_end[:5])

    #  Calculating Speed
    vx    = ego_past[:, 3]
    vy    = ego_past[:, 4]
    speed = np.sqrt(vx**2 + vy**2)

    #  Collapse ego_subgraph(12  Columns)
    ego_subgraph = np.hstack((
        ego_past[:-1,   :2],                   # x_start, y_start
        ego_past[1:,    :2],                   # x_end,   y_end
        ego_past[:-1,   2].reshape(-1, 1),     # heading_start
        ego_past[1:,    2].reshape(-1, 1),     # heading_end
        timestamp_list.reshape(-1, 1),         #  Normalization timestamp
        speed[:-1].reshape(-1, 1),             # v_start
        speed[1:].reshape(-1, 1),              # v_end
        np.ones((N-1, 1)) * subgraph_ID,       # subgraph ID
        ego_segment_start.reshape(-1, 1),      #  Relative start_time ( sec)
        ego_segment_end.reshape(-1, 1)         #  Relative end_time   ( sec)
    ))
    trajectory_subgraph = np.vstack((trajectory_subgraph, ego_subgraph))
    trajectory_ID_to_indices[subgraph_ID] = (0, N-2)
    subgraph_ID_to_type[subgraph_ID] = 'ego'  # ✅  Add ego  Subchart Type Embedding
    subgraph_ID += 1

    # Ego It’s... ground truth -  Directly using the correctly calculated incremental data
    ground_truth = ego_future  # It’s already incremental. It doesn’t need to be recalculated.
    ground_truth = ground_truth.reshape(1, -1, 2)  #  Shape: [1, future_steps, 2]

    # ——  Handle Other agents ——

    speed_threshold = 0.01  # It’s below this speed. agent  Considered as “still”, units:m/s
    # with `agent_labels.SPEED_THRESHOLD` The value is the same..

    #  Only full retention is required. label;`drop_static=False` It’s open simultaneously. agent  Side with lane  Two sides. label.
    agent_labels = subgraph_ID_to_label = lane_labels_list = None
    if not drop_static:
        from agent_labels import compute_agent_labels  # noqa: WPS433
        from lane_labels import compute_lane_labels    # noqa: WPS433
        # agent  Side: Return the list with agents_past **Align by Place**(No slots available for None),
        # So, we’re using the same subscript below. i It’s a good idea. No second set of maps..
        agent_labels = compute_agent_labels(agents_past)
        # lane  Side: with vector_map['lanes'] Align by Place.
        # ⚠️ It’s... `lane_dist_rank` Yes.** Line by distance**,No, it’s not. lanes  Original subscript for %1
        #    (agent  Side-down sign. rank,lane Not on the side -- the two sides are different, and the mix is a quiet miscalculation.).
        lane_labels_list = compute_lane_labels(vector_map['lanes'], lane_route_channels)
        subgraph_ID_to_label = {}

    for i, agent_hist in enumerate(agents_past):
        M = agent_hist.shape[0]
        if M < 2 or np.all(agent_hist == 0):
            continue

        # Reuse timestamp_list,But I got it. M-1
        agent_ts           = timestamp_list[: M - 1]
        agent_seg_start    = ego_timestamps[:M][:-1]
        agent_seg_end      = ego_timestamps[:M][1:]
        vx_a               = agent_hist[:, 3]; vy_a = agent_hist[:, 4]
        speed_a            = np.sqrt(vx_a**2 + vy_a**2)
        #  Calculates the average speed of each track (leaves the first end point))
        avg_speed = np.mean((speed_a[:-1] + speed_a[1:]) / 2)

        #  Skip this if the average speed is less than the threshold agent
        # 🔴 D3:drop_static=False  Time**No more skipping** —— The still car is still on the map. Shit. label  After mask.
        #    That’s exactly what I’m talking about.「 Cut the side of the car.」The premise is that you can’t just go in the picture. 29.53% The space is almost zero..
        if drop_static and avg_speed < speed_threshold:
            continue

        agent_subgraph = np.hstack((
            agent_hist[:-1,   :2],                 # x_start, y_start
            agent_hist[1:,    :2],                 # x_end,   y_end
            agent_hist[:-1,   2].reshape(-1, 1),   # heading_start
            agent_hist[1:,    2].reshape(-1, 1),   # heading_end
            agent_ts.reshape(-1, 1),               # normalized timestamp
            speed_a[:-1].reshape(-1, 1),           # v_start
            speed_a[1:].reshape(-1, 1),            # v_end
            np.ones((M-1, 1)) * subgraph_ID,       # subgraph ID
            agent_seg_start.reshape(-1, 1),        # relative start_time
            agent_seg_end.reshape(-1, 1)           # relative end_time
        ))
        start_ID = trajectory_subgraph.shape[0]
        trajectory_subgraph = np.vstack((trajectory_subgraph, agent_subgraph))
        end_ID   = trajectory_subgraph.shape[0] - 1
        trajectory_ID_to_indices[subgraph_ID] = (start_ID, end_ID)
        subgraph_ID_to_type[subgraph_ID] = 'agent'  #   Tags agent  Subtage Type
        # D3:label  Hang on**This. agent I actually got it. subgraph_ID** Go on. agents_past  Subscripts for i)
        #     —— The two are different: without a slot to skip subgraph_ID ♪ Don’t increase, and ♪ i Incremental as always.
        #      Use the wrong one. label  misplaced with submap, and**I’m not gonna miss it.**( Silent type defects).
        if subgraph_ID_to_label is not None:
            subgraph_ID_to_label[subgraph_ID] = agent_labels[i]
        subgraph_ID += 1

    # ——  Back-back pairs. map_subgraph , and then you can only fill in the last two columns. 0  Placed ——

    for lane_idx, lane in enumerate(vector_map['lanes']):
        L = len(lane)
        #  Parent transformer_predictor.py  Locked to death. Linear(9,128)/
        # LayerNorm(9) and col9  Already. subgraph_ID,Node feature cannot be extended to 10 Vi, so... route  Signal In
        # lane  Only three empty channels at nodes —— col6/col7/col8 Yeah. lane & Always 0  Place, carry zero.:
        #   col6 = route Periphery clip(1-d/radius,0,1)   col7 =  Along route  Normalization progress
        #   col8 = is_on_route ∈ {0,1}
        # lane_route_channels=None The time three rows are all 0.0,with route Align byte before introduction
        #(danger  Line process_pittsburgh.py  Wait for the old caller zero effect).
        ch = (0.0, 0.0, 0.0)
        if lane_route_channels is not None and lane_idx < len(lane_route_channels):
            row = lane_route_channels[lane_idx]
            ch = (float(row[0]), float(row[1]), float(row[2]))
        lane_subgraph = np.hstack((
            lane[:-1, :2],
            lane[1:,  :2],
            lane[:-1, 2].reshape(-1,1),
            lane[1:,  2].reshape(-1,1),
            np.full((L-1,1), ch[0]),          # ★ col6:timestamp  Placebar → route Periphery
            np.full((L-1,1), ch[1]),          # ★ col7:v_start  Placebar   → route  Progress
            np.full((L-1,1), ch[2]),          # ★ col8:v_end  Placebar     → is_on_route
            np.ones((L-1,1)) * subgraph_ID,   # subgraph ID
            np.zeros((L-1,1)),                # start_time  Placed
            np.zeros((L-1,1))                 # end_time    Placed
        ))
        start_ID = map_subgraph.shape[0]
        map_subgraph = np.vstack((map_subgraph, lane_subgraph))
        end_ID   = map_subgraph.shape[0] - 1
        map_ID_to_indices[subgraph_ID] = (start_ID, end_ID)
        subgraph_ID_to_type[subgraph_ID] = 'lane'  # ✅  Mark as Sub-Page
        # D4:lane label  Also hang on**This one. lane I actually got it. subgraph_ID** Go, go, go!.
        #     lane Not on the side.「No slot available」♪ Skipping the logic, but ♪ subgraph_ID Yes. agent  Then we’ll follow.,
        #     with lane_idx  Shorter one offset -- use lane_idx ♪ When the key will be with ♪ agent ♪ The key space crashes ♪.
        if subgraph_ID_to_label is not None and lane_idx < len(lane_labels_list):
            subgraph_ID_to_label[subgraph_ID] = lane_labels_list[lane_idx]
        subgraph_ID += 1

    #  Decision-making A LANE-only: Deleted second paragraph lane  Encoding (formerly double encoded) subgraph_ID  Double, nothing. type  Organisation)
    # and crosswalk/route  Empty pass Loop;lane  Only once from the first section above.

    # print("[DEBUG] trajectory_subgraph shape:", trajectory_subgraph.shape)
    # print("[DEBUG] map_subgraph shape:", map_subgraph.shape)

    final_polyline = np.vstack((trajectory_subgraph, map_subgraph))

    # print("[DEBUG] final polyline shape (after vstack):", final_polyline.shape)
    #
    # if final_polyline.shape[1] < 12:
    #     print("❗WARNING: polyline truncated — check map_subgraph dimensions!")
    # else:
    #     print("[DEBUG] First 3 rows of final polyline (start_time, end_time):")
    #     for i in range(min(3, final_polyline.shape[0])):
    #         print(f"Row {i} | start={final_polyline[i][10]:.2f}, end={final_polyline[i][11]:.2f}")

    #  Add at the end of the function: tectonic subgraph ID  Map to node index range
    subgraph_id_to_node_indices = {}
    current_index = 0
    polyline = np.vstack((trajectory_subgraph, map_subgraph))
    for row in polyline:
        sub_id = int(row[9])  # I’m not sure. 9  List as Subtract ID
        if sub_id not in subgraph_id_to_node_indices:
            subgraph_id_to_node_indices[sub_id] = [current_index, current_index]
        else:
            subgraph_id_to_node_indices[sub_id][1] = current_index
        current_index += 1

    # ✅  Fix: Use absolute position to save instead of relative coordinates
    ego_last_position = ego_last_absolute_position  #  Use absolute coordinates

    # data frame
    pooled_dict = subgraph_pooling(polyline, subgraph_id_to_node_indices)

    agent_histories = np.asarray(agents_past, dtype=np.float32) if agents_past is not None else None
    agent_futures_array = np.asarray(agents_future, dtype=np.float32) if agents_future is not None else None

    feature_data = [[
        polyline,
        ground_truth,
        trajectory_ID_to_indices,
        map_ID_to_indices,
        trajectory_subgraph.shape[0],
        map_subgraph.shape[0],
        subgraph_id_to_node_indices,
        subgraph_ID_to_type,
        pooled_dict,
        ego_last_position,  #  Add ego Last observed position (absolute coordinates))
        ego_history.cpu().numpy() if ego_history is not None else None,  #  Add ego Historical Trails
        agent_histories,
        agent_futures_array
    ]]

    columns = [
        "POLYLINE_FEATURES",
        "GROUND_TRUTH",
        "TRAJ_ID_TO_INDICES",
        "LANE_ID_TO_INDICES",
        "TARJ_SIZE",
        "LANE_SIZE",
        "SUBGRAPH_ID_TO_NODE_INDICES",
        "SUBGRAPH_ID_TO_TYPE",
        "SUBGRAPH_FEATURES",
        "EGO_LAST_POS",  #  Add Missing ego Last Position Bar
        "EGO_HISTORY",   #  Add ego History Tracks
        "AGENT_HISTORIES",
        "AGENT_FUTURES"
    ]

    # 🔴 D3:** Just... drop_static=False  Add this column to the list**.The column collection of the default file remains the same word for word,
    #     Otherwise...「 New products mask It’s the same bytes as the old product when it’s done.」This door is not gonna start..
    if subgraph_ID_to_label is not None:
        feature_data[0].append(subgraph_ID_to_label)
        columns.append("SUBGRAPH_ID_TO_LABEL")

    return pd.DataFrame(feature_data, columns=columns)


def save_features(df, name, dir_=None):
    """
    Save a pandas DataFrame to a pickle file in the specified directory.

    Args:
        df (pandas.DataFrame): The DataFrame to save.
        name (str): The base name of the file to which the DataFrame will be saved.
        dir_ (str, optional): The directory where the pickle file will be saved.
                              If not specified, './input_data' will be used.

    Returns:
        None
    """
    # Set default directory if not provided
    dir_ = './input_data' if dir_ is None else dir_

    # Create the directory if it doesn't exist
    os.makedirs(dir_, exist_ok=True)

    # Define the complete path for the pickle file
    file_path = os.path.join(dir_, f"features_{name}.pkl")

    # Save the DataFrame as a pickle file
    df.to_pickle(file_path)




def decoding_features(observations, traj_id_to_indices):
    """
     Use polyline  Characteristics and polyline_id →  Index Map Extract ego/agent  Trajectory
     Input:
        observations: [N, 10]，polyline_features
        traj_id_to_indices: tensor, shape=[num_polylines, 3], Every act [polyline_id, start, end]
     Output:
        ego_past, agent_past_list, lane_list, crosswalk_list, route_lane_list, agent_current_pose_list
    """
    ego_past = None
    agent_past_list = []
    agent_current_pose_list = []

    lane_list, crosswalk_list, route_lane_list = [], [], []

    observations = observations.cpu().numpy() if torch.is_tensor(observations) else observations
    traj_id_to_indices = traj_id_to_indices.cpu().numpy() if torch.is_tensor(traj_id_to_indices) else traj_id_to_indices

    for row in traj_id_to_indices:
        polyline_id, start_idx, end_idx = map(int, row)
        traj = observations[start_idx:end_idx + 1]

        if traj.shape[0] < 1:
            print(f"[SKIP] Polyline {polyline_id} is empty.")
            continue

        start_x, start_y = traj[:, 0], traj[:, 1]
        end_x, end_y = traj[:, 2], traj[:, 3]
        last_end_x, last_end_y = end_x[-1], end_y[-1]

        x = np.append(start_x, last_end_x)
        y = np.append(start_y, last_end_y)
        traj_xy = np.stack((x, y), axis=1)

        if polyline_id == 0:
            ego_past = traj_xy
        else:
            agent_past_list.append(traj_xy)
            agent_current_pose_list.append([last_end_x, last_end_y])

    if ego_past is None:
        return None, None, None, None, None, None

    if len(agent_current_pose_list) == 0:
        print("[SKIP] No agents present. Returning empty pose list.")
        agent_current_pose_list = torch.zeros((1, 2))  # Fallback placeholder

    agent_current_pose_list = torch.tensor(agent_current_pose_list, dtype=torch.float32)
    return ego_past, agent_past_list, lane_list, crosswalk_list, route_lane_list, agent_current_pose_list


def increment_to_trajectories(predictions, agent_current_pose_list, ego_current_abs):
    """
     Convert the projected trajectory increment to absolute coordinate form
    :param predictions: shape [1, N*2]
    :param agent_current_pose_list: shape [N, 2], Every one.agent Current absolute coordinates (for drawing only))
    :param ego_current_abs: tensor([x, y]),ego Current Absolute Coordinates
    :return: shape [1, N, 2]  Prognosis trajectory (absolute coordinates))
    """
    increments = predictions.view(1, config.NUM_FUTURE_POSES, 2)
    predicted_path_list = torch.zeros(1, config.NUM_FUTURE_POSES, 2, device=increments.device)

    #   Rehabilitation numpy and tensor The problem of mixing
    if isinstance(ego_current_abs, np.ndarray):
        ego_current_abs = torch.tensor(ego_current_abs, dtype=torch.float32, device=increments.device)

    predicted_path_list[:, 0, :] = ego_current_abs + increments[:, 0, :]
    for i in range(1, config.NUM_FUTURE_POSES):
        predicted_path_list[:, i, :] = predicted_path_list[:, i - 1, :] + increments[:, i, :]

    return predicted_path_list



def wrap_to_pi(theta):
    return (theta + np.pi) % (2 * np.pi) - np.pi


COLOR_DICT = {
    'centerline': '#6495ED',
    'crosswalk': '#778899',
    'route_lane': '#191970',
    'agent': '#007672',
    'ego': '#d33e4c',
    'others': '#d3e8ef',
}


def create_ego_raster(vehicle_state):
    # Extract ego vehicle dimensions
    vehicle_parameters = get_pacifica_parameters()
    ego_width = vehicle_parameters.width
    ego_front_length = vehicle_parameters.front_length
    ego_rear_length = vehicle_parameters.rear_length

    # Extract ego vehicle state
    x_center, y_center, heading = vehicle_state[0], vehicle_state[1], vehicle_state[2]
    ego_bottom_right = (x_center - ego_rear_length, y_center - ego_width / 2)

    # Paint the rectangle
    rect = plt.Rectangle(
        ego_bottom_right,
        ego_front_length + ego_rear_length,
        ego_width,
        linewidth=2,
        color=COLOR_DICT['ego'],
        alpha=0.6,
        zorder=3,
        transform=mpl.transforms.Affine2D().rotate_around(
            *(x_center, y_center), heading
        ) + plt.gca().transData)

    plt.gca().add_patch(rect)


def create_agents_raster(agents):
    for i in range(agents.shape[0]):
        if agents[i, 0] != 0:
            x_center, y_center, heading = agents[i, 0], agents[i, 1], agents[i, 2]
            agent_length, agent_width = agents[i, 6], agents[i, 7]
            agent_bottom_right = (x_center - agent_length / 2, y_center - agent_width / 2)

            rect = plt.Rectangle(
                agent_bottom_right,
                agent_length,
                agent_width,
                linewidth=1,
                color=COLOR_DICT['agent'],
                alpha=0.6,
                zorder=3,
                transform=mpl.transforms.Affine2D().rotate_around(
                    *(x_center, y_center), heading
                ) + plt.gca().transData
            )

            plt.gca().add_patch(rect)


def create_map_raster(lanes, crosswalks, route_lanes):
    for lane in lanes:
        if lane[0][0] != 0:
            plt.plot(
                lane[:, 0],
                lane[:, 1],
                color=COLOR_DICT['centerline'],
                linewidth=2
            )  # plot centerline

    for crosswalk in crosswalks:
        if crosswalk[0][0] != 0:
            plt.plot(
                crosswalk[:, 0],
                crosswalk[:, 1],
                color=COLOR_DICT['crosswalk'],
                linewidth=2
            )  # plot crosswalk

    # for route_lane in route_lanes:
    #     if route_lane[0][0] != 0:
    #         plt.plot(
    #             route_lane[:, 0],
    #             route_lane[:, 1],
    #             color=COLOR_DICT['route_lane'],
    #             linewidth=2
    #         ) # plot route_lanes


def retrieve_prediction_result(initial_positions, increments):
    """
    Rebuild full trajectory based on initial position and position increment.

     Parameters:
    - initial_positions: A shape of (num_agents, 2) , which contains the initials of each agent x and y  Coordinates.
    - increments: A shape of (num_agents, 80) , the size of each line contains 40  individual x Incremental and 40  individual y Incremental.

     Back:
    - paths: A shape of (num_agents, 41, 2) , the size of the graph, which contains the complete trajectory of each agent, starting at the initial position.
    """

    num_agents = initial_positions.shape[0]
    #  Make sure the incremental load is in the right shape. (num_agents, 40, 2)
    increments = increments.view(num_agents, 40, 2)

    #  Initialize the path to the scale, one more point per agent, so yes 41 A little bit.
    paths = torch.zeros(num_agents, 41, 2)

    #  Set the initial position of each agent
    paths[:, 0, :] = initial_positions

    # Accumulation position increment to construct a complete path
    for i in range(1, 41):
        paths[:, i, :] = paths[:, i - 1, :] + increments[:, i - 1, :]

    return paths


def draw_trajectory(ego_trajectory, agent_trajectories, alpha=1, linewidth=1, show_legend=True):
    # plot ego trajectory
    plt.plot(
        ego_trajectory[:, 0],
        ego_trajectory[:, 1],
        color=COLOR_DICT['ego'],
        linewidth=linewidth,
        zorder=3,
        alpha=alpha,
        label='Ego Traj' if show_legend else None
    )

    for i, traj in enumerate(agent_trajectories):
        traj = np.array(traj)
        if traj.shape[0] >= 2 and not np.all(traj == 0):
            plt.plot(
                traj[:, 0],
                traj[:, 1],
                color=COLOR_DICT['agent'],
                linewidth=linewidth,
                zorder=2,
                alpha=alpha,
                label='Agent Traj' if show_legend and i == 0 else None  #  Duplication of Legends
            )


def draw_prediction(ego_trajectory, agent_trajectories, alpha=1, linewidth=1, color='orange', show_legend=True):
    # plot predicted ego trajectory
    plt.plot(
        ego_trajectory[:, 0],
        ego_trajectory[:, 1],
        color=color,
        linewidth=linewidth,
        zorder=5,
        alpha=alpha,
        label='Prediction' if show_legend else None
    )

    for i, traj in enumerate(agent_trajectories):
        traj = np.array(traj)
        if traj.shape[0] >= 2 and not np.all(traj == 0):
            plt.plot(
                traj[:, 0],
                traj[:, 1],
                color=color,
                linewidth=linewidth,
                zorder=4,
                alpha=alpha,
                label='Agent Pred' if show_legend and i == 0 else None
            )
