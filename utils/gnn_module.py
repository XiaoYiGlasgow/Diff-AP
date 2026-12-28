# gnn_module.py -  Full version to support custom adjacent matrix construction
import numpy as np
from typing import Dict, List, Tuple, Optional, Set

class AdjacencyMatrixBuilder:
    """
     Customised adjacent matrix builder
     Support for flexible configuration of linkages between different transport elements
    """

    def __init__(self):
        #  Define the type of transport element
        self.ELEMENT_TYPES = {
            'EGO': 0,           #  Auto
            'VEHICLE': 1,       #  Other vehicles
            'LANE': 2,          #  Drive line
            'CROSSWALK': 3,     # The crosswalk.
            'TRAFFIC_LIGHT': 4, #  Traffic lights
            'STOP_SIGN': 5,     #  Stop sign
            'ROAD_EDGE': 6      #  Road boundary
        }

        #  Default connection rule
        self.connection_rules = {
            'ego_to_vehicle': True,      # ego Connect to other vehicles
            'ego_to_lane': True,         # ego Connect to the driveway line
            'ego_to_road_elements': True, # ego Connect to road elements
            'vehicle_to_vehicle': True,   #  Connectivity between vehicles
            'vehicle_to_lane': True,     # Whether the vehicle is connected to the driveway
            'lane_to_lane': True,        # Is there a connection between the lanes?
            'distance_threshold': 30.0,   #  Distance threshold( Rice)
            'angle_threshold': 45.0,      #  Angle threshold( degrees)
        }

        #  Exclude list:subgraph ID Do Not Join Connection
        self.excluded_subgraphs = set()

        #  Connect list only: only these subgraph ID It’s connected.
        self.only_connect_subgraphs = None  # None Express Unlimited

    def set_connection_rule(self, rule_name: str, value):
        """ Set Connection Rules"""
        if rule_name in self.connection_rules:
            self.connection_rules[rule_name] = value
        else:
            print(f"Warning: Unknown rule '{rule_name}'")

    def exclude_subgraph(self, subgraph_id: int):
        """ Excludes specified subgraph Do not participate in any connection"""
        self.excluded_subgraphs.add(subgraph_id)

    def set_only_connect_subgraphs(self, subgraph_ids: List[int]):
        """ Settings Only Specified subgraph It’s connected."""
        self.only_connect_subgraphs = set(subgraph_ids)

    def clear_restrictions(self):
        """ Clear All Limits"""
        self.excluded_subgraphs.clear()
        self.only_connect_subgraphs = None

    def _calculate_distance(self, pos1: np.ndarray, pos2: np.ndarray) -> float:
        """ Count the distance between the two positions."""
        return np.linalg.norm(pos1[:2] - pos2[:2])

    def _calculate_angle_diff(self, heading1: float, heading2: float) -> float:
        """ Calculating the difference of angle between two directions( degrees)"""
        diff = abs(heading1 - heading2)
        return min(diff, 360 - diff)

    def _should_connect(self,
                       id1: int, type1: int, pos1: np.ndarray,
                       id2: int, type2: int, pos2: np.ndarray) -> bool:
        """ Two.subgraph Should Connect"""

        #  Check list of exclusions
        if id1 in self.excluded_subgraphs or id2 in self.excluded_subgraphs:
            return False

        #  Check only connection lists
        if self.only_connect_subgraphs is not None:
            if id1 not in self.only_connect_subgraphs or id2 not in self.only_connect_subgraphs:
                return False

        #  Calculate Distance
        distance = self._calculate_distance(pos1, pos2)
        if distance > self.connection_rules['distance_threshold']:
            return False

        # Whether or not to connect by type combination
        ego_type = self.ELEMENT_TYPES['EGO']
        vehicle_type = self.ELEMENT_TYPES['VEHICLE']
        lane_type = self.ELEMENT_TYPES['LANE']

        # ego Connect to the vehicle
        if (type1 == ego_type and type2 == vehicle_type) or (type1 == vehicle_type and type2 == ego_type):
            return self.connection_rules['ego_to_vehicle']

        # ego To the link to the driveway.
        if (type1 == ego_type and type2 == lane_type) or (type1 == lane_type and type2 == ego_type):
            return self.connection_rules['ego_to_lane']

        # ego Connection to other road elements
        if type1 == ego_type or type2 == ego_type:
            return self.connection_rules['ego_to_road_elements']

        #  Connection between vehicles
        if type1 == vehicle_type and type2 == vehicle_type:
            return self.connection_rules['vehicle_to_vehicle']

        #  Vehicle to the lane line
        if (type1 == vehicle_type and type2 == lane_type) or (type1 == lane_type and type2 == vehicle_type):
            return self.connection_rules['vehicle_to_lane']

        #  Connection between the lane lines
        if type1 == lane_type and type2 == lane_type:
            return self.connection_rules['lane_to_lane']

        #  Default connection to other types
        return True

    def build_adjacency_matrix(self,
                             subgraph_vectors: Dict[int, np.ndarray],
                             subgraph_types: Dict[int, int]) -> Dict:
        """
         Build custom adjacent matrix

        Args:
            subgraph_vectors: {subgraph_id: pooled_vector}
            subgraph_types: {subgraph_id: element_type}

        Returns:
            dict: {'nodes': [...], 'edges': [...], 'edge_types': [...]}
        """
        nodes = list(subgraph_vectors.keys())
        edges = []
        edge_types = []

        #  Build Connection
        for i, node1 in enumerate(nodes):
            for j, node2 in enumerate(nodes):
                if i >= j:  #  Avoiding duplication of connections and self-connection
                    continue

                #  Fetch Location Information( Presupposing 3 V-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-x,y,z Coordinates)
                pos1 = subgraph_vectors[node1][:3]
                pos2 = subgraph_vectors[node2][:3]

                #  Get type information
                type1 = subgraph_types.get(node1, 1)  #  Default as Vehicle Type
                type2 = subgraph_types.get(node2, 1)

                # To determine if it should be connected
                if self._should_connect(node1, type1, pos1, node2, type2, pos2):
                    edges.append((node1, node2))
                    #  Set edge type by type of connection
                    edge_type = self._get_edge_type(type1, type2)
                    edge_types.append(edge_type)

        return {
            'nodes': nodes,
            'edges': edges,
            'edge_types': edge_types
        }

    def _get_edge_type(self, type1: int, type2: int) -> int:
        """ Determine the border type by two nodes of connection"""
        ego_type = self.ELEMENT_TYPES['EGO']
        vehicle_type = self.ELEMENT_TYPES['VEHICLE']
        lane_type = self.ELEMENT_TYPES['LANE']

        #  Define border type
        if (type1 == ego_type and type2 == vehicle_type) or (type1 == vehicle_type and type2 == ego_type):
            return 0  # ego-vehicle Connection
        elif (type1 == ego_type and type2 == lane_type) or (type1 == lane_type and type2 == ego_type):
            return 1  # ego-lane Connection
        elif type1 == vehicle_type and type2 == vehicle_type:
            return 2  # vehicle-vehicle Connection
        elif (type1 == vehicle_type and type2 == lane_type) or (type1 == lane_type and type2 == vehicle_type):
            return 3  # vehicle-lane Connection
        elif type1 == lane_type and type2 == lane_type:
            return 4  # lane-lane Connection
        else:
            return 5  #  Other type of connection


#  Simplified function to maintain compatibility backwards
def subgraph_pooling(polyline, subgraph_id_to_indices):
    """ Simplified sub-graph pool"""
    pooled_vectors = {}
    for subgraph_id, (start, end) in subgraph_id_to_indices.items():
        if end >= start and start < len(polyline):
            segment = polyline[start:end+1]
            if len(segment) > 0:
                #  Simple average pooling
                pooled = np.mean(segment, axis=0)
                #  Make sure it is.12 V
                if len(pooled) < 12:
                    pooled = np.pad(pooled, (0, 12 - len(pooled)))
                elif len(pooled) > 12:
                    pooled = pooled[:12]
                pooled_vectors[subgraph_id] = pooled
    return pooled_vectors


def build_graph_from_subgraphs(subgraph_vectors, subgraph_types, distance_threshold=30.0,
                               adjacency_builder=None, **kwargs):
    """
     Build a chart structure to support a custom adjacent matrix

    Args:
        subgraph_vectors:  Sub-chart vector dictionary
        subgraph_types:  Subtage Type Dictionary
        distance_threshold:  Distance threshold
        adjacency_builder:  Custom Neighborhood Matrix Builder
        **kwargs:  Other parameters
    """
    if adjacency_builder is None:
        #  Use default all-connect builders
        adjacency_builder = AdjacencyMatrixBuilder()
        adjacency_builder.set_connection_rule('distance_threshold', distance_threshold)

    return adjacency_builder.build_adjacency_matrix(subgraph_vectors, subgraph_types)


#  Example Use Functions
def create_custom_adjacency_config():
    """ Creates examples of custom adjacent matrix configurations"""
    builder = AdjacencyMatrixBuilder()

    #  Example:1: Ban ego Connect to road elements
    builder.set_connection_rule('ego_to_lane', False)
    builder.set_connection_rule('ego_to_road_elements', False)

    #  Example:2: Excluded specific vehicles( Assumptions subgraph_id=5 It’s a jamming car.)
    builder.exclude_subgraph(5)

    #  Example:3: Set a smaller connection distance
    builder.set_connection_rule('distance_threshold', 15.0)

    return builder
