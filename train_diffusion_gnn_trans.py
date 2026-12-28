"""
 Integration Version Diffusion Hazardous scene generator training script

 Use GNN+Transformer As scene encoder (substitute)SimpleSceneEncoder)

 Structure:
1. TransformerPredictor (GNN+Transformer Encoder) -> 384 VIDEO SIDE FILLS
2. SceneConditionEncoder -> 256 Diving Vector
3. DangerSceneDiffusion ->  Generated Tracks

 Data sources:
- processed_data/features_*.pkl: POLYLINE_FEATURES For GNN+Transformer Input
- danger_pair_scenarios/danger_pair_*.pkl: GT Tracks and hazard indicators for use Diffusion Training

 Usage method:
python train_diffusion_gnn_trans.py --epochs 50 --batch_size 4
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import warnings

import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass
import argparse
from datetime import datetime
from tqdm import tqdm
import concurrent.futures
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

import config

#  Add Path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)
sys.path.insert(0, os.path.join(current_dir, 'models'))
sys.path.insert(0, os.path.join(current_dir, 'utils'))
sys.path.insert(0, os.path.join(current_dir, 'src'))

# TransformerPredictor It’s in this warehouse. models/( Previously outside the warehouse, revenue received)

#  Import Module
from scene_condition_encoder import SceneConditionEncoder, ConditionEncoderConfig, AgentPredictionHead
from danger_diffusion import DangerSceneDiffusion, DiffusionConfig, LaneEncoder
from dataset import GraphData

#  Import TransformerPredictor
try:
    from transformer_predictor import TransformerPredictor
    print("[SUCCESS] TransformerPredictor imported")
except ImportError as e:
    print(f"[ERROR] TransformerPredictor import failed: {e}")
    sys.exit(1)

#  Import danger_score(For Calculator SVO and danger)
sys.path.insert(0, os.path.join(current_dir, 'utils'))
from danger_score import DangerScoreConfig, compute_danger_score, compute_pair_svo

#  Import danger_score_torch(For training.danger loss Calculate)
from danger_score_torch import (
    DangerExceedLoss, DangerScoreConfigTorch,
)


# ============================================================
#  Configure
# ============================================================

@dataclass
class TrainingConfig:
    """ Training Configuration"""
    processed_data_dir: str = config.DIFFUSION_PROCESSED_DATA_DIR
    danger_pair_dir: str = config.NEW_DANGER_PAIR_DIR
    output_dir: str = config.DIFFUSION_TRAINING_GNN_TRANS_DIR

    epochs: int = 50
    batch_size: int = 4
    lr: float = 1e-4
    device: str = 'cuda'

    max_samples: int = None
    save_every: int = 10

    #  Early stop: Every epoch loss  Approach early_stop_window  Slide average of individual (resistance) diffusion  Single epoch Noise),
    #  Continuous early_stop_patience  individual epoch  Slide average no improvement(> min_delta) Stop.patience<=0  Close (run full) epochs).
    early_stop_patience: int = 0
    early_stop_min_delta: float = 0.0
    early_stop_window: int = 5

    #  Time window configuration (requires matching configuration for data processing))
    num_past_poses: int = 40  # 4 Second History
    num_future_poses: int = 60  # 6 Seconds of the Future

    # [v6.0]  Six.C:Retraining in motorsognometric parameters
    use_kinematic_v6_0: bool = False  # True =  Use (Δv,Δθ)  Space training (needs and needs) eval  Side decoded alignment)

    # Map-conditioned DDPM:lane conditioning( Programme B)
    use_map_conditioning: bool = True  # False = baseline  Disincorporation (no map conditions))

    # v9: Exclude agent  Future grievances 6s  Samples of the project (rehabilitation) target  Contamination, default off = v8  Behaviour)
    exclude_truncated_agent: bool = False
    # v9: Use agent_future[0] Reconstruct agent present( Fix A1  Time Orientation bug, Default off)
    fix_agent_alignment: bool = False
    # v9  Phase 2 B1:condition  Add key agent It’s... xy  Location (default) off =  Phase 1  Behaviour)
    use_agent_xy: bool = False

    # v10 CFG: Properties classifier-free guidance.danger_dropout_enable=True  Jean. encoder  Create
    # null-danger token;danger_dropout It’s a sample of them at the training. danger  Set null  Probability (typical) 0.1~0.2).
    # Phase 0  Evidence v9 danger  Conditional ignored(conditioning collapse), Shit. dropout  Forced model learned
    # cond/uncond That’s different. generate_cfg Zoom in. Default off = v9  Behaviour (without prejudice to old paths)).
    danger_dropout_enable: bool = False
    danger_dropout: float = 0.0


# ============================================================
# DDP  Support
# ============================================================

class _GNNWrapper(nn.Module):
    """ Will TransformerPredictor  Packages are standard. forward(),♪ ♪ And I’m gonna ♪ DDP It’s normal. hook.

    Returns (scene_feat [B,384], ego_pred [B,120]):
      - scene_feat:  Encoder features for SceneConditionEncoder and AgentPredictionHead  Use
      - ego_pred:   GNN+Trans  Pre-trained. ego  Future trajectory predictions(Δx/Δy,60 Step)
    The encoder only runs once.:get_encoder_features()  Got it. 384-dim, Answer me again. feature_fusion + output_head.
    """
    def __init__(self, predictor: nn.Module):
        super().__init__()
        self.predictor = predictor

    def forward(self, batched_graph):
        scene_feat = self.predictor.get_encoder_features(batched_graph)   # [B, 384]
        fused      = self.predictor.feature_fusion(scene_feat)            # [B, 128]
        ego_pred   = self.predictor.output_head(fused)                    # [B, 120]
        return scene_feat, ego_pred


# ============================================================
#  Dataset tool functions (module level for parallel worker  Call)
# ============================================================

_CACHE_VERSION = 5  # Incremental as data processing logic changes, automatically rendering old caches invalid(v4:  Marginal inertity recalculation,cache Not gnn_edge_index)

# Lane polyline extraction
#  Attention.:POLYLINE_FEATURES col-9 Yes. subgraph_id(Not type),Yes SUBGRAPH_ID_TO_TYPE  Checklist
# To locate. lane  Lines;every scene lane  Line fixed 900(60 lanes × 15 segs),Zero. padding
MAX_LANE_SEGS    = 900   # padding/ capacity limit, with features pkl  Fixed Structure Alignment
SUBGRAPH_ID_COL  = 9     # subgraph_id column index in POLYLINE_FEATURES


def _build_gnn_edge_index(positions: np.ndarray) -> torch.Tensor:
    """radius-30m No Sides (similar original) _build_graph_data_fn  Logical, byte-syllable).

    Inert recalculation:cache No more. gnn_edge_index( Single sample test results ~84MB),In the __getitem__  Lee.
     Use cache node position positions=graph.x[:, :2]  Count now. This is a full sample. RAM/ Disk.
    """
    num_nodes = positions.shape[0]
    if num_nodes <= 1:
        return torch.tensor([[0], [0]], dtype=torch.long)
    diff = positions[:, None, :] - positions[None, :, :]   # (N, N, 2)
    dists = np.linalg.norm(diff, axis=-1)                  # (N, N)
    i_idx, j_idx = np.where(
        (dists <= 30.0) & (np.arange(num_nodes)[:, None] < np.arange(num_nodes)[None, :])
    )
    if len(i_idx) == 0:
        return torch.tensor([[0], [0]], dtype=torch.long)
    edges = np.concatenate([
        np.stack([i_idx, j_idx], axis=1),
        np.stack([j_idx, i_idx], axis=1),
    ])
    return torch.tensor(edges, dtype=torch.long).t().contiguous()


def _build_graph_data_fn(polyline_features, traj_id_to_indices, lane_id_to_indices, subgraph_id_to_type):
    """ Build GraphData(**Not gnn_edge_index**, Savings cache/RAM).

    gnn_edge_index Rebuilded from node location → I’m not going in. data_list/cache( Single sample 84MB→~150KB).
    Yes. __getitem__ Inline _build_gnn_edge_index(graph.x[:, :2])  Current (conform with old)).
    """
    x = torch.tensor(polyline_features[:, :9], dtype=torch.float32)

    gnn_x = x.clone()

    if 0 in traj_id_to_indices:
        start, end = traj_id_to_indices[0]
        ego_poly = polyline_features[start:end + 1, :2]
        if len(ego_poly) >= 40:
            ego_hist = torch.tensor(ego_poly[:40], dtype=torch.float32)
        else:
            pad = np.zeros((40 - len(ego_poly), 2))
            ego_hist = torch.tensor(np.concatenate([ego_poly, pad]), dtype=torch.float32)
    else:
        ego_hist = torch.zeros(40, 2, dtype=torch.float32)

    # gnn_edge_index  Empty: by __getitem__  Use _build_gnn_edge_index now (not available) cache)
    return GraphData(x=x, gnn_x=gnn_x, gnn_edge_index=None, ego_history=ego_hist)


def _compute_increments_fn(traj: np.ndarray, start_pos: np.ndarray) -> np.ndarray:
    increments = np.zeros((traj.shape[0], 2))
    increments[0] = traj[0, :2] - start_pos
    increments[1:] = traj[1:, :2] - traj[:-1, :2]
    return increments.flatten()


def _offroad_fraction_np(xy: np.ndarray, lane_segs: np.ndarray, half_width: float) -> float:
    """The tracks are down on all lanes. half_width  ratio outside; no effective drive back nan.

    ⚠️  caliber and benchmark_filter._offroad_fraction Align (scan to the nearest lane segment), min-over-segs
    No diversion. Keep it in sync..
    """
    valid = np.abs(lane_segs).sum(axis=-1) > 0
    segs = lane_segs[valid]
    if len(segs) == 0 or len(xy) == 0:
        return float("nan")
    p = xy[:, None, :]; a = segs[None, :, :2]; b = segs[None, :, 2:]
    ab = b - a; ap = p - a
    t = np.clip((ap * ab).sum(-1) / (ab * ab).sum(-1).clip(min=1e-8), 0.0, 1.0)
    proj = a + t[..., None] * ab
    return float((np.linalg.norm(p - proj, axis=-1).min(axis=1) > half_width).mean())


def _is_offroad_keyagent(ego_fut_xy: np.ndarray, agent_fut_xy: np.ndarray, lane_segs: np.ndarray,
                         half_width: float = 3.0, max_agent_offroad: float = 0.3,
                         ego_on_thr: float = 0.2) -> bool:
    """ Data Layer Offline key agent  Cases (and benchmark  Seed filtering calibration is consistent):
    ego GT In the driveway. But... agent GT  Big part of the detour. → True(Reactions skip, Models don’t learn off-track cars.).
    No driveway coverage(nan)  or ego  Also off-track (overlay poor)/ When I can’t believe it. → False( Let it go. No gambling.).
    """
    lane = np.asarray(lane_segs)
    ego_off = _offroad_fraction_np(np.asarray(ego_fut_xy)[:, :2], lane, half_width)
    agent_off = _offroad_fraction_np(np.asarray(agent_fut_xy)[:, :2], lane, half_width)
    if np.isnan(ego_off) or np.isnan(agent_off):
        return False
    return (ego_off < ego_on_thr) and (agent_off > max_agent_offroad)


def _process_agent_future_fn(agent_future: np.ndarray, agent_history: np.ndarray) -> np.ndarray:
    n = len(agent_future)
    af2d = agent_future[:60, :2] if n >= 60 else np.concatenate([agent_future[:, :2], np.zeros((60 - n, 2))])
    out = np.zeros((60, 5))
    out[:, :2] = af2d
    out[:, 2] = agent_history[-1, 2]
    out[:, 3] = agent_history[-1, 3]
    out[:, 4] = agent_history[-1, 4]
    return out


def _extrapolate_agent_fn(agent_history: np.ndarray, target_len: int) -> np.ndarray:
    lp, lh, lvx, lvy = agent_history[-1, :2], agent_history[-1, 2], agent_history[-1, 3], agent_history[-1, 4]
    t = np.arange(1, target_len + 1) * 0.1
    out = np.zeros((target_len, 5))
    out[:, 0] = lp[0] + lvx * t
    out[:, 1] = lp[1] + lvy * t
    out[:, 2] = lh
    out[:, 3] = lvx
    out[:, 4] = lvy
    return out


def _agent_future_truncated(af_raw) -> bool:
    """ Original key_agent_future Do you have a tail? (0,0) padding(agent The future is not enough. 6s).

    danger_pair pkl  Lee. key_agent_future Yes (60,5),agent  Early departure./ Drop it! track  Time
    The tail frame is fixed. (0,0)(It’s absolutely impossible to stop physically. ego  Current position. Any tail
    (0,0) The frame is considered to be cut. agent The future is considered as not available..
    """
    if af_raw is None:
        return True
    af = np.asarray(af_raw)
    if af.ndim != 2 or af.shape[0] < 60:
        return True
    xy = af[:60, :2]
    nonzero = np.where(np.abs(xy).sum(axis=1) != 0)[0]
    if len(nonzero) == 0:
        return True
    trailing_zeros = 60 - 1 - int(nonzero[-1])
    return trailing_zeros > 0


def _realign_agent_present(agent_history: np.ndarray, agent_future_full: np.ndarray) -> np.ndarray:
    """A1  Repair: In source preprocessing agent history  From present  After(`get_tracked_objects_at_iteration(0..19)`
     Time Orientation bug),So, `agent_history[-1]` It’s true. present+1.9s.But... `agent_future[0]` It’s real.
    present(with ego  Alignment. future[0] + Reconstruct the first speed agent present  Frame, Jean. agent with ego  Time
     Alignment, `agent_inc[0]=0`(with ego Symmetry) and let condition It’s... agent present  State from the right moment.
     Back copy,Do not change original array."""
    af = np.asarray(agent_future_full)
    new = np.array(agent_history, dtype=np.float32).copy()
    d = af[1, :2] - af[0, :2]
    new[-1, 0] = af[0, 0]
    new[-1, 1] = af[0, 1]
    new[-1, 2] = float(np.arctan2(d[1], d[0]))
    new[-1, 3] = d[0] / 0.1
    new[-1, 4] = d[1] / 0.1
    return new


def _load_single_sample(args: tuple) -> Optional[dict]:
    """ Parallel worker: Load and handle singles danger_pair  Sample.

    args I’m not sure. 3  Elements (optional))exclude_truncated:True  Skip agent  Future grievances 6s The sample.,
     Avoid being padding  Contamination agent target  Enter joint_increments(recon_loss  None mask).
    args I’m not sure. 4  Elements (optional))fix_agent_alignment:True  Time agent_future[0] Reconstruct agent present
    ( Fix A1  Time Orientation bug,For more details. _realign_agent_present).
    """
    danger_pair_file_str, processed_data_dir_str = args[0], args[1]
    exclude_truncated = args[2] if len(args) > 2 else False
    fix_agent_alignment = args[3] if len(args) > 3 else False
    danger_pair_file = Path(danger_pair_file_str)
    processed_data_dir = Path(processed_data_dir_str)

    stem = danger_pair_file.stem
    if stem.startswith('danger_pair_features_'):
        scenario_name = stem.replace('danger_pair_features_', '').split('_agent')[0]
    else:
        scenario_name = stem.replace('danger_pair_', '').split('_agent')[0]

    processed_file = processed_data_dir / f"features_{scenario_name}.pkl"
    if not processed_file.exists():
        return None

    try:
        danger_pair_data = pd.read_pickle(danger_pair_file)
        processed_data = pd.read_pickle(processed_file)

        pf = processed_data.iloc[0]['POLYLINE_FEATURES']
        graph_data = _build_graph_data_fn(
            pf,
            processed_data.iloc[0]['TRAJ_ID_TO_INDICES'],
            processed_data.iloc[0].get('LANE_ID_TO_INDICES', {}),
            processed_data.iloc[0].get('SUBGRAPH_ID_TO_TYPE', {}),
        )

        # Extract lane centerline segments, ego-centric.
        # col-9 Yes. subgraph_id, Required SUBGRAPH_ID_TO_TYPE  Check the screens. type=='lane'  Line.
        # col 0:4 = [x_start, y_start, x_end, y_end]( Connect to the end of the adjacent line).
        _sid_to_type = processed_data.iloc[0].get('SUBGRAPH_ID_TO_TYPE', {})
        _lane_out = np.zeros((MAX_LANE_SEGS, 4), dtype=np.float32)
        _sids = pf[:, SUBGRAPH_ID_COL].astype(int)
        _lane_mask = np.array([_sid_to_type.get(s, '') == 'lane' for s in _sids], dtype=bool)
        _lane_segs = pf[_lane_mask, :4].astype(np.float32)
        _n = min(len(_lane_segs), MAX_LANE_SEGS)
        if _n > 0:
            _lane_out[:_n] = _lane_segs[:_n]
        lane_polylines = _lane_out

        ego_history = danger_pair_data['ego_history']
        agent_history = danger_pair_data['key_agent_history']
        ego_future_gt = np.array(danger_pair_data['ego_future_gt'])

        version = danger_pair_data.get('pair_schema_version')
        if version is not None and version != config.PAIR_SCHEMA_VERSION:
            raise ValueError(f"Unsupported danger-pair schema {version}: {danger_pair_file}")
        if version is not None and (ego_future_gt.shape != (60, 5)
                                    or np.shape(danger_pair_data.get('key_agent_future')) != (60, 5)):
            raise ValueError(f"Expected complete 60×5 futures: {danger_pair_file}")

        #  Completion ego_future_gt Yes 5  Columns
        if ego_future_gt.ndim == 2 and ego_future_gt.shape[1] == 2:
            ego_xy = np.vstack([ego_history[-1:, :2], ego_future_gt[:, :2]])
            dxy = np.diff(ego_xy, axis=0)
            tmp = np.zeros((ego_future_gt.shape[0], 5))
            tmp[:, :2] = ego_future_gt
            tmp[:, 2] = np.arctan2(dxy[:, 1], dxy[:, 0])
            tmp[:, 3] = dxy[:, 0] / 0.1
            tmp[:, 4] = dxy[:, 1] / 0.1
            ego_future_gt = tmp

        # Yes, always.
        rh = abs(float(agent_history[-1, 2])) % (2 * np.pi)
        if rh > np.pi:
            rh = 2 * np.pi - rh
        if rh > np.deg2rad(150.0) and float(agent_history[-1, 0]) > 3.0:
            return None

        ego_last_pos = ego_history[-1, :2]
        gt_increments = _compute_increments_fn(ego_future_gt[:, :2], ego_last_pos)

        af_raw = danger_pair_data.get('key_agent_future')
        #  Exclude agent  Future grievances 6s The sample.(target (Standing sources) _is_offroad_keyagent  Same paragraph skip
        if exclude_truncated and version is None and _agent_future_truncated(af_raw):
            return None
        if version is not None:
            agent_future_full = np.asarray(af_raw)
        elif af_raw is not None:
            agent_future_full = _process_agent_future_fn(af_raw, agent_history)
        else:
            agent_future_full = _extrapolate_agent_fn(agent_history, 60)

        # A1  Repair: used agent_future[0] Reconstruct agent present( Preprocessing of source agent history  Time Orientation bug)
        if fix_agent_alignment and version is None and af_raw is not None:
            agent_history = _realign_agent_present(agent_history, agent_future_full)

        #  Data Layer Offline key agent  Filter:ego In the middle of the road, but... agent GT  Off the road. → skip( Models don’t learn off-track cars.)
        if _is_offroad_keyagent(ego_future_gt, agent_future_full, lane_polylines):
            return None

        # fix_agent_alignment  Time agent_history[-1]=future[0] → inc[0]=0(with ego  Symmetry)
        agent_inc_flat = _compute_increments_fn(agent_future_full[:, :2], agent_history[-1, :2])
        joint_increments = np.concatenate([gt_increments, agent_inc_flat])

        danger_config = DangerScoreConfig()
        svo_info = compute_pair_svo(ego_history, ego_future_gt, agent_history, agent_future_full, danger_config)
        danger_result = compute_danger_score(ego_history, ego_future_gt, agent_history, agent_future_full, danger_config)

        gt_outcome_danger = danger_result['outcome_danger']['total_score']

        return {
            'graph_data': graph_data,
            'ego_history': ego_history,
            'agent_history': agent_history,
            'ego_future_gt': ego_future_gt,
            'agent_future_gt': agent_future_full,
            'gt_increments': gt_increments,
            'joint_increments': joint_increments,
            'ego_last_pos': ego_last_pos,
            'ego_last_heading': float(ego_history[-1, 2]),
            'ego_last_vx': float(ego_history[-1, 3]),
            'ego_last_vy': float(ego_history[-1, 4]),
            'svo_angle': svo_info['ego_svo_angle_deg'],
            'inherent_danger': danger_result['inherent_danger']['total_score'],
            'gt_outcome_danger': gt_outcome_danger,
            'danger_target': gt_outcome_danger + 2.0,
            'scenario_name': scenario_name,
            'key_agent_id': danger_pair_data.get('key_agent_id', -1),
            'lane_polylines': lane_polylines,
        }
    except Exception as exc:
        warnings.warn(f"Skipping {danger_pair_file}: {exc}", RuntimeWarning)
        return None


def _load_single_sample_kinematic_v6_0(args: tuple) -> Optional[dict]:
    """[v6.0]  Six.C:  Same _load_single_sample,But I will. gt/joint increments  Encoding As (Δv,Δθ)  Space.

     Direct packaging _load_single_sample, Backing dict  Replace Incremental Encoding Before.
    """
    result = _load_single_sample(args)
    if result is None:
        return None

    from kinematic_v6_0 import (
        encode_ego_kinematic_v6_0,
        encode_agent_kinematic_v6_0,
    )

    gt_kin   = encode_ego_kinematic_v6_0(result['ego_future_gt'], result['ego_history'])
    agent_kin = encode_agent_kinematic_v6_0(result['agent_future_gt'], result['agent_history'])
    result['gt_increments']    = gt_kin
    result['joint_increments'] = np.concatenate([gt_kin, agent_kin])
    return result


# ============================================================
#  Dataset
# ============================================================

class IntegratedDiffusionDataset(Dataset):
    """
     Integration of data sets -  Loading simultaneously processed_data and danger_pair Data

    processed_data: POLYLINE_FEATURES For GNN+Transformer Input
    danger_pair: GT Tracks and hazard indicators for use Diffusion Training
    """

    def __init__(
        self,
        processed_data_dir: str,
        danger_pair_dir: str,
        max_samples: int = None,
        danger_config: DangerScoreConfig = None,
        num_workers: int = 8,
        cache_file: str = None,
        use_kinematic_v6_0: bool = False,   # [v6.0]  Six.C
        exclude_truncated_agent: bool = False,  # v9:  Skip agent  Future grievances 6s The sample.
        fix_agent_alignment: bool = False,  # v9:  Use future[0] Reconstruct agent present( Fix A1)
    ):
        self.processed_data_dir = Path(processed_data_dir)
        self.danger_pair_dir = Path(danger_pair_dir)
        self.danger_config = danger_config if danger_config else DangerScoreConfig()
        self.use_kinematic_v6_0 = use_kinematic_v6_0  # [v6.0]
        self.exclude_truncated_agent = exclude_truncated_agent  # v9
        self.fix_agent_alignment = fix_agent_alignment  # v9

        self.danger_pair_files = sorted(self.danger_pair_dir.glob('danger_pair_*.pkl'))
        if max_samples:
            self.danger_pair_files = self.danger_pair_files[:max_samples]

        if not self.danger_pair_files:
            raise FileNotFoundError(f"No danger_pair_*.pkl files in {self.danger_pair_dir}; see docs/DATA.md")
        print(f"[IntegratedDiffusionDataset] {len(self.danger_pair_files)} pair files found")

        # ── Cache Cache Cache: Load directly ──────────────────────────────────
        _suffix = ("_excltrunc" if exclude_truncated_agent else "") + \
                  ("_fixalign" if fix_agent_alignment else "")
        if cache_file:
            cache_path = Path(cache_file)
        elif max_samples:
            cache_path = self.danger_pair_dir / f"dataset_cache_{max_samples}{_suffix}.pt"
        else:
            cache_path = self.danger_pair_dir / f"dataset_cache{_suffix}.pt"
        if self._cache_is_valid(cache_path, self.danger_pair_files, max_samples):
            print(f"[IntegratedDiffusionDataset] loading cache {cache_path.name} ...")
            cached = torch.load(cache_path, weights_only=False)
            self.data_list = cached['data_list']
            print(f"[IntegratedDiffusionDataset] {len(self.data_list)} samples loaded from cache")
            return

        # ──  Parallel Build ────────────────────────────────────────────
        # [v6.0]  Six.C: kinematic encoding requires a different loader function
        load_fn = (_load_single_sample_kinematic_v6_0
                   if use_kinematic_v6_0 else _load_single_sample)
        if use_kinematic_v6_0:
            print("[IntegratedDiffusionDataset] using the kinematic (Δv,Δθ) encoding")

        n_workers = min(num_workers, len(self.danger_pair_files))
        print(f"[IntegratedDiffusionDataset] loading with {n_workers} workers ...")
        args_list = [(str(f), str(self.processed_data_dir), self.exclude_truncated_agent,
                      self.fix_agent_alignment)
                     for f in self.danger_pair_files]

        self.data_list = []
        failed_count = 0
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as executor:
            for data in tqdm(
                executor.map(load_fn, args_list),
                total=len(args_list),
                desc="Loading data",
            ):
                if data is not None:
                    self.data_list.append(data)
                else:
                    failed_count += 1

        print(f"[IntegratedDiffusionDataset] {len(self.data_list)} samples loaded, {failed_count} filtered out")

        # ──  Save Cache ────────────────────────────────────────────
        print(f"[IntegratedDiffusionDataset] writing cache {cache_path.name} ...")
        torch.save({
            'data_list': self.data_list,
            'version': _CACHE_VERSION,
            'num_files': len(self.danger_pair_files),
            'max_samples': max_samples,
        }, cache_path)
        print("[IntegratedDiffusionDataset] cache written")

    @staticmethod
    def _cache_is_valid(cache_path: Path, danger_pair_files: list, max_samples) -> bool:
        if not cache_path.exists():
            return False
        try:
            meta = torch.load(cache_path, weights_only=False)
            if meta.get('version') != _CACHE_VERSION:
                print("[IntegratedDiffusionDataset] cache version changed, rebuilding")
                return False
            if meta.get('num_files') != len(danger_pair_files):
                return False
            if meta.get('max_samples') != max_samples:
                return False
        except Exception:
            return False
        cache_mtime = cache_path.stat().st_mtime
        for f in danger_pair_files:
            if f.stat().st_mtime > cache_mtime:
                print("[IntegratedDiffusionDataset] source files changed, rebuilding the cache")
                return False
        return True

    def _load_and_process_data(self, danger_pair_file: Path) -> Optional[dict]:
        """
         Load and process individual samples

         Read it together processed_data and danger_pair Data
        """
        #  From danger_pair Filename Ripping scenario Name (compatible with two naming formats))
        # danger_pair_features_{name}_agent{id}.pkl  or danger_pair_{name}_agent{id}.pkl
        stem = danger_pair_file.stem
        if stem.startswith('danger_pair_features_'):
            scenario_name = stem.replace('danger_pair_features_', '').split('_agent')[0]
        else:
            scenario_name = stem.replace('danger_pair_', '').split('_agent')[0]
        processed_file = self.processed_data_dir / f"features_{scenario_name}.pkl"

        #  Inspection processed_data Existence of file
        if not processed_file.exists():
            return None

        #  Load two data files
        danger_pair_data = pd.read_pickle(danger_pair_file)
        processed_data = pd.read_pickle(processed_file)

        #  Ripping processed_data Medium POLYLINE_FEATURES
        polyline_features = processed_data.iloc[0]['POLYLINE_FEATURES']  # (N, 12)
        traj_id_to_indices = processed_data.iloc[0]['TRAJ_ID_TO_INDICES']
        lane_id_to_indices = processed_data.iloc[0].get('LANE_ID_TO_INDICES', {})
        subgraph_id_to_type = processed_data.iloc[0].get('SUBGRAPH_ID_TO_TYPE', {})

        #  Build Chart Data
        graph_data = self._build_graph_data(
            polyline_features,
            traj_id_to_indices,
            lane_id_to_indices,
            subgraph_id_to_type
        )

        #  Ripping danger_pair Track data in
        ego_history = danger_pair_data['ego_history']  # (40, 5)
        agent_history = danger_pair_data['key_agent_history']  # (40, 5)
        ego_future_gt = np.array(danger_pair_data['ego_future_gt'])  # may be (60,2) or (60,5)

        #  Completion ego_future_gt Yes 5 Columns (part of old version)pkl Only left.xy)
        #  Use the trail differential to extrapolate heading/vx/vy, More accurate than direct use of historical end-of-life frames.
        if ego_future_gt.ndim == 2 and ego_future_gt.shape[1] == 2:
            # Scroll the historical end frame xy  As the point of difference
            ego_xy = np.vstack([ego_history[-1:, :2], ego_future_gt[:, :2]])  # (61, 2)
            dxy    = np.diff(ego_xy, axis=0)                                  # (60, 2)
            headings = np.arctan2(dxy[:, 1], dxy[:, 0])                      # (60,)
            vx = dxy[:, 0] / 0.1                                              # dt=0.1s
            vy = dxy[:, 1] / 0.1
            tmp = np.zeros((ego_future_gt.shape[0], 5))
            tmp[:, :2] = ego_future_gt
            tmp[:, 2]  = headings
            tmp[:, 3]  = vx
            tmp[:, 4]  = vy
            ego_future_gt = tmp

        # Yeah, right on the driveway.:ego-centric frame Medium ego heading≈0,Yes, the car.heading≈π
        agent_heading_last = float(agent_history[-1, 2])
        rel_heading_abs = abs(agent_heading_last) % (2 * np.pi)
        if rel_heading_abs > np.pi:
            rel_heading_abs = 2 * np.pi - rel_heading_abs
        agent_x = float(agent_history[-1, 0])
        if rel_heading_abs > np.deg2rad(150.0) and agent_x > 3.0:
            return None  # skip opposite-lane oncoming agent

        #  Calculate GT Track increment(ego, 120-dim)
        ego_last_pos = ego_history[-1, :2]
        ego_future_2d = ego_future_gt[:, :2]  # (60, 2)
        gt_increments = self._compute_increments(ego_future_2d, ego_last_pos)

        #  Process agent Future trajectory
        agent_future = danger_pair_data.get('key_agent_future')
        if agent_future is not None:
            agent_future_full = self._process_agent_future(agent_future, agent_history)
        else:
            agent_future_full = self._extrapolate_agent(agent_history, 60)

        #  Calculate joint Incremental(240-dim = ego_120 ‖ agent_120)
        agent_last_pos = agent_history[-1, :2]
        agent_inc_flat = self._compute_increments(agent_future_full[:, :2], agent_last_pos)
        joint_increments = np.concatenate([gt_increments, agent_inc_flat])  # (240,)

        #  Calculate SVO and danger Indicators
        svo_info = compute_pair_svo(
            ego_history, ego_future_gt,
            agent_history, agent_future_full,
            self.danger_config
        )

        danger_result = compute_danger_score(
            ego_history, ego_future_gt,
            agent_history, agent_future_full,
            self.danger_config
        )

        inherent_danger = danger_result['inherent_danger']['total_score']
        gt_outcome_danger = danger_result['outcome_danger']['total_score']

        #  Objective danger(- Yes.GT Higher)
        danger_margin = 2.0
        danger_target = gt_outcome_danger + danger_margin

        return {
            #  Figure data (used for GNN+Transformer)
            'graph_data': graph_data,

            #  Trajectory Data
            'ego_history': ego_history,
            'agent_history': agent_history,
            'ego_future_gt': ego_future_gt,
            'agent_future_gt': agent_future_full,
            'gt_increments': gt_increments,        # (120,) ego-only, kept for compat
            'joint_increments': joint_increments,  # (240,) ego+agent, used as diffusion x_0

            #  Last Frame Status
            'ego_last_pos': ego_history[-1, :2],
            'ego_last_heading': ego_history[-1, 2],
            'ego_last_vx': ego_history[-1, 3],
            'ego_last_vy': ego_history[-1, 4],

            # danger Indicators
            'svo_angle': svo_info['ego_svo_angle_deg'],
            'inherent_danger': inherent_danger,
            'gt_outcome_danger': gt_outcome_danger,
            'danger_target': danger_target,

            #  Metadata
            'scenario_name': scenario_name,
            'key_agent_id': danger_pair_data.get('key_agent_id', -1)
        }

    def _build_graph_data(
        self,
        polyline_features: np.ndarray,
        traj_id_to_indices: dict,
        lane_id_to_indices: dict,
        subgraph_id_to_type: dict
    ) -> GraphData:
        """
         Build GraphData Object for TransformerPredictor

        Args:
            polyline_features: (N, 12)  Characteristic vector
            traj_id_to_indices:  Trajectory ID To Index Map
            lane_id_to_indices:  Drive ID To Index Map
            subgraph_id_to_type:  Subtract ID To Type Map

        Returns:
            GraphData Object
        """
        #  Create node feature (N, 9) -  Before 9 Wys TransformerPredictor
        x = torch.tensor(polyline_features[:, :9], dtype=torch.float32)

        #  Create border index (use a simple full connection diagram))
        num_nodes = x.size(0)

        # GNN Side index: distance-based connection
        if num_nodes > 1:
            #  Calculate Node Location
            positions = polyline_features[:, :2]  # (N, 2) x, y

            #  Create edge within distance threshold
            distance_threshold = 30.0
            edges = []
            for i in range(num_nodes):
                for j in range(i + 1, num_nodes):
                    dist = np.linalg.norm(positions[i] - positions[j])
                    if dist <= distance_threshold:
                        edges.append([i, j])
                        edges.append([j, i])  #  Two-way Side

            if len(edges) > 0:
                gnn_edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
            else:
                #  At least create a self-ring
                gnn_edge_index = torch.tensor([[0], [0]], dtype=torch.long)
        else:
            gnn_edge_index = torch.tensor([[0], [0]], dtype=torch.long)

        # GNN Node Characteristics
        gnn_x = x.clone()

        #  Create ego_history (40, 2) -  Can not open message
        #  From ID=0 Track extraction ego History
        if 0 in traj_id_to_indices:
            start, end = traj_id_to_indices[0]
            ego_polyline = polyline_features[start:end+1]
            #  Ripping Location (x, y)
            ego_history_positions = ego_polyline[:, :2]
            #  Make sure it is.40 Frame
            if len(ego_history_positions) >= 40:
                ego_history_tensor = torch.tensor(ego_history_positions[:40], dtype=torch.float32)
            else:
                #  Fill to 40 Frame
                padding = np.zeros((40 - len(ego_history_positions), 2))
                ego_history_full = np.concatenate([ego_history_positions, padding])
                ego_history_tensor = torch.tensor(ego_history_full, dtype=torch.float32)
        else:
            ego_history_tensor = torch.zeros(40, 2, dtype=torch.float32)

        #  Create GraphData Object
        graph_data = GraphData(
            x=x,
            gnn_x=gnn_x,
            gnn_edge_index=gnn_edge_index,
            ego_history=ego_history_tensor
        )

        return graph_data

    def _compute_increments(self, traj: np.ndarray, start_pos: np.ndarray) -> np.ndarray:
        """ Calculate trajectory increment"""
        increments = np.zeros((traj.shape[0], 2))
        increments[0] = traj[0, :2] - start_pos
        for t in range(1, traj.shape[0]):
            increments[t] = traj[t, :2] - traj[t-1, :2]
        return increments.flatten()

    def _process_agent_future(self, agent_future: np.ndarray, agent_history: np.ndarray) -> np.ndarray:
        """ Process agent Future trajectory"""
        if len(agent_future) < 60:
            agent_future_2d = agent_future[:, :2]
            padding = np.zeros((60 - len(agent_future), 2))
            agent_future_2d = np.concatenate([agent_future_2d, padding])
        else:
            agent_future_2d = agent_future[:60, :2]

        agent_future_full = np.zeros((60, 5))
        agent_future_full[:, :2] = agent_future_2d
        agent_future_full[:, 2] = agent_history[-1, 2]  # heading
        agent_future_full[:, 3] = agent_history[-1, 3]  # vx
        agent_future_full[:, 4] = agent_history[-1, 4]  # vy
        return agent_future_full

    def _extrapolate_agent(self, agent_history: np.ndarray, target_len: int) -> np.ndarray:
        """ Linear Extrapush agent Trajectory"""
        last_pos = agent_history[-1, :2]
        last_heading = agent_history[-1, 2]
        last_vx = agent_history[-1, 3]
        last_vy = agent_history[-1, 4]

        agent_future = np.zeros((target_len, 5))
        dt = 0.1
        for t in range(target_len):
            agent_future[t, 0] = last_pos[0] + last_vx * (t + 1) * dt
            agent_future[t, 1] = last_pos[1] + last_vy * (t + 1) * dt
            agent_future[t, 2] = last_heading
            agent_future[t, 3] = last_vx
            agent_future[t, 4] = last_vy
        return agent_future

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        """ Get a single sample"""
        data = self.data_list[idx]

        # Inert Reconstruction radius-30  Side:cache No border (provincial) RAM/ Disk) with Cache Node Position now Counted, Construct fresh GraphData
        # (Do Not Write Back data_list,- I’m out of here. 84MB The watch is here. RAM In-over.)
        _gd = data['graph_data']
        _edge_index = _build_gnn_edge_index(_gd.x[:, :2].numpy())
        _graph = GraphData(x=_gd.x, gnn_x=_gd.gnn_x, gnn_edge_index=_edge_index, ego_history=_gd.ego_history)

        return {
            'graph_data': _graph,
            'ego_history': torch.tensor(data['ego_history'], dtype=torch.float32),
            'agent_history': torch.tensor(data['agent_history'], dtype=torch.float32),
            'ego_future_gt': torch.tensor(data['ego_future_gt'], dtype=torch.float32),
            'agent_future_gt': torch.tensor(data['agent_future_gt'], dtype=torch.float32),
            'gt_increments': torch.tensor(data['gt_increments'], dtype=torch.float32),
            'joint_increments': torch.tensor(data['joint_increments'], dtype=torch.float32),

            'ego_last_pos': torch.tensor(data['ego_last_pos'], dtype=torch.float32),
            'ego_last_heading': torch.tensor(data['ego_last_heading'], dtype=torch.float32),
            'ego_last_vx': torch.tensor(data['ego_last_vx'], dtype=torch.float32),
            'ego_last_vy': torch.tensor(data['ego_last_vy'], dtype=torch.float32),

            'svo_angle': torch.tensor([data['svo_angle']], dtype=torch.float32),
            'inherent_danger': torch.tensor([data['inherent_danger']], dtype=torch.float32),
            'gt_outcome_danger': torch.tensor([data['gt_outcome_danger']], dtype=torch.float32),
            'danger_target': torch.tensor([data['danger_target']], dtype=torch.float32),

            'scenario_name': data['scenario_name'],
            'key_agent_id': data['key_agent_id'],
            'lane_polylines': torch.tensor(data['lane_polylines'], dtype=torch.float32),
        }


def collate_fn(batch: List[dict]) -> dict:
    """
     Custom collate Function

     Need to be addressed GraphData Batch processing of objects
    """
    from torch_geometric.data import Batch

    #  Batch GraphData Object
    graph_data_list = [item['graph_data'] for item in batch]
    batched_graph = Batch.from_data_list(graph_data_list)

    result = {
        'batched_graph': batched_graph,

        'ego_history': torch.stack([item['ego_history'] for item in batch]),
        'agent_history': torch.stack([item['agent_history'] for item in batch]),
        'ego_future_gt': torch.stack([item['ego_future_gt'] for item in batch]),
        'agent_future_gt': torch.stack([item['agent_future_gt'] for item in batch]),
        'gt_increments': torch.stack([item['gt_increments'] for item in batch]),
        'joint_increments': torch.stack([item['joint_increments'] for item in batch]),

        'ego_last_pos': torch.stack([item['ego_last_pos'] for item in batch]),
        'ego_last_heading': torch.stack([item['ego_last_heading'] for item in batch]),
        'ego_last_vx': torch.stack([item['ego_last_vx'] for item in batch]),
        'ego_last_vy': torch.stack([item['ego_last_vy'] for item in batch]),

        'svo_angle': torch.stack([item['svo_angle'] for item in batch]),
        'inherent_danger': torch.stack([item['inherent_danger'] for item in batch]),
        'gt_outcome_danger': torch.stack([item['gt_outcome_danger'] for item in batch]),
        'danger_target': torch.stack([item['danger_target'] for item in batch]),

        'scenario_names': [item['scenario_name'] for item in batch],
        'key_agent_ids': [item['key_agent_id'] for item in batch],
        'lane_polylines': torch.stack([item['lane_polylines'] for item in batch]),
    }

    return result


# ============================================================
#  Training Functions
# ============================================================

def _compute_batch_loss(
    batch: dict,
    diffusion_model: DangerSceneDiffusion,
    gnn_trans_encoder: nn.Module,
    condition_encoder: SceneConditionEncoder,
    agent_pred_head: AgentPredictionHead,
    lane_encoder: nn.Module,
    loss_fn: DangerExceedLoss,
    device: str,
    t_generator: Optional[torch.Generator] = None,
    danger_dropout: float = 0.0,
):
    """ Single batch  Forward + loss(Not zero_grad/backward/step).

    For train_epoch() and official scripts val pass  Share, make sure that both sides are fully aligned..
     Back (total_loss_batch, loss_dict, aux_loss),total_loss_batch  Encapsulated aux.
    t_generator Not None  Timefix generator  Sample timescales(val Rewind, cross. epoch -Caby.).
    """
    batched_graph = batch['batched_graph'].to(device)
    gt_increments = batch['joint_increments'].to(device)  # x_0 [B, 240]: ego_120 || agent_120

    #  Trajectory data (used for danger Calculate)
    ego_history = batch['ego_history'].to(device)  # [batch, 40, 5]
    agent_history = batch['agent_history'].to(device)  # [batch, 40, 5]
    agent_future_gt = batch['agent_future_gt'].to(device)  # [batch, 60, 5]

    #  Final frame state (for re-orbiting))
    ego_last_pos = batch['ego_last_pos'].to(device)  # [batch, 2]
    ego_last_heading = batch['ego_last_heading'].to(device)  # [batch]
    ego_last_vx = batch['ego_last_vx'].to(device)  # [batch]
    ego_last_vy = batch['ego_last_vy'].to(device)  # [batch]

    #  Conditional Encoding Input
    svo_angle = batch['svo_angle'].to(device)  # [batch, 1]
    inherent_danger = batch['inherent_danger'].to(device)  # [batch, 1]
    danger_target = batch['danger_target'].to(device)  # [batch, 1]
    gt_outcome_danger = batch['gt_outcome_danger'].to(device)  # [batch, 1]
    lane_polylines = batch['lane_polylines'].to(device)  # [batch, 200, 4]

    # 1. GNN+Transformer Encoded scene features, with pre-trained ego  Projections
    scene_feat, ego_pred = gnn_trans_encoder(batched_graph)

    # 1.5. AgentPredictionHead: Use scene_feat + agent  Final status forecast agent  Baseline trajectory
    agent_last_state = agent_history[:, -1, :]                            # [B, 5]
    agent_pred = agent_pred_head(scene_feat, agent_last_state)            # [B, 120]
    pred_baseline = torch.cat([ego_pred, agent_pred], dim=-1)             # [B, 240]
    aux_loss = 0.3 * F.mse_loss(pred_baseline, gt_increments)

    #  Pure DDPM: Use GT outcome danger  As conditioning target( Fixed, non-dynamic optimization)
    danger_target_static = gt_outcome_danger  # [batch, 1]

    # 2.  Conditional Encoding -> (batch, 256)
    # B1:  From condition_encoder  Read it. use_agent_xy( Authority and not Linear  dimensions consistent;compatibility DDP).
    _enc_mod = condition_encoder.module if hasattr(condition_encoder, 'module') else condition_encoder
    _use_xy = getattr(_enc_mod, 'use_agent_xy', False)
    # use_agent_xy=True  Pass [x,y,heading,vx,vy](0:5), Otherwise, it’s just... [heading,vx,vy](2:5)
    agent_state = agent_history[:, -1, 0:5] if _use_xy else agent_history[:, -1, 2:5]
    # v10 CFG:danger_dropout  Training only effective(encoder  Internal press self.training  Second Door Control;val  Pass 0)
    condition = condition_encoder(scene_feat, svo_angle, inherent_danger, danger_target_static,
                                  agent_state=agent_state, danger_dropout=danger_dropout)

    # Map conditioning: fuse lane features into condition
    if diffusion_model.config.use_map_conditioning and lane_encoder is not None:
        condition = condition + lane_encoder(lane_polylines)

    # 3. Diffusion Forward transmission: add noise and predict
    batch_size = gt_increments.size(0)
    num_diffusion_steps = diffusion_model.config.num_diffusion_steps

    #  Random sampling time steps(val  Import Fixed generator To cross epoch -Caby.)
    t = torch.randint(0, num_diffusion_steps, (batch_size,), device=device, generator=t_generator)

    #  Add Noise
    x_t, noise = diffusion_model.add_noise(gt_increments, t)

    #  Predicting noise
    noise_pred = diffusion_model.denoiser(x_t, condition, t)

    # 4.  Recovery from noise predictions x_0:x_0 = (x_t - sqrt(1-α̅_t) * noise_pred) / sqrt(α̅_t)
    alpha_bar_t = diffusion_model.alpha_bars[t]
    x_0_pred = (x_t - (1 - alpha_bar_t).sqrt().unsqueeze(-1) * noise_pred) / \
               alpha_bar_t.sqrt().unsqueeze(-1)

    # 5.  Calculate Loss( Pure DDPM:recon + jerk/direction Re-profiling)
    total_loss_batch, loss_dict = loss_fn(
        x_0_pred, gt_increments,
        ego_history, agent_history,
        ego_last_pos, ego_last_heading, ego_last_vx, ego_last_vy,
        gt_outcome_danger.squeeze(-1),
        svo_angle,
        danger_target=danger_target_static.squeeze(-1),
    )
    total_loss_batch = total_loss_batch + aux_loss
    return total_loss_batch, loss_dict, aux_loss


def train_epoch(
    diffusion_model: DangerSceneDiffusion,
    gnn_trans_encoder: nn.Module,
    condition_encoder: SceneConditionEncoder,
    agent_pred_head: AgentPredictionHead,
    lane_encoder: nn.Module,
    loss_fn: DangerExceedLoss,
    danger_config_torch: DangerScoreConfigTorch,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    device: str,
    epoch: int,
    danger_dropout: float = 0.0,
) -> Dict:
    """
     Train one.epoch -  Use Full DangerExceedLoss

    Loss Composition (actually included) total  Item):
    1. recon_loss: MSE(x_0_pred, x_0)（recon_weight=1.0）
    2. jerk_loss / direction_reversal_loss / proximity_loss / lane_deviation_loss:  Track Normal
    3. aux_loss: MSE(pred_baseline, joint_gt)  —  Oversight AgentPredictionHead
     Notes: danger/upper_bound Weights are 0( Pure DDPM,It’s only for reasoning. SVO  Gradients Guide);
        smoothness/validity  Old placeholder removed (smooth by) jerk_loss  Mind.).
    """
    diffusion_model.train()
    gnn_trans_encoder.train()
    condition_encoder.train()
    agent_pred_head.train()
    if lane_encoder is not None:
        lane_encoder.train()

    total_loss = 0.0
    total_recon_loss = 0.0
    #  Real Count total  regular item
    total_jerk_loss = 0.0
    total_dir_rev_loss = 0.0
    total_proximity_loss = 0.0
    num_batches = 0

    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")

    for batch in progress_bar:
        #  Clear Zero Gradient
        optimizer.zero_grad()

        #  Single batch  Forward + loss(with val  Shared _compute_batch_loss,Align caliber)
        total_loss_batch, loss_dict, aux_loss = _compute_batch_loss(
            batch, diffusion_model, gnn_trans_encoder, condition_encoder,
            agent_pred_head, lane_encoder, loss_fn, device,
            danger_dropout=danger_dropout,
        )

        #  Reverse transmission
        total_loss_batch.backward()

        #  Gradient Crop
        torch.nn.utils.clip_grad_norm_(
            list(gnn_trans_encoder.parameters()) +
            list(condition_encoder.parameters()) +
            list(diffusion_model.parameters()) +
            list(agent_pred_head.parameters()) +
            (list(lane_encoder.parameters()) if lane_encoder is not None else []),
            max_norm=1.0
        )

        optimizer.step()

        #  Records
        total_loss += total_loss_batch.item()
        total_recon_loss += loss_dict['recon_loss'].item()
        total_jerk_loss += loss_dict['jerk_loss'].item()
        total_dir_rev_loss += loss_dict['direction_reversal_loss'].item()
        total_proximity_loss += loss_dict['proximity_loss'].item()
        num_batches += 1

        progress_bar.set_postfix({
            'loss': f"{total_loss_batch.item():.4f}",
            'recon': f"{loss_dict['recon_loss'].item():.3f}",
            'dir_rev': f"{loss_dict['direction_reversal_loss'].item():.3f}",
            'aux': f"{aux_loss.item():.3f}",
        })

    return {
        'total_loss': total_loss / num_batches,
        'recon_loss': total_recon_loss / num_batches,
        'jerk_loss': total_jerk_loss / num_batches,
        'direction_reversal_loss': total_dir_rev_loss / num_batches,
        'proximity_loss': total_proximity_loss / num_batches,
        'num_batches': num_batches
    }


def build_models(config: TrainingConfig, device: str):
    """ Construct 5  Model component (behaviour and train_integrated Intraconnection Conformity, excluding DDP  Packaging).

    For small batch validation of scripts and official training scripts(train_diffusion_v9.py) Share, no drifting copies.
     Back (gnn_trans_encoder, condition_encoder, diffusion_model, agent_pred_head,
          lane_encoder, diffusion_config);lane_encoder Yes. use_map_conditioning=False  Time None.
    """
    use_map = getattr(config, 'use_map_conditioning', True)

    gnn_trans_encoder = _GNNWrapper(TransformerPredictor()).to(device)
    condition_config = ConditionEncoderConfig(
        use_agent_xy=getattr(config, 'use_agent_xy', False),
        danger_dropout_enable=getattr(config, 'danger_dropout_enable', False),  # v10 CFG
    )
    condition_encoder = SceneConditionEncoder(condition_config).to(device)
    diffusion_config = DiffusionConfig(use_map_conditioning=use_map)
    diffusion_model = DangerSceneDiffusion(diffusion_config).to(device)
    agent_pred_head = AgentPredictionHead().to(device)
    # lane_encoder  Only map conditioning  Create on startup, avoid DDP find_unused_parameters Crash
    lane_encoder = (
        LaneEncoder(out_dim=diffusion_config.lane_encoder_out_dim).to(device)
        if use_map else None
    )
    return (gnn_trans_encoder, condition_encoder, diffusion_model,
            agent_pred_head, lane_encoder, diffusion_config)


def build_loss(config: TrainingConfig, danger_config_torch) -> 'DangerExceedLoss':
    """ Construct DangerExceedLoss( Pure DDPM  weight, and train_integrated  Unanimous).

    recon=1.0, danger=0.0( Pure DDPM, Optimise danger, Use it in reasoning. SVO  Gradients Guide),
    upper_bound=0.0, danger_margin=0.5.direction_reversal/jerk Yes DangerExceedLoss  Internal Default.
    """
    _use_kin = getattr(config, 'use_kinematic_v6_0', False)
    return DangerExceedLoss(
        recon_weight=1.0,
        danger_weight=0.0,       #  Pure DDPM: Optimise danger, Use it in reasoning. SVO  Gradients Guide
        upper_bound_weight=0.0,  # Idem, avoid. pred_danger/gt_danger The margin exploded.
        danger_margin=0.5,
        config=danger_config_torch,
        use_kinematic_v6_0=_use_kin,  # [v6.0]  Six.C
    )


def train_integrated(config: TrainingConfig):
    """ Complete training process, support single cards and torchrun  Doca. DDP."""

    # ── DDP  Initialize ──────────────────────────────────────────────
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    use_ddp = local_rank >= 0
    if use_ddp:
        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
    else:
        device = config.device
        if device == 'cuda' and not torch.cuda.is_available():
            print("Warning: CUDA Not Available, Usage CPU")
            device = 'cpu'

    rank = dist.get_rank() if use_ddp else 0
    is_main = (rank == 0)

    if is_main:
        print("=" * 60)
        print(" Start training for integration Diffusion  Dangerous scene generator")
        mode_str = f"DDP ({dist.get_world_size()} GPUs)" if use_ddp else " Single Card"
        print(f" Mode: {mode_str}  device: {device}")
        print("=" * 60)

    output_path = Path(config.output_dir)
    if is_main:
        output_path.mkdir(parents=True, exist_ok=True)
    if use_ddp:
        dist.barrier()  #  Wait. rank-0  Build Directory

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = output_path / f'train_log_{timestamp}.txt'

    # ──  Dataset (only) rank-0  Build/ Write caches, the rest of the process is waiting) ───────────
    if is_main:
        print("\n1.  Load training data...")
    if use_ddp:
        dist.barrier()  #  Ensure rank-0  Finish writing the cache first.

    dataset = IntegratedDiffusionDataset(
        config.processed_data_dir,
        config.danger_pair_dir,
        max_samples=config.max_samples,
        num_workers=8,
        use_kinematic_v6_0=getattr(config, 'use_kinematic_v6_0', False),  # [v6.0]
        exclude_truncated_agent=getattr(config, 'exclude_truncated_agent', False),  # v9
        fix_agent_alignment=getattr(config, 'fix_agent_alignment', False),  # v9
    )

    if use_ddp:
        sampler = DistributedSampler(dataset, shuffle=True)
        dataloader = DataLoader(
            dataset,
            batch_size=config.batch_size,
            sampler=sampler,
            collate_fn=collate_fn,
            num_workers=4,
            pin_memory=True,
            persistent_workers=True,
        )
    else:
        sampler = None
        dataloader = DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=4,
            pin_memory=True,
            persistent_workers=True,
        )

    if is_main:
        print(f"    Dataset Size: {len(dataset)}")
        print(f"   Batch size: {config.batch_size}  Num batches: {len(dataloader)}")

    # ──  Create Model ────────────────────────────────────────────────
    if is_main:
        print("\n2.  Create Model...")

    use_map = getattr(config, 'use_map_conditioning', True)

    (gnn_trans_encoder, condition_encoder, diffusion_model,
     agent_pred_head, lane_encoder, diffusion_config) = build_models(config, device)

    if use_ddp:
        gnn_trans_encoder        = DDP(gnn_trans_encoder,        device_ids=[local_rank], find_unused_parameters=False)
        condition_encoder        = DDP(condition_encoder,        device_ids=[local_rank], find_unused_parameters=False)
        diffusion_model.denoiser = DDP(diffusion_model.denoiser, device_ids=[local_rank], find_unused_parameters=False)
        agent_pred_head          = DDP(agent_pred_head,          device_ids=[local_rank], find_unused_parameters=False)
        if use_map:
            lane_encoder         = DDP(lane_encoder,             device_ids=[local_rank], find_unused_parameters=False)

    danger_config_torch = DangerScoreConfigTorch()
    _use_kin = getattr(config, 'use_kinematic_v6_0', False)
    loss_fn = build_loss(config, danger_config_torch)
    if _use_kin and is_main:
        print("  [v6.0  Six.C] DangerExceedLoss  Use motor science decoder mode")

    lane_params = list(lane_encoder.parameters()) if use_map else []

    if is_main:
        total_params = sum(p.numel() for p in gnn_trans_encoder.parameters()) + \
                       sum(p.numel() for p in condition_encoder.parameters()) + \
                       sum(p.numel() for p in diffusion_model.parameters()) + \
                       sum(p.numel() for p in agent_pred_head.parameters()) + \
                       sum(p.numel() for p in lane_params)
        print(f"    Total argument volume: {total_params}  Loss: pure DDPM (recon=1.0, aux=0.3, smooth+jerk Re-profiling)")
        print(f"   Map conditioning: {diffusion_config.use_map_conditioning}")

    # ──  Optimizer ──────────────────────────────────────────────────
    all_params = list(gnn_trans_encoder.parameters()) + \
                 list(condition_encoder.parameters()) + \
                 list(diffusion_model.parameters()) + \
                 list(agent_pred_head.parameters()) + \
                 lane_params
    optimizer = optim.Adam(all_params, lr=config.lr)

    # ──  Support: Extract state_dict( Strip it off. DDP It’s... module.  Prefix) ────────
    def _ckpt_dict(epoch, extra=None):
        gnn_w  = gnn_trans_encoder.module if use_ddp else gnn_trans_encoder
        cond   = condition_encoder.module  if use_ddp else condition_encoder
        aph    = agent_pred_head.module    if use_ddp else agent_pred_head
        diff_sd = diffusion_model.state_dict()
        if use_ddp:
            diff_sd = {k.replace('denoiser.module.', 'denoiser.'): v for k, v in diff_sd.items()}
        d = {
            'gnn_trans_encoder':   gnn_w.predictor.state_dict(),
            'condition_encoder':   cond.state_dict(),
            'diffusion_model':     diff_sd,
            'agent_prediction_head': aph.state_dict(),
            'optimizer': optimizer.state_dict(),
            'epoch': epoch,
        }
        if use_map:
            lane_e = lane_encoder.module if use_ddp else lane_encoder
            d['lane_encoder'] = lane_e.state_dict()
        if extra:
            d.update(extra)
        return d

    # ──  Training cycle ────────────────────────────────────────────────
    if is_main:
        print("\n3.  Start training....")
    best_loss = float('inf')
    #  Early stop state (slide window average) + patience)
    loss_history: List[float] = []
    best_window_mean = float('inf')
    epochs_no_improve = 0

    for epoch in range(1, config.epochs + 1):
        if use_ddp:
            sampler.set_epoch(epoch)  #  Every epoch  Restart shuffle

        train_info = train_epoch(
            diffusion_model, gnn_trans_encoder, condition_encoder, agent_pred_head,
            lane_encoder, loss_fn, danger_config_torch,
            dataloader, optimizer, device, epoch,
            danger_dropout=getattr(config, 'danger_dropout', 0.0),  # v10 CFG
        )

        should_stop = False
        if is_main:
            log_line = (
                f"Epoch {epoch}: total={train_info['total_loss']:.4f}, "
                f"recon={train_info['recon_loss']:.4f}, "
                f"jerk={train_info['jerk_loss']:.4f}, "
                f"dir_rev={train_info['direction_reversal_loss']:.4f}, "
                f"prox={train_info['proximity_loss']:.4f}"
            )
            print(log_line)
            with open(log_file, 'a') as f:
                f.write(log_line + '\n')

            if train_info['total_loss'] < best_loss:
                best_loss = train_info['total_loss']
                torch.save(_ckpt_dict(epoch, {'loss': best_loss}),
                           output_path / 'best_model.pt')
                print(f"    Save Best Model: loss={best_loss:.4f}")

            if epoch % config.save_every == 0:
                torch.save(_ckpt_dict(epoch),
                           output_path / f'checkpoint_epoch_{epoch}.pt')
                print(f"    Save checkpoint: epoch={epoch}")

            #  Early stop: Near window  individual epoch loss  Slide average (anti) diffusion  Single epoch Noise),
            #  Continuous patience  individual epoch  Slide average no improvement(> min_delta) Stop.best_model  Always keep the best in the whole process.
            if config.early_stop_patience and config.early_stop_patience > 0:
                loss_history.append(train_info['total_loss'])
                w = max(1, config.early_stop_window)
                if len(loss_history) >= w:
                    window_mean = sum(loss_history[-w:]) / w
                    if window_mean < best_window_mean - config.early_stop_min_delta:
                        best_window_mean = window_mean
                        epochs_no_improve = 0
                    else:
                        epochs_no_improve += 1
                    if epochs_no_improve >= config.early_stop_patience:
                        msg = (f"   [ Stop early.]  Near {w}-epoch  Slide mean continuous {epochs_no_improve} epoch No improvement"
                               f"(best_window_mean={best_window_mean:.4f})→ Yes. epoch {epoch}  Stop")
                        print(msg)
                        with open(log_file, 'a') as f:
                            f.write(msg + '\n')
                        should_stop = True

        # DDP We’re gonna stop the radio and make sure we all get there. rank  Exit together (direct when single process) break)
        if use_ddp:
            stop_t = torch.tensor([1 if should_stop else 0], device=device)
            dist.broadcast(stop_t, src=0)
            should_stop = bool(stop_t.item())
        if should_stop:
            break

    if use_ddp:
        dist.destroy_process_group()

    if is_main:
        print("\n4.  Training complete.!")
        print(f"    Best loss: {best_loss:.4f}   Model Save To: {output_path}")

    return {'best_loss': best_loss, 'output_dir': str(output_path)}


# ============================================================
#  Test Functions
# ============================================================

def test_single_sample():
    """
     Testing of individual sample processing processes
    """
    print("\n" + "=" * 60)
    print(" Test individual sample process")
    print("=" * 60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    #  Load a single sample
    processed_dir = config.PROCESSED_DATA_DIR
    danger_pair_dir = config.DANGER_PAIR_SCENARIOS_DIR

    dataset = IntegratedDiffusionDataset(processed_dir, danger_pair_dir, max_samples=2)

    if len(dataset) == 0:
        print("[ERROR] No samples loaded successfully")
        return False

    sample = dataset[0]
    print(f"\n Sample data:")
    print(f"  graph_data.x: {sample['graph_data'].x.shape}")
    print(f"  graph_data.gnn_edge_index: {sample['graph_data'].gnn_edge_index.shape}")
    print(f"  ego_history: {sample['ego_history'].shape}")
    print(f"  gt_increments: {sample['gt_increments'].shape}")
    print(f"  svo_angle: {sample['svo_angle'].shape}")
    print(f"  inherent_danger: {sample['inherent_danger']}")
    print(f"  gt_outcome_danger: {sample['gt_outcome_danger']}")

    #  Create Model
    print("\n Create Model...")
    gnn_trans_encoder = TransformerPredictor().to(device)
    condition_config = ConditionEncoderConfig()
    condition_encoder = SceneConditionEncoder(condition_config).to(device)
    diffusion_config = DiffusionConfig()
    diffusion_model = DangerSceneDiffusion(diffusion_config).to(device)

    #  Batch
    batch = collate_fn([sample])
    batched_graph = batch['batched_graph'].to(device)
    gt_increments = batch['gt_increments'].to(device)
    svo_angle = batch['svo_angle'].to(device)
    inherent_danger = batch['inherent_danger'].to(device)
    danger_target = batch['danger_target'].to(device)

    print(f"\n Batch:")
    print(f"  batched_graph.x: {batched_graph.x.shape}")
    print(f"  batched_graph.batch: {batched_graph.batch.shape if hasattr(batched_graph, 'batch') else 'None'}")

    #  Pretest transmission
    print("\n Pretest transmission...")

    with torch.no_grad():
        # 1. GNN+Transformer Encoding
        scene_feat = gnn_trans_encoder.get_encoder_features(batched_graph)
        print(f"  scene_feat: {scene_feat.shape}")

        # 2.  Conditional Encoding
        agent_history_t = batch['agent_history'].to(device)  # [1, 40, 5]
        agent_state_t = agent_history_t[:, -1, 2:5]          # [1, 3]
        condition = condition_encoder(scene_feat, svo_angle, inherent_danger, danger_target,
                                      agent_state=agent_state_t)
        print(f"  condition: {condition.shape}")

        # 3. Diffusion Forward Dissemination
        loss, info = diffusion_model(gt_increments, condition)
        print(f"  diffusion_loss: {loss.item():.4f}")

        # 4.  Generate Test
        generated = diffusion_model.generate(condition)
        print(f"  generated: {generated.shape}")

    print("\n" + "=" * 60)
    print(" Test passed.!")
    print("=" * 60)

    return True


# ============================================================
#  Main Functions
# ============================================================

def set_seed(seed: int = 42) -> None:
    """ Fixed Random Feed (Repeat). Scripts were not set seed → v8  Set (No Open) cudnn.deterministic So we don’t slow down the training.)."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def main():
    parser = argparse.ArgumentParser(description=' Training integration version Diffusion Dangerous scene generator')

    parser.add_argument('--processed_data_dir', type=str,
                        default=config.DIFFUSION_PROCESSED_DATA_DIR,
                        help='processed_data Contents')

    parser.add_argument('--danger_pair_dir', type=str,
                        default=config.NEW_DANGER_PAIR_DIR,
                        help='danger_pair Contents')

    parser.add_argument('--output_dir', type=str,
                        default=config.DIFFUSION_TRAINING_GNN_TRANS_DIR,
                        help=' Output Directory')

    parser.add_argument('--epochs', type=int, default=50,
                        help=' Training epoch Number')

    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size')

    parser.add_argument('--lr', type=float, default=1e-4,
                        help=' Learning rate')

    parser.add_argument('--device', type=str, default='cuda',
                        help=' Equipment (cuda/cpu)')

    parser.add_argument('--max_samples', type=int, default=None,
                        help=' Maximum sample (for debugging))')

    parser.add_argument('--save_every', type=int, default=10,
                        help=' Every How much epoch Save once')
    parser.add_argument('--early_stop_patience', type=int, default=0,
                        help=' Stop early. patience( Slide averages are continuously unchanged epoch  Number);<=0  Close')
    parser.add_argument('--early_stop_min_delta', type=float, default=0.0,
                        help=' Early stop minimum improvement threshold (sliding averages need to be reduced at least so much to improve)')
    parser.add_argument('--early_stop_window', type=int, default=5,
                        help=' Stop slide window size early (near) N  individual epoch loss  Take the mean of the noise resistance)')

    parser.add_argument('--test_only', action='store_true',
                        help=' Run tests only, no training')
    parser.add_argument('--use_kinematic_v6_0', action='store_true', default=False,
                        help='[v6.0]  Six.C:  Use (Δv,Δθ)  Physical training in sports, physical effectiveness by clamp  Structural assurance')
    parser.add_argument('--no_map_conditioning', action='store_true', default=False,
                        help=' Close lane map conditioning(baseline  digestion; default open')
    parser.add_argument('--exclude_truncated_agent', action='store_true', default=False,
                        help='v9:  Skip agent  Future grievances 6s( End padding)- The sample. target  Pollution')
    parser.add_argument('--fix_agent_alignment', action='store_true', default=False,
                        help='v9:  Use agent_future[0] Reconstruct agent present, Fix A1  Time Orientation bug')
    parser.add_argument('--condition_agent_xy', action='store_true', default=False,
                        help='v9  Phase 2 B1: condition  Add key agent It’s... xy  Location(agent_state 4→6 V)')

    args = parser.parse_args()

    set_seed(42)

    if args.test_only:
        #  Run test only
        success = test_single_sample()
        return

    #  Checking equipment
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("Warning: CUDA Not Available, Usage CPU")
        args.device = 'cpu'

    #  Create Profile
    # [v6.0]  Six.C:  Automodify output_dir  By distinguishing. kinematic  Results of training
    out_dir = args.output_dir
    if args.use_kinematic_v6_0 and 'v6_0_kinematic' not in out_dir:
        from pathlib import Path as _P
        out_dir = str(_P(out_dir).parent / (_P(out_dir).name + '_v6_0_kinematic'))
    if args.exclude_truncated_agent and 'excltrunc' not in out_dir:
        from pathlib import Path as _P
        out_dir = str(_P(out_dir).parent / (_P(out_dir).name + '_excltrunc'))
    if args.fix_agent_alignment and 'fixalign' not in out_dir:
        from pathlib import Path as _P
        out_dir = str(_P(out_dir).parent / (_P(out_dir).name + '_fixalign'))
    if args.condition_agent_xy and 'agentxy' not in out_dir:
        from pathlib import Path as _P
        out_dir = str(_P(out_dir).parent / (_P(out_dir).name + '_agentxy'))
    train_config = TrainingConfig(
        processed_data_dir=args.processed_data_dir,
        danger_pair_dir=args.danger_pair_dir,
        output_dir=out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        max_samples=args.max_samples,
        save_every=args.save_every,
        early_stop_patience=args.early_stop_patience,
        early_stop_min_delta=args.early_stop_min_delta,
        early_stop_window=args.early_stop_window,
        use_kinematic_v6_0=args.use_kinematic_v6_0,  # [v6.0]
        use_map_conditioning=not args.no_map_conditioning,
        exclude_truncated_agent=args.exclude_truncated_agent,  # v9
        fix_agent_alignment=args.fix_agent_alignment,  # v9
        use_agent_xy=args.condition_agent_xy,  # v9  Phase 2 B1
    )

    #  Start training.
    result = train_integrated(train_config)

    print("\n Results of training:")
    print(f"   Best loss: {result['best_loss']:.4f}")
    print(f"   Output Directory: {result['output_dir']}")


if __name__ == "__main__":
    main()
