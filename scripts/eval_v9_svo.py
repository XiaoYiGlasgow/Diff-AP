#!/usr/bin/env python3
"""
v9  Assess script: No guide SDEdit  Baseline vs SVO  Guided comparison (based on v5.0  Evaluator, fit. v9  Data fixation)

v9  Experiment Lines = A1/A2  Data bug  Rehabilitation(loader  Patch):
  - --fix_agent_alignment: Use agent_future[0] Reconstruct agent present, Fix A1  Time Orientation bug
  - --exclude_truncated_agent: Skip agent  Future Cut(padding) Samples, repairs. A2
   These two were assessed. flag It has to be consistent with training, otherwise training/ Assessments of inconsistent calibres, distorted results.

 Path:danger pair  Two directories with scene characteristics, and they’re being passed on. --danger_pair_dir with --processed_data_dir.

 Example usage(v9  Phase 1 speed):
  python scripts/eval_v9_svo.py \
    --checkpoint checkpoints/best_model.pt \
    --danger_pair_dir data/danger_pairs_speed_full \
    --processed_data_dir data/processed_features_speed_full \
    --dataset_type speed --fix_agent_alignment --exclude_truncated_agent \
    --mode both --max_samples 100 --output_dir eval_results/v9_stage1/speed
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# ──  Path Settings ───────────────────────────────────────────────────────────────
GNN_TRANS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GNN_TRANS_DIR))
sys.path.insert(0, str(GNN_TRANS_DIR / 'models'))
sys.path.insert(0, str(GNN_TRANS_DIR / 'utils'))
sys.path.insert(0, str(GNN_TRANS_DIR / 'src'))

from danger_diffusion import DangerSceneDiffusion, DiffusionConfig, LaneEncoder
from scene_condition_encoder import SceneConditionEncoder, ConditionEncoderConfig, AgentPredictionHead
from danger_score import DangerScoreConfig, compute_danger_score, compute_pair_svo

# Reuse training script data sets and tools
sys.path.insert(0, str(GNN_TRANS_DIR))
from train_diffusion_gnn_trans import (
    _GNNWrapper,
    _load_single_sample,
    collate_fn,
)
from transformer_predictor import TransformerPredictor
from svo_torch import SvoTorchConfig


class SimpleEvalDataset(torch.utils.data.Dataset):
    """ Order Load danger_pair  Sample, bypass. ProcessPoolExecutor fork  Deadlock.."""

    def __init__(self, processed_data_dir: str, danger_pair_dir: str,
                 max_samples: Optional[int] = None,
                 exclude_truncated: bool = False,
                 fix_agent_alignment: bool = False):
        pair_files = sorted(Path(danger_pair_dir).glob('*.pkl'))
        if max_samples:
            pair_files = pair_files[:max_samples]

        self.data_list = []
        for f in tqdm(pair_files, desc='Loading data'):
            #  Consistent with training: must be synchronized exclude/fix_align( Fix A1/A2), Otherwise, train./ Unsatisfactory distribution of assessments
            result = _load_single_sample(
                (str(f), processed_data_dir, exclude_truncated, fix_agent_alignment))
            if result is not None:
                self.data_list.append(result)
        print(f'[SimpleEvalDataset] loaded {len(self.data_list)} of {len(pair_files)} scenes'
              f'  (exclude_truncated={exclude_truncated}, fix_agent_alignment={fix_agent_alignment})')

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        data = self.data_list[idx]
        return {
            'graph_data':       data['graph_data'],
            'ego_history':      torch.tensor(data['ego_history'],      dtype=torch.float32),
            'agent_history':    torch.tensor(data['agent_history'],    dtype=torch.float32),
            'ego_future_gt':    torch.tensor(data['ego_future_gt'],    dtype=torch.float32),
            'agent_future_gt':  torch.tensor(data['agent_future_gt'],  dtype=torch.float32),
            'gt_increments':    torch.tensor(data['gt_increments'],    dtype=torch.float32),
            'joint_increments': torch.tensor(data['joint_increments'], dtype=torch.float32),
            'ego_last_pos':     torch.tensor(data['ego_last_pos'],     dtype=torch.float32),
            'ego_last_heading': torch.tensor(data['ego_last_heading'], dtype=torch.float32),
            'ego_last_vx':      torch.tensor(data['ego_last_vx'],      dtype=torch.float32),
            'ego_last_vy':      torch.tensor(data['ego_last_vy'],      dtype=torch.float32),
            'svo_angle':        torch.tensor([data['svo_angle']],      dtype=torch.float32),
            'inherent_danger':  torch.tensor([data['inherent_danger']], dtype=torch.float32),
            'gt_outcome_danger':torch.tensor([data['gt_outcome_danger']], dtype=torch.float32),
            'danger_target':    torch.tensor([data['danger_target']],  dtype=torch.float32),
            'lane_polylines':   torch.tensor(data['lane_polylines'],   dtype=torch.float32),
            'scenario_name':    data['scenario_name'],
            'key_agent_id':     data['key_agent_id'],
        }


# ──  Constant ──────────────────────────────────────────────────────────────────
DT = 0.1   #  Length of time (seconds))


# ──  Tools Functions ───────────────────────────────────────────────────────────────

def increments_to_5col(
    dxdy: np.ndarray,        # (T, 2) Incremental
    last_pos: np.ndarray,    # (2,)  Last historical location
) -> np.ndarray:
    """ Will (dx, dy) Incremental sequence restored to (x, y, heading, vx, vy)  Five-bar format."""
    T = dxdy.shape[0]
    pos = last_pos[None, :] + np.cumsum(dxdy, axis=0)   # (T, 2)

    vx = dxdy[:, 0] / DT
    vy = dxdy[:, 1] / DT
    heading = np.arctan2(dxdy[:, 1], dxdy[:, 0] + 1e-8)

    out = np.zeros((T, 5), dtype=np.float32)
    out[:, 0] = pos[:, 0]
    out[:, 1] = pos[:, 1]
    out[:, 2] = heading
    out[:, 3] = vx
    out[:, 4] = vy
    return out


# ── offroad  Caliber (unified))────────────────────────────────────────────────────
#  Two simultaneous thresholds, avoid「 Indicators vs  Constraints」Consistency of calibres offroad%  Overrated:
#   OFFROAD_LANE_HW : in-lane  Strict calibre (half wide per car lane), diagnosis「Do you want to stay in this lane?」.
#   OFFROAD_ROAD_HW : on-road Easier caliber,= guidance L_lane  Binding road_half_width,
#                      Diagnosis「Whether within the bound road」(with build_benchmark  Same caliber).
#  Assessment Default in-lane Threshold;on-road  Additional threshold reported, name distinction, conclusion quoted on-road.
OFFROAD_LANE_HW: float = 1.75   # in-lane( Strict)
OFFROAD_ROAD_HW: float = 3.0    # on-road（= danger_diffusion config.road_half_width）


def _lane_metrics(
    ego_xy: np.ndarray,        # (T, 2) ego absolute positions
    lane_segs: np.ndarray,     # (K, 4) [x0,y0,x1,y1], zero-padding rows allowed
    half_width: float = OFFROAD_LANE_HW,
) -> tuple:
    """ Trafficway deviation indicator: return (mean_deviation_m, offroad_fraction).

     Requesting projection distance for each track point to the nearest lane segment,relu(dist - half_width) For Deviation;
    offroad_fraction = It’s all over the driveway. half_width A point outside. The variant depends on min-over-segs
    You can’t get a car. (nan, nan).

    half_width  See OFFROAD_LANE_HW / OFFROAD_ROAD_HW; Two caliber in. eval_single  Report.
    """
    valid = np.abs(lane_segs).sum(axis=-1) > 0           # (K,)
    segs = lane_segs[valid]
    if len(segs) == 0 or len(ego_xy) == 0:
        return float('nan'), float('nan')

    p  = ego_xy[:, None, :]                               # (T, 1, 2)
    a  = segs[None, :, :2]                                # (1, K, 2)
    b  = segs[None, :, 2:]                                # (1, K, 2)
    ab = b - a                                            # (1, K, 2)
    ap = p - a                                            # (T, K, 2)
    denom = (ab * ab).sum(-1).clip(min=1e-8)             # (1, K)
    t = (ap * ab).sum(-1) / denom                         # (T, K)
    t = np.clip(t, 0.0, 1.0)
    proj = a + t[..., None] * ab                          # (T, K, 2)
    dist = np.linalg.norm(p - proj, axis=-1)             # (T, K)
    min_dist = dist.min(axis=1)                           # (T,)
    deviation = np.maximum(min_dist - half_width, 0.0)
    return float(deviation.mean()), float((min_dist > half_width).mean())


def eval_single(
    ego_history_np: np.ndarray,     # (40, 5)
    agent_history_np: np.ndarray,   # (40, 5)
    gen_dxdy: np.ndarray,           # (T, 2) ego  Generate an incremental amount
    agent_future_np: np.ndarray,    # (60, 5) agent GT  Future (fixed))
    danger_cfg: DangerScoreConfig,
    lane_segs: Optional[np.ndarray] = None,   # (K, 4)  Traffic lane segment for driveway deviation indicators
    gen_agent_dxdy: Optional[np.ndarray] = None,  # (T, 2) agent  generating increments;no None  Time danger/SVO  Generate with agent
) -> Dict:
    """ Evaluation of individual trajectory calculation indicators.

    gen_agent_dxdy Not None , with generated agent  Tracks (not) GT agent)Yeah. danger/SVO,
    To Test「ego+agent  Both sides are more selfish. → The scene is more dangerous.」.agent present  Remove agent_history[-1]
    (fix_align  After future[0], Training joint_increments agent  Half-caliber).
    """
    ego_last_pos = ego_history_np[-1, :2]
    ego_future = increments_to_5col(gen_dxdy, ego_last_pos)   # (60, 5)

    if gen_agent_dxdy is not None:
        agent_future_eval = increments_to_5col(gen_agent_dxdy, agent_history_np[-1, :2])  # (60, 5)
    else:
        agent_future_eval = agent_future_np

    result = compute_danger_score(
        ego_history_np, ego_future,
        agent_history_np, agent_future_eval,
        danger_cfg,
    )
    svo = compute_pair_svo(
        ego_history_np, ego_future,
        agent_history_np, agent_future_eval,
        danger_cfg,
    )

    rec = {
        'outcome_danger': result['outcome_danger']['total_score'],
        'has_collision':  result['collision_info']['has_collision'],
        'min_distance':   result['collision_info']['min_distance'],
        'ego_svo_deg':    svo['ego_svo_angle_deg'],
        'agent_svo_deg':  svo['agent_svo_angle_deg'],
    }
    if lane_segs is not None:
        lane_dev, offroad = _lane_metrics(ego_future[:, :2], lane_segs, OFFROAD_LANE_HW)
        _, offroad_road   = _lane_metrics(ego_future[:, :2], lane_segs, OFFROAD_ROAD_HW)
        rec['lane_dev']          = lane_dev
        rec['offroad_frac']      = offroad        # in-lane 1.75m( Strict)
        rec['offroad_frac_road'] = offroad_road   # on-road 3.0m(= Constraint calibration)
    if gen_agent_dxdy is not None:
        #  Generate agent  First Frame Incremental Parameter (Instant Check))+  Generate agent Is it on the road?)
        rec['agent_inc0_norm'] = float(np.linalg.norm(gen_agent_dxdy[0]))
        if lane_segs is not None:
            _, agent_offroad      = _lane_metrics(agent_future_eval[:, :2], lane_segs, OFFROAD_LANE_HW)
            _, agent_offroad_road = _lane_metrics(agent_future_eval[:, :2], lane_segs, OFFROAD_ROAD_HW)
            rec['agent_offroad_frac']      = agent_offroad
            rec['agent_offroad_frac_road'] = agent_offroad_road
    return rec


# ──  Model Load ───────────────────────────────────────────────────────────────

def load_models(checkpoint_path: str, device: torch.device, use_agent_xy: bool = False):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    gnn_trans = _GNNWrapper(TransformerPredictor()).to(device)
    gnn_trans.predictor.load_state_dict(ckpt['gnn_trans_encoder'])
    gnn_trans.eval()

    # B1: use_agent_xy It has to be in line with the training.(agent_state 4 vs 6 V) or else condition_encoder Weight shape does not match
    condition_encoder = SceneConditionEncoder(
        ConditionEncoderConfig(use_agent_xy=use_agent_xy)).to(device)
    condition_encoder.load_state_dict(ckpt['condition_encoder'])
    condition_encoder.eval()

    diffusion_model = DangerSceneDiffusion(DiffusionConfig()).to(device)
    diffusion_model.load_state_dict(ckpt['diffusion_model'])
    diffusion_model.eval()

    agent_pred_head = AgentPredictionHead().to(device)
    agent_pred_head.load_state_dict(ckpt['agent_prediction_head'])
    agent_pred_head.eval()

    # map-conditioned checkpoint  Ham lane_encoder;no-map checkpoint No, I don’t..
    #  Must Load and build_condition I’m in, or else I’m out. map prior ♪ And the driveway knowledge ♪ eval  Time lost..
    lane_encoder = None
    if 'lane_encoder' in ckpt:
        lane_encoder = LaneEncoder(out_dim=DiffusionConfig().lane_encoder_out_dim).to(device)
        lane_encoder.load_state_dict(ckpt['lane_encoder'])
        lane_encoder.eval()
        print('[load_models] map-conditioned checkpoint, lane_encoder loaded')
    else:
        print('[load_models] checkpoint without a lane_encoder')

    return gnn_trans, condition_encoder, diffusion_model, agent_pred_head, lane_encoder


# ──  Conditional vector construction (matching with training scripts)) ────────────────────────────────────────

@torch.no_grad()
def build_condition(
    batch: Dict,
    gnn_trans: nn.Module,
    condition_encoder: nn.Module,
    device: torch.device,
    lane_encoder: Optional[nn.Module] = None,
    use_agent_xy: bool = False,
) -> torch.Tensor:
    batched_graph   = batch['batched_graph'].to(device)
    svo_angle       = batch['svo_angle'].to(device)
    inherent_danger = batch['inherent_danger'].to(device)
    gt_outcome      = batch['gt_outcome_danger'].to(device)
    agent_history   = batch['agent_history'].to(device)
    # B1: use_agent_xy=True  Pass [x,y,heading,vx,vy](0:5), Otherwise, it’s just... [heading,vx,vy](2:5)
    agent_state     = agent_history[:, -1, 0:5] if use_agent_xy else agent_history[:, -1, 2:5]

    scene_feat, _ = gnn_trans(batched_graph)
    condition = condition_encoder(
        scene_feat, svo_angle, inherent_danger, gt_outcome,
        agent_state=agent_state,
    )
    # map-conditioned: Integration with training lane  Characteristics(condition + lane_encoder(lane_polylines))
    if lane_encoder is not None:
        lane_polylines = batch['lane_polylines'].to(device)
        condition = condition + lane_encoder(lane_polylines)
    return condition


# ──  Main assessment cycle ─────────────────────────────────────────────────────────────

def run_eval(
    dataloader: DataLoader,
    gnn_trans: nn.Module,
    condition_encoder: nn.Module,
    diffusion_model: DangerSceneDiffusion,
    agent_pred_head: nn.Module,
    danger_cfg: DangerScoreConfig,
    device: torch.device,
    lane_encoder: Optional[nn.Module] = None,
    use_agent_xy: bool = False,
    k: int = 50,
    mode: str = 'both',          # 'baseline' | 'guided' | 'both'
    svo_scale: float = 1.0,
    svo_target_deg: float = -45.0,
    max_samples: Optional[int] = None,
    danger_on_gen_agent: bool = False,  # True: danger/SVO  Generate with agent(gen[:,120:])Not GT agent
    # [Phase2] agent  Binding (only) full  Block: Put agent ♪ On the road ♪/ Sports is real. Check it out. agent  Can you be led to danger?
    lane_constrain_agent: bool = False,
    kin_constrain_agent: bool = False,
    lane_weight: float = 1.0,
    # [v6.0] guidance params
    use_relative_target: bool = True,
    relative_delta_deg: float = 15.0,
    lambda_kinematic: float = 0.3,
    time_varying_scale: bool = True,
    grad_clip_norm: float = 1.0,
    use_lowpass: bool = True,
    lowpass_cutoff_ratio: float = 0.3,
    use_bezier: bool = False,
    bezier_n_ctrl: int = 10,
) -> Dict:
    """
    Returns dict with keys 'baseline' and/or 'guided', each containing lists of per-sample metrics.
    Also returns 'gt' metrics for reference.
    """
    svo_cfg = SvoTorchConfig()

    records_gt       = []
    records_baseline = []
    records_guided   = []
    records_full     = []

    run_baseline = mode in ('baseline', 'both', 'full', 'all')
    run_guided   = mode in ('guided', 'both', 'all')
    run_full     = mode in ('full', 'all')

    total = 0
    for batch in tqdm(dataloader, desc=f'Evaluating ({mode})'):
        if max_samples and total >= max_samples:
            break

        B = batch['ego_history'].shape[0]

        # ──  Condition vector ───────────────────────────────────────────────────────
        condition = build_condition(batch, gnn_trans, condition_encoder, device,
                                     use_agent_xy=use_agent_xy,
                                     lane_encoder=lane_encoder)

        # ──  Baseline trajectory x_0(GT joint increments) ───────────────────────────
        x0 = batch['joint_increments'].to(device)   # (B, 240)

        ego_history_b   = batch['ego_history']    # (B, 40, 5)  numpy after collate
        agent_history_b = batch['agent_history']  # (B, 40, 5)
        agent_future_b  = batch['agent_future_gt']  # (B, 60, 5)
        ego_last_pos_b  = batch['ego_last_pos']     # (B, 2)
        lane_b          = batch['lane_polylines'].numpy()  # (B, L, 4)

        # GT danger( Reference value at each extrapolation)
        gt_dxdy_b = batch['gt_increments'].numpy()  # (B, 120) flat → reshape to (B, 60, 2)
        gt_dxdy_b = gt_dxdy_b.reshape(B, 60, 2)

        for i in range(B):
            egoH  = ego_history_b[i].numpy()    # (40, 5)
            agH   = agent_history_b[i].numpy()  # (40, 5)
            agF   = agent_future_b[i].numpy()   # (60, 5)

            # GT  Evaluation
            gt_dxdy = gt_dxdy_b[i]              # (60, 2)
            gt_m = eval_single(egoH, agH, gt_dxdy, agF, danger_cfg, lane_segs=lane_b[i])
            records_gt.append(gt_m)

        # ── No Guide SDEdit  Baseline ─────────────────────────────────────────────
        if run_baseline:
            with torch.no_grad():
                gen_baseline = diffusion_model.sdedit_generate_dx_dy(
                    x0, condition, k=k
                )   # (B, 240)
            gen_ego_baseline = gen_baseline[:, :120].reshape(B, 60, 2).cpu().numpy()
            gen_agent_baseline = gen_baseline[:, 120:].reshape(B, 60, 2).cpu().numpy()

            for i in range(B):
                egoH = ego_history_b[i].numpy()
                agH  = agent_history_b[i].numpy()
                agF  = agent_future_b[i].numpy()
                m = eval_single(egoH, agH, gen_ego_baseline[i], agF, danger_cfg,
                                lane_segs=lane_b[i],
                                gen_agent_dxdy=gen_agent_baseline[i] if danger_on_gen_agent else None)
                records_baseline.append(m)

        # ── SVO  Guide(v6.0, ego-only) ─────────────────────────────────────
        if run_guided:
            ego_hist_t   = batch['ego_history'].to(device)    # (B, 40, 5)
            agent_hist_t = batch['agent_history'].to(device)  # (B, 40, 5)

            gen_guided = diffusion_model.sdedit_with_svo_guidance_v6_0(
                x0, condition,
                ego_history=ego_hist_t,
                agent_history=agent_hist_t,
                k=k,
                svo_target_deg=svo_target_deg,
                svo_guidance_scale=svo_scale,
                svo_config=svo_cfg,
                use_relative_target=use_relative_target,
                relative_delta_deg=relative_delta_deg,
                lambda_kinematic=lambda_kinematic,
                time_varying_scale=time_varying_scale,
                grad_clip_norm=grad_clip_norm,
                use_lowpass=use_lowpass,
                lowpass_cutoff_ratio=lowpass_cutoff_ratio,
                use_bezier=use_bezier,
                bezier_n_ctrl=bezier_n_ctrl,
            )   # (B, 240)
            gen_ego_guided = gen_guided[:, :120].reshape(B, 60, 2).detach().cpu().numpy()
            gen_agent_guided = gen_guided[:, 120:].reshape(B, 60, 2).detach().cpu().numpy()

            for i in range(B):
                egoH = ego_history_b[i].numpy()
                agH  = agent_history_b[i].numpy()
                agF  = agent_future_b[i].numpy()
                m = eval_single(egoH, agH, gen_ego_guided[i], agF, danger_cfg,
                                lane_segs=lane_b[i],
                                gen_agent_dxdy=gen_agent_guided[i] if danger_on_gen_agent else None)
                records_guided.append(m)

        # ── Phase2  Three complete guides.(symmetric SVO + soft-min prox + L_lane) ──
        if run_full:
            ego_hist_t   = batch['ego_history'].to(device)
            agent_hist_t = batch['agent_history'].to(device)
            lane_t       = batch['lane_polylines'].to(device)

            gen_full = diffusion_model.sdedit_with_full_guidance_phase2(
                x0, condition,
                ego_history=ego_hist_t,
                agent_history=agent_hist_t,
                lane_polylines=lane_t,
                k=k,
                svo_target_deg=svo_target_deg,
                svo_guidance_scale=svo_scale,
                svo_config=svo_cfg,
                use_relative_target=use_relative_target,
                relative_delta_deg=relative_delta_deg,
                lambda_kinematic=lambda_kinematic,
                lane_weight=lane_weight,
                lane_constrain_agent=lane_constrain_agent,
                kin_constrain_agent=kin_constrain_agent,
                time_varying_scale=time_varying_scale,
                grad_clip_norm=grad_clip_norm,
                use_lowpass=use_lowpass,
                lowpass_cutoff_ratio=lowpass_cutoff_ratio,
                use_bezier=use_bezier,
                bezier_n_ctrl=bezier_n_ctrl,
            )   # (B, 240)
            gen_ego_full = gen_full[:, :120].reshape(B, 60, 2).detach().cpu().numpy()
            gen_agent_full = gen_full[:, 120:].reshape(B, 60, 2).detach().cpu().numpy()

            for i in range(B):
                egoH = ego_history_b[i].numpy()
                agH  = agent_history_b[i].numpy()
                agF  = agent_future_b[i].numpy()
                m = eval_single(egoH, agH, gen_ego_full[i], agF, danger_cfg,
                                lane_segs=lane_b[i],
                                gen_agent_dxdy=gen_agent_full[i] if danger_on_gen_agent else None)
                records_full.append(m)

        total += B

    return {
        'gt':       records_gt,
        'baseline': records_baseline,
        'guided':   records_guided,
        'full':     records_full,
    }


# ──  Summary statistics ───────────────────────────────────────────────────────────────

def summarize(records_gt: List[Dict], records_gen: List[Dict], label: str) -> Dict:
    n = len(records_gen)
    if n == 0:
        return {}

    gt_dangers  = np.array([r['outcome_danger'] for r in records_gt])
    gen_dangers = np.array([r['outcome_danger'] for r in records_gen])
    collisions  = np.array([r['has_collision']  for r in records_gen], dtype=float)
    min_dists   = np.array([r['min_distance']   for r in records_gen])
    gen_svos    = np.array([r['ego_svo_deg']    for r in records_gen])
    gt_svos     = np.array([r['ego_svo_deg']    for r in records_gt])

    delta_danger = gen_dangers - gt_dangers
    success      = (gen_dangers > gt_dangers).astype(float)

    summary = {
        'label':          label,
        'n_samples':      n,
        #  Key indicators
        'success_rate':   float(success.mean()),
        'delta_danger':   float(delta_danger.mean()),
        'mean_gen_danger': float(gen_dangers.mean()),
        'mean_gt_danger':  float(gt_dangers.mean()),
        # SVO
        'mean_gen_svo':   float(gen_svos.mean()),
        'mean_gt_svo':    float(gt_svos.mean()),
        'delta_svo_vs_gt': float((gt_svos - gen_svos).mean()),   #  Positive value [p] =  More competition.
        #  Observations
        'collision_rate': float(collisions.mean()),
        'mean_min_dist':  float(min_dists.mean()),
    }
    #  Traffic path deviation (if) records  Ham lane  Indicators)
    if records_gen and 'lane_dev' in records_gen[0]:
        lane_devs = np.array([r['lane_dev']     for r in records_gen], dtype=float)
        offroads  = np.array([r['offroad_frac'] for r in records_gen], dtype=float)
        summary['mean_lane_dev']     = float(np.nanmean(lane_devs))
        summary['mean_offroad_frac'] = float(np.nanmean(offroads))   # in-lane 1.75m
        if 'offroad_frac_road' in records_gen[0]:
            summary['mean_offroad_frac_road'] = float(np.nanmean(
                [r['offroad_frac_road'] for r in records_gen]))      # on-road 3.0m
    # agent  Dimensions:agent_svo  There’s always.;inc0/offroad  Only gen-agent - We have a caliber.
    if records_gen and 'agent_svo_deg' in records_gen[0]:
        gen_asvo = np.array([r['agent_svo_deg'] for r in records_gen], dtype=float)
        summary['mean_gen_agent_svo'] = float(gen_asvo.mean())
        if records_gt and 'agent_svo_deg' in records_gt[0]:
            gt_asvo = np.array([r['agent_svo_deg'] for r in records_gt], dtype=float)
            summary['mean_gt_agent_svo']    = float(gt_asvo.mean())
            summary['delta_agent_svo_vs_gt'] = float((gt_asvo - gen_asvo).mean())  #  Positive value [p]= More competition.
    if records_gen and 'agent_inc0_norm' in records_gen[0]:
        summary['mean_agent_inc0'] = float(np.mean([r['agent_inc0_norm'] for r in records_gen]))
    if records_gen and 'agent_offroad_frac' in records_gen[0]:
        summary['mean_agent_offroad_frac'] = float(
            np.nanmean([r['agent_offroad_frac'] for r in records_gen]))   # in-lane 1.75m
        if 'agent_offroad_frac_road' in records_gen[0]:
            summary['mean_agent_offroad_frac_road'] = float(np.nanmean(
                [r['agent_offroad_frac_road'] for r in records_gen]))     # on-road 3.0m
    return summary


def compare_baseline_vs_guided(
    records_baseline: List[Dict],
    records_guided: List[Dict],
) -> Dict:
    if not records_baseline or not records_guided:
        return {}
    n = min(len(records_baseline), len(records_guided))
    baseline_svos = np.array([r['ego_svo_deg']    for r in records_baseline[:n]])
    guided_svos   = np.array([r['ego_svo_deg']    for r in records_guided[:n]])
    baseline_d    = np.array([r['outcome_danger'] for r in records_baseline[:n]])
    guided_d      = np.array([r['outcome_danger'] for r in records_guided[:n]])

    out = {
        'delta_svo':    float((baseline_svos - guided_svos).mean()),   #  Positive value [p] = guidance ♪ ♪ And I’m gonna ♪ ego SVO  Smaller
        'delta_danger': float((guided_d - baseline_d).mean()),         #  Positive value [p] = guidance  Make the scene more dangerous.
        'n_samples':    n,
    }
    if 'agent_svo_deg' in records_baseline[0] and 'agent_svo_deg' in records_guided[0]:
        b_asvo = np.array([r['agent_svo_deg'] for r in records_baseline[:n]])
        g_asvo = np.array([r['agent_svo_deg'] for r in records_guided[:n]])
        out['delta_agent_svo'] = float((b_asvo - g_asvo).mean())       #  Positive value [p] = guidance ♪ ♪ And I’m gonna ♪ agent SVO  Smaller
    return out


# ──  Print Summary ───────────────────────────────────────────────────────────────

def print_summary(s: Dict):
    print(f"\n{'='*55}")
    print(f"  {s['label']}  (n={s['n_samples']})")
    print(f"{'='*55}")
    print(f"  success_rate    : {s['success_rate']*100:.1f}%  (gen > gt danger)")
    print(f"  Δdanger         : {s['delta_danger']:+.4f}  "
          f"(gen={s['mean_gen_danger']:.4f}, gt={s['mean_gt_danger']:.4f})")
    print(f"  gen SVO         : {s['mean_gen_svo']:.1f}°   "
          f"gt SVO: {s['mean_gt_svo']:.1f}°   "
          f"ΔSVO(vs gt): {s['delta_svo_vs_gt']:+.1f}°")
    print(f"  collision_rate  : {s['collision_rate']*100:.1f}%  [obs only]")
    print(f"  min_distance    : {s['mean_min_dist']:.2f} m  [obs only]")
    if 'mean_lane_dev' in s:
        _o = f"  lane_deviation  : {s['mean_lane_dev']:.3f} m   offroad: {s['mean_offroad_frac']*100:.1f}% @1.75m(in-lane)"
        if 'mean_offroad_frac_road' in s:
            _o += f" / {s['mean_offroad_frac_road']*100:.1f}% @3.0m(on-road=Constraint calibration)"
        print(_o)
    if 'mean_gen_agent_svo' in s:
        _a = f"  agent SVO       : {s['mean_gen_agent_svo']:.1f}°"
        if 'delta_agent_svo_vs_gt' in s:
            _a += f"   ΔagentSVO(vs gt): {s['delta_agent_svo_vs_gt']:+.1f}°"
        print(_a)
    if 'mean_agent_inc0' in s:
        print(f"  agent |inc0|    : {s['mean_agent_inc0']:.3f} m  [ Swing Check, gen-agent]")
    if 'mean_agent_offroad_frac' in s:
        _ao = f"  agent offroad   : {s['mean_agent_offroad_frac']*100:.1f}% @1.75m(in-lane)"
        if 'mean_agent_offroad_frac_road' in s:
            _ao += f" / {s['mean_agent_offroad_frac_road']*100:.1f}% @3.0m(on-road=Constraint calibration)"
        _ao += "  [gen-agent]"
        print(_ao)


def print_comparison(c: Dict):
    if not c:
        return
    print(f"\n{'─'*55}")
    print(f"  Baseline vs Guided  Comparison (n={c['n_samples']})")
    print(f"{'─'*55}")
    print(f"  ΔSVO (baseline−guided) : {c['delta_svo']:+.2f}°  "
          f"({'guidance ♪ ♪ And I’m gonna ♪ ego  More competition. ✓' if c['delta_svo'] > 0 else 'guidance  Unencumbered ego  More competition.'})")
    print(f"  Δdanger (guided−baseline): {c['delta_danger']:+.4f}  "
          f"({'guidance  Raise risk ✓' if c['delta_danger'] > 0 else 'guidance No hazard increase'})")


def print_comparison_full(c: Dict):
    """Phase2 baseline vs full-guidance  Directional Check Print."""
    if not c:
        return
    print(f"\n{'─'*55}")
    print(f"  Baseline vs Phase2-full  Comparison (n={c['n_samples']})")
    print(f"{'─'*55}")
    print(f"  ΔSVO (baseline−full)     : {c['delta_svo']:+.2f}°  "
          f"({'full ♪ ♪ And I’m gonna ♪ ego  More competition. ✓' if c['delta_svo'] > 0 else 'full  Unencumbered ego  More competition.'})")
    if 'delta_agent_svo' in c:
        print(f"  Δagent SVO (base−full)   : {c['delta_agent_svo']:+.2f}°  "
              f"({'full ♪ ♪ And I’m gonna ♪ agent  More competition. ✓' if c['delta_agent_svo'] > 0 else 'full  Unencumbered agent  More competition.'})")
    print(f"  Δdanger (full−baseline)  : {c['delta_danger']:+.4f}  "
          f"({'full  Raise risk ✓' if c['delta_danger'] > 0 else 'full No hazard increase'})")
    if 'delta_lane_dev' in c:
        print(f"  Δlane_dev (base−full)    : {c['delta_lane_dev']:+.3f} m  "
              f"({'L_lane  Make the tracks more raily. ✓' if c['delta_lane_dev'] > 0 else 'L_lane No reduction deviation'})")
        print(f"  Δoffroad (base−full)     : {c['delta_offroad_frac']*100:+.1f}%  "
              f"({'L_lane  Reduction of crossing points ✓' if c['delta_offroad_frac'] > 0 else 'L_lane Not reduced across borders'})")


# ──  Main Functions ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint',       required=True)
    parser.add_argument('--danger_pair_dir',  required=True)
    parser.add_argument('--processed_data_dir', default=None,
                        help=' Default with danger_pair_dir  Same class. processed_data  Contents')
    parser.add_argument('--dataset_type',     required=True, choices=['speed', 'intersection'])
    #  Matching training caliber (ret.) A1/A2):The evaluation must be the same as the training. flag, Otherwise, the distribution is not consistent.
    parser.add_argument('--exclude_truncated_agent', action='store_true', default=False,
                        help=' Skip agent  Future grievances 6s( End padding)The sample.(A2)')
    parser.add_argument('--fix_agent_alignment', action='store_true', default=False,
                        help=' Use agent_future[0] Reconstruct agent present, Fix A1  Time Orientation bug')
    parser.add_argument('--condition_agent_xy', action='store_true', default=False,
                        help='v9  Phase 2 B1: condition  Add agent xy(It is necessary to be consistent with training, otherwise the weight shape does not match)')
    parser.add_argument('--mode',             default='both',
                        choices=['baseline', 'guided', 'both', 'full', 'all'],
                        help="full=baseline+Phase2 Three leads.;all=baseline+v6.0+Phase2")
    parser.add_argument('--k',                type=int,   default=50)
    parser.add_argument('--svo_scale',        type=float, default=1.0)
    parser.add_argument('--svo_target_deg',   type=float, default=-45.0)
    parser.add_argument('--batch_size',       type=int,   default=4)
    parser.add_argument('--max_samples',      type=int,   default=None)
    parser.add_argument('--output_dir',       default=None)
    parser.add_argument('--danger_on_gen_agent', action='store_true', default=False,
                        help='danger/SVO  With Generated agent  Trajectory(gen[:,120:])Not GT agent,'
                             ' Test ego+agent  Both sides are more selfish.→It’s even more dangerous.')
    # [Phase2] agent  Binding (only) full):- Put it on. agent ♪ On the road ♪/ Sports is real. Check it out. agent  Can you be led to danger?
    parser.add_argument('--lane_constrain_agent', action='store_true', default=False,
                        help='L_lane Concurrent binding agent  On the road. ego)')
    parser.add_argument('--kin_constrain_agent', action='store_true', default=False,
                        help=' Physical authenticity is also bound by it. agent( Default just ego)')
    parser.add_argument('--lane_weight',      type=float, default=1.0,
                        help='[Phase2] L_lane Weights (default) 1.0;build_benchmark  Use real operations. 10)')
    parser.add_argument('--device',           default='cuda')
    # [v6.0] guidance params
    parser.add_argument('--use_relative_target',  type=int,   default=1,
                        help='[v6.0] 1= Relative target baseline−delta( Default),0= Absolutely. svo_target_deg')
    parser.add_argument('--relative_delta_deg',   type=float, default=15.0,
                        help='[v6.0] - Yes. baseline SVO  Low How Low (Default) 15.0)')
    parser.add_argument('--lambda_kinematic',     type=float, default=0.3,
                        help='[v6.0] kinematic realism loss Weights (default) 0.3)')
    parser.add_argument('--time_varying_scale',   type=int,   default=1,
                        help='[v6.0] 1= Time change scale (t+1)/k,0= Fixed scale')
    parser.add_argument('--grad_clip_norm',       type=float, default=1.0,
                        help='[v6.0]  Every step guidance L2  Magnitude Upper limit (default) 1.0)')
    parser.add_argument('--use_lowpass',          type=int,   default=1,
                        help='[v6.0] 1=FFT  Low-intensity filter (six)A),0=No filter')
    parser.add_argument('--lowpass_cutoff_ratio', type=float, default=0.3,
                        help='[v6.0]  Low pass cut-off ratio (default) 0.3)')
    parser.add_argument('--use_bezier',           type=int,   default=0,
                        help='[v6.0] 1=Bezier  Control Point Smooth (VI)B),0=Do not do')
    parser.add_argument('--bezier_n_ctrl',        type=int,   default=10,
                        help='[v6.0] Bezier  Control points (default) 10)')
    args = parser.parse_args()

    os.chdir(GNN_TRANS_DIR)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    danger_pair_dir  = Path(args.danger_pair_dir)
    processed_dir    = Path(args.processed_data_dir) if args.processed_data_dir \
                       else danger_pair_dir.parent / 'processed_data'

    print(f'[eval_v5_svo] dataset_type={args.dataset_type}  mode={args.mode}')
    print(f'  checkpoint : {args.checkpoint}')
    print(f'  danger_dir : {danger_pair_dir}')
    print(f'  k={args.k}  svo_scale={args.svo_scale}  svo_target={args.svo_target_deg}°')

    # ──  Load Model ────────────────────────────────────────────────────────
    print('\n[1]  Load Model...')
    gnn_trans, condition_encoder, diffusion_model, agent_pred_head, lane_encoder = \
        load_models(args.checkpoint, device, use_agent_xy=args.condition_agent_xy)

    # ──  Loading data sets ──────────────────────────────────────────────────────
    print('[2]  Loading data sets...')
    dataset = SimpleEvalDataset(
        str(processed_dir),
        str(danger_pair_dir),
        max_samples=args.max_samples,
        exclude_truncated=args.exclude_truncated_agent,
        fix_agent_alignment=args.fix_agent_alignment,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )
    print(f'   Dataset Size: {len(dataset)}')

    # ──  Evaluation ────────────────────────────────────────────────────────────
    print('[3]  Start evaluation...')
    danger_cfg = DangerScoreConfig()
    records = run_eval(
        dataloader,
        gnn_trans, condition_encoder, diffusion_model, agent_pred_head,
        danger_cfg, device,
        lane_encoder=lane_encoder,
        use_agent_xy=args.condition_agent_xy,
        k=args.k,
        mode=args.mode,
        svo_scale=args.svo_scale,
        svo_target_deg=args.svo_target_deg,
        max_samples=args.max_samples,
        danger_on_gen_agent=args.danger_on_gen_agent,
        lane_constrain_agent=args.lane_constrain_agent,
        kin_constrain_agent=args.kin_constrain_agent,
        lane_weight=args.lane_weight,
        use_relative_target=bool(args.use_relative_target),
        relative_delta_deg=args.relative_delta_deg,
        lambda_kinematic=args.lambda_kinematic,
        time_varying_scale=bool(args.time_varying_scale),
        grad_clip_norm=args.grad_clip_norm,
        use_lowpass=bool(args.use_lowpass),
        lowpass_cutoff_ratio=args.lowpass_cutoff_ratio,
        use_bezier=bool(args.use_bezier),
        bezier_n_ctrl=args.bezier_n_ctrl,
    )

    # ──  Summary ────────────────────────────────────────────────────────────
    results = {'dataset_type': args.dataset_type, 'mode': args.mode}

    if records['baseline']:
        s_base = summarize(records['gt'], records['baseline'],
                           f'{args.dataset_type} | SDEdit baseline (k={args.k})')
        print_summary(s_base)
        results['baseline'] = s_base

    if records['guided']:
        s_guided = summarize(records['gt'], records['guided'],
                             f'{args.dataset_type} | SVO guided (scale={args.svo_scale})')
        print_summary(s_guided)
        results['guided'] = s_guided

    if records['full']:
        s_full = summarize(records['gt'], records['full'],
                           f'{args.dataset_type} | Phase2 full guidance (scale={args.svo_scale})')
        print_summary(s_full)
        results['full'] = s_full

    if records['baseline'] and records['guided']:
        cmp = compare_baseline_vs_guided(records['baseline'], records['guided'])
        print_comparison(cmp)
        results['comparison'] = cmp

    if records['baseline'] and records['full']:
        cmp_full = compare_baseline_vs_guided(records['baseline'], records['full'])
        #  Supplement the traffic track deviation comparison(Phase2  Exclusive)
        if 'mean_lane_dev' in (results.get('baseline') or {}) and 'mean_lane_dev' in s_full:
            cmp_full['delta_lane_dev'] = float(
                results['baseline']['mean_lane_dev'] - s_full['mean_lane_dev'])
            cmp_full['delta_offroad_frac'] = float(
                results['baseline']['mean_offroad_frac'] - s_full['mean_offroad_frac'])
        print_comparison_full(cmp_full)
        results['comparison_full'] = cmp_full

    # ──  Save ────────────────────────────────────────────────────────────
    if args.output_dir:
        out_path = Path(args.output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        tag = f'{args.dataset_type}_{args.mode}_k{args.k}_scale{args.svo_scale}'
        if args.danger_on_gen_agent:
            tag += '_genagent'
        json_path = out_path / f'eval_{tag}.json'
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f'\n Results saved: {json_path}')


if __name__ == '__main__':
    main()
