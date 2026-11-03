#!/usr/bin/env python3
"""
v9 评估脚本：无引导 SDEdit 基线 vs SVO 引导对比（基于 v5.0 评估器，适配 v9 数据修复）

v9 实验线 = A1/A2 数据 bug 修复（loader 补丁）：
  - --fix_agent_alignment：用 agent_future[0] 重构 agent present，修 A1 时间方向 bug
  - --exclude_truncated_agent：跳过 agent 未来截断（padding）样本，修 A2
  评估时这两个 flag 必须与训练保持一致，否则训练/评估口径不一致、结果失真。

⚠️ 路径（见 DATA_DIRS_MAP.md）：speed danger_pair 与 processed 不同级，必须显式传
   --processed_data_dir data/processed_features_speed_full。

用法示例（v9 阶段1 speed）：
  python scripts/eval_v9_svo.py \
    --checkpoint experiments/danger_generation/checkpoints/diffusion_training_gnn_trans_excltrunc_fixalign/best_model.pt \
    --danger_pair_dir src/danger_generation/core/dataset/danger_pairs_speed_full \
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

# ── 路径设置 ───────────────────────────────────────────────────────────────
GNN_TRANS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GNN_TRANS_DIR))
sys.path.insert(0, str(GNN_TRANS_DIR / 'models'))
sys.path.insert(0, str(GNN_TRANS_DIR / 'utils'))
sys.path.insert(0, str(GNN_TRANS_DIR / 'src'))

from danger_diffusion import DangerSceneDiffusion, DiffusionConfig, LaneEncoder
from scene_condition_encoder import SceneConditionEncoder, ConditionEncoderConfig, AgentPredictionHead
from danger_score import DangerScoreConfig, compute_danger_score, compute_pair_svo

# 复用训练脚本的数据集和工具
sys.path.insert(0, str(GNN_TRANS_DIR))
from train_diffusion_gnn_trans import (
    _GNNWrapper,
    _load_single_sample,
    collate_fn,
)
from transformer_predictor import TransformerPredictor
from svo_torch import SvoTorchConfig


class SimpleEvalDataset(torch.utils.data.Dataset):
    """顺序加载 danger_pair 样本，绕过 ProcessPoolExecutor fork 死锁。"""

    def __init__(self, processed_data_dir: str, danger_pair_dir: str,
                 max_samples: Optional[int] = None,
                 exclude_truncated: bool = False,
                 fix_agent_alignment: bool = False):
        pair_files = sorted(Path(danger_pair_dir).glob('*.pkl'))
        if max_samples:
            pair_files = pair_files[:max_samples]

        self.data_list = []
        for f in tqdm(pair_files, desc='Loading data'):
            # 与训练口径一致：必须同步传 exclude/fix_align（修 A1/A2），否则训练/评估分布不一致
            result = _load_single_sample(
                (str(f), processed_data_dir, exclude_truncated, fix_agent_alignment))
            if result is not None:
                self.data_list.append(result)
        print(f'[SimpleEvalDataset] 成功加载 {len(self.data_list)} / {len(pair_files)} 个样本'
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


# ── 常量 ──────────────────────────────────────────────────────────────────
DT = 0.1   # 时间步长（秒）


# ── 工具函数 ───────────────────────────────────────────────────────────────

def increments_to_5col(
    dxdy: np.ndarray,        # (T, 2) 增量
    last_pos: np.ndarray,    # (2,) 最后历史位置
) -> np.ndarray:
    """将 (dx, dy) 增量序列还原为 (x, y, heading, vx, vy) 五列格式。"""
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


# ── offroad 口径（统一）────────────────────────────────────────────────────
# 两个并报的阈值，避免「指标 vs 约束」口径不一致导致 offroad% 被高估：
#   OFFROAD_LANE_HW : in-lane 严格口径（单车道半宽），诊断「是否留在本车道」。
#   OFFROAD_ROAD_HW : on-road 宽松口径，= guidance L_lane 约束的 road_half_width，
#                     诊断「是否在约束所认定的路面内」（与 build_benchmark 同口径）。
# 评估默认 in-lane 阈值；on-road 阈值额外并报，二者命名区分，结论引用 on-road。
OFFROAD_LANE_HW: float = 1.75   # in-lane（严格）
OFFROAD_ROAD_HW: float = 3.0    # on-road（= danger_diffusion config.road_half_width）


def _lane_metrics(
    ego_xy: np.ndarray,        # (T, 2) ego absolute positions
    lane_segs: np.ndarray,     # (K, 4) [x0,y0,x1,y1], zero-padding rows allowed
    half_width: float = OFFROAD_LANE_HW,
) -> tuple:
    """车道偏离指标：返回 (mean_deviation_m, offroad_fraction)。

    对每个轨迹点求到最近车道线段的投影距离，relu(dist - half_width) 为偏离量；
    offroad_fraction = 落在所有车道 half_width 之外的点比例。变道靠 min-over-segs
    天然不罚（就近车道）。无有效车道时返回 (nan, nan)。

    half_width 见 OFFROAD_LANE_HW / OFFROAD_ROAD_HW；两口径在 eval_single 并报。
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
    gen_dxdy: np.ndarray,           # (T, 2) ego 生成增量
    agent_future_np: np.ndarray,    # (60, 5) agent GT 未来（固定）
    danger_cfg: DangerScoreConfig,
    lane_segs: Optional[np.ndarray] = None,   # (K, 4) 车道线段，用于车道偏离指标
    gen_agent_dxdy: Optional[np.ndarray] = None,  # (T, 2) agent 生成增量；非 None 时 danger/SVO 用生成 agent
) -> Dict:
    """对单条生成轨迹计算评估指标。

    gen_agent_dxdy 非 None 时，用生成的 agent 轨迹（而非 GT agent）算 danger/SVO，
    以检验「ego+agent 双方都更自私 → 场景更危险」。agent present 取 agent_history[-1]
    （fix_align 后即 future[0]，与训练 joint_increments agent 半部同口径）。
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
        rec['offroad_frac']      = offroad        # in-lane 1.75m（严格）
        rec['offroad_frac_road'] = offroad_road   # on-road 3.0m（= 约束口径）
    if gen_agent_dxdy is not None:
        # 生成 agent 首帧增量范数（瞬移检查）+ 生成 agent 是否在路（两口径并报）
        rec['agent_inc0_norm'] = float(np.linalg.norm(gen_agent_dxdy[0]))
        if lane_segs is not None:
            _, agent_offroad      = _lane_metrics(agent_future_eval[:, :2], lane_segs, OFFROAD_LANE_HW)
            _, agent_offroad_road = _lane_metrics(agent_future_eval[:, :2], lane_segs, OFFROAD_ROAD_HW)
            rec['agent_offroad_frac']      = agent_offroad
            rec['agent_offroad_frac_road'] = agent_offroad_road
    return rec


# ── 模型加载 ───────────────────────────────────────────────────────────────

def load_models(checkpoint_path: str, device: torch.device, use_agent_xy: bool = False):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    gnn_trans = _GNNWrapper(TransformerPredictor()).to(device)
    gnn_trans.predictor.load_state_dict(ckpt['gnn_trans_encoder'])
    gnn_trans.eval()

    # B1: use_agent_xy 必须与训练一致（agent_state 4 vs 6 维），否则 condition_encoder 权重形状不匹配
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

    # map-conditioned checkpoint 含 lane_encoder；no-map checkpoint 没有。
    # 必须加载并在 build_condition 里融合，否则 map prior 的车道知识在 eval 时丢失。
    lane_encoder = None
    if 'lane_encoder' in ckpt:
        lane_encoder = LaneEncoder(out_dim=DiffusionConfig().lane_encoder_out_dim).to(device)
        lane_encoder.load_state_dict(ckpt['lane_encoder'])
        lane_encoder.eval()
        print('[load_models] map-conditioned checkpoint：已加载 lane_encoder')
    else:
        print('[load_models] no-map checkpoint：无 lane_encoder')

    return gnn_trans, condition_encoder, diffusion_model, agent_pred_head, lane_encoder


# ── 条件向量构建（与训练脚本对齐） ────────────────────────────────────────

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
    # B1: use_agent_xy=True 传 [x,y,heading,vx,vy]（0:5），否则只传 [heading,vx,vy]（2:5）
    agent_state     = agent_history[:, -1, 0:5] if use_agent_xy else agent_history[:, -1, 2:5]

    scene_feat, _ = gnn_trans(batched_graph)
    condition = condition_encoder(
        scene_feat, svo_angle, inherent_danger, gt_outcome,
        agent_state=agent_state,
    )
    # map-conditioned：与训练一致融合 lane 特征（condition + lane_encoder(lane_polylines)）
    if lane_encoder is not None:
        lane_polylines = batch['lane_polylines'].to(device)
        condition = condition + lane_encoder(lane_polylines)
    return condition


# ── 主评估循环 ─────────────────────────────────────────────────────────────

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
    danger_on_gen_agent: bool = False,  # True: danger/SVO 用生成 agent（gen[:,120:]）而非 GT agent
    # [Phase2] agent 约束（仅 full 块）：把 agent 摁在路面/运动学真实，检验真实 agent 能否被引导危险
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

        # ── 条件向量 ───────────────────────────────────────────────────────
        condition = build_condition(batch, gnn_trans, condition_encoder, device,
                                     use_agent_xy=use_agent_xy,
                                     lane_encoder=lane_encoder)

        # ── 基线轨迹 x_0（GT joint increments） ───────────────────────────
        x0 = batch['joint_increments'].to(device)   # (B, 240)

        ego_history_b   = batch['ego_history']    # (B, 40, 5)  numpy after collate
        agent_history_b = batch['agent_history']  # (B, 40, 5)
        agent_future_b  = batch['agent_future_gt']  # (B, 60, 5)
        ego_last_pos_b  = batch['ego_last_pos']     # (B, 2)
        lane_b          = batch['lane_polylines'].numpy()  # (B, L, 4)

        # GT danger（每次推断时的参考值）
        gt_dxdy_b = batch['gt_increments'].numpy()  # (B, 120) flat → reshape to (B, 60, 2)
        gt_dxdy_b = gt_dxdy_b.reshape(B, 60, 2)

        for i in range(B):
            egoH  = ego_history_b[i].numpy()    # (40, 5)
            agH   = agent_history_b[i].numpy()  # (40, 5)
            agF   = agent_future_b[i].numpy()   # (60, 5)

            # GT 评估
            gt_dxdy = gt_dxdy_b[i]              # (60, 2)
            gt_m = eval_single(egoH, agH, gt_dxdy, agF, danger_cfg, lane_segs=lane_b[i])
            records_gt.append(gt_m)

        # ── 无引导 SDEdit 基线 ─────────────────────────────────────────────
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

        # ── SVO 引导（v6.0, ego-only） ─────────────────────────────────────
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

        # ── Phase2 完整三项引导（symmetric SVO + soft-min prox + L_lane） ──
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


# ── 汇总统计 ───────────────────────────────────────────────────────────────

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
        # 主要指标
        'success_rate':   float(success.mean()),
        'delta_danger':   float(delta_danger.mean()),
        'mean_gen_danger': float(gen_dangers.mean()),
        'mean_gt_danger':  float(gt_dangers.mean()),
        # SVO
        'mean_gen_svo':   float(gen_svos.mean()),
        'mean_gt_svo':    float(gt_svos.mean()),
        'delta_svo_vs_gt': float((gt_svos - gen_svos).mean()),   # 正值 = 更竞争
        # 观测
        'collision_rate': float(collisions.mean()),
        'mean_min_dist':  float(min_dists.mean()),
    }
    # 车道偏离（若 records 含 lane 指标）
    if records_gen and 'lane_dev' in records_gen[0]:
        lane_devs = np.array([r['lane_dev']     for r in records_gen], dtype=float)
        offroads  = np.array([r['offroad_frac'] for r in records_gen], dtype=float)
        summary['mean_lane_dev']     = float(np.nanmean(lane_devs))
        summary['mean_offroad_frac'] = float(np.nanmean(offroads))   # in-lane 1.75m
        if 'offroad_frac_road' in records_gen[0]:
            summary['mean_offroad_frac_road'] = float(np.nanmean(
                [r['offroad_frac_road'] for r in records_gen]))      # on-road 3.0m
    # agent 维度：agent_svo 总有；inc0/offroad 仅 gen-agent 口径下有
    if records_gen and 'agent_svo_deg' in records_gen[0]:
        gen_asvo = np.array([r['agent_svo_deg'] for r in records_gen], dtype=float)
        summary['mean_gen_agent_svo'] = float(gen_asvo.mean())
        if records_gt and 'agent_svo_deg' in records_gt[0]:
            gt_asvo = np.array([r['agent_svo_deg'] for r in records_gt], dtype=float)
            summary['mean_gt_agent_svo']    = float(gt_asvo.mean())
            summary['delta_agent_svo_vs_gt'] = float((gt_asvo - gen_asvo).mean())  # 正值=更竞争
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
        'delta_svo':    float((baseline_svos - guided_svos).mean()),   # 正值 = guidance 使 ego SVO 更小
        'delta_danger': float((guided_d - baseline_d).mean()),         # 正值 = guidance 使场景更危险
        'n_samples':    n,
    }
    if 'agent_svo_deg' in records_baseline[0] and 'agent_svo_deg' in records_guided[0]:
        b_asvo = np.array([r['agent_svo_deg'] for r in records_baseline[:n]])
        g_asvo = np.array([r['agent_svo_deg'] for r in records_guided[:n]])
        out['delta_agent_svo'] = float((b_asvo - g_asvo).mean())       # 正值 = guidance 使 agent SVO 更小
    return out


# ── 打印摘要 ───────────────────────────────────────────────────────────────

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
            _o += f" / {s['mean_offroad_frac_road']*100:.1f}% @3.0m(on-road=约束口径)"
        print(_o)
    if 'mean_gen_agent_svo' in s:
        _a = f"  agent SVO       : {s['mean_gen_agent_svo']:.1f}°"
        if 'delta_agent_svo_vs_gt' in s:
            _a += f"   ΔagentSVO(vs gt): {s['delta_agent_svo_vs_gt']:+.1f}°"
        print(_a)
    if 'mean_agent_inc0' in s:
        print(f"  agent |inc0|    : {s['mean_agent_inc0']:.3f} m  [瞬移检查, gen-agent]")
    if 'mean_agent_offroad_frac' in s:
        _ao = f"  agent offroad   : {s['mean_agent_offroad_frac']*100:.1f}% @1.75m(in-lane)"
        if 'mean_agent_offroad_frac_road' in s:
            _ao += f" / {s['mean_agent_offroad_frac_road']*100:.1f}% @3.0m(on-road=约束口径)"
        _ao += "  [gen-agent]"
        print(_ao)


def print_comparison(c: Dict):
    if not c:
        return
    print(f"\n{'─'*55}")
    print(f"  Baseline vs Guided 对比 (n={c['n_samples']})")
    print(f"{'─'*55}")
    print(f"  ΔSVO (baseline−guided) : {c['delta_svo']:+.2f}°  "
          f"({'guidance 使 ego 更竞争 ✓' if c['delta_svo'] > 0 else 'guidance 未使 ego 更竞争'})")
    print(f"  Δdanger (guided−baseline): {c['delta_danger']:+.4f}  "
          f"({'guidance 提升危险度 ✓' if c['delta_danger'] > 0 else 'guidance 未提升危险度'})")


def print_comparison_full(c: Dict):
    """Phase2 baseline vs full-guidance 方向检查打印。"""
    if not c:
        return
    print(f"\n{'─'*55}")
    print(f"  Baseline vs Phase2-full 对比 (n={c['n_samples']})")
    print(f"{'─'*55}")
    print(f"  ΔSVO (baseline−full)     : {c['delta_svo']:+.2f}°  "
          f"({'full 使 ego 更竞争 ✓' if c['delta_svo'] > 0 else 'full 未使 ego 更竞争'})")
    if 'delta_agent_svo' in c:
        print(f"  Δagent SVO (base−full)   : {c['delta_agent_svo']:+.2f}°  "
              f"({'full 使 agent 更竞争 ✓' if c['delta_agent_svo'] > 0 else 'full 未使 agent 更竞争'})")
    print(f"  Δdanger (full−baseline)  : {c['delta_danger']:+.4f}  "
          f"({'full 提升危险度 ✓' if c['delta_danger'] > 0 else 'full 未提升危险度'})")
    if 'delta_lane_dev' in c:
        print(f"  Δlane_dev (base−full)    : {c['delta_lane_dev']:+.3f} m  "
              f"({'L_lane 使轨迹更贴车道 ✓' if c['delta_lane_dev'] > 0 else 'L_lane 未减少偏离'})")
        print(f"  Δoffroad (base−full)     : {c['delta_offroad_frac']*100:+.1f}%  "
              f"({'L_lane 减少越界点 ✓' if c['delta_offroad_frac'] > 0 else 'L_lane 未减少越界'})")


# ── 主函数 ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint',       required=True)
    parser.add_argument('--danger_pair_dir',  required=True)
    parser.add_argument('--processed_data_dir', default=None,
                        help='默认与 danger_pair_dir 同级的 processed_data 目录')
    parser.add_argument('--dataset_type',     required=True, choices=['speed', 'intersection'])
    # 与训练口径对齐（修 A1/A2）：评估时务必与训练用相同 flag，否则分布不一致
    parser.add_argument('--exclude_truncated_agent', action='store_true', default=False,
                        help='跳过 agent 未来不满 6s（尾部 padding）的样本（A2）')
    parser.add_argument('--fix_agent_alignment', action='store_true', default=False,
                        help='用 agent_future[0] 重构 agent present，修 A1 时间方向 bug')
    parser.add_argument('--condition_agent_xy', action='store_true', default=False,
                        help='v9 阶段2 B1: condition 加入 agent xy（须与训练一致，否则权重形状不匹配）')
    parser.add_argument('--mode',             default='both',
                        choices=['baseline', 'guided', 'both', 'full', 'all'],
                        help="full=baseline+Phase2三项引导；all=baseline+v6.0+Phase2")
    parser.add_argument('--k',                type=int,   default=50)
    parser.add_argument('--svo_scale',        type=float, default=1.0)
    parser.add_argument('--svo_target_deg',   type=float, default=-45.0)
    parser.add_argument('--batch_size',       type=int,   default=4)
    parser.add_argument('--max_samples',      type=int,   default=None)
    parser.add_argument('--output_dir',       default=None)
    parser.add_argument('--danger_on_gen_agent', action='store_true', default=False,
                        help='danger/SVO 用生成的 agent 轨迹（gen[:,120:]）而非 GT agent，'
                             '检验 ego+agent 双方更自私→更危险')
    # [Phase2] agent 约束（仅 full）：把 agent 摁在路面/运动学真实，检验真实 agent 能否被引导危险
    parser.add_argument('--lane_constrain_agent', action='store_true', default=False,
                        help='L_lane 同时约束 agent 在路面（默认只管 ego）')
    parser.add_argument('--kin_constrain_agent', action='store_true', default=False,
                        help='运动学真实性也约束 agent（默认只管 ego）')
    parser.add_argument('--lane_weight',      type=float, default=1.0,
                        help='[Phase2] L_lane 权重（默认 1.0；build_benchmark 真实操作点用 10）')
    parser.add_argument('--device',           default='cuda')
    # [v6.0] guidance params
    parser.add_argument('--use_relative_target',  type=int,   default=1,
                        help='[v6.0] 1=相对目标 baseline−delta（默认），0=绝对 svo_target_deg')
    parser.add_argument('--relative_delta_deg',   type=float, default=15.0,
                        help='[v6.0] 比 baseline SVO 低多少度（默认 15.0）')
    parser.add_argument('--lambda_kinematic',     type=float, default=0.3,
                        help='[v6.0] kinematic realism loss 权重（默认 0.3）')
    parser.add_argument('--time_varying_scale',   type=int,   default=1,
                        help='[v6.0] 1=时变 scale (t+1)/k，0=固定 scale')
    parser.add_argument('--grad_clip_norm',       type=float, default=1.0,
                        help='[v6.0] 每步 guidance L2 范数上限（默认 1.0）')
    parser.add_argument('--use_lowpass',          type=int,   default=1,
                        help='[v6.0] 1=FFT 低通滤波（六A），0=不滤波')
    parser.add_argument('--lowpass_cutoff_ratio', type=float, default=0.3,
                        help='[v6.0] 低通截止比例（默认 0.3）')
    parser.add_argument('--use_bezier',           type=int,   default=0,
                        help='[v6.0] 1=Bezier 控制点平滑（六B），0=不做')
    parser.add_argument('--bezier_n_ctrl',        type=int,   default=10,
                        help='[v6.0] Bezier 控制点数（默认 10）')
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

    # ── 加载模型 ────────────────────────────────────────────────────────
    print('\n[1] 加载模型...')
    gnn_trans, condition_encoder, diffusion_model, agent_pred_head, lane_encoder = \
        load_models(args.checkpoint, device, use_agent_xy=args.condition_agent_xy)

    # ── 加载数据集 ──────────────────────────────────────────────────────
    print('[2] 加载数据集...')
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
    print(f'  数据集大小: {len(dataset)}')

    # ── 评估 ────────────────────────────────────────────────────────────
    print('[3] 开始评估...')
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

    # ── 汇总 ────────────────────────────────────────────────────────────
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
        # 补充车道偏离对比（Phase2 专属）
        if 'mean_lane_dev' in (results.get('baseline') or {}) and 'mean_lane_dev' in s_full:
            cmp_full['delta_lane_dev'] = float(
                results['baseline']['mean_lane_dev'] - s_full['mean_lane_dev'])
            cmp_full['delta_offroad_frac'] = float(
                results['baseline']['mean_offroad_frac'] - s_full['mean_offroad_frac'])
        print_comparison_full(cmp_full)
        results['comparison_full'] = cmp_full

    # ── 保存 ────────────────────────────────────────────────────────────
    if args.output_dir:
        out_path = Path(args.output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        tag = f'{args.dataset_type}_{args.mode}_k{args.k}_scale{args.svo_scale}'
        if args.danger_on_gen_agent:
            tag += '_genagent'
        json_path = out_path / f'eval_{tag}.json'
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f'\n结果已保存: {json_path}')


if __name__ == '__main__':
    main()
