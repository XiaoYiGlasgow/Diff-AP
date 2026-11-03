#!/usr/bin/env python
"""正式版 v9 训练脚本（Step 1：整合 loader 补丁的全量重训）。

区别于小批验证脚本 `train_diffusion_gnn_trans.py`，本脚本面向正式训练，加入：
  - train/val split（按 scenario 分组，防 ego/agent 同场景泄漏），best_model 按 **val loss** 选；
  - 复现性落盘（resolved_config.json / pip_freeze.txt / env_info.json / git_commit.txt）；
  - 版本化实验命名 `v9_{variant}_{dataset_type}_full_{timestamp}`；
  - `--variant {noxy,xy}` 统一两版对照入口（唯一差异为 condition 是否含 agent xy）。

复用已验证组件（不复制副本）：dataset / build_models / build_loss / train_epoch /
_compute_batch_loss / collate_fn / set_seed 均从 `train_diffusion_gnn_trans` 导入。
训练目标维持纯 DDPM（danger_weight=0，danger 可控性由推理侧 SVO 引导负责）。

用法见文件末尾 main() 或仓库 plan。单进程显存约 21GB，仅在空闲卡启动。
"""

import argparse
import json
import logging
import platform
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

# ── 复用已验证组件（实际副本即本仓库根目录的 train_diffusion_gnn_trans.py） ──
from train_diffusion_gnn_trans import (
    DangerScoreConfigTorch,
    IntegratedDiffusionDataset,
    TrainingConfig,
    _compute_batch_loss,
    build_loss,
    build_models,
    collate_fn,
    set_seed,
    train_epoch,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_v9")

# variant → (fix_agent_alignment, exclude_truncated_agent, use_agent_xy)
# 两版唯一差异为 use_agent_xy；其余超参完全一致，保证 danger 可控性差异只归因于 agent xy。
_VARIANT_FLAGS: Dict[str, Dict[str, bool]] = {
    "noxy": {"fix_agent_alignment": True, "exclude_truncated_agent": True, "use_agent_xy": False},
    "xy": {"fix_agent_alignment": True, "exclude_truncated_agent": True, "use_agent_xy": True},
}


@dataclass(frozen=True)
class V9RunConfig:
    """正式训练 run 级配置（与建模无关的实验/复现项）。"""

    variant: str
    dataset_type: str
    val_ratio: float
    seed: int
    val_seed: int  # val 扩散时间步采样的固定 seed（跨 epoch 可比）


def _split_train_val(
    dataset: IntegratedDiffusionDataset, val_ratio: float, seed: int
) -> Tuple[Subset, Subset]:
    """按 scenario 分组做 train/val 划分，避免同场景的 ego/agent 对跨集泄漏。

    无 scenario_name 时退化为样本级随机划分。
    """
    n = len(dataset)
    scenarios = [dataset.data_list[i].get("scenario_name", str(i)) for i in range(n)]
    groups: Dict[str, List[int]] = {}
    for idx, name in enumerate(scenarios):
        groups.setdefault(name, []).append(idx)

    uniq = sorted(groups.keys())
    rng = np.random.RandomState(seed)
    rng.shuffle(uniq)
    n_val_groups = max(1, int(round(len(uniq) * val_ratio)))
    val_names = set(uniq[:n_val_groups])

    train_idx, val_idx = [], []
    for name in uniq:
        (val_idx if name in val_names else train_idx).extend(groups[name])

    # 极端兜底：任一集为空时退化为样本级 90/10
    if not train_idx or not val_idx:
        perm = rng.permutation(n)
        cut = max(1, int(round(n * val_ratio)))
        val_idx, train_idx = list(perm[:cut]), list(perm[cut:])

    logger.info(
        "train/val split: %d scenarios → %d train / %d val 样本（val_groups=%d/%d）",
        len(uniq), len(train_idx), len(val_idx), n_val_groups, len(uniq),
    )
    return Subset(dataset, train_idx), Subset(dataset, val_idx)


@torch.no_grad()
def validate(
    diffusion_model, gnn_trans_encoder, condition_encoder, agent_pred_head,
    lane_encoder, loss_fn, dataloader: DataLoader, device: str, val_seed: int,
) -> Dict[str, float]:
    """val pass：复用 _compute_batch_loss（与训练同口径），固定 generator 使跨 epoch 可比。"""
    for m in (diffusion_model, gnn_trans_encoder, condition_encoder, agent_pred_head):
        m.eval()
    if lane_encoder is not None:
        lane_encoder.eval()

    gen = torch.Generator(device=device)
    gen.manual_seed(val_seed)

    tot, recon, dir_rev, n = 0.0, 0.0, 0.0, 0
    for batch in dataloader:
        total_loss_batch, loss_dict, _ = _compute_batch_loss(
            batch, diffusion_model, gnn_trans_encoder, condition_encoder,
            agent_pred_head, lane_encoder, loss_fn, device, t_generator=gen,
        )
        tot += float(total_loss_batch.item())
        recon += float(loss_dict["recon_loss"].item())
        dir_rev += float(loss_dict["direction_reversal_loss"].item())
        n += 1

    n = max(n, 1)
    return {"total_loss": tot / n, "recon_loss": recon / n, "direction_reversal_loss": dir_rev / n}


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(Path(__file__).parent)
        ).decode().strip()
    except Exception:
        return "unknown"


def record_environment(out_dir: Path, train_cfg: TrainingConfig, run_cfg: V9RunConfig) -> None:
    """落盘复现性产物（rules/experiment-reproducibility.md）。"""
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "resolved_config.json").write_text(
        json.dumps({"training": asdict(train_cfg), "run": asdict(run_cfg)},
                   indent=2, ensure_ascii=False, default=str)
    )

    env_info = {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_model": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
        "gpu_count": torch.cuda.device_count(),
        "timestamp": datetime.now().isoformat(),
    }
    (out_dir / "env_info.json").write_text(json.dumps(env_info, indent=2))
    (out_dir / "git_commit.txt").write_text(_git_commit() + "\n")

    try:
        freeze = subprocess.check_output(["pip", "freeze"]).decode()
        (out_dir / "pip_freeze.txt").write_text(freeze)
    except Exception as e:  # pip freeze 失败不阻塞训练
        logger.warning("pip freeze 失败，跳过: %s", e)


def _save_checkpoint(
    path: Path, epoch: int, gnn_trans_encoder, condition_encoder, diffusion_model,
    agent_pred_head, lane_encoder, optimizer, train_cfg: TrainingConfig,
    run_cfg: V9RunConfig, val_metrics: Dict[str, float],
) -> None:
    """保存 checkpoint（键与 eval_v9_svo.py 的 load_models 一致；额外含 config/seed/val_metrics）。"""
    ckpt = {
        "gnn_trans_encoder": gnn_trans_encoder.predictor.state_dict(),
        "condition_encoder": condition_encoder.state_dict(),
        "diffusion_model": diffusion_model.state_dict(),
        "agent_prediction_head": agent_pred_head.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "config": {"training": asdict(train_cfg), "run": asdict(run_cfg)},
        "seed": run_cfg.seed,
        "val_metrics": val_metrics,
    }
    if lane_encoder is not None:
        ckpt["lane_encoder"] = lane_encoder.state_dict()
    torch.save(ckpt, path)


def train_v9(args: argparse.Namespace) -> Dict:
    """正式训练主流程（单卡）。"""
    set_seed(args.seed)
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA 不可用，回退 CPU")
        device = "cpu"

    flags = _VARIANT_FLAGS[args.variant]
    run_cfg = V9RunConfig(
        variant=args.variant, dataset_type=args.dataset_type,
        val_ratio=args.val_ratio, seed=args.seed, val_seed=args.val_seed,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # v10 CFG：danger_dropout>0 即启用属性 dropout（encoder 创建 null-danger token），输出前缀 v10cfg_
    cfg_on = args.danger_dropout > 0.0
    prefix = "v10cfg" if cfg_on else "v9"
    out_dir = Path(args.output_dir) / f"{prefix}_{args.variant}_{args.dataset_type}_full_{timestamp}"

    train_cfg = TrainingConfig(
        processed_data_dir=args.processed_data_dir,
        danger_pair_dir=args.danger_pair_dir,
        output_dir=str(out_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
        max_samples=args.max_samples,
        save_every=args.save_every,
        use_map_conditioning=not args.no_map_conditioning,
        exclude_truncated_agent=flags["exclude_truncated_agent"],
        fix_agent_alignment=flags["fix_agent_alignment"],
        use_agent_xy=flags["use_agent_xy"],
        danger_dropout_enable=cfg_on,
        danger_dropout=args.danger_dropout,
    )

    logger.info("=" * 60)
    logger.info("正式版 v9 训练 | variant=%s | dataset=%s | out=%s",
                args.variant, args.dataset_type, out_dir)
    logger.info("flags: fix_align=%s exclude_trunc=%s use_agent_xy=%s danger_dropout=%.2f(enable=%s)",
                flags["fix_agent_alignment"], flags["exclude_truncated_agent"], flags["use_agent_xy"],
                args.danger_dropout, cfg_on)
    logger.info("=" * 60)

    record_environment(out_dir, train_cfg, run_cfg)

    # ── 数据（两版共用 _excltrunc_fixalign 缓存；use_agent_xy 不影响缓存） ──
    logger.info("加载数据 ...")
    dataset = IntegratedDiffusionDataset(
        train_cfg.processed_data_dir,
        train_cfg.danger_pair_dir,
        max_samples=train_cfg.max_samples,
        num_workers=8,
        exclude_truncated_agent=train_cfg.exclude_truncated_agent,
        fix_agent_alignment=train_cfg.fix_agent_alignment,
    )
    train_set, val_set = _split_train_val(dataset, args.val_ratio, args.seed)

    train_loader = DataLoader(
        train_set, batch_size=train_cfg.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=train_cfg.batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=4, pin_memory=True,
    )
    logger.info("train batches=%d  val batches=%d", len(train_loader), len(val_loader))

    # ── 模型 / 损失 / 优化器（复用 builders） ──
    (gnn_trans_encoder, condition_encoder, diffusion_model,
     agent_pred_head, lane_encoder, _diff_cfg) = build_models(train_cfg, device)
    danger_config_torch = DangerScoreConfigTorch()
    loss_fn = build_loss(train_cfg, danger_config_torch)

    params = (list(gnn_trans_encoder.parameters()) + list(condition_encoder.parameters())
              + list(diffusion_model.parameters()) + list(agent_pred_head.parameters())
              + (list(lane_encoder.parameters()) if lane_encoder is not None else []))
    optimizer = torch.optim.Adam(params, lr=train_cfg.lr)

    # ── 训练循环：train_epoch（训练）+ validate（选 best） ──
    metrics_path = out_dir / "metrics.json"
    history: List[Dict] = []
    best_val = float("inf")

    for epoch in range(1, train_cfg.epochs + 1):
        train_info = train_epoch(
            diffusion_model, gnn_trans_encoder, condition_encoder, agent_pred_head,
            lane_encoder, loss_fn, danger_config_torch,
            train_loader, optimizer, device, epoch,
        )
        val_info = validate(
            diffusion_model, gnn_trans_encoder, condition_encoder, agent_pred_head,
            lane_encoder, loss_fn, val_loader, device, args.val_seed,
        )

        logger.info(
            "Epoch %d | train total=%.4f recon=%.4f dir_rev=%.4f | val total=%.4f recon=%.4f dir_rev=%.4f",
            epoch, train_info["total_loss"], train_info["recon_loss"], train_info["direction_reversal_loss"],
            val_info["total_loss"], val_info["recon_loss"], val_info["direction_reversal_loss"],
        )
        history.append({"epoch": epoch, "train": train_info, "val": val_info})
        metrics_path.write_text(json.dumps(history, indent=2, ensure_ascii=False))

        if val_info["total_loss"] < best_val:
            best_val = val_info["total_loss"]
            _save_checkpoint(out_dir / "best_model.pt", epoch, gnn_trans_encoder, condition_encoder,
                             diffusion_model, agent_pred_head, lane_encoder, optimizer,
                             train_cfg, run_cfg, val_info)
            logger.info("  ↑ 新 best（val total=%.4f）已保存 best_model.pt", best_val)

        if epoch % train_cfg.save_every == 0:
            _save_checkpoint(out_dir / f"checkpoint_epoch_{epoch}.pt", epoch, gnn_trans_encoder,
                             condition_encoder, diffusion_model, agent_pred_head, lane_encoder,
                             optimizer, train_cfg, run_cfg, val_info)

    logger.info("训练完成 | best val total=%.4f | 输出 %s", best_val, out_dir)
    return {"best_val": best_val, "output_dir": str(out_dir)}


def main() -> None:
    p = argparse.ArgumentParser(description="正式版 v9 训练（Step 1：loader 补丁全量重训）")
    p.add_argument("--variant", choices=list(_VARIANT_FLAGS.keys()), required=True,
                   help="noxy=fix_align+exclude；xy=再加 condition agent xy(scale30 归一化)")
    p.add_argument("--dataset_type", default="speed", choices=["speed", "intersection"])
    p.add_argument("--danger_pair_dir", required=True, help="绝对路径，如 .../danger_pairs_speed_full")
    p.add_argument("--processed_data_dir", required=True,
                   help="绝对路径，如 .../data/processed_features_speed_full（勿用 default processed_data）")
    p.add_argument("--output_dir", default="experiments/danger_generation/checkpoints",
                   help="实验根目录，脚本自动追加 v9_{variant}_{dataset}_full_{timestamp}")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max_samples", type=int, default=None, help="仅干跑/调试用；正式训练留空=全量")
    p.add_argument("--save_every", type=int, default=10)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val_seed", type=int, default=12345, help="val 扩散时间步固定 seed（跨 epoch 可比）")
    p.add_argument("--no_map_conditioning", action="store_true", default=False)
    p.add_argument("--danger_dropout", type=float, default=0.0,
                   help="v10 CFG：训练逐样本把 danger 置 null 的概率（典型 0.1~0.2）；>0 启用属性 dropout + null-danger token，输出前缀 v10cfg_")
    args = p.parse_args()

    train_v9(args)


if __name__ == "__main__":
    main()
