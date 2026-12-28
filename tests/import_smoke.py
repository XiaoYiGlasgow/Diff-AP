#!/usr/bin/env python3
"""Import smoke test: every module in the paper's dependency closure must import.

Usage:
    python tests/import_smoke.py
"""
import sys
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO/'models', REPO/'utils', REPO/'scripts', REPO/'preprocessing'):
    sys.path.insert(0, str(p))

# nuplan-devkit No, it’s not. pip  When you’re packing, press config - Yes. NUPLAN_DEVKIT_ROOT  Add sys.path
import config as _C  # noqa: E402
if Path(_C.NUPLAN_DEVKIT_ROOT).is_dir() and _C.NUPLAN_DEVKIT_ROOT not in sys.path:
    sys.path.append(_C.NUPLAN_DEVKIT_ROOT)

MODULES = [
    'config',
    # models
    'transformer_predictor', 'danger_diffusion', 'scene_condition_encoder',
    # metrics / guidance terms
    'danger_score', 'danger_score_torch', 'svo_torch', 'svo_readout',
    'kinematic_v6_0', 'bezier_torch_v6_0', 'trajectory_converter', 'dataset',
    # data pipeline
    'gnn_module', 'data_utils', 'ttc_filter', 'agent_labels', 'lane_labels',
    # entry points
    'train_diffusion_gnn_trans', 'train_diffusion_v9',
    'eval_v9_svo', 'eval_v10_threeway_closesubset', 'eval_v10_ablation',
    'eval_v10_stratified', 'realism_jsd', 'print_tables', 'diag_svo_guidance',
]

failed = []
for m in MODULES:
    try:
        __import__(m)
        print(f'  ok    {m}')
    except Exception as e:
        failed.append((m, e))
        print(f'  FAIL  {m}: {type(e).__name__}: {e}')

print(f'\n{len(MODULES) - len(failed)}/{len(MODULES)} modules imported')
if failed:
    print('\n--- first traceback ---')
    m, _ = failed[0]
    try:
        __import__(m)
    except Exception:
        traceback.print_exc()
    sys.exit(1)
