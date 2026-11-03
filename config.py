"""Diff-SVO 全局配置。

所有绝对路径都通过环境变量注入，不在代码里写死。最少需要设置的两个：

    export NUPLAN_DATA_ROOT=/path/to/nuplan-v1.1/splits/train_pittsburgh
    export NUPLAN_MAP_ROOT=/path/to/nuplan/dataset/maps

其余目录默认落在本仓库下（data/、checkpoints/、eval_results/、outputs/），
也可以用 DIFFSVO_DATA_DIR / DIFFSVO_CKPT_DIR / DIFFSVO_RESULTS_DIR / DIFFSVO_OUTPUT_DIR 改写。
nuPlan 数据集需自行申请许可获取，本仓库不分发任何原始或派生数据。
"""
import os

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = REPO_ROOT  # 兼容旧名


def _env(name, default):
    return os.environ.get(name) or default


# === nuPlan 原始数据（需自备许可）===
NUPLAN_DEVKIT_ROOT = _env('NUPLAN_DEVKIT_ROOT', os.path.join(os.path.dirname(REPO_ROOT), 'nuplan-devkit'))
DATA_PATH = _env('NUPLAN_DATA_ROOT', os.path.join(NUPLAN_DEVKIT_ROOT, 'nuplan/dataset/nuplan-v1.1/splits/train_pittsburgh'))
MAP_PATH = _env('NUPLAN_MAP_ROOT', os.path.join(NUPLAN_DEVKIT_ROOT, 'nuplan/dataset/maps'))
SENSOR_PATH = _env('NUPLAN_SENSOR_ROOT', os.path.join(NUPLAN_DEVKIT_ROOT, 'nuplan/dataset/nuplan-v1.1/sensor_blobs'))
MAP_VERSION = 'nuplan-maps-v1.0'

# === 本仓库产物目录 ===
DATA_DIR = _env('DIFFSVO_DATA_DIR', os.path.join(REPO_ROOT, 'data'))
CHECKPOINT_DIR = _env('DIFFSVO_CKPT_DIR', os.path.join(REPO_ROOT, 'checkpoints'))
EVAL_RESULTS_DIR = _env('DIFFSVO_RESULTS_DIR', os.path.join(REPO_ROOT, 'eval_results'))
OUTPUT_DIR = _env('DIFFSVO_OUTPUT_DIR', os.path.join(REPO_ROOT, 'outputs'))

# 论文主模型权重（见 README 的 Release 下载说明）
MAIN_CHECKPOINT = os.path.join(CHECKPOINT_DIR, 'best_model.pt')

# 预处理产物
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed_data')
PROCESSED_DATA_BY_TYPE_DIR = os.path.join(DATA_DIR, 'processed_data_by_type')
PROCESSED_FEATURES_DIR = os.path.join(DATA_DIR, 'processed_features_speed_full')
DANGER_PAIR_SCENARIOS_DIR = os.path.join(DATA_DIR, 'danger_pair_scenarios')
DANGER_PAIR_DIR = os.path.join(DATA_DIR, 'danger_pairs_speed_full')
NEW_DANGER_PAIR_DIR = DANGER_PAIR_DIR
DIFFUSION_PROCESSED_DATA_DIR = PROCESSED_FEATURES_DIR
SAVE_PATH = PROCESSED_DATA_DIR
TRAIN_PATH = os.path.join(PROCESSED_DATA_BY_TYPE_DIR, 'processed_medium_magnitude_speed')
TEST_PATH = TRAIN_PATH
WEIGHT_PATH = os.path.join(DATA_DIR, 'model_weights')

# 实验输出
DANGER_GENERATION_RESULTS_DIR = os.path.join(OUTPUT_DIR, 'danger_generation')
DANGER_GENERATION_BASELINES_DIR = os.path.join(DANGER_GENERATION_RESULTS_DIR, 'baselines')
DIFFUSION_TRAINING_GNN_TRANS_DIR = os.path.join(CHECKPOINT_DIR, 'diffusion_training_gnn_trans')
DIFFUSION_TRAINING_EXPERIMENTS_DIR = os.path.join(OUTPUT_DIR, 'training_runs')
DIFFUSION_VISUALIZATION_RESULTS_DIR = os.path.join(OUTPUT_DIR, 'visualizations')
TTC_FILTER_RESULTS_DIR = os.path.join(DANGER_GENERATION_RESULTS_DIR, 'ttc_filter_results')
GENERATED_DANGER_SCENES_DIR = os.path.join(DANGER_GENERATION_RESULTS_DIR, 'generated_scenes')
BENCHMARK_DIR = os.path.join(DANGER_GENERATION_RESULTS_DIR, 'benchmark')
ANALYSIS_RESULTS_DIR = os.path.join(OUTPUT_DIR, 'analysis')

SCENARIOS_PER_TYPE = 1000000
TOTAL_SCENARIOS = 20000000

# === 时间与场景契约（论文 Sec. IV-A）===
DISCRETE_SIZE = 10        # 10 Hz
PAST_TIME_HORIZON = 2     # 2 s 历史
FUTURE_TIME_HORIZON = 6   # 6 s 未来
NUM_PAST_POSES = DISCRETE_SIZE * PAST_TIME_HORIZON      # 20 帧
NUM_FUTURE_POSES = DISCRETE_SIZE * FUTURE_TIME_HORIZON  # 60 帧

NUM_AGENTS = 20
LANE_NUM = 40
LANE_POINTS_NUM = 50
ROUTE_LANES_NUM = 10
CROSSWALKS_NUM = 5
ROUTE_LANES_POINTS_NUM = 51
CROSSWALKS_POINTS_NUM = 31
QUERY_RADIUS = 50

# LANE-only 地图契约（预处理与编码共用的唯一来源）
MAP_FEATURES = ['LANE']
MAX_ELEMENTS = {'LANE': LANE_NUM}
MAX_POINTS = {'LANE': LANE_POINTS_NUM}
MAP_RADIUS = QUERY_RADIUS
INTERPOLATION = 'linear'

ROUTE_MODES = ('none', 'three_channel')
ROUTE_MODE = 'none'

# === 训练超参（论文 Table I）===
SEED = 42
EPOCHS = 100
BATCH_SIZE = 8
LEARNING_RATE = 1e-3
IN_CHANNELS = 9
OUT_CHANNELS = NUM_FUTURE_POSES * 2

DECAY_LR_EVERY = 10
DECAY_LR_FACTOR = 0.5
SHOW_EVERY = 100
VAL_EVERY = 5
VALIDATION_SPLIT = 0.1
TEST_SPLIT = 0.1

# === GNN + Transformer 架构（论文 Sec. IV-D）===
POLYLINE_FEATURE_DIM = IN_CHANNELS
EMBED_DIM = 128
NUM_HEADS = 8
FF_DIM = 256
NUM_LAYERS = 3
OUTPUT_DIM = OUT_CHANNELS
HIDDEN_DIM = 64
