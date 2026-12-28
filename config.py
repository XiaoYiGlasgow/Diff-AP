"""Diff-AP  Global Configuration.

 Assessment, training and tabulation of default catalogues in the warehouse(data/, checkpoints/, eval_results/, outputs/),
Yes, I can. DIFFSVO_DATA_DIR / DIFFSVO_CKPT_DIR / DIFFSVO_RESULTS_DIR / DIFFSVO_OUTPUT_DIR Rewrite.
 From nuPlan  Set the following two variables when the original data set is built:

    export NUPLAN_DATA_ROOT=/path/to/nuplan-v1.1/splits/train_pittsburgh
    export NUPLAN_MAP_ROOT=/path/to/nuplan/dataset/maps

nuPlan  Original Data From nuplan.org  downloading;weights and benchmark  See you on the download. README.
"""
import os

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = REPO_ROOT  #  Compatibility with old name


def _env(name, default):
    return os.environ.get(name) or default


# === nuPlan  Original data (permit permission))===
NUPLAN_DEVKIT_ROOT = _env('NUPLAN_DEVKIT_ROOT', os.path.join(os.path.dirname(REPO_ROOT), 'nuplan-devkit'))
DATA_PATH = _env('NUPLAN_DATA_ROOT', os.path.join(NUPLAN_DEVKIT_ROOT, 'nuplan/dataset/nuplan-v1.1/splits/train_pittsburgh'))
MAP_PATH = _env('NUPLAN_MAP_ROOT', os.path.join(NUPLAN_DEVKIT_ROOT, 'nuplan/dataset/maps'))
SENSOR_PATH = _env('NUPLAN_SENSOR_ROOT', os.path.join(NUPLAN_DEVKIT_ROOT, 'nuplan/dataset/nuplan-v1.1/sensor_blobs'))
MAP_VERSION = 'nuplan-maps-v1.0'

# === This warehouse’s catalogue ===
DATA_DIR = _env('DIFFSVO_DATA_DIR', os.path.join(REPO_ROOT, 'data'))
CHECKPOINT_DIR = _env('DIFFSVO_CKPT_DIR', os.path.join(REPO_ROOT, 'checkpoints'))
EVAL_RESULTS_DIR = _env('DIFFSVO_RESULTS_DIR', os.path.join(REPO_ROOT, 'eval_results'))
OUTPUT_DIR = _env('DIFFSVO_OUTPUT_DIR', os.path.join(REPO_ROOT, 'outputs'))

#  Main model weights (see downloading mode) README)
MAIN_CHECKPOINT = os.path.join(CHECKPOINT_DIR, 'best_model.pt')

#  Preprocessing products
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed_data')
PROCESSED_DATA_BY_TYPE_DIR = os.path.join(DATA_DIR, 'processed_data_by_type')
PROCESSED_FEATURES_DIR = os.path.join(DATA_DIR, 'processed_features_speed_full')
DANGER_PAIR_SCENARIOS_DIR = os.path.join(DATA_DIR, 'danger_pair_scenarios')
DANGER_PAIR_DIR = os.path.join(DATA_DIR, 'danger_pairs_speed_full')
PAIR_SCHEMA_VERSION = 2  # absolute future states and histories ending at the recorded anchor
NEW_DANGER_PAIR_DIR = DANGER_PAIR_DIR
DIFFUSION_PROCESSED_DATA_DIR = PROCESSED_FEATURES_DIR
SAVE_PATH = PROCESSED_DATA_DIR
TRAIN_PATH = os.path.join(PROCESSED_DATA_BY_TYPE_DIR, 'processed_medium_magnitude_speed')
TEST_PATH = TRAIN_PATH
WEIGHT_PATH = os.path.join(DATA_DIR, 'model_weights')

#  Experiment Output
DANGER_GENERATION_RESULTS_DIR = os.path.join(OUTPUT_DIR, 'danger_generation')
DIFFUSION_TRAINING_GNN_TRANS_DIR = os.path.join(CHECKPOINT_DIR, 'diffusion_training_gnn_trans')
DIFFUSION_TRAINING_EXPERIMENTS_DIR = os.path.join(OUTPUT_DIR, 'training_runs')
DIFFUSION_VISUALIZATION_RESULTS_DIR = os.path.join(OUTPUT_DIR, 'visualizations')
TTC_FILTER_RESULTS_DIR = os.path.join(DANGER_GENERATION_RESULTS_DIR, 'ttc_filter_results')
GENERATED_DANGER_SCENES_DIR = os.path.join(DANGER_GENERATION_RESULTS_DIR, 'generated_scenes')
BENCHMARK_DIR = os.path.join(DANGER_GENERATION_RESULTS_DIR, 'benchmark')
ANALYSIS_RESULTS_DIR = os.path.join(OUTPUT_DIR, 'analysis')

SCENARIOS_PER_TYPE = 1000000
TOTAL_SCENARIOS = 20000000

# ===  Time and scene contract ===
DISCRETE_SIZE = 10        # 10 Hz
PAST_TIME_HORIZON = 2     # 2 s  History
FUTURE_TIME_HORIZON = 6   # 6 s  Future
NUM_PAST_POSES = DISCRETE_SIZE * PAST_TIME_HORIZON      # 20  Frame
NUM_FUTURE_POSES = DISCRETE_SIZE * FUTURE_TIME_HORIZON  # 60  Frame

NUM_AGENTS = 20
LANE_NUM = 40
LANE_POINTS_NUM = 50
ROUTE_LANES_NUM = 10
CROSSWALKS_NUM = 5
ROUTE_LANES_POINTS_NUM = 51
CROSSWALKS_POINTS_NUM = 31
QUERY_RADIUS = 50

# LANE-only  Map compact (pre-processing and coding only))
MAP_FEATURES = ['LANE']
MAX_ELEMENTS = {'LANE': LANE_NUM}
MAX_POINTS = {'LANE': LANE_POINTS_NUM}
MAP_RADIUS = QUERY_RADIUS
INTERPOLATION = 'linear'

ROUTE_MODES = ('none', 'three_channel')
ROUTE_MODE = 'none'

# ===  Model input output dimension (training superspectrum) docs/REPRODUCE.md The training orders.)===
IN_CHANNELS = 9
OUT_CHANNELS = NUM_FUTURE_POSES * 2

# === GNN + Transformer  Structure (paper) Sec. IV-C)===
POLYLINE_FEATURE_DIM = IN_CHANNELS
EMBED_DIM = 128
NUM_HEADS = 8
FF_DIM = 256
NUM_LAYERS = 3
OUTPUT_DIM = OUT_CHANNELS
HIDDEN_DIM = 64
