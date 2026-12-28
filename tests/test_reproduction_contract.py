"""Regression checks for the public data and evaluation interfaces."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
for folder in (REPO, REPO / 'models', REPO / 'utils', REPO / 'preprocessing', REPO / 'scripts'):
    sys.path.insert(0, str(folder))

import build_danger_pairs as pairs
import eval_v10_ablation as ablation
import eval_v10_threeway_closesubset as evaluation
import train_diffusion_gnn_trans as training


class ReproductionContract(unittest.TestCase):
    def test_fresh_pair_keeps_positions_and_current_key_state(self):
        states = [
            SimpleNamespace(
                rear_axle=SimpleNamespace(x=0.5 * i, y=0.0, heading=0.0),
                dynamic_car_state=SimpleNamespace(rear_axle_velocity_2d=SimpleNamespace(x=5.0, y=0.0)),
            )
            for i in range(1, 61)
        ]
        scenario = SimpleNamespace(get_ego_future_trajectory=lambda **_: iter(states))
        ego_future = pairs.extract_ego_future(scenario, 0.0, 0.0, 0.0)
        ego_history = np.zeros((40, 5), dtype=np.float32)
        key_history = ego_history.copy()
        key_history[:, 0] = 5.0
        key_future = ego_future.copy()
        key_future[:, 0] += 5.0
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pair = pairs.save_danger_pair(
                'test', ego_history, ego_future, key_history, key_future, [],
                dict(agent_id=1, lon_ttc=2.0, lat_ttc=2.0), 0.0, root,
            )
            pd.DataFrame([dict(POLYLINE_FEATURES=np.zeros((1, 12)), TRAJ_ID_TO_INDICES={})]).to_pickle(
                root / 'features_test.pkl'
            )
            with patch.object(training, '_build_graph_data_fn', return_value=None):
                result = training._load_single_sample((str(pair), str(root), True, True))

        np.testing.assert_allclose(result['gt_increments'].reshape(60, 2)[:, 0], 0.5)
        np.testing.assert_allclose(result['joint_increments'][120:].reshape(60, 2)[:, 0], 0.5)
        np.testing.assert_array_equal(result['ego_future_gt'], ego_future)
        np.testing.assert_array_equal(result['agent_history'], key_history)
        np.testing.assert_array_equal(result['agent_future_gt'], key_future)

    def test_missing_key_frame_does_not_become_ground_truth(self):
        obj = SimpleNamespace(track_token='key', center=SimpleNamespace(x=5.0, y=0.0, heading=0.0))
        frames = [[obj] for _ in range(60)]
        scenario = SimpleNamespace(get_future_tracked_objects=lambda **_: iter(frames))
        history = {'key': np.zeros((40, 5), dtype=np.float32)}
        self.assertEqual(pairs.extract_agent_futures(scenario, history, 0.0, 0.0, 0.0)['key'].shape, (60, 5))
        frames[20] = []
        self.assertNotIn('key', pairs.extract_agent_futures(scenario, history, 0.0, 0.0, 0.0))

    def test_contact_rates_have_distinct_denominators(self):
        base = dict(danger=0, offr=0, ag_offr=0, ac_mx=0, ac_ex=0, sp_mx=0, tmin=9)
        rows = [
            dict(base, gg=1, coll=True, present_gap=6, gt_min=4),
            dict(base, gg=2, coll=True, present_gap=4, gt_min=2),
            dict(base, gg=4, coll=False, present_gap=6, gt_min=4),
        ]
        metrics = evaluation.summarize('test', rows)['close_contact_proxy']
        self.assertEqual(metrics['threshold_m'], 3.125)
        for name, expected in [('absolute', (2, 3)), ('filtered', (1, 3)), ('safe_to_contact', (1, 2))]:
            self.assertEqual((metrics[name]['numerator'], metrics[name]['denominator']), expected)
        self.assertIsNone(evaluation.rate_with_wilson(0, 0)['rate'])

    def test_resume_requires_matching_signature(self):
        with tempfile.TemporaryDirectory() as directory:
            part = Path(directory) / 'part.json'
            self.assertIsNone(ablation.read_part(part, 'current'))
            ablation.write_json(part, dict(run_signature='previous', summary={}, per=[]))
            self.assertIsNone(ablation.read_part(part, 'current'))
            self.assertIsNotNone(ablation.read_part(part, 'previous'))


if __name__ == '__main__':
    unittest.main()
