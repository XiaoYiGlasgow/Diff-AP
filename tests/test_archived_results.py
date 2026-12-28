"""Archived results must reproduce the table values from saved per-scene data."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for folder in (REPO, REPO / 'models', REPO / 'utils', REPO / 'scripts'):
    sys.path.insert(0, str(folder))

import eval_v10_stratified as stratified
import eval_v10_threeway_closesubset as evaluation
import realism_jsd

RESULTS = REPO / 'results'
FULL = 'D_danger_s1_cap1_notvs'


def load(name):
    return json.loads((RESULTS / name).read_text())


class ArchivedResults(unittest.TestCase):
    def assert_summary(self, actual, expected):
        for key, value in expected.items():
            if isinstance(value, dict):
                self.assert_summary(actual[key], value)
            elif isinstance(value, float):
                np.testing.assert_allclose(actual[key], value, rtol=1e-9, err_msg=key)
            else:
                self.assertEqual(actual[key], value, key)

    def test_guidance_summaries_follow_from_scenes(self):
        for name in ('table_iii.json', 'table_vii.json'):
            payload = load(name)
            for summary in payload['summaries']:
                rows = payload['persample'][summary['name']]
                self.assert_summary(evaluation.summarize(summary['name'], rows), summary)

    def test_stratified_summary_follows_from_scenes(self):
        payload = load('table_v.json')
        summary = stratified.summarize(payload['persample'])
        self.assert_summary(summary, {k: payload[k] for k in ('groups', 'per_class', 'overall')})

    def test_stratified_scene_list_matches_results(self):
        scenes = json.loads(stratified.SCENE_LIST.read_text())
        rows = {r['gidx']: (r['cls'], r['pg_bin']) for r in load('table_v.json')['persample']}
        self.assertEqual({s['gidx']: (s['cls'], s['pg_bin']) for s in scenes}, rows)
        self.assertEqual(len(rows), 330)

    def test_realism_jsd(self):
        table_iii = realism_jsd.jsd_from_file(RESULTS / 'table_iii_ego_trajectories.npz')['overall']['jsd'][FULL]
        table_vi = realism_jsd.jsd_from_file(RESULTS / 'table_vi_ego_trajectories.npz')['overall']['jsd'][FULL]
        self.assertEqual([round(table_iii[m], 4) for m in realism_jsd.METRICS], [0.1321, 0.0764, 0.0770])
        self.assertEqual([round(table_vi[m], 4) for m in realism_jsd.METRICS], [0.1449, 0.0812, 0.1127])


if __name__ == '__main__':
    unittest.main()
