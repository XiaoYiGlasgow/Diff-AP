#!/usr/bin/env python3
"""Realism metrics of Tables III and VI: JSD between generated and recorded ego motion.

Three per-frame ego quantities are compared at 10 Hz: speed, the magnitude of its change
per second, and the magnitude of the heading change between consecutive displacements.
Each quantity uses 40 bins shared by all configurations, the recorded data and all
interaction types. Heading changes use frames in which both adjacent steps reach 0.5 m/s
in every trajectory being compared. JSD uses the natural logarithm.

Usage:
    python scripts/realism_jsd.py results/table_iii_ego_trajectories.npz
    python scripts/realism_jsd.py results/table_vi_ego_trajectories.npz
"""
import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np

DT = 0.1
BINS = 40
MIN_SPEED = 0.5
TYPES = ('oncoming', 'same', 'agent_slow')
METRICS = ('speed', 'acceleration', 'heading_change')


def _direction(future: np.ndarray):
    step = future[-1, :2] - future[0, :2]
    length = float(np.linalg.norm(step))
    return (step / length if length > 1e-6 else step), length


def classify(ego_future: np.ndarray, key_future: np.ndarray) -> str:
    """Interaction type from the recorded 6 s displacement directions."""
    key_dir, key_length = _direction(key_future)
    if key_length < 3.0:
        return 'agent_slow'
    ego_dir, _ = _direction(ego_future)
    angle = np.degrees(np.arccos(np.clip(float(ego_dir @ key_dir), -1, 1)))
    return 'same' if angle < 45 else ('cross' if angle < 135 else 'oncoming')


def _histogram(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts = np.histogram(values, edges)[0].astype(float) + 1e-9
    return counts / counts.sum()


def _divergence(p: np.ndarray, q: np.ndarray) -> float:
    mid = (p + q) / 2
    return float(0.5 * (np.dot(p, np.log(p / mid)) + np.dot(q, np.log(q / mid))))


def ego_jsd(generated: Dict[str, np.ndarray], recorded: np.ndarray, classes: np.ndarray) -> dict:
    """JSD per group and configuration from (scenes, 60, 2) displacement arrays."""
    names, arrays = list(generated), [*generated.values(), recorded]
    speeds = [(np.linalg.norm(x, axis=-1) / DT).astype(np.float64) for x in arrays]
    moving = np.logical_and.reduce([v >= MIN_SPEED for v in speeds])
    moving = moving[:, 1:] & moving[:, :-1]
    turns = [np.diff(np.arctan2(x[..., 1], x[..., 0]), axis=-1) for x in arrays]
    metrics = dict(
        speed=speeds,
        acceleration=[np.abs(np.diff(v, axis=-1)) / DT for v in speeds],
        heading_change=[np.where(moving, np.abs(np.arctan2(np.sin(d), np.cos(d))), np.nan)
                        for d in turns],
    )
    edges = {key: np.linspace(min(np.nanmin(x) for x in seq), max(np.nanmax(x) for x in seq), BINS + 1)
             for key, seq in metrics.items()}
    results = {}
    for group in (*TYPES, 'cross', 'overall'):
        mask = np.ones(len(classes), dtype=bool) if group == 'overall' else classes == group
        if not mask.any():
            continue
        jsd: Dict[str, Dict[str, float]] = {name: {} for name in names}
        for key, seq in metrics.items():
            samples = [x[mask][np.isfinite(x[mask])] for x in seq]
            if not all(len(x) for x in samples):
                for name in names:
                    jsd[name][key] = float('nan')
                continue
            hists = [_histogram(x, edges[key]) for x in samples]
            for name, hist in zip(names, hists):
                jsd[name][key] = _divergence(hist, hists[-1])
        results[group] = dict(n=int(mask.sum()), jsd=jsd)
    return results


def jsd_from_file(path: Path) -> dict:
    with np.load(path) as data:
        arrays = {key: data[key] for key in data.files}
    recorded, classes = arrays.pop('gt'), arrays.pop('classes')
    arrays.pop('gidx', None)
    return ego_jsd(arrays, recorded, classes)


def print_jsd(results: dict) -> None:
    print(f'{"group":>11} {"n":>4}  {"configuration":<24}' + ''.join(f'{m:>16}' for m in METRICS))
    for group, row in results.items():
        for name, values in row['jsd'].items():
            print(f'{group:>11} {row["n"]:>4}  {name:<24}' + ''.join(f'{values[m]:>16.4f}' for m in METRICS))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('trajectories', type=Path, help='npz with gt, classes and one array per configuration')
    parser.add_argument('--json', type=Path, help='also write the results to this file')
    args = parser.parse_args()
    results = jsd_from_file(args.trajectories)
    print_jsd(results)
    if args.json:
        args.json.write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
