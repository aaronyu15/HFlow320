"""Regression checks for the HFlow320 half-open scoring contract."""

import argparse
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hflow320_eval_utils import (
    canonical_mask_hash,
    center_crop_mask,
    common_support_masked_metrics,
    event_mask_from_xy,
    fixed_input_event_bounds,
    load_target_interval_event_mask,
    masked_flow_metrics_numpy,
    resolve_target_interval_bounds,
)


def metric_checks():
    active = event_mask_from_xy([0, 3, 3, 9], [0, 1, 1, 9], 4, 5)
    assert active.shape == (4, 5)
    assert active.sum() == 2 and active[0, 0] and active[1, 3]
    cropped = center_crop_mask(active, (2, 3))
    assert cropped.shape == (2, 3) and cropped.sum() == 1

    target = np.zeros((2, 4, 5), dtype=np.float32)
    prediction = target.copy()
    target[0, 0, 0] = target[0, 1, 3] = 100.0
    prediction[0, 0, 0] = 104.0
    prediction[0, 1, 3] = 103.0
    valid = np.ones((4, 5), dtype=bool)
    metrics = masked_flow_metrics_numpy(prediction, target, valid, active)
    assert metrics['support_pixels'] == 2 and metrics['epe'] == 3.5
    # Exactly 3 px is not an outlier. Four px is >3 px but not >5% of 100 px.
    assert metrics['strict_gt3_pct'] == 50.0
    assert metrics['outlier_pct'] == 0.0
    assert np.isclose(metrics['aae_deg'], np.degrees(np.arccos(0.999)), atol=1e-4)
    empty = masked_flow_metrics_numpy(prediction, target, ~valid, active)
    assert empty['support_pixels'] == 0 and np.isnan(empty['strict_gt3_pct'])
    common = common_support_masked_metrics(prediction, target, valid, active, (2, 3))
    assert common['support_pixels'] == 1
    assert common['canonical_mask_hash'] == canonical_mask_hash(cropped)


EVENTS = {
    'x': np.array([0, 2, 3, 4, 0], dtype=np.uint16),
    'y': np.array([0, 1, 2, 2, 3], dtype=np.uint16),
    't': np.array([10, 20, 30, 30, 40], dtype=np.uint64),
    'p': np.array([0, 1, 0, 1, 0], dtype=np.uint8),
}
TIMESTAMPS = {
    'event_start': np.array([20, 30, 40, 21]),
    'event_end': np.array([30, 40, 41, 30]),
}
INDICES = {
    'frame_event_start': np.array([1, 2, 4, 2]),
    'frame_event_end': np.array([2, 4, 5, 2]),
}
EXPECTED = [(1, 2), (2, 4), (4, 5), (2, 2)]


def assert_bounds(event_h5, indexed, times):
    for i, expected in enumerate(EXPECTED):
        assert resolve_target_interval_bounds(indexed, event_h5, i) == expected
        assert resolve_target_interval_bounds(times, event_h5, i) == expected
        window = int(TIMESTAMPS['event_end'][i] - TIMESTAMPS['event_start'][i])
        assert fixed_input_event_bounds(
            event_h5['events/t'], float(TIMESTAMPS['event_end'][i]), window, expected[1],
        ) == expected

    # A fixed model window can be shorter than the stored target interval.
    assert fixed_input_event_bounds(event_h5['events/t'], 30, 9, 2) == (2, 2)
    a, b = resolve_target_interval_bounds(indexed, event_h5, 0)
    m = event_mask_from_xy(event_h5['events/x'][a:b], event_h5['events/y'][a:b], 4, 5)
    assert m.sum() == 1 and m[1, 2] and not m[2, 3] and not m[2, 4]
    for end in (-1, 3, 6):  # invalid, contains boundary time, invalid
        try:
            fixed_input_event_bounds(event_h5['events/t'], 30, 10, end)
        except ValueError:
            continue
        raise AssertionError(f"Invalid end {end} was accepted")


def prefixed(prefix, values):
    return {f"{prefix}/{key}": value for key, value in values.items()}


def write_group(h5, group_name, values):
    group = h5.create_group(group_name)
    for key, value in values.items():
        group.create_dataset(key, data=value)


def hdf5_checks(h5py):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        e, i, t = (root/name for name in ('events.h5', 'indexed.h5', 'timestamps.h5'))
        with h5py.File(e, 'w') as f:
            write_group(f, 'events', EVENTS)
        with h5py.File(i, 'w') as f:
            write_group(f, 'flow', INDICES | TIMESTAMPS)
        with h5py.File(t, 'w') as f:
            write_group(f, 'flow', TIMESTAMPS)
        with h5py.File(e) as eh, h5py.File(i) as ih, h5py.File(t) as th:
            assert_bounds(eh, ih, th)
        for frame_idx, (a, b) in enumerate(EXPECTED):
            mask1 = load_target_interval_event_mask(str(e), str(i), frame_idx, 4, 5)
            mask2 = load_target_interval_event_mask(str(e), str(t), frame_idx, 4, 5)
            assert mask1['start_idx'] == a and mask1['end_idx'] == b
            assert mask1['event_count'] == mask2['event_count'] == b - a
            assert np.array_equal(mask1['mask'], mask2['mask'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--require-hdf5', action='store_true')
    args = parser.parse_args()
    metric_checks()
    assert_bounds(prefixed('events', EVENTS), prefixed('flow', INDICES), prefixed('flow', TIMESTAMPS))
    print('PASS: NumPy metric and in-memory half-open boundary regressions')
    try:
        import h5py
    except ImportError:
        if args.require_hdf5:
            raise
        print('SKIP: HDF5 round-trip (h5py unavailable)')
    else:
        hdf5_checks(h5py)
        print('PASS: HDF5 round-trip for stored bounds and timestamp fallback')


if __name__ == '__main__':
    main()
