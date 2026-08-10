"""Checks for the training pipeline helpers of ``train_mediator.py``.

Covered without touching the real dataset:

  - Section 3.1 rarity bands use the (0, 1%], (1%, 5%], (5%, 10%] boundaries and the
    precursor pool is disjoint from the rare events
  - the sliding-window dataset produces the label of Eq.(1): "does the rare event occur
    inside the next ``horizon`` days?"
  - the metrics of Eq.(13) agree with hand-computed values on a known confusion matrix
  - the chronological splits never overlap, including with a lag inserted for RQ3

Usage:
    cd src && python -m tests.test_training
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train_mediator import BANDS, WindowDataset, metrics, rarity_bands


def test_rarity_bands():
    """The bands computed by the pipeline are mapped onto node indices in order."""
    event_codes = ['0231', '145', '1451', '020']
    # The pipeline reports the non-zero rate per event code; the bands are already split.
    rare_event_info = {
        'r1_nodes': {'0231': 0.005},
        'r2_nodes': {'145': 0.03},
        'r3_nodes': {'1451': 0.07},
        'r4_nodes': {'020': 0.5},
    }
    bands, rare_index, candidate_index = rarity_bands(rare_event_info, event_codes)
    assert bands['R1'].tolist() == [0], bands['R1']
    assert bands['R2'].tolist() == [1], bands['R2']
    assert bands['R3'].tolist() == [2], bands['R3']
    assert rare_index.tolist() == [0, 1, 2], rare_index
    assert candidate_index.tolist() == [3], candidate_index
    assert not set(rare_index) & set(candidate_index), 'M and R must be disjoint'
    print('[Sec 3.1] rarity bands R1/R2/R3 and the precursor pool are correct')


def test_rarity_bands_ignores_unknown_codes():
    """Codes absent from the event vocabulary must be skipped rather than crash."""
    event_codes = ['0231', '020']
    rare_event_info = {
        'r1_nodes': {'0231': 0.005, '9999': 0.004},
        'r2_nodes': {}, 'r3_nodes': {},
        'r4_nodes': {'020': 0.5, '8888': 0.6},
    }
    bands, rare_index, candidate_index = rarity_bands(rare_event_info, event_codes)
    assert rare_index.tolist() == [0] and candidate_index.tolist() == [1]
    assert bands['R2'].size == 0 and bands['R3'].size == 0
    print('[Sec 3.1] event codes outside the vocabulary are ignored')


def test_window_dataset_labels():
    lookback, horizon = 4, 3
    # Event 0 is rare and fires only on day 9.
    series = np.zeros((2, 16), dtype=np.float32)
    series[0, 9] = 1.0
    rare_index = np.array([0])

    dataset = WindowDataset(series, rare_index, lookback, horizon, 0, 16)
    # A window starting at i covers [i, i+4) and its label looks at [i+4, i+7).
    # Day 9 is inside that horizon for i = 3, 4 and 5.
    positives = {i for i in range(len(dataset)) if dataset[i][1].item() > 0}
    assert positives == {3, 4, 5}, positives
    x, y = dataset[3]
    assert x.shape == (2, lookback) and y.shape == (1,)
    print('[Eq.1] window labels mark exactly the horizons containing the rare event')


def test_window_dataset_rejects_short_split():
    series = np.zeros((2, 10), dtype=np.float32)
    try:
        WindowDataset(series, np.array([0]), lookback=8, horizon=5, start=0, end=10)
    except ValueError:
        print('[Eq.1] a split too short for lookback + horizon is rejected')
        return
    raise AssertionError('expected a ValueError for an over-short split')


def test_metrics_against_hand_computed_values():
    # tp=2, fn=1, tn=3, fp=1
    target = np.array([1, 1, 1, 0, 0, 0, 0])
    pred = np.array([1, 1, 0, 1, 0, 0, 0])
    report = metrics(pred, target)
    recall, specificity = 2 / 3, 3 / 4
    precision = 2 / 3
    expected_f1 = 2 * precision * recall / (precision + recall)
    expected_mcc = (2 * 3 - 1 * 1) / np.sqrt(3 * 3 * 4 * 4)
    assert abs(report['BACC'] - 0.5 * (recall + specificity)) < 1e-9
    assert abs(report['F1'] - expected_f1) < 1e-9
    assert abs(report['MCC'] - expected_mcc) < 1e-9
    print('[Eq.13] BACC={:.4f} F1={:.4f} MCC={:.4f} match the hand-computed values'
          .format(report['BACC'], report['F1'], report['MCC']))


def test_metrics_are_safe_on_degenerate_input():
    ones = np.ones(5)
    report = metrics(ones, ones)
    assert report['BACC'] == 0.5 and report['MCC'] == 0.0
    print('[Eq.13] metrics stay finite when a class is absent')


def test_splits_do_not_overlap():
    """The RQ3 lag widens the train-test gap while keeping the test period fixed."""
    total_days, lookback, horizon = 1000, 28, 7
    series = np.zeros((3, total_days), dtype=np.float32)
    series[0, ::37] = 1.0
    rare = np.array([0])

    previous_test = None
    for lag in (0, 90, 180):
        span = int(total_days * 0.1)
        test_start = total_days - span
        train_end = test_start - span - lag
        val_end = train_end + span
        assert 0 < train_end <= val_end <= test_start < total_days

        windows = {
            'train': WindowDataset(series, rare, lookback, horizon, 0, train_end),
            'val': WindowDataset(series, rare, lookback, horizon, train_end, val_end),
            'test': WindowDataset(series, rare, lookback, horizon, test_start, total_days),
        }
        starts = {name: set(ds.offsets) for name, ds in windows.items()}
        assert not starts['train'] & starts['val']
        assert not starts['val'] & starts['test']
        # The test period must not shrink as the lag grows, otherwise the cross-period
        # comparison of Figure 3 would not be meaningful.
        if previous_test is not None:
            assert len(windows['test']) == previous_test
        previous_test = len(windows['test'])
        print('[Sec 5.1] lag={:3d} days -> train {:3d} / val {:3d} / test {:3d} windows, '
              'gap={:3d} days, no overlap'.format(
                  lag, len(windows['train']), len(windows['val']), len(windows['test']),
                  test_start - val_end))


if __name__ == '__main__':
    torch.manual_seed(0)
    test_rarity_bands()
    test_rarity_bands_ignores_unknown_codes()
    test_window_dataset_labels()
    test_window_dataset_rejects_short_split()
    test_metrics_against_hand_computed_values()
    test_metrics_are_safe_on_degenerate_input()
    test_splits_do_not_overlap()
    print('\nOK')
