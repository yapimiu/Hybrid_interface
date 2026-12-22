"""Оптическая проверка только на синтетических сегментах исходного анализатора."""
import json

import numpy as np
import pytest

from app.bci.photodiode import analyze_photodiode


def example(levels, noise=0., drift=0., onset_ms=8):
    rng = np.random.default_rng(42)
    time = np.arange(-100., 801., 4.)
    light = (time >= onset_ms) & (time < onset_ms + 100)
    segments = []
    for _ in range(5):
        for tile in rng.permutation(9):
            signal = rng.normal(100., noise, time.size) + time * drift + light * levels.get(tile, 0)
            samples = np.column_stack((light * (tile == 4) * 500, signal))
            segments.append({'stim_key': f'стимул_{tile}', 'eeg_samples': samples.tolist()})
    return {'epoch_time_ms': time.tolist(), 'epoch_segments': segments, 'target': 4}


@pytest.mark.parametrize('tile, amplitude', [(0, 100.), (8, -100.)])
@pytest.mark.parametrize('onset_ms', [-50, -32, 8, 28])
def test_selected_channel_both_polarities_independent_of_cue_and_expected(tile, amplitude, onset_ms):
    run = example({tile: amplitude}, noise=1., drift=.01, onset_ms=onset_ms)
    detected = analyze_photodiode(run, 1, expected=4)
    assert detected['status'] == 'detected' and detected['channel_0idx'] == 1
    assert detected['tile'] == tile and detected['matches'] is False
    assert detected['expected'] == 4
    assert detected['counts'] == {str(i): 5 for i in range(9)}
    assert detected['scores_uv'][str(tile)] == pytest.approx(100., abs=2.)
    assert analyze_photodiode(run, 1, expected=tile)['matches'] is True
    other = analyze_photodiode(run, 0)
    assert other['tile'] == 4 and other['matches'] is None
    json.dumps(detected, allow_nan=False)


@pytest.mark.parametrize('levels, noise, drift', [
    ({}, 0, 0), ({}, 3., 0), ({}, 0, 2.), (dict.fromkeys(range(9), 200), 2., 0),
    ({0: 10, 1: -10}, 0, 0), ({7: 100, 8: 80}, 1., 0),
])
def test_flat_noise_drift_common_light_or_ambiguous(levels, noise, drift):
    result = analyze_photodiode(example(levels, noise, drift), 1, expected=7)
    assert result['status'] == 'insufficient_evidence' and result['reason']
    assert result['tile'] is result['matches'] is None


def test_bad_epochs_do_not_count_towards_minimum_for_any_tile():
    run = example({2: 100})
    segment = next(s for s in run['epoch_segments'] if s['stim_key'] == 'стимул_0')
    segment['eeg_samples'][30][1] = float('nan')
    result = analyze_photodiode(run, 1)
    assert result['tile'] is None and result['counts']['0'] == 4
    json.dumps(result, allow_nan=False)
    assert analyze_photodiode(run, 2)['tile'] is None
    assert analyze_photodiode({}, 0)['tile'] is None


def test_inconsistent_responses_do_not_identify_a_tile():
    run = example({3: 100})
    hits = [s for s in run['epoch_segments'] if s['stim_key'] == 'стимул_3']
    for segment in hits[:2]:
        for row in segment['eeg_samples']:
            row[1] *= -1
    assert analyze_photodiode(run, 1)['tile'] is None
