"""Проверка дочернего окна без настоящего PsychoPy, экрана или LSL."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.bci.stimulus_overlay import _label_layout, install_photodiode_overlay


@pytest.mark.parametrize('size', [(1920, 1080), (1366, 768), (1080, 1920), (1024, 768)])
def test_sensor_label_stays_outside_grid(size):
    layout = _label_layout(size, 1000)
    if size == (1024, 768):
        assert layout is None
        return
    (x, y), angle, width, height = layout
    if angle == 90:
        width, height = height, width
    assert x - width / 2 > 500 or y - height / 2 > 500
    assert x + width / 2 < size[0] / 2 and y + height / 2 < size[1] / 2


class Stimulus:
    def __init__(self):
        self.win = SimpleNamespace(size=(1920, 1080))
        self.grid = SimpleNamespace(size=3)

    def _apply_stim_control_meta(self, cmd):
        self._overlay_exp_index = cmd['experiment_index']


def test_sensor_label_follows_only_current_trial(tmp_path):
    def label(win, **kwargs):
        return SimpleNamespace(autoDraw=False, boundingBox=(180, 22), **kwargs)

    gui = SimpleNamespace(StimulusApp=Stimulus, visual=SimpleNamespace(TextStim=label),
                          config=SimpleNamespace(TILE_SIZE_PX=120, TILE_SPACING_PX=20, TILE_DISPLAY_SCALE=2.5))
    path = tmp_path / 'photodiode_live.json'
    install_photodiode_overlay(gui, path)
    app = gui.StimulusApp()
    status = app._sensor_label
    cmd = {'state': 'trial', 'experiment_index': 1}
    path.write_text(json.dumps({'trial': 1, 'text': 'Фотодиод · плитка 0'}))
    with patch('app.bci.stimulus_overlay.time.monotonic', side_effect=[1, 1.1, 1.3, 1.4, 1.6, 2, 3]):
        app._apply_stim_control_meta(cmd)
        assert status.autoDraw and status.text.endswith('0')
        path.write_text(json.dumps({'trial': 1, 'text': 'Фотодиод · плитка 8'}))
        app._apply_stim_control_meta(cmd)
        assert status.text.endswith('0')
        app._apply_stim_control_meta(cmd)
        assert status.text.endswith('8')
        cmd['experiment_index'] = 2
        app._apply_stim_control_meta(cmd)
        assert not status.autoDraw
        app._apply_stim_control_meta(cmd)
        assert not status.autoDraw
        path.write_text(json.dumps({'trial': 2, 'text': 'Фотодиод · сбор данных'}))
        app._apply_stim_control_meta(cmd)
        assert status.autoDraw and status.text.endswith('данных')
        app._apply_stim_control_meta({**cmd, 'state': 'paused'})
        assert not status.autoDraw
