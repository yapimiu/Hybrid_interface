"""Оптическая проверка в Qt без открытия потоков и запуска стимулятора."""
from unittest.mock import patch

import pytest
from PyQt5.QtWidgets import QApplication
from pylsl import StreamInfo

from app.viewer import SignalViewerWindow


@pytest.fixture
def panel():
    app = QApplication.instance() or QApplication([])
    with patch('app.viewer.LSLReceiver.start'):
        window = SignalViewerWindow()
    try:
        window.p300_panel.set_stream(StreamInfo('test', 'Signal', 2, 250), ['Photo', 'Cz'])
        window.experiment_panel.refresh()
        yield window.experiment_panel
    finally:
        window.close()
        app.processEvents()


def test_sensor_selection_resets_on_stream_change(panel):
    channel, expected = panel.photodiode_channel, panel.photodiode_expected
    assert channel.currentData() is None and not expected.isEnabled()
    assert 'Photo' in channel.itemText(1) and channel.itemData(1) == 0
    channel.setCurrentIndex(1)
    assert expected.isEnabled()
    expected.setCurrentIndex(expected.findData(8))
    panel.viewer.p300_panel.set_stream(StreamInfo('next', 'EEG', 1, 250), ['AUX'])
    with patch.object(panel.controller, 'start') as start:
        panel.start()  # раньше, чем сработает таймер refresh
        start.assert_not_called()
    assert channel.currentData() is None and expected.currentData() is None
    assert 'AUX' in channel.itemText(1) and not expected.isEnabled()


def test_optical_settings_locked_until_session_ends(panel):
    panel.photodiode_channel.setCurrentIndex(1)
    panel._reset_results(True)
    panel.controller._state('trial', 'Проба')
    assert not panel.photodiode_channel.isEnabled()
    assert not panel.photodiode_expected.isEnabled()
    panel.controller._state('stopped', 'Остановлено')
    assert panel.photodiode_channel.isEnabled() and panel.photodiode_expected.isEnabled()
    assert 'нет завершённых проб' in panel.photodiode_live.text()


def test_sensor_plan_and_result_separate_from_cue_and_auc(panel):
    panel.subject.setText('synthetic')
    panel.photodiode_channel.setCurrentIndex(1)
    panel.photodiode_expected.setCurrentIndex(panel.photodiode_expected.findData(0))
    with patch.object(panel.controller, 'start') as start:
        panel.start()
        plan = start.call_args.args[0]
        assert plan.photodiode_channel == plan.photodiode_expected == 0
        assert 'AUC' in panel.live.text()
        for row, (tile, expected, matches, text) in enumerate([
            (0, 0, True, 'Совпадение'), (8, 0, False, 'Расхождение'),
            (3, None, None, 'не указано'), (None, 0, None, 'Нет сигнала'),
        ]):
            panel.show_result({'trial': row + 1, 'target': 4, 'winner': 5,
                               'clean_counts': {'0': 6}, 'status': 'decision',
                               'photodiode': {'tile': tile, 'expected': expected,
                                              'matches': matches, 'reason': 'Нет сигнала'}})
            assert panel.table.item(row, 1).text() == '4'
            assert panel.table.item(row, 2).text() == '5'
            assert text in panel.table.item(row, 5).text() and text in panel.photodiode_live.text()
        panel.photodiode_channel.setCurrentIndex(0)
        panel.start()
        assert start.call_args.args[0].photodiode_expected is None
        assert panel.table.columnCount() == 5 and panel.photodiode_live.isHidden()
