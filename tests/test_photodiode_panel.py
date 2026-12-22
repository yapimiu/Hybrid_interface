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
    channel = panel.photodiode_channel
    assert channel.currentData() is None
    assert 'Photo' in channel.itemText(1) and channel.itemData(1) == 0
    channel.setCurrentIndex(1)
    panel.subject.setText('synthetic')
    panel.viewer.p300_panel.set_stream(StreamInfo('next', 'EEG', 1, 250), ['AUX'])
    with patch.object(panel.controller, 'start') as start:
        panel.start()  # раньше, чем сработает таймер refresh
        start.assert_not_called()
    assert channel.currentData() is None
    assert 'AUX' in channel.itemText(1)


def test_optical_settings_locked_until_session_ends(panel):
    panel.photodiode_channel.setCurrentIndex(1)
    panel._reset_results(True)
    panel.controller._state('trial', 'Проба')
    assert not panel.photodiode_channel.isEnabled()
    panel.controller._state('stopped', 'Остановлено')
    assert panel.photodiode_channel.isEnabled()
    assert 'нет завершённых проб' in panel.photodiode_live.text()


def test_preview_is_replaced_by_final_result_and_cleared_on_interruption(panel):
    panel._reset_results(True)
    controller = panel.controller
    controller._state('trial', 'Проба')
    controller.photodiode_updated.emit(1, {'tile': None, 'text': 'Фотодиод · сбор данных 1/2'})
    assert panel.table.horizontalHeaderItem(5).text() == 'Плитка датчика'
    assert panel.table.horizontalHeaderItem(6).text() == 'Статус датчика'
    assert panel.table.item(0, 5).text() == '—'
    assert '1/2' in panel.photodiode_live.text() and '1/2' in panel.table.item(0, 6).text()
    controller.photodiode_updated.emit(1, {'tile': 0, 'text': 'Фотодиод · плитка 0 (предварительно)'})
    assert panel.table.item(0, 5).text() == '0'
    assert 'предварительно' in panel.photodiode_live.text()
    result = {'trial': 1, 'target': 3, 'winner': 4, 'clean_counts': {'0': 6}, 'status': 'decision',
              'photodiode': {'tile': 8, 'expected': None, 'matches': None}}
    controller.results.append(result)
    controller.trial_finished.emit(result)
    assert panel.table.rowCount() == 1 and panel.table.item(0, 5).text() == '8'
    assert 'предварительно' not in panel.photodiode_live.text()
    controller.index = 1
    controller.photodiode_updated.emit(2, {'tile': None, 'text': 'Фотодиод · сбор данных 0/2'})
    assert panel.table.item(1, 5).text() == '—' and 'плитка 8' not in panel.photodiode_live.text()
    controller._state('failed', 'Ошибка')
    controller.photodiode_updated.emit(2, {'tile': 5, 'text': 'Фотодиод · плитка 5 (предварительно)'})
    assert panel.table.rowCount() == 1 and panel.table.item(0, 5).text() == '8'
    assert 'прервана' in panel.photodiode_live.text()


def test_sensor_plan_and_result_separate_from_cue_and_auc(panel):
    panel.subject.setText('synthetic')
    panel.photodiode_channel.setCurrentIndex(1)
    assert not hasattr(panel, 'photodiode_expected')
    with patch.object(panel.controller, 'start') as start:
        panel.start()
        plan = start.call_args.args[0]
        assert plan.photodiode_channel == 0 and plan.photodiode_expected is None
        assert 'AUC' in panel.live.text()
        for row, tile in enumerate([0, 8, None]):
            panel.show_result({'trial': row + 1, 'target': 4, 'winner': 5,
                               'clean_counts': {'0': 6}, 'status': 'decision',
                               'photodiode': {'tile': tile, 'expected': None,
                                              'matches': None, 'reason': 'Нет сигнала'}})
            assert panel.table.item(row, 1).text() == '4'
            assert panel.table.item(row, 2).text() == '5'
            assert panel.table.item(row, 5).text() == (str(tile) if tile is not None else '—')
            status = 'Определена' if tile is not None else 'Нет сигнала'
            assert status in panel.table.item(row, 6).text()
            assert (f'плитка {tile}' if tile is not None else status) in panel.photodiode_live.text()
        panel.photodiode_channel.setCurrentIndex(0)
        panel.start()
        assert start.call_args.args[0].photodiode_expected is None
        assert panel.table.columnCount() == 5 and panel.photodiode_live.isHidden()


def test_demo_uses_synthetic_signal_without_stream_or_archive(panel):
    from app.bci.photodiode_demo import PhotodiodeDemo

    panel.viewer.p300_panel.disconnected()
    panel.refresh()
    channel = panel.photodiode_channel
    assert channel.isEnabled() and 'Ожидание' in channel.currentText()
    with patch.object(panel, 'open_demo') as open_demo:
        channel.setCurrentIndex(1)
        channel.activated.emit(1)
        open_demo.assert_called_once()
        assert channel.currentIndex() == 0 and channel.currentData() is None
    with patch.object(panel.controller, 'start') as start:
        panel.demo_button.click()
        demo = panel.findChild(PhotodiodeDemo)
        assert demo.timer.isActive()
        demo.timer.stop()
        assert demo.table.item(0, 1).text() == '—'
        for _ in range(17):
            demo.step()
        assert demo.table.item(0, 1).text() == str(demo.actual)
        assert demo.table.item(0, 2).text() == 'Предварительно'
        for _ in range(27):
            demo.step()
        assert demo.table.item(0, 1).text() == str(demo.actual)
        assert demo.table.item(0, 2).text() == 'Совпадение'
        demo.restart()
        assert demo.timer.isActive() and demo.table.item(0, 1).text() == '—'
        demo.close()
        assert not demo.timer.isActive()
        start.assert_not_called()
        assert panel.controller.writer is None and panel.table.rowCount() == 0
