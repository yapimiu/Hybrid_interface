"""Global diagnostics retain bounded state events without sensitive payloads."""
from unittest.mock import patch
from types import SimpleNamespace

import pytest
from PyQt5.QtWidgets import QApplication

from app.diagnostic_log import DiagnosticLog


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def test_log_is_bounded_copyable_and_clearable(app):
    log = DiagnosticLog()
    assert log.text.isReadOnly()
    for index in range(1600):
        log.append('EEG', f'event {index}')
    assert log.text.document().blockCount() == 1500
    assert 'event 0\n' not in log.text.toPlainText()
    log.copy_button.click()
    assert app.clipboard().text() == log.text.toPlainText()
    assert '[EEG] event 1599' in app.clipboard().text()
    log.clear_button.click()
    assert log.text.toPlainText() == ''


def test_experiment_log_does_not_copy_subject_archive_or_error_text(app):
    log = DiagnosticLog()
    log.experiment_state('failed', 'subject=private /private/subject/session EEG=123')
    assert 'сессия прервана' in log.text.toPlainText()
    assert 'subject' not in log.text.toPlainText()
    assert '/private' not in log.text.toPlainText()


def test_duplicate_events_are_suppressed_until_cleared(app):
    log = DiagnosticLog()
    log.append('P300', 'Нет источников')
    log.append('EEG', 'Поиск')
    log.append('P300', 'Нет источников')
    assert log.text.document().blockCount() == 2
    log.clear_button.click()
    log.append('P300', 'Нет источников')
    assert 'Нет источников' in log.text.toPlainText()


def test_child_lsl_failure_is_classified_without_raw_payload(app):
    from app.bci.controls import ProcessControls
    controls = ProcessControls()
    entries = []
    controls.diagnostic.connect(lambda source, message: entries.append(message))
    chunks = iter(['private-subject: LSL: не удалось соз', 'дать стрим /private/archive\n'])
    process = SimpleNamespace(readAllStandardOutput=lambda: next(chunks).encode('utf-8'))
    controls._read_process_output('stimulus', process)
    controls._read_process_output('stimulus', process)
    assert len(entries) == 1
    assert 'LSL не удалось создать стрим' in entries[0]
    assert 'private' not in entries[0]


@pytest.mark.parametrize('raw, expected', [
    ('Потоки событий не найдены. private', 'не найдены'),
    ('Найдено несколько потоков событий. private', 'несколько источников'),
    ('Нужен один поток маркеров private', 'точному имени'),
    ('/private/traceback', 'Ошибка открытия'),
])
def test_connection_failure_categories_do_not_expose_raw_text(app, raw, expected):
    from app.bci.panel import P300Panel
    panel = P300Panel()
    entries = []
    panel.diagnostic.connect(lambda source, message: entries.append(message))
    try:
        panel._connect_failed(raw, panel.connection_revision)
        assert expected in entries[0]
        assert 'private' not in entries[0]
    finally:
        panel.begin_shutdown()


def test_viewer_routes_metadata_events_without_samples_or_raw_messages(app):
    from app.viewer import SignalViewerWindow
    with patch('app.viewer.LSLReceiver.start'):
        window = SignalViewerWindow()
    try:
        window.receiver.diagnostic.emit('EEG', 'Повторный поиск')
        window.p300_panel.diagnostic.emit('P300', 'Подключение маркеров')
        window.component_controls.diagnostic.emit('Процессы', 'stimulus: запущен')
        window.experiment_panel.controller.state_changed.emit('failed', '/private/subject123')
        text = window.diagnostic_log.text.toPlainText()
        assert 'Повторный поиск' in text
        assert 'Подключение маркеров' in text
        assert 'stimulus: запущен' in text
        assert '/private' not in text
        assert window.tabs.tabText(window.tabs.indexOf(window.diagnostic_log)) == 'Журнал'
    finally:
        window.close()
