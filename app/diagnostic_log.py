"""Bounded GUI diagnostics; callers supply metadata, never samples or raw output."""
from datetime import datetime
from collections import OrderedDict
import time

from PyQt5.QtWidgets import QApplication, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget


def stream_description(info):
    """Only public stream name/type, without XML, channel labels or source IDs."""
    def clean(value):
        return ''.join(char for char in str(value) if char.isprintable())[:120]
    return f'{clean(info.name())} ({clean(info.type())})'


class DiagnosticLog(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._recent = OrderedDict()
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel('Журнал текущего запуска. EEG, маркеры, пути и вывод внешних программ не записываются.'))
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.document().setMaximumBlockCount(1500)
        layout.addWidget(self.text)
        row = QHBoxLayout()
        self.copy_button = QPushButton('Копировать журнал')
        self.copy_button.clicked.connect(self.copy)
        self.clear_button = QPushButton('Очистить')
        self.clear_button.clicked.connect(self.clear)
        row.addWidget(self.copy_button)
        row.addWidget(self.clear_button)
        row.addStretch()
        layout.addLayout(row)

    def append(self, source, message):
        source = ' '.join(str(source).split())[:40]
        message = ' '.join(str(message).split())[:500]
        key = (source, message)
        now = time.monotonic()
        if key in self._recent and now - self._recent[key] < 5:
            return
        self._recent[key] = now
        self._recent.move_to_end(key)
        if len(self._recent) > 128:
            self._recent.popitem(last=False)
        self.text.appendPlainText(f'{datetime.now().astimezone().isoformat(timespec="seconds")} [{source}] {message}')

    def clear(self):
        self._recent.clear()
        self.text.clear()

    def copy(self):
        QApplication.clipboard().setText(self.text.toPlainText())

    def experiment_state(self, state, _message):
        # Controller messages may contain archive paths and subject identifiers.
        states = {'preparing': 'Подготовка', 'connecting': 'Подключение маркеров',
                  'trial': 'Регистрация пробы', 'draining': 'Ожидание полного EEG-ответа',
                  'pause': 'Между пробами', 'completed': 'Протокол завершён',
                  'stopped': 'Остановлен оператором', 'failed': 'Ошибка; сессия прервана'}
        if state in states:
            self.append('Эксперимент', states[state])
