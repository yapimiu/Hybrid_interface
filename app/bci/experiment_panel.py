"""Research operator page for one complete P300 session."""
from pathlib import Path

import numpy as np

from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox,
    QLabel, QLineEdit, QSpinBox, QDoubleSpinBox, QPushButton, QFileDialog, QComboBox,
    QTableWidget, QTableWidgetItem, QHeaderView, QScrollArea)

from .experiment import ExperimentController, ExperimentPlan
from .panel import output_root
from .erp_sums import ObjectSumsView
from .photodiode_demo import PhotodiodeDemo


class ExperimentPanel(QScrollArea):
    def __init__(self, viewer, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet('''
            QWidget { background: #0a0a0a; color: #e8e8e8; }
            QLineEdit, QSpinBox, QDoubleSpinBox { background: #1e1e1e; padding: 6px; border: 1px solid #555; }
            QPushButton { background: #283b43; padding: 10px; border: 1px solid #45636f; border-radius: 4px; }
            QPushButton:hover { background: #35515d; }
            QPushButton:disabled { color: #777; background: #1b252a; }
            QGroupBox { border: 1px solid #444; margin-top: 12px; padding: 12px; }
            QTableWidget, QHeaderView::section { background: #151b1e; color: #e8e8e8; }
        ''')
        self.viewer = viewer
        self.controller = ExperimentController(viewer.p300_panel, viewer.component_controls, self)
        self.setWidgetResizable(True)
        self.setFrameShape(QScrollArea.NoFrame)
        content = QWidget()
        layout = QVBoxLayout(content)
        self.setWidget(content)
        title = QLabel('Эксперимент P300')
        title.setStyleSheet('font-size: 24px; font-weight: bold; color: #5bc0be;')
        layout.addWidget(title)
        description = QLabel('Выберите канал фотодиода и оставьте датчик на одной плитке. Программа определит её номер по вспышкам. '
                             'В режиме P300 испытуемый смотрит на указанную целевую плитку.')
        description.setWordWrap(True)
        layout.addWidget(description)
        self.readiness = QLabel()
        self.readiness.setWordWrap(True)
        layout.addWidget(self.readiness)
        settings = QGroupBox('Параметры сессии')
        form = QFormLayout(settings)
        self.stimulus_source = QComboBox()
        self.stimulus_source.addItem('Встроенный стимулятор Пронина', False)
        self.stimulus_source.addItem('Сторонний стимулятор P300 (маркеры по LSL)', True)
        self.stimulus_source.addItem('Карточки камеры — P300', 'camera')
        self.stimulus_source.setToolTip('Во втором режиме программа не запускает стимулятор: она ждёт '
            'поток маркеров, выбранный на вкладке P300 (пустое имя — автоматический поиск). '
            'Сторонний стимулятор должен '
            'публиковать маркеры -1|trial_start|target=N, вспышки и -2|trial_end.')
        form.addRow('Источник стимуляции:', self.stimulus_source)
        self._photodiode_stream = None
        self.photodiode_channel = QComboBox()
        self.photodiode_channel.activated.connect(self._channel_activated)
        self.photodiode_channel.setToolTip('Выбор канала включает определение плитки. Нумерация каналов с 1. '
                                           'Для проверки нужны вспышки и паузы по 100 мс и baseline от 80 мс.')
        sensor_row = QHBoxLayout()
        sensor_row.addWidget(self.photodiode_channel, stretch=1)
        self.demo_button = QPushButton('Проверить без датчика')
        self.demo_button.clicked.connect(self.open_demo)
        sensor_row.addWidget(self.demo_button)
        form.addRow('Канал фотодиода:', sensor_row)
        self.subject = QLineEdit()
        self.subject.setPlaceholderText('Например, S01')
        self.trials = QSpinBox()
        self.trials.setRange(1, 200)
        self.trials.setValue(5)
        self.repetitions = QSpinBox()
        self.repetitions.setRange(5, 40)
        self.repetitions.setValue(12)
        self.repetitions.setToolTip('Число вспышек каждой плитки во встроенном стимуляторе. '
            'Со сторонним стимулятором задаёт только ориентир таймаута пробы.')
        self.seed = QSpinBox()
        self.seed.setRange(0, 2_147_483_647)
        self.seed.setValue(0)
        self.seed.setToolTip('Seed очереди целевых плиток исходного протокола. Порядок вспышек генерирует стимулятор.')
        self.pause = QDoubleSpinBox()
        self.pause.setRange(0, 60)
        self.pause.setValue(1)
        self.folder = QLineEdit(str(output_root() / 'experiments'))
        browse = QPushButton('Выбрать папку…')
        browse.setStyleSheet('padding: 3px 8px;')
        browse.clicked.connect(self.browse)
        folder_row = QHBoxLayout()
        folder_row.addWidget(self.folder)
        folder_row.addWidget(browse)
        form.addRow('Испытуемый:', self.subject)
        form.addRow('Проб в сессии:', self.trials)
        form.addRow('Вспышек каждой плитки за пробу:', self.repetitions)
        form.addRow('Seed плана целей:', self.seed)
        form.addRow('Пауза между пробами, с:', self.pause)
        form.addRow('Сохранение экспериментов:', folder_row)
        layout.addWidget(settings)
        self.settings = settings
        row = QHBoxLayout()
        self.start_button = QPushButton('Начать единый эксперимент')
        self.start_button.clicked.connect(self.start)
        self.stop_button = QPushButton('Остановить и закрыть архив')
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(lambda: self.controller.stop())
        advanced = QPushButton('Настроить ERP / каналы')
        advanced.clicked.connect(lambda: viewer.tabs.setCurrentWidget(viewer.p300_panel))
        hybrid = QPushButton('Готовый протокол P300 / SSVEP')
        hybrid.clicked.connect(self.open_hybrid)
        for button in (self.start_button, self.stop_button, advanced, hybrid):
            row.addWidget(button)
        layout.addLayout(row)
        self.hybrid_button = hybrid
        self.status = QLabel('Готовность: для записи требуется EEG с поступающими отсчётами.')
        self.status.setWordWrap(True)
        self.status.setStyleSheet('padding: 12px; background: #18333c; color: white; font-size: 15px;')
        layout.addWidget(self.status)
        self.live = QLabel('Объект внимания: —')
        self.live.setWordWrap(True)
        self.live.setStyleSheet('font-size: 20px; color: #5bc0be; padding: 8px;')
        layout.addWidget(self.live)
        self.photodiode_live = QLabel()
        self.photodiode_live.setWordWrap(True)
        self.photodiode_live.setStyleSheet('font-size: 20px; color: #ffcf80; padding: 8px;')
        layout.addWidget(self.photodiode_live)
        self.table = QTableWidget()
        self._reset_results(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        layout.addWidget(self.table, stretch=1)
        self.sums_view = ObjectSumsView(viewer.p300_panel, 'Сумма эпох по объектам: текущая / последняя проба')
        layout.addWidget(self.sums_view)
        self.controller.state_changed.connect(self.show_state)
        self.controller.photodiode_updated.connect(self.show_photodiode)
        self.controller.trial_finished.connect(self.show_result)
        self.timer = QTimer(self)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()
        self.refresh()

    def open_demo(self):
        demo = PhotodiodeDemo(self)
        demo.setAttribute(Qt.WA_DeleteOnClose)
        demo.open()

    def _channel_activated(self, index):
        if self._photodiode_stream is None and index == 1:
            self.photodiode_channel.setCurrentIndex(0)
            self.open_demo()

    def _sync_photodiode_channels(self):
        panel = self.viewer.p300_panel
        if panel.stream_info is self._photodiode_stream and self.photodiode_channel.count():
            return
        self._photodiode_stream = panel.stream_info
        self.photodiode_channel.clear()
        if panel.stream_info is None:
            self.photodiode_channel.addItem('Ожидание потока EEG/Signal', None)
            self.photodiode_channel.addItem('Проверить без датчика…', None)
            return
        self.photodiode_channel.addItem('Выключено · выберите канал для включения', None)
        for index, name in enumerate(panel.stream_names):
            self.photodiode_channel.addItem(f'Включено · {index + 1} · {name}', index)

    def _reset_results(self, optical):
        self.table.setRowCount(0)
        headers = ['Проба', 'Предъявленная цель', 'Предполагаемый объект', 'Чистых эпох минимум', 'Результат']
        if optical:
            headers = ['Проба', 'Цель (cue)', 'Объект AUC', 'Мин. чистых эпох', 'Результат AUC',
                       'Плитка датчика', 'Статус датчика']
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeToContents if optical else QHeaderView.Interactive)
        if optical:
            for index in (0, 1, 2, 3, 5):
                header.setSectionResizeMode(index, QHeaderView.ResizeToContents)
        self.photodiode_live.setVisible(optical)
        self.photodiode_live.setText('Фотодиод — ожидание начала пробы')

    def browse(self):
        path = QFileDialog.getExistingDirectory(self, 'Папка экспериментов', self.folder.text())
        if path:
            self.folder.setText(path)

    def start(self):
        try:
            if not self.folder.text().strip():
                raise ValueError('Выберите папку для эксперимента')
            channel = self.photodiode_channel.currentData()
            self._sync_photodiode_channels()
            if channel != self.photodiode_channel.currentData():
                raise ValueError('Поток EEG изменился. Заново выберите канал фотодиода.')
            source = self.stimulus_source.currentData()
            plan = ExperimentPlan(self.subject.text().strip(), self.trials.value(),
                                  self.repetitions.value(), self.seed.value(), self.pause.value(),
                                  external_stimulus=bool(source), camera_cards=source == 'camera',
                                  photodiode_channel=channel)
            self.controller.start(plan, Path(self.folder.text()))
            self._reset_results(channel is not None)
            self.refresh()
        except Exception as exc:
            self.status.setText(str(exc))

    def show_state(self, state, text):
        active = self.controller.active
        writing = not self.controller.stopped()
        self.settings.setEnabled(not active and not writing)
        self.start_button.setEnabled(not active and not writing)
        self.hybrid_button.setEnabled(not active and not writing)
        self.stop_button.setEnabled(active)
        self.status.setText(text)
        if not active and not self.photodiode_live.isHidden():
            completed = len(self.controller.results)
            if self.table.rowCount() > completed:
                self.table.setRowCount(completed)
                self.photodiode_live.setText(f'Фотодиод · проба {completed + 1} прервана')
            if not completed:
                self.photodiode_live.setText('Фотодиод — нет завершённых проб')

    def show_photodiode(self, trial, sensor):
        if self.controller.state not in ('trial', 'draining') or trial != self.controller.index + 1:
            return
        row = trial - 1
        if row == self.table.rowCount():
            self.table.insertRow(row)
            self.table.setItem(row, 0, QTableWidgetItem(str(trial)))
            self.table.scrollToBottom()
            self.ensureWidgetVisible(self.photodiode_live)
        tile = sensor['tile']
        self.table.setItem(row, 5, QTableWidgetItem(str(tile) if tile is not None else '—'))
        self.table.setItem(row, 6, QTableWidgetItem(sensor['text']))
        self.photodiode_live.setText(f'Проба {trial} · {sensor["text"]}')

    def show_result(self, result):
        row = result['trial'] - 1
        if row == self.table.rowCount():
            self.table.insertRow(row)
        values = [result['trial'], result['target'], result['winner'] if result['winner'] is not None else '—',
                  min(result['clean_counts'].values()),
                  'Выбор получен' if result['status'] == 'decision' else 'Недостаточно пригодных данных']
        sensor = result.get('photodiode')
        if sensor is not None:
            tile = sensor['tile']
            if tile is None:
                report = sensor['reason']
                message = f'Плитка не определена. {report}'
            else:
                report = 'Определена'
                message = f'Итог · плитка {tile}'
            self.photodiode_live.setText(f'Проба {result["trial"]} · Фотодиод · {message}')
            values.extend([tile if tile is not None else '—', report])
        for column, value in enumerate(values):
            self.table.setItem(row, column, QTableWidgetItem(str(value)))
        if sensor is not None:
            self.table.scrollToBottom()
            self.ensureWidgetVisible(self.photodiode_live)

    def refresh(self):
        window = self.viewer
        self._sync_photodiode_channels()
        if self.stimulus_source.currentData() == 'camera':
            stimulus_note = 'Настройте модель и источник изображения на вкладке «Запуск и проверка». Окно карточек откроется автоматически.'
        elif self.stimulus_source.currentData():
            stimulus_note = (f'Сторонний стимулятор: перед началом запустите его. Поток маркеров: '
                f'«{window.p300_panel.marker_name.text() or "автоматический поиск"}». '
                'Если потоков несколько, выберите нужный на вкладке P300 до начала сессии. '
                'Программа не запускает и не останавливает его процесс.')
        else:
            stimulus_note = 'Исходный стимулятор будет запущен автоматически при начале сессии.'
        if self.photodiode_channel.currentData() is not None:
            stimulus_note += (' При записи EEG исключите фотодиод из ROI и отключите CAR (учитывает все каналы). '
                              'Если подключён только датчик, оставьте его в ROI и смотрите только результат «Фотодиод».')
        self.readiness.setText(f'EEG: {window.stream_name or "не подключён"}; отсчётов: {window.sample_count}. '
            f'P300: {"маркеры подключены" if window.p300_panel._inlet_markers is not None else "ожидает маркеры"}. '
            + stimulus_note)
        snap = window.p300_panel.analysis_snapshot()
        counts = snap['clean_counts']
        minimum = min((counts.get(f'стимул_{i}', 0) for i in range(9)), default=0)
        values = snap['decision'].get('winner_debug', {}).get('final_metric_values', [])
        distinguishable = len(values) == 9 and np.isfinite(values).all() and np.ptp(values) > 1e-9
        winner = snap['winner'] if self.controller.active and minimum >= 5 and distinguishable else None
        if self.controller.state == 'trial' or self.controller.state == 'draining':
            self.sums_view.refresh()
        elif self.controller.results and self.sums_view.result is not self.controller.last_sums:
            self.sums_view.display(self.controller.last_sums, f'Проба {self.controller.results[-1]["trial"]}')
        if not self.controller.active and self.controller.results:
            last = self.controller.results[-1]
            winner = last['winner']
            minimum = min(last['clean_counts'].values())
        label = 'AUC' if not self.photodiode_live.isHidden() else 'Объект внимания'
        self.live.setText(f'{label} (предварительно / последняя проба): {winner if winner is not None else "—"}; '
                          f'эпох каждой плитки минимум: {minimum}/5')

    def open_hybrid(self):
        self.viewer.tabs.setCurrentWidget(self.viewer.component_controls)
        self.viewer.component_controls.launch('protocol')
