"""Автономная проверка индикатора плитки на синтетических откликах."""
import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (QDialog, QGridLayout, QHBoxLayout, QHeaderView, QLabel,
                             QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)

from .photodiode import analyze_photodiode, preview_photodiode


class PhotodiodeDemo(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle('Проверка без датчика')
        self.setMinimumWidth(540)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel('Симуляция · виртуальный датчик на случайной плитке'))
        self.message = QLabel()
        self.message.setStyleSheet('font-size: 19px; color: #ffcf80; padding: 8px;')
        layout.addWidget(self.message)
        grid = QGridLayout()
        self.tiles = []
        for i in range(9):
            tile = QLabel(str(i))
            tile.setAlignment(Qt.AlignCenter)
            tile.setMinimumHeight(72)
            self.tiles.append(tile)
            grid.addWidget(tile, i // 3, i % 3)
        layout.addLayout(grid)
        self.table = QTableWidget(1, 3)
        self.table.setHorizontalHeaderLabels(['Раунд', 'Плитка датчика', 'Статус датчика'])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setFixedHeight(72)
        layout.addWidget(self.table)
        buttons = QHBoxLayout()
        repeat = QPushButton('Повторить')
        repeat.clicked.connect(self.restart)
        close = QPushButton('Закрыть')
        close.clicked.connect(self.reject)
        buttons.addWidget(repeat)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.step)
        self.finished.connect(lambda: self.timer.stop())
        self.rng = np.random.default_rng()
        self.restart()

    def restart(self):
        self.actual = int(self.rng.integers(9))
        self.order = np.concatenate([self.rng.permutation(9) for _ in range(5)])
        self.run = {'epoch_time_ms': np.arange(-100, 801, 4), 'epoch_segments': []}
        self.step()
        self.timer.start(200)

    def step(self):
        segments = self.run['epoch_segments']
        active = int(self.order[len(segments)])
        time_ms = self.run['epoch_time_ms']
        signal = self.rng.normal(0, 1, time_ms.size)
        if active == self.actual:
            signal[(time_ms >= 8) & (time_ms < 108)] += 100
        segments.append({'stim_key': f'стимул_{active}', 'eeg_samples': signal[:, None]})
        if len(segments) == len(self.order):
            self.timer.stop()
            tile = analyze_photodiode(self.run, 0)['tile']
            active = self.actual
            status = 'Совпадение' if tile == self.actual else 'Расхождение'
            self.message.setText(f'Датчик на плитке {self.actual} · результат {tile if tile is not None else "—"}')
        else:
            preview = preview_photodiode(self.run, 0)
            tile = preview['tile']
            status = 'Предварительно' if tile is not None else 'Сбор данных'
            self.message.setText(preview['text'])
        for i, label in enumerate(self.tiles):
            border = '#5bc0be' if i == active else '#34434b'
            color = '#ffcf80' if i == tile else '#e8e8e8'
            label.setStyleSheet(f'font-size: 26px; color: {color}; background: #151b1e; border: 3px solid {border};')
        current_round = (len(segments) - 1) // 9 + 1
        for col, value in enumerate((f'{current_round}/5', tile, status)):
            item = QTableWidgetItem(str(value) if value is not None else '—')
            item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(0, col, item)
