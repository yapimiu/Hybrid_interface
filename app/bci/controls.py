"""Launch original upstream programs and its synthetic validation battery."""
import json
import os
from pathlib import Path
import shutil
import sys

from PyQt5.QtCore import QProcess, QProcessEnvironment, QSettings, QThread, QTimer, pyqtSignal
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QFileDialog, QPlainTextEdit, QGroupBox, QFormLayout, QSpinBox

from .panel import output_root
from .process_tree import ProcessTree

UPSTREAM_COMMIT = '4e5dc7c0165da40c1ec2eacd633032c2415e31ec'


def bundled_source():
    root = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parents[2]))
    return root / 'vendor' / 'hybrid_bci'


def prepare_runtime(root):
    destination = Path(root) / 'upstream_runtime' / UPSTREAM_COMMIT
    # Keep mutable upstream settings/logs outside bundled resources. All source
    # is copied verbatim, including both programs' separate app namespaces.
    if not (destination / '.ready').exists():
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copytree(bundled_source(), destination, dirs_exist_ok=True)
        (destination / '.ready').write_text(UPSTREAM_COMMIT, encoding='ascii')
    return destination


class ValidationJob(QThread):
    completed = pyqtSignal(object)
    failed = pyqtSignal(str)

    def run(self):
        try:
            from validation.p300_synthetic import run_p300_synthetic_battery
            self.completed.emit(run_p300_synthetic_battery(seed=0))
        except Exception as exc:
            self.failed.emit(str(exc))


class ProcessControls(QWidget):
    shutdown_progress = pyqtSignal()
    component_finished = pyqtSignal(str, int)
    diagnostic = pyqtSignal(str, str)
    managed_session = False

    def __init__(self, parent=None):
        super().__init__(parent)
        self.settings = QSettings('HybridInterface', 'ProninIntegration')
        self.processes = {}
        self.process_trees = {}
        self.validation_job = None
        self.closing = False
        layout = QVBoxLayout(self)
        description = QLabel('Исходные программы Сергея Пронина запускаются отдельными процессами. '
            'Для P300 используйте встроенную вкладку и «Стимулятор». '
            '«Гибридный протокол» открывает исходный операторский интерфейс P300/SSVEP со своими требованиями к оборудованию. '
            'Алгоритмы и последовательность протокола не изменены.')
        description.setWordWrap(True)
        layout.addWidget(description)
        hint = QLabel('Компоненты используют среду приложения и запускаются отдельными процессами. '
                      'Выбирать внешний Python не требуется. При запуске из исходников зависимости '
                      'стимулятора и камеры должны быть установлены в текущем окружении.')
        hint.setWordWrap(True)
        layout.addWidget(hint)
        row = QHBoxLayout()
        self.stimulus_button = QPushButton('Запустить стимулятор Пронина')
        self.stimulus_button.clicked.connect(lambda: self.launch('stimulus'))
        row.addWidget(self.stimulus_button)
        self.protocol_button = QPushButton('Гибридный протокол Пронина')
        self.protocol_button.clicked.connect(lambda: self.launch('protocol'))
        row.addWidget(self.protocol_button)
        stop = QPushButton('Остановить запущенные компоненты')
        stop.clicked.connect(self.stop_processes)
        row.addWidget(stop)
        layout.addLayout(row)
        camera_group = QGroupBox('Карточки камеры — P300')
        camera_form = QFormLayout(camera_group)
        self.camera_weights = self._camera_file_field(camera_form, 'Локальные веса YOLO (.pt):', 'camera_weights', 'Локальные веса YOLO', 'YOLO (*.pt)')
        self.camera_index = QSpinBox()
        self.camera_index.setRange(0, 99)
        self.camera_index.setValue(int(self.settings.value('camera_index', 1)))
        self.camera_index.valueChanged.connect(lambda value: self.settings.setValue('camera_index', value))
        camera_form.addRow('Индекс камеры:', self.camera_index)
        self.camera_video = self._camera_file_field(camera_form, 'Видео вместо камеры (необязательно):', 'camera_video', 'Локальный видеофайл')
        self.camera_frontend = self._camera_file_field(camera_form, 'Исходный sended.py (необязательно):', 'camera_frontend', 'Исходный sended.py', 'Python (*.py)')
        camera_hint = QLabel('Запуск из вкладки «Единый эксперимент», режим «Карточки камеры — P300». '
            'Используется среда приложения. '
            'Веса выбираются локально; пустое поле видео означает камеру. '
            'Без sended.py используется встроенное окно карточек.')
        camera_hint.setWordWrap(True)
        camera_form.addRow(camera_hint)
        layout.addWidget(camera_group)
        self.validate_button = QPushButton('Проверка P300 без оборудования (симулятор Пронина)')
        self.validate_button.clicked.connect(self.validate)
        layout.addWidget(self.validate_button)
        self.status = QLabel('Компоненты не запущены. Проверка использует искусственные данные и не измеряет качество на человеке.')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.document().setMaximumBlockCount(1500)
        layout.addWidget(self.log)

    def _camera_file_field(self, form, label, key, title, file_filter='Все файлы (*)'):
        field = QLineEdit(str(self.settings.value(key, '')))
        field.editingFinished.connect(lambda: self.settings.setValue(key, field.text().strip()))
        row = QHBoxLayout()
        row.addWidget(field)
        choose = QPushButton('Выбрать…')
        def select():
            path, _ = QFileDialog.getOpenFileName(self, title, '', file_filter)
            if path:
                field.setText(path)
                self.settings.setValue(key, path)
        choose.clicked.connect(select)
        row.addWidget(choose)
        form.addRow(label, row)
        return field

    def any_running(self):
        return any(p.state() != QProcess.NotRunning for p in self.processes.values())

    def validate_python(self):
        # Preserve sys.executable's venv symlink in source mode.
        return sys.executable

    def validate_camera(self):
        """Local path preflight only; never probe hardware or import camera dependencies."""
        weights = self.camera_weights.text().strip()
        if not weights or not Path(weights).is_file() or Path(weights).suffix.lower() != '.pt':
            raise ValueError('Выберите существующий локальный файл весов YOLO .pt; автоматическая загрузка не используется')
        for field, label in ((self.camera_video, 'видеофайл'), (self.camera_frontend, 'sended.py')):
            value = field.text().strip()
            if value and not Path(value).is_file():
                raise ValueError('Не найден выбранный ' + label)
        return self.validate_python()

    def launch(self, kind, extra_args=None):
        if kind not in ('camera', 'stimulus', 'protocol'):
            self.status.setText('Неизвестный компонент')
            return
        if self.managed_session and extra_args is None:
            self.status.setText('Компонентами сейчас управляет единый эксперимент')
            return
        existing = self.processes.get(kind)
        if existing and existing.state() != QProcess.NotRunning:
            self.status.setText('Этот компонент уже запущен')
            return
        if any(name != kind and process.state() != QProcess.NotRunning for name, process in self.processes.items()):
            self.status.setText('Сначала остановите текущий компонент: протокол сам управляет стимулятором, два потока маркеров недопустимы.')
            return
        try:
            python = self.validate_camera() if kind == 'camera' else self.validate_python()
        except ValueError as exc:
            self.status.setText(str(exc))
            self.diagnostic.emit('Процессы', 'Проверка окружения не пройдена')
            return
        try:
            if kind == 'camera':
                if not extra_args or len(extra_args) != 1 or not Path(extra_args[0]).is_dir():
                    raise ValueError('Камера запускается только для текущей папки единого эксперимента')
                root = Path(extra_args[0]).resolve()
                bundle = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parents[2]))
                script = bundle / 'integrations' / 'camera_p300' / 'run_cards.py'
                if not script.is_file():
                    raise ValueError('Не найден встроенный запуск карточек камеры; проверьте сборку приложения')
            else:
                root = prepare_runtime(output_root())
                script = root / ('run_app.py' if kind == 'stimulus' else 'scripts/protocol_runner_gui.py')
        except Exception as exc:
            self.status.setText('Не удалось подготовить исходные программы: ' + str(exc))
            self.diagnostic.emit('Процессы', 'Не удалось подготовить исходные программы')
            return
        payload = ['--no-analyzer'] if kind == 'stimulus' else []
        if kind == 'camera':
            payload.extend([str(root), '--weights', str(Path(self.camera_weights.text().strip()).resolve())])
            if self.camera_video.text().strip():
                payload.extend(['--video', str(Path(self.camera_video.text().strip()).resolve())])
            else:
                payload.extend(['--camera', str(self.camera_index.value())])
            if self.camera_frontend.text().strip():
                payload.extend(['--frontend', str(Path(self.camera_frontend.text().strip()).resolve())])
        elif extra_args:
            payload.extend(extra_args)
        from .component_entry import validate_arguments
        try:
            validate_arguments(kind, payload)
        except SystemExit:
            self.status.setText('Недопустимые аргументы компонента')
            return
        args = ([] if getattr(sys, 'frozen', False) else [str(Path(__file__).resolve().parents[1] / 'main.py')])
        args.extend(['--component', kind, '--runtime-root', str(root), '--', *payload])
        process = QProcess(self)
        process.setProgram(python)
        process.setArguments(args)
        process.setWorkingDirectory(str(root))
        env = QProcessEnvironment.systemEnvironment()
        # Do not leak the bundled host's Qt/plugin paths into another Python/Qt.
        for key in ('PYTHONPATH', 'PYTHONHOME', 'QT_QPA_PLATFORM_PLUGIN_PATH', 'QT_PLUGIN_PATH', 'QT_QPA_PLATFORM'):
            env.remove(key)
        env.insert('PYTHONUNBUFFERED', '1')
        env.insert('PYTHONIOENCODING', 'utf-8')
        if kind == 'camera':
            env.insert('YOLO_AUTOINSTALL', 'false')
        process.setProcessEnvironment(env)
        process.setProcessChannelMode(QProcess.MergedChannels)
        process.readyReadStandardOutput.connect(lambda: self._read_process_output(kind, process))
        process.errorOccurred.connect(lambda _error: self._process_error(kind, process))
        process.finished.connect(lambda code, _status: self.status.setText(f'{kind}: процесс завершён, код {code}. Подробности в журнале.'))
        process.started.connect(lambda: self._own_process(kind, process))
        process.started.connect(lambda: self.diagnostic.emit('Процессы', f'{kind}: запущен'))
        process.finished.connect(lambda code, _status: self.diagnostic.emit('Процессы', f'{kind}: завершён, код {code}'))
        process.finished.connect(lambda: self._release_process(kind))
        process.finished.connect(lambda code, _status: self.component_finished.emit(kind, code))
        process.finished.connect(self.shutdown_progress)
        self.processes[kind] = process
        if kind == 'camera':
            for key in ('camera_weights', 'camera_video', 'camera_frontend'):
                self.settings.setValue(key, getattr(self, key).text().strip())
        self.log.appendPlainText('Запуск: ' + python + ' ' + ' '.join(args))
        self.status.setText('Запускается ' + kind)
        self.diagnostic.emit('Процессы', f'{kind}: запуск')
        process.start()
        return process

    def _read_process_output(self, kind, process):
        text = bytes(process.readAllStandardOutput()).decode('utf-8', errors='replace')
        self.log.appendPlainText(text)
        # Chunk boundaries need not coincide with lines. Keep only a short tail
        # on the process; emit fixed categories, never the external payload.
        combined = getattr(process, '_diagnostic_tail', '') + text
        process._diagnostic_tail = combined[-200:]
        lowered = combined.lower()
        if kind == 'camera' and ('modulenotfounderror' in lowered or 'importerror' in lowered):
            self.diagnostic.emit('Процессы', 'camera: отсутствуют зависимости среды приложения')
        elif kind == 'camera' and ('не удалось открыть источник' in lowered or 'источник не передаёт кадры' in lowered):
            self.diagnostic.emit('Процессы', 'camera: источник камеры/видео недоступен или видео закончилось')
        elif kind == 'camera' and ('filenotfounderror' in lowered or 'invalid load key' in lowered or 'weights only load failed' in lowered):
            self.diagnostic.emit('Процессы', 'camera: не удалось загрузить локальные ресурсы; проверьте веса модели и выбранные файлы')
        elif kind == 'camera' and 'результат p300 не получен' in lowered:
            self.diagnostic.emit('Процессы', 'camera: результат P300 не получен; проверьте поток маркеров и состояние сессии')
        elif 'не удалось создать стрим' in lowered or 'could not create stream' in lowered:
            self.diagnostic.emit('Процессы', f'{kind}: LSL не удалось создать стрим; проверьте liblsl и публикацию источника')
        elif 'traceback (most recent call last)' in lowered:
            self.diagnostic.emit('Процессы', f'{kind}: исключение во внешней программе')

    def _process_error(self, kind, process):
        self.diagnostic.emit('Процессы', f'{kind}: ошибка процесса, код {int(process.error())}')
        self.status.setText('Ошибка запуска: ' + process.errorString())
        if process.error() == QProcess.FailedToStart:
            self.component_finished.emit(kind, -1)

    def _own_process(self, kind, process):
        try:
            self.process_trees[kind] = ProcessTree(process.processId())
        except Exception as exc:
            process.kill()
            self.diagnostic.emit('Процессы', 'Не удалось установить управление дочерними процессами')
            self.log.appendPlainText('Не удалось установить управление дочерними процессами: ' + str(exc))

    def _release_process(self, kind):
        tree = self.process_trees.pop(kind, None)
        if tree:
            tree.close()

    def stop_processes(self):
        for process in self.processes.values():
            if process.state() != QProcess.NotRunning:
                self.diagnostic.emit('Процессы', 'Остановка собственного процесса')
                process.terminate()
                QTimer.singleShot(3000, lambda p=process: p.kill() if p.state() != QProcess.NotRunning else None)

    def validate(self):
        if self.validation_job and self.validation_job.isRunning():
            return
        self.validate_button.setEnabled(False)
        self.status.setText('Выполняется исходная синтетическая проверка P300…')
        self.diagnostic.emit('Проверка', 'Запущена синтетическая проверка P300')
        self.validation_job = ValidationJob(self)
        self.validation_job.completed.connect(self._validation_done)
        self.validation_job.failed.connect(lambda text: self.status.setText('Проверка не завершена: ' + text))
        self.validation_job.failed.connect(lambda _text: self.diagnostic.emit('Проверка', 'Ошибка синтетической проверки'))
        self.validation_job.finished.connect(lambda: self.validate_button.setEnabled(not self.closing))
        self.validation_job.finished.connect(self.shutdown_progress)
        self.validation_job.start()

    def _validation_done(self, report):
        self.diagnostic.emit('Проверка', 'Синтетическая проверка завершена; оборудование не проверялось')
        text = json.dumps(report, ensure_ascii=False, indent=2)
        try:
            path = output_root() / 'p300_synthetic_validation.json'
            path.write_text(text, encoding='utf-8')
            self.status.setText(f'Синтетическая проверка завершена. Отчёт: {path}. Это не проверка на реальной ЭЭГ.')
        except OSError as exc:
            self.status.setText('Проверка завершена, но отчёт не сохранён: ' + str(exc))
        self.log.appendPlainText(text)

    def begin_shutdown(self):
        self.closing = True
        self.stop_processes()

    def stopped(self):
        return all(p.state() == QProcess.NotRunning for p in self.processes.values()) and not (
            self.validation_job and self.validation_job.isRunning())
