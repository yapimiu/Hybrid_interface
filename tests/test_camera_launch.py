"""Managed camera launch config only: no subprocess, camera or model imports."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from PyQt5.QtCore import QProcess
from PyQt5.QtWidgets import QApplication

from app.bci.controls import ProcessControls


@pytest.fixture
def controls(tmp_path):
    app = QApplication.instance() or QApplication([])
    settings = MagicMock()
    settings.value.side_effect = lambda key, default=None: default
    with patch('app.bci.controls.QSettings', return_value=settings):
        widget = ProcessControls()
    path = tmp_path / 'local.pt'
    path.write_bytes(b'test-only')
    widget.camera_weights.setText(str(path))
    yield widget
    widget.begin_shutdown()
    app.processEvents()


@pytest.mark.parametrize('field', ['camera_weights', 'camera_video', 'camera_frontend'])
def test_preflight_rejects_missing_local_paths(controls, tmp_path, field):
    getattr(controls, field).setText(str(tmp_path / 'missing'))
    with pytest.raises(ValueError):
        controls.validate_camera()


def test_preflight_rejects_downloadable_model_name(controls):
    controls.camera_weights.setText('yolov8s.pt')
    with pytest.raises(ValueError, match='локальный'):
        controls.validate_camera()


def test_preflight_uses_current_runtime_ignores_external_settings(controls, monkeypatch):
    monkeypatch.setattr('app.bci.controls.sys.executable', '/venv/bin/python')
    assert controls.validate_camera() == '/venv/bin/python'
    assert not hasattr(controls, 'camera_python')
    assert not hasattr(controls, 'python')


@pytest.mark.parametrize('video', [False, True])
def test_camera_uses_owned_wrapper_local_weights_and_source(controls, tmp_path, video):
    if video:
        clip = tmp_path / 'sample.mp4'
        clip.write_bytes(b'test-only')
        controls.camera_video.setText(str(clip))
    with patch.object(QProcess, 'start') as start, patch('app.bci.controls.prepare_runtime') as upstream:
        process = controls.launch('camera', extra_args=[str(tmp_path)])
    start.assert_called_once_with()
    upstream.assert_not_called()
    assert controls.processes['camera'] is process
    assert process.program() == controls.validate_camera()
    args = process.arguments()
    assert Path(args[0]).name == 'main.py'
    assert args[1:6] == ['--component', 'camera', '--runtime-root', str(tmp_path.resolve()), '--']
    assert args[6] == str(tmp_path.resolve())
    assert args[7:9] == ['--weights', controls.camera_weights.text()]
    assert args[9:] == (['--video', controls.camera_video.text()] if video else ['--camera', '1'])
    assert process.workingDirectory() == str(tmp_path.resolve())
    assert not process.processEnvironment().contains('PYTHONPATH')


def test_camera_bundle_data_and_optional_frontend(controls, tmp_path, monkeypatch):
    bundle = tmp_path / 'bundle'
    script = bundle / 'integrations' / 'camera_p300' / 'run_cards.py'
    script.parent.mkdir(parents=True)
    script.write_text('# test-only')
    frontend = tmp_path / 'sended.py'
    frontend.write_text('# unchanged')
    controls.camera_frontend.setText(str(frontend))
    monkeypatch.setattr('app.bci.controls.sys._MEIPASS', str(bundle), raising=False)
    monkeypatch.setattr('app.bci.controls.sys.frozen', True, raising=False)
    with patch.object(QProcess, 'start'):
        process = controls.launch('camera', extra_args=[str(tmp_path)])
    assert process.program() == sys.executable
    assert process.arguments()[:5] == ['--component', 'camera', '--runtime-root', str(tmp_path.resolve()), '--']
    assert not process.processEnvironment().contains('PYTHONPATH')
    assert process.arguments()[-2:] == ['--frontend', str(frontend)]
    assert frontend.read_text() == '# unchanged'


@pytest.mark.parametrize('raw, expected', [
    ('ModuleNotFoundError: private-package', 'отсутствуют зависимости'),
    ('RuntimeError: Не удалось открыть источник /private/video', 'источник камеры/видео'),
    ('FileNotFoundError: /private/weights', 'локальные ресурсы'),
    ('Результат P300 не получен /private/session', 'результат P300 не получен'),
])
def test_camera_safe_diagnostics(controls, raw, expected):
    messages = []
    controls.diagnostic.connect(lambda source, message: messages.append(message))
    process = SimpleNamespace(readAllStandardOutput=lambda: raw.encode('utf-8'))
    controls._read_process_output('camera', process)
    assert expected in messages[0]
    assert 'private' not in messages[0]
