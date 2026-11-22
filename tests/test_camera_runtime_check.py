"""Runtime probe reports dependency failures without opening hardware or networks."""
import json
import sys
from types import SimpleNamespace

import pytest

import app.main as entry


@pytest.mark.parametrize('failure', [False, True])
def test_camera_runtime_report_and_exit(monkeypatch, tmp_path, failure):
    report = tmp_path / 'runtime.json'
    monkeypatch.setattr(sys, 'argv', ['HybridInterface', '--check-camera-runtime', '--report', str(report)])
    monkeypatch.setenv('YOLO_OFFLINE', 'false')
    monkeypatch.setenv('YOLO_AUTOINSTALL', 'true')
    calls = []
    def ones(shape, device):
        calls.append((shape, device))
        if failure:
            raise OSError('synthetic WinError 1114')
        return SimpleNamespace(sum=lambda: SimpleNamespace(item=lambda: 4.0))
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(__version__='2.8.0+cpu', ones=ones))
    monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(YOLO=type('YOLO', (), {})))
    assert entry.main() == (1 if failure else 0)
    value = json.loads(report.read_text(encoding='utf-8'))
    assert value['ok'] is not failure
    assert calls == [((2, 2), 'cpu')]
    import os
    assert os.environ['YOLO_OFFLINE'] == 'true'
    assert os.environ['YOLO_AUTOINSTALL'] == 'false'
    if failure:
        assert 'WinError 1114' in value['error']
        assert 'OSError' in value['traceback']
    else:
        assert value['torch'] == '2.8.0+cpu'


def test_camera_import_failure_is_written_to_report(monkeypatch, tmp_path):
    report = tmp_path / 'runtime.json'
    monkeypatch.setattr(sys, 'argv', ['HybridInterface', '--check-camera-runtime', '--report', str(report)])
    monkeypatch.setenv('YOLO_OFFLINE', 'true')
    monkeypatch.setenv('YOLO_AUTOINSTALL', 'false')
    monkeypatch.setitem(sys.modules, 'ultralytics', None)
    assert entry.main() == 1
    assert 'ModuleNotFoundError' in json.loads(report.read_text(encoding='utf-8'))['error']
