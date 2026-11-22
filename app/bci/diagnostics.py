"""Offline import and numerical smoke check for the packaged application."""
import importlib.metadata
from importlib.util import find_spec
from pathlib import Path
import sys
import numpy as np
from pylsl import library_version
from p300_analysis.signal_processing import bandpass_filter
from p300_analysis.online_engine import P300OnlineEngine
from app.bci.panel import P300Panel
from validation.p300_synthetic import run_p300_synthetic_battery
from app.bci.experiment import ExperimentPlan


def self_check():
    values = bandpass_filter(np.zeros((500, 2)), 250)
    assert values.shape == (500, 2) and np.isfinite(values).all()
    P300OnlineEngine()
    validation = run_p300_synthetic_battery(seed=0)
    assert validation['summary']['both_decide'] == validation['summary']['trials']
    plan = ExperimentPlan('self-check', trials=9).targets()
    assert sorted(plan) == list(range(9))
    if getattr(sys, 'frozen', False):
        if sys.version_info[:2] != (3, 10):
            raise RuntimeError('Сборка должна использовать Python 3.10')
        root = Path(sys._MEIPASS)
        scripts = ('vendor/hybrid_bci/run_app.py', 'vendor/hybrid_bci/scripts/protocol_runner_gui.py',
                   'integrations/camera_p300/run_cards.py')
        missing = [name for name in ('psychopy', 'pyglet', 'cv2', 'pygame', 'ultralytics', 'sklearn', 'lap')
                   if find_spec(name) is None]
        missing.extend(name for name in scripts if not (root / name).is_file())
        if missing:
            raise RuntimeError('В сборке отсутствуют компоненты: ' + ', '.join(missing))
    return {'ok': True, 'python': sys.version.split()[0], 'lsl': library_version(),
            'engine': 'p300_analysis', 'unified_plan': plan, 'synthetic_validation': validation,
            'versions': {name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'pylsl')}}
