"""Isolated same-runtime entry for bundled components; imports no host GUI."""
import argparse
import os
from pathlib import Path
import runpy
import subprocess
import sys

from .stimulus_overlay import install_photodiode_overlay


SCRIPTS = {'stimulus': 'run_app.py', 'protocol': 'scripts/protocol_runner_gui.py',
           'analyzer': 'scripts/p300_analyzer.py'}


def restore_child_stdio():
    # Windowed frozen builds may initialize these as None. Prefer inherited
    # QProcess pipes; absent handles must not break third-party print calls.
    for name, descriptor in (('stdout', 1), ('stderr', 2)):
        if getattr(sys, name) is None:
            try:
                stream = os.fdopen(os.dup(descriptor), 'w', encoding='utf-8', errors='replace', buffering=1)
            except OSError:
                stream = open(os.devnull, 'w', encoding='utf-8')
            setattr(sys, name, stream)


def validate_arguments(kind, arguments):
    parser = argparse.ArgumentParser(prog='component ' + kind, allow_abbrev=False)
    if kind == 'stimulus':
        for flag in ('--auto-random-protocol', '--no-analyzer'):
            parser.add_argument(flag, action='store_true')
        for flag in ('--auto-calib-trials', '--auto-calib-target-tile-id', '--auto-plan-trials',
                     '--auto-plan-target-tile-id', '--auto-plan-target-repeats', '--auto-plan-target-epochs',
                     '--sequences', '--auto-max-trials'):
            parser.add_argument(flag, type=int)
        parser.add_argument('--inter-trial-s', type=float)
        parser.add_argument('--stim-control-dir')
    elif kind == 'camera':
        parser.add_argument('session')
        parser.add_argument('--weights', required=True)
        source = parser.add_mutually_exclusive_group()
        source.add_argument('--camera', type=int)
        source.add_argument('--video')
        parser.add_argument('--frontend')
    return parser.parse_args(arguments)


def adapt_frozen_subprocesses(root, executable):
    """Upstream protocol spawns sys.executable + run_app.py; preserve its source."""
    original = subprocess.Popen
    scripts = {(root / script).resolve(): kind for kind, script in SCRIPTS.items()}

    class ComponentPopen(original):
        def __init__(self, args, *positional, **kwargs):
            if (isinstance(args, (list, tuple)) and len(args) >= 2
                    and str(args[0]) == executable):
                kind = scripts.get(Path(args[1]).resolve())
                if kind is not None:
                    payload = list(args[2:])
                    validate_arguments(kind, payload)
                    args = [executable, '--component', kind, '--runtime-root', str(root),
                            '--component-child', '--', *payload]
            super().__init__(args, *positional, **kwargs)

    subprocess.Popen = ComponentPopen


def main(arguments=None):
    restore_child_stdio()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--component', choices=(*SCRIPTS, 'camera'), required=True)
    parser.add_argument('--runtime-root', type=Path, required=True)
    parser.add_argument('--component-child', action='store_true')
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args(arguments)
    payload = args.arguments[1:] if args.arguments[:1] == ['--'] else args.arguments
    options = validate_arguments(args.component, payload)
    root = args.runtime_root.resolve()
    if not root.is_dir():
        parser.error('Не найден рабочий каталог компонента')
    bundle = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parents[2]))
    script = (bundle / 'integrations/camera_p300/run_cards.py' if args.component == 'camera'
              else root / SCRIPTS[args.component])
    if not script.is_file():
        parser.error('Не найден встроенный скрипт компонента')
    if sys.platform != 'win32' and not args.component_child:
        os.setsid()
    if getattr(sys, 'frozen', False) and args.component in ('protocol', 'stimulus'):
        adapt_frozen_subprocesses(root, sys.executable)
    os.chdir(root)
    # The upstream project also owns the top-level package name "app".
    for name in list(sys.modules):
        if name == 'app' or name.startswith('app.'):
            del sys.modules[name]
    sys.path.insert(0, str(root))
    sys.argv = [str(script), *payload]
    if args.component == 'stimulus' and options.stim_control_dir:
        live_path = Path(options.stim_control_dir) / 'photodiode_live.json'
        if live_path.is_file():
            from gui import gui
            install_photodiode_overlay(gui, live_path)
    runpy.run_path(str(script), run_name='__main__')
