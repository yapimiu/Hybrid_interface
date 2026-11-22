"""Проверить импорт научного ядра и liblsl в собранном приложении без GUI/сети."""

import json
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--executable', type=Path, help='Check an alternate build without replacing a running executable')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    executable = (root / "dist" / "Hybrid Interface.app" / "Contents" / "MacOS" / "HybridInterface"
                  if sys.platform == "darwin" else root / "dist" / "HybridInterface.exe")
    if args.executable:
        executable = args.executable.resolve()
    with tempfile.TemporaryDirectory(prefix="hybrid-check-") as folder:
        report = Path(folder) / "check.json"
        env = {**os.environ, "MPLBACKEND": "Agg", "MPLCONFIGDIR": folder}
        # Windows one-file builds unpack bundled PsychoPy and Torch before
        # the check starts. Allow time for extraction and antivirus scanning.
        timeout = 300 if sys.platform == "win32" else 60
        if sys.platform == 'win32':
            camera_report = Path(folder) / 'camera-runtime.json'
            camera_env = {**env, 'YOLO_CONFIG_DIR': folder, 'YOLO_AUTOINSTALL': 'false'}
            completed = subprocess.run([str(executable), '--check-camera-runtime', '--report', str(camera_report)],
                                       check=False, timeout=timeout, env=camera_env, capture_output=True,
                                       text=True, encoding='utf-8', errors='replace')
            try:
                camera_result = json.loads(camera_report.read_text(encoding='utf-8'))
            except (OSError, json.JSONDecodeError):
                camera_result = {'ok': False, 'error': 'Camera check exited without a valid report',
                                 'stdout': completed.stdout[-8000:], 'stderr': completed.stderr[-8000:]}
            print(json.dumps(camera_result, ensure_ascii=False, indent=2), flush=True)
            if completed.returncode != 0 or camera_result.get('ok') is not True:
                raise RuntimeError(f'Camera runtime check failed (exit {completed.returncode}): '
                                   + camera_result.get('error', 'unknown error'))
        subprocess.run([str(executable), "--self-check", "--report", str(report)],
                       check=True, timeout=timeout, env=env)
        result = json.loads(report.read_text(encoding="utf-8"))
        if result.get("ok") is not True:
            raise RuntimeError("Bundle self-check failed")
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
