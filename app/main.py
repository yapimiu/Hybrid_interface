"""Точка входа приложения приёма и отображения LSL сигнала."""

import argparse
import json
from pathlib import Path
import sys


def main():
    if '--component' in sys.argv[1:]:
        if not getattr(sys, 'frozen', False):
            # Component cwd contains the upstream "app" package. Bootstrap
            # the host dispatcher by absolute entry path before isolating it.
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from app.bci.component_entry import main as component_main
        return component_main(sys.argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true", help="Проверить зависимости P300 без GUI и сети")
    parser.add_argument("--check-camera-runtime", action="store_true", help="Проверить импорт YOLO и CPU-операцию Torch без камеры и сети")
    parser.add_argument("--report", type=Path, help="JSON-отчёт автоматической проверки")
    args, _qt_args = parser.parse_known_args()
    if args.check_camera_runtime:
        import os
        import traceback
        os.environ['YOLO_OFFLINE'] = 'true'
        os.environ['YOLO_AUTOINSTALL'] = 'false'
        report = {'ok': False, 'check': 'camera-runtime'}
        try:
            # Match camera startup order: load Torch/YOLO before GUI/video DLLs.
            from ultralytics import YOLO
            import torch
            value = torch.ones((2, 2), device='cpu').sum().item()
            if value != 4:
                raise RuntimeError('Unexpected Torch CPU result')
            report.update(ok=True, torch=str(torch.__version__), yolo=YOLO.__name__, cpu_sum=value)
        except Exception as exc:
            report.update(error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
        text = json.dumps(report, indent=2, ensure_ascii=False)
        if args.report:
            args.report.write_text(text, encoding='utf-8')
        elif sys.stdout is not None:
            print(text)
        return 0 if report['ok'] else 1
    if args.self_check:
        from app.bci.diagnostics import self_check
        report = self_check()
        if args.report:
            args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return
    from app.viewer import main as viewer_main
    viewer_main()


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    raise SystemExit(main())
