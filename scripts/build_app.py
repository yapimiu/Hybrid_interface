import os
import subprocess
import sys


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def main() -> int:
    if sys.version_info[:2] != (3, 10):
        print("Сборка требует Python 3.10.", file=sys.stderr)
        return 2
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    spec_path = os.path.join(repo_root, "hybrid_interface.spec")

    if not os.path.exists(spec_path):
        print(f"Spec not found: {spec_path}", file=sys.stderr)
        return 2

    os.chdir(repo_root)
    _run([sys.executable, "-m", "PyInstaller", "--clean", "--noconfirm", spec_path])
    print("\nOK. See dist/", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
