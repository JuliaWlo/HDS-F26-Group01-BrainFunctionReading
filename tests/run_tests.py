"""Run all tests without pytest:  python -m tests.run_tests   (pytest tests/ also works)."""
import importlib
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODULES = ["tests.test_eeg", "tests.test_eye", "tests.test_stats_and_models", "tests.test_reproduction", "tests.test_end_to_end_synthetic"]


def main():
    passed, failed = 0, []
    for mod_name in MODULES:
        mod = importlib.import_module(mod_name)
        for name in sorted(n for n in dir(mod) if n.startswith("test_")):
            start = time.time()
            try:
                getattr(mod, name)()
                passed += 1
                print(f"PASS  {mod_name}.{name} ({time.time() - start:.1f}s)")
            except Exception:
                failed.append(f"{mod_name}.{name}")
                print(f"FAIL  {mod_name}.{name}")
                traceback.print_exc()
    print(f"\n{passed} passed, {len(failed)} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
