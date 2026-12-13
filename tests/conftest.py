"""Windows support for the test suite, without editing upstream test files.

On Linux/macOS this file does nothing.

* scripts/infer_policy.py imports termios/tty (POSIX only) for its keyboard
  reader; placeholder modules let tests/test_infer_policy_bam.py import it.
  The tests never touch the keyboard reader.
* test_train_on_path_is_a_mjlab_trainer looks for b"mjlab" in the first 8 KB
  of the `train` script. On Windows `train` is a ~47 KB train.exe launcher
  with the script stored near the end, so the check fails on a correct
  install; it is marked xfail (non-strict) there.
"""

import sys
import types

import pytest

ON_WINDOWS = sys.platform == "win32"

if ON_WINDOWS:
    for _name in ("termios", "tty"):
        sys.modules.setdefault(_name, types.ModuleType(_name))


def pytest_collection_modifyitems(config, items):
    if not ON_WINDOWS:
        return
    mark = pytest.mark.xfail(
        reason="Windows train.exe keeps the mjlab script past the first 8 KB",
        strict=False,
    )
    for item in items:
        if item.name == "test_train_on_path_is_a_mjlab_trainer":
            item.add_marker(mark)
