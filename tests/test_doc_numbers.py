import subprocess
import sys

from conftest import ROOT


def test_check_doc_numbers_self_test():
    r = subprocess.run(
        [sys.executable, str(ROOT / "outputs" / "check_doc_numbers.py"), "--self-test"],
        capture_output=True, text=True, timeout=60,
    )
    assert r.returncode == 0, r.stdout + r.stderr
