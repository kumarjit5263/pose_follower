"""The custom markers must be known however pytest is started - a run from the
project's parent folder (or an IDE whose workspace is one) doesn't read
pytest.ini, and used to give an "Unknown pytest.mark.vision" warning per
marked test."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARKED = ["test_audio.py", "test_cases.py", "test_scenario_files.py", "test_vision.py"]


def test_markers_are_registered_when_run_from_the_parent_folder():
    args = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
            "-W", "error::pytest.PytestUnknownMarkWarning"]
    args += [str(Path(ROOT.name) / "tests" / f) for f in MARKED]
    r = subprocess.run(args, cwd=ROOT.parent, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "PytestUnknownMarkWarning" not in r.stdout + r.stderr
