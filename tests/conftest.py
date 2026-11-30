import shutil
import sys
import uuid
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

TMP_ROOT = Path.cwd() / "tmp-pytest"


@pytest.fixture
def tmp_path():
    """Workspace-local temp dirs.

    pytest's own tmp_path lives outside the workspace and can be read-only in
    sandboxed environments, so tests use a plain directory under the repo.
    (No tempfile.mkdtemp: its 0o700 mode breaks under restricted Windows tokens.)
    """
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    path = TMP_ROOT / f"t-{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
