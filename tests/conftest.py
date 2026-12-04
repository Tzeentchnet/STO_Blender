"""Pytest configuration ensuring STO_Blender package root is importable via its parent."""

from __future__ import annotations

import sys
from pathlib import Path

_PARENT = str(Path(__file__).resolve().parents[2])
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)


def skip_unless_installed(vfs, path: str) -> None:
    """Skip the test when ``path`` is not in the VFS.

    Launcher installs that hold only the required files lack most maps until a player visits them
    (each zone folder keeps just its ``world_cells.deps``), so name a file the test reads.
    """
    import pytest

    if not vfs.exists(path):
        pytest.skip(f"{path} is not downloaded in this install")
