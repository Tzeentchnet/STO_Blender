"""Star Trek Online (STO) direct archive & asset importer for Blender 5.2+."""

from __future__ import annotations


def register() -> None:
    from .blender_io import anim_sync
    from .ui import operators, panels, preferences

    preferences.register()
    operators.register()
    panels.register()
    anim_sync.register()


def unregister() -> None:
    from .blender_io import anim_sync
    from .ui import operators, panels, preferences

    anim_sync.unregister()
    panels.unregister()
    operators.unregister()
    preferences.unregister()


if __name__ == "__main__":
    register()
