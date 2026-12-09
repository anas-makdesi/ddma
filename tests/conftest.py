"""Shared pytest settings.

With pytest-xdist (``pytest -n auto --dist loadgroup``, as CI runs it) the tests are spread
over worker processes one by one. A module- or session-scoped fixture would then be built
once in every worker that runs one of its tests; the tests that use such a fixture of the
suite are kept on one worker instead (one ``xdist_group`` per module), so each is built once.
"""

from __future__ import annotations

import pytest


@pytest.hookimpl(tryfirst=True)  # before pytest-xdist reads the groups
def pytest_collection_modifyitems(config, items):
    """Group the tests that share a module- or session-scoped fixture (pytest-xdist only)."""
    if not config.pluginmanager.hasplugin("xdist"):
        return
    for item in items:
        info = getattr(item, "_fixtureinfo", None)
        defs = getattr(info, "name2fixturedefs", {}) if info is not None else {}
        # only the suite's own fixtures (pytest's and plugins' have an empty baseid)
        if any(
            d and d[-1].baseid and d[-1].scope in ("module", "package", "session")
            for d in defs.values()
        ):
            item.add_marker(pytest.mark.xdist_group(item.module.__name__))
