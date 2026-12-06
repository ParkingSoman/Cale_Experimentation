"""Pytest configuration and shared fixtures for the Kimi K3.1 Pro Sprint-2 E2E suite."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import pytest

from .fixtures_and_validators import (
    REAL_REPO_ROOT,
    build_planted_mini_kimi,
    evict_lab_modules,
    write_mini_kimi_shards_to_dir,
)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "tier1: Tier 1 feature functional tests")
    config.addinivalue_line("markers", "tier2: Tier 2 boundary, corner, and AST anti-cheat tests")
    config.addinivalue_line("markers", "tier3: Tier 3 cross-feature integration tests")
    config.addinivalue_line("markers", "tier4: Tier 4 real-world acceptance gate scenarios")
    config.addinivalue_line("markers", "feature(fid): Feature identifier F1..F9")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    mode = os.environ.get("KIMI_E2E_MODE", "").strip().lower()
    if not mode or mode == "all":
        return
    kept = []
    deselected = []
    for item in items:
        is_t4 = any(m.name == "tier4" for m in item.iter_markers())
        if mode == "suite" and is_t4:
            deselected.append(item)
        elif mode == "acceptance" and not is_t4:
            deselected.append(item)
        else:
            kept.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept


@pytest.fixture(scope="session", autouse=True)
def _isolated_mpl_config_dir(tmp_path_factory: pytest.TempPathFactory):
    if "MPLCONFIGDIR" not in os.environ:
        mpl_dir = tmp_path_factory.mktemp("mpl_cfg")
        os.environ["MPLCONFIGDIR"] = str(mpl_dir)


@pytest.fixture(scope="function")
def target_root() -> Path:
    raw = os.environ.get("KIMI_E2E_TARGET_ROOT")
    root = Path(raw).resolve() if raw else REAL_REPO_ROOT.resolve()
    evict_lab_modules()
    return root


@pytest.fixture(scope="function")
def mini_kimi() -> Dict[str, Any]:
    return build_planted_mini_kimi()


@pytest.fixture(scope="function")
def mini_kimi_disk_dir(tmp_path: Path, mini_kimi: Dict[str, Any]) -> Dict[str, Any]:
    paths = write_mini_kimi_shards_to_dir(mini_kimi, tmp_path)
    return {"root": tmp_path, "mini": mini_kimi, "paths": paths}
