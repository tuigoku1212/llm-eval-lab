"""Shared fixtures. Every test is offline: no real API is ever called."""

from __future__ import annotations

from pathlib import Path

import pytest

from .helpers import REPO_ROOT


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT
