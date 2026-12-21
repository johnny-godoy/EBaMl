"""Fixtures of the tests of the compiled kernels."""

import pytest


@pytest.fixture
def warn_unproven(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow the kernels that return a certificate to run on a number larger than 2^900."""
    monkeypatch.setenv("EBAML_UNPROVEN_INPUTS", "warn")
