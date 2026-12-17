"""Check the source tree and Sage stub contracts, including expected type errors."""

import subprocess
import sys
from pathlib import Path

import pytest
from sage.all import QQ

from uconf import Lie
from uconf.models.lie import LieComponent


def test_sage_cached_method_callers():
    """Keep the two cache layouts and calling conventions in sync with Sage."""
    component = Lie(3, QQ)
    keys = component._basis_keys()
    assert component._basis_keys.cache is keys
    assert component._basis_keys.f(component) == keys
    with pytest.raises(TypeError):
        LieComponent._basis_keys(component)  # pyright: ignore[reportCallIssue]

    key = keys[0]
    coeffs = component._assoc_from_basis_key(key)
    assert LieComponent._assoc_from_basis_key.cached(component, key) is coeffs
    assert component._assoc_from_basis_key.f(component, key) == coeffs


def test_sage_typing_contracts():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pyright",
            "--pythonpath",
            sys.executable,
            "src",
            "tests/typing/contracts.py",
            "typings",
        ],
        check=False,
        cwd=root,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
