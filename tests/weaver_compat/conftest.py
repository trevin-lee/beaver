"""weaver-compatibility tests: run against a real weaver-core install.

Locally they skip when weaver-core (or the particle_transformer checkout) is missing. CI sets
BEAVER_COMPAT_REQUIRED=1, which turns those skips into failures so they can't pass silently.
"""

import os

import pytest

REQUIRED = os.environ.get("BEAVER_COMPAT_REQUIRED") == "1"


def require_weaver():
    try:
        import weaver  # noqa: F401
    except ImportError:
        if REQUIRED:
            raise
        pytest.skip(
            "weaver-core not installed (pip install weaver-core==0.5.5)", allow_module_level=True
        )


def require(condition: bool, why: str):
    """skipif that becomes a hard failure in CI."""
    if REQUIRED and not condition:
        raise RuntimeError(f"BEAVER_COMPAT_REQUIRED=1 but {why}")
    return pytest.mark.skipif(not condition, reason=why)
