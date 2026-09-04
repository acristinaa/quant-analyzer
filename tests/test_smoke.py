"""Trivial smoke test.

Exists so CI has a green check to enforce from day one, before any real code
lands. Replaced in substance by the unit and integration tests that arrive
with later feature branches.
"""

import qia


def test_package_exposes_version() -> None:
    assert isinstance(qia.__version__, str)
    assert qia.__version__
