import qia


def test_package_exposes_version() -> None:
    assert isinstance(qia.__version__, str)
    assert qia.__version__
