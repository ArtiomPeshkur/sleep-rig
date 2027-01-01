import os, sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="session")
def synthetic_night(tmp_path_factory):
    """Paths to a synthetic night prepared by the real benchmark code (see tests/synthetic.py)."""
    pytest.importorskip("numba")   # src/estimators.py (benchmark extras: pip install -e .[bench,test])
    pytest.importorskip("mne")     # src/data.py imports it, though the cache means no EDF is read
    import synthetic
    return synthetic.build(str(tmp_path_factory.mktemp("synthetic")))
