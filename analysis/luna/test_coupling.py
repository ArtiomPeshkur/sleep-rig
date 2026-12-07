import math, os
import pytest

EDF = os.environ.get("SC4001_PSG", "data/sedf/SC4001E0-PSG.edf")
HYP = os.environ.get("SC4001_HYP", "data/sedf/SC4001EC-Hypnogram.edf")


def test_luna_to_repo_convention():
    from coupling import luna_to_repo_deg  # write this helper first
    assert math.isclose(luna_to_repo_deg(270), 0, abs_tol=1e-9)   # positive peak
    assert math.isclose(abs(luna_to_repo_deg(90)), 180, abs_tol=1e-9)  # trough


@pytest.mark.skipif(not os.path.exists(EDF), reason="download Sleep-EDF first")
def test_coupling_phase_runs():
    from coupling import coupling_phase
    ph = coupling_phase(EDF, HYP)
    assert -180 <= ph <= 180
