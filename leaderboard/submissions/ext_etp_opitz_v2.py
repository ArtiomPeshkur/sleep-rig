"""ext_etp_opitz with the hybrid's rising-flank gate: same port of OpitzLab/CL-phase ETP
(MIT, Copyright (c) 2019 OpitzLab; licence text and all constants in ext_etp_opitz.py), but a
wave may only fire once the causal 0.5-2 Hz signal is back up to 0.5 x |trough depth|.
Tuned parameter: offset (samples) added to the predicted peak time."""
import importlib.util, os

_spec = importlib.util.spec_from_file_location(
    "lb_ext_etp_base", os.path.join(os.path.dirname(os.path.abspath(__file__)), "ext_etp_opitz.py"))
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)


class ETPFlank(_base.ETP):
    name = "ext_etp_opitz_v2"
    gate = True


ESTIMATOR = ETPFlank()
