"""slowphase: causal slow-wave up-state targeting for closed-loop acoustic stimulation."""
from .stream import PhaseTargeter, Click
from .echt import ECHT
from .ridge import RidgeModel

__all__ = ["PhaseTargeter", "Click", "ECHT", "RidgeModel"]
__version__ = "0.2.0"
