"""slowphase: causal slow-wave up-state targeting for closed-loop acoustic stimulation."""
from .stream import PhaseTargeter, Click
from .echt import ECHT
from .ridge import RidgeModel
from .kalman import KalmanOscillator

__all__ = ["PhaseTargeter", "Click", "ECHT", "RidgeModel", "KalmanOscillator"]
__version__ = "0.3.0"
