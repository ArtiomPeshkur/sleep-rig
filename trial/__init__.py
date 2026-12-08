"""trial: blinded n-of-1 STIM/SHAM protocol for closed-loop acoustic stimulation nights.

Self-experiment tooling. The arm of each night is sealed in an encrypted allocation file and
never printed, logged or written next to the night's data. Every night runs the identical
pipeline; on SHAM nights the audio player is built with gain 0, so the same zero-amplitude
waveform goes through the same open output stream at the same times. See docs/trial/.
"""
from .allocation import SealedAllocation, generate
from .blind import BlindedPlayer, open_session

__all__ = ["SealedAllocation", "generate", "BlindedPlayer", "open_session"]
