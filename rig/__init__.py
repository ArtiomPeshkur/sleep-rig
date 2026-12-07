"""rig: live closed-loop acoustic stimulation around slowphase.

    EEG source (Muse S Athena via BrainFlow, OpenMuse/LSL, or a replay of a recorded night)
      -> derivation (default: Fpz minus mean mastoid, -(TP9+TP10)/2)
      -> causal resample to 100 Hz (the rate slowphase's Kalman constants were validated at)
      -> optional causal sleep gate
      -> slowphase.PhaseTargeter (Kalman timer by default; slowphase is used, never modified)
      -> scheduler: each click is placed at a fixed time after the EEG sample it was decided on
         (the latency budget), so Bluetooth packet jitter does not become phase jitter
      -> audio (wired output via sounddevice) or a logging player.

Nothing here has run on a real Muse S Athena yet. See rig/README.md for what is verified.
"""
from .resample import StreamResampler
from .clock import SampleClock
from .pipeline import Pipeline, ClickEvent, DERIVATIONS
from .players import NullPlayer, pink_click

__all__ = ["StreamResampler", "SampleClock", "Pipeline", "ClickEvent", "DERIVATIONS",
           "NullPlayer", "pink_click"]
