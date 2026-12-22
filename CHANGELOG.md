# Changelog

All notable changes to `slowphase` and the benchmark. Dates are when the change reached `main`.
Versions before 0.3.0 were not tagged; their commits are listed so they can be checked out.

## Unreleased

- CI: GitHub Actions runs `pytest` on Python 3.10-3.13 for every push and pull request.
- Tests: the three streaming-equals-offline checks (ecHT hybrid, ridge, Kalman) now also run on a
  synthetic night built by the benchmark's own extraction code (`tests/synthetic.py`), so they no
  longer skip without the Sleep-EDF download.
- `examples/quickstart_synthetic.py`: runs without data; tested by `tests/test_quickstart.py`.
- `pytest` with no arguments now collects `tests/` only (`learn/` holds unfinished exercises).
- Docs: README live-rig status matches `rig/README.md`; "55 ms" is stated as applied (6 samples =
  60 ms at 100 Hz); package description names the Kalman tracker as the default.
- Added `CONTRIBUTING.md`, `CITATION.cff`, this changelog.

## 0.3.0 (2026-12-07; tag to be added)

- Default timer is the Kalman oscillator tracker (`slowphase/kalman.py`, `timer="kalman"`): no
  learned weights, any latency, constants validated at 100 Hz. 77.7% ± 0.4 of clicks within ±45°
  of the up-state on all 153 Sleep-EDF nights (held-out people, oracle gate, 55 ms nominal).
- Ridge (`timer="ridge"`) and the v0.1 hybrid (`timer="echt"`) kept.
- Later additions without a version bump: robustness analyses (#12), round 2 analyses (#11),
  live Muse S Athena rig `rig/` (#9), blinded n-of-1 trial tooling `trial/` (#10), preprint
  v0.3 (#13); rig reconnect on silent band and MAC handling (#14, 2026-12-15).

## 0.2.0 (2026-12-07, commit 5d06a4b)

- Default timer: ridge phase forecaster with shipped weights for 100 Hz / 55 ms
  (`slowphase/models/ridge_sleepedf_fpzcz_100hz_55ms.npz`). 67.3% ± 0.5 on all 153 nights.

## 0.1.0 (2026-12-07, commit 4ce1a08)

- First `slowphase` release: streaming rising-flank + ecHT hybrid targeter, streaming-equals-
  offline test, BrainFlow example. Benchmark v0 on Sleep-EDF Fpz-Cz (e8c10f3).
