# Slow-wave phase leaderboard (Miami Neuromodulators)

Every club member submits **one causal estimator**, in one file. It is scored on the same
benchmark as the main repo (v0): Sleep-EDF Fpz-Cz, subjects 0-9 (20 nights), held-out people.

## The challenge

During deep sleep (N2/N3), the EEG shows slow waves (~0.5-2 Hz). Closed-loop acoustic
stimulation plays a short click timed to the **up-state** (the positive peak). Your job: after a
deep trough has been detected, decide **when to click** so the sound lands on the peak, using
only the EEG you have seen so far.

- **Ground truth** (never shown to your estimator on scored subjects): the whole night filtered
  0.5-2 Hz with a zero-phase 2nd-order Butterworth (`sosfiltfilt`), then Hilbert phase.
  Phase 0 = positive peak, ±180° = trough.
- **Arming** (done for you, same for everyone): causal 0.5-2 Hz Butterworth; inside expert-scored
  N2/N3; a trough deeper than the 5th percentile of all earlier negative half-waves that night;
  2.5 s refractory. That gives 14,467 armed waves over 20 nights.
- **Your decision**: at each sample `j = 0 … 149` (1.5 s) after the trough, click now or wait.
  You may skip a wave (never click).
- **Score**: % of clicks whose true phase **at the moment the sound plays** is within ±45° of the
  peak. Chance is 25%. Primary latency L = 55 ms (Bluetooth EEG + wired audio). 0 and 100 ms are
  also reported.
- **Splits**: 20 random 5/5 splits of the 10 subjects (`numpy.random.default_rng(0)`, drawn
  exactly as `src/score.py`). Your one parameter is tuned on the 5 training subjects (best hit
  rate on a grid you supply); the score is the hit rate on the 5 held-out subjects. Reported:
  mean ± SD over splits, and the paired difference to the current best (hybrid flank + ecHT).

## Causal rules

1. **No future samples.** At step `j` you see only samples up to and including `trough + j`.
   The harness enforces this: `obs.raw` / `obs.bp` are fresh read-only copies of the last
   `history_s` seconds ending at the current sample. Data after it is never handed to you.
2. **Latency is added after your decision.** If you click at step `j` and ask for a delay `d`
   samples, the sound plays at `trough + j + max(d, L)`. You cannot schedule earlier than the
   latency allows. Clicks that would play after `trough + 1.89 s` do not count (they count as
   waves not clicked).
3. **Tuned/trained only on training subjects.** Your one parameter is picked on training
   subjects. If you learn a model (`trainable = True`), `fit()` receives only the training
   subjects' nights of that split (with their ground truth, as labels). It is refit every split.
4. **Do not read data yourself.** No `np.load`, `open`, globbing the data folder, global state
   that survives across nights, or peeking at the ground truth. `run.py` warns on suspicious
   source text and maintainers review every submission by hand.
5. **One parameter.** Constants are fine, but anything you hand-tuned by looking at test scores
   defeats the point. Choose them once, before running the full leaderboard, and say so in your
   docstring. Fixed seeds if you use randomness.
6. Keep it under ~10 minutes on a laptop for all three latencies.

## Setup and run

```bash
pip install mne numpy scipy numba pandas
bash scripts/download_sleepedf.sh ~/data/sedf              # ~1 GB, AWS mirror of PhysioNet
python -I leaderboard/prepare.py ~/data/sedf ~/data/work   # ~1 min on 4 cores
python -I leaderboard/run.py ~/data/work/lb                # 55 ms only, ~6 min for all
python -I leaderboard/run.py ~/data/work/lb --latency 0,55,100      # full table, ~15 min
python -I leaderboard/run.py ~/data/work/lb --only my_name,hybrid_flank_echt   # just yours
```

`prepare.py` reuses `src/extract.py` unchanged (same arming and truth), then cuts each armed
wave's 10 s of history + 1.5 s horizon into `WORK/lb/*.npz`. `run.py` writes
`leaderboard/results.csv` (summary) and `leaderboard/results_splits.csv` (per split) and prints
the markdown table below.

## How to submit

Copy `submissions/trough_delay.py` (simplest) or `submissions/flank.py` to
`submissions/<your_name>.py` and open a pull request that adds only that file.

```python
import numpy as np
from interface import Estimator

class MyEstimator(Estimator):
    name = "my_name"
    author = "Your Name"
    history_s = 1.0          # seconds of past EEG in each window (max 10)
    trainable = False        # True -> fit(train, ctx) is called per split

    def param_grid(self, ctx):               # your ONE tunable parameter
        return np.arange(ctx.latency / ctx.fs, 0.5, 0.01)

    def start(self, waves, p, ctx):          # once per night; waves.depth = trough depths (uV)
        return {"thr": 0.5 * np.abs(waves.depth)}

    def step(self, obs, state, p):           # called for j = 0 .. 149 after the trough
        # obs.raw, obs.bp: (k, n) windows ENDING NOW (k = waves tonight, n = history_s * fs)
        # obs.j: samples since trough; obs.active: waves not yet clicked; obs.ctx: fs, latency
        # return (k,) ints: -1 = wait, d >= 0 = click now, sound plays max(d, L) samples later
        return np.where(obs.bp[:, -1] >= state["thr"], int(round(p * obs.ctx.fs)), -1)

ESTIMATOR = MyEstimator()
```

All waves of a night are processed together (vectorise with numpy; no per-wave Python loops if
you can avoid them). Only the first non-negative return per wave counts. `fs` = 100 Hz,
L = 0 / 6 / 10 samples. Full field documentation: `interface.py`. You may import numpy, scipy
and `slowphase` (e.g. `from slowphase import ECHT`).

## Results (20 splits, held-out subjects)

### 55 ms latency (primary)

| rank | submission | author | % within ±45° (SD) | vs hybrid (SD) | better in | clicked | on-target/h | mean err | R |
|---|---|---|---|---|---|---|---|---|---|
| 1 | ridge_forecast | ML baseline | **71.0** (2.6) | +8.5 (0.8) | 20/20 | 87% | 89 | -2° | 0.72 |
| 2 | hybrid_flank_echt | reference (v0.1) | **62.5** (3.1) | reference | - | 88% | 79 | -7° | 0.64 |
| 3 | flank | reference (v0) | **57.5** (3.6) | -5.0 (0.9) | 0/20 | 88% | 73 | -17° | 0.63 |
| 4 | echt_1s | reference (v0) | **55.6** (3.0) | -6.9 (0.6) | 0/20 | 100% | 80 | -9° | 0.54 |
| 5 | trough_delay | reference (v0) | **36.3** (3.0) | -26.1 (1.1) | 0/20 | 100% | 52 | -24° | 0.30 |

### 0 and 100 ms

| submission | 0 ms (SD) | vs hybrid | 100 ms (SD) | vs hybrid |
|---|---|---|---|---|
| ridge_forecast | **74.8** (2.6) | +9.1 (1.1), 20/20 | **66.1** (2.0) | +7.8 (1.4), 20/20 |
| hybrid_flank_echt | 65.7 (3.1) | reference | 58.3 (2.5) | reference |
| echt_1s | 58.9 (2.9) | -6.8 | 53.0 (3.0) | -5.3 |
| flank | 56.8 (3.4) | -8.9 | 56.6 (3.1) | -1.7 |
| trough_delay | 36.0 (2.6) | -29.7 | 36.5 (2.8) | -21.8 |

**Reproduction check.** The four reference submissions reimplement `src/score.py`'s `flank`,
`hyb_cross_100`, `echt100` and `fixed` through this interface. Their per-split held-out hit
rates are identical to `src/score.py` (max difference 0.0 points, all 20 splits, all three
latencies): flank 57.5 ± 3.6, hybrid 62.5 ± 3.1 at 55 ms.

### The ML baseline (`submissions/ridge_forecast.py`)

The baseline keeps the hybrid's skeleton (rising flank picks the waves, then click when the
phase enters a target window) but replaces the ecHT phase with a **ridge regression** that
predicts (cos, sin) of the true phase at **play time** (now + L) from the last 0.6 s of causal
band-passed EEG, the last 1 s of raw EEG (both scaled by trough depth), the ecHT phase, time
since the trough and log depth. It is closed-form numpy, refit on the 5 training subjects in
every split (~240k rows), and tuned only on its target phase. Result: **71.0 ± 2.6% at 55 ms,
+8.5 ± 0.8 points over the hybrid, better in 20/20 splits**, with the same 87-88% of waves
clicked.

Caveats: (1) The constants (ridge alpha 30, feature lengths, training span 0.8 s after the flank)
were chosen once and not tuned, but a first version was tried and dropped: it regressed
time-to-peak at the flank sample and scored **53.5 ± 2.8%** (-8.9 vs hybrid), because the time
to the next peak is bimodal when the flank arrives late. Two looks at the held-out data, not one.
(2) The model learns to predict this benchmark's own ground truth (a 0.5-2 Hz zero-phase filter);
how much of the gain transfers to "real" up-states, other ages, or the Muse montage is untested.
(3) Same oracle-hypnogram gate and young subjects as v0.


**Untouched-subject check (`holdout.py`).** To test whether the gain was tuned to subjects 0-9,
every method was trained and tuned on all 20 nights of subjects 0-9, then scored once on
Sleep-EDF subjects 10-19 (19 nights, never used while building anything), at 55 ms:
ridge 70.9%, hybrid 62.6%, flank 55.4% within ±45°; clicked 88-89% of waves each; on-target
clicks per hour 92 vs 82. Ridge minus hybrid per subject: **+8.2 points, 95% bootstrap CI
[+7.0, +9.5], better in 10/10 subjects.** So the gain is not an artifact of looking at the 0-9
splits twice. Caveats (2) and (3) still apply: same truth filter, same oracle gate, young adults.

**All ages (153 nights, 78 subjects).** Run by the main benchmark thread with this harness:
10 random half/half subject splits, 55 ms, oracle gate
(`python -I leaderboard/run.py WORK/lb --nsplit 10 --expect-nights 0`, data prepared with the
F/G-night fix in `src/data.py`). **ridge 67.3 ± 0.5% vs hybrid 57.1 ± 0.6%, +10.2 ± 0.2 points,
better in 10/10 splits**; on-target clicks per hour 85 vs 73; both click ~87% of waves. The
hybrid number matches the independent `src/score_ages.py` result (57.3%), so harness and
scorer agree. Files: `results_allages/`.

### Kalman oscillator tracker (`submissions/kalman_oscillator.py`), borrowed from GPS receivers

GPS receivers track a carrier's phase with a state-space (Kalman) model instead of a fixed filter.
Same idea here (state-space phase estimation, Matsuda & Komaki 2017; Wodeyar et al. 2021): model
raw EEG as two noisy rotating oscillators (0.9 Hz slow wave, 11 Hz to absorb spindles/alpha) plus
white noise, filter causally, and rotate the slow oscillator's state forward by the latency to
predict the phase at play time. Same flank skeleton as the hybrid. No learning; constants set
once before scoring, not tuned.

| latency | kalman (SD) | ridge | hybrid | kalman - hybrid | better in |
|---|---|---|---|---|---|
| 0 ms | **83.2** (1.0) | 74.8 | 65.7 | +17.5 (2.3) | 20/20 |
| 55 ms | **79.4** (1.2) | 71.0 | 62.5 | +16.9 (2.0) | 20/20 |
| 100 ms | **72.0** (0.9) | 66.1 | 58.3 | +13.7 (2.2) | 20/20 |

Untouched subjects 10-19 (`holdout.py`, 55 ms): kalman 79.5%, ridge 70.9%, hybrid 62.6%;
kalman minus hybrid per subject +17.0 points, 95% bootstrap CI [+15.5, +18.4], 10/10 subjects;
on-target clicks/h 100 vs 92 vs 82; it clicks 82-86% of waves (hybrid 88%). Caveats: scored
against this benchmark's 0.5-2 Hz zero-phase truth (an oscillator model near 0.9 Hz may suit that
definition, see the check below); Muse montage untested.

**All ages (153 nights, 78 subjects, 10 half/half splits, 55 ms; run by the main benchmark
thread):** kalman 77.7 ± 0.4% vs hybrid 57.1% (+20.7 ± 0.5, 10/10), ridge 67.3%; clicks 82% of
waves, 94 on-target/h (ridge 85, hybrid 73).

**Different truth definition (`alt_truth.py`).** Rescored subjects 0-9 with truth = whole-night
zero-phase 0.3-4 Hz Butterworth + Hilbert instead of 0.5-2 Hz (ridge retrained on the new truth),
55 ms: kalman 71.7 ± 1.2%, ridge 66.4 ± 2.4%, hybrid 43.5 ± 3.6%, flank 41.8 ± 3.9%; kalman -
hybrid +28.2 (20/20). All methods lose points with a wider band (the phase is noisier), but the
oscillator model loses the least, so its lead is not an artifact of the 0.5-2 Hz definition.

## Other groups' methods (external entries, 2026-12-07)

Each entry re-implements a published, open-source real-time phase method in this harness. No
external code was copied: methods were ported to numpy from code or paper, licence recorded in
each file. Constants were set before scoring (adapted to the 0.5-2 Hz band where the authors gave
none). Subjects 0-9, 20 splits; hybrid = 62.5% at 55 ms.

| entry | source (licence) | 0 ms | 55 ms (SD) | 100 ms | vs hybrid at 55 ms |
|---|---|---|---|---|---|
| ext_eegepe_mcintosh_v2 | McIntosh & Sajda 2020 JNE, py_eegepe linear predictor (MIT) | | **74.9** (2.1) | | +12.4, 20/20 |
| ext_cecht_osmers | calibrated ecHT, Osmers (BSD-3 + no-profit/no-military clause) | 62.2 | 60.8 (3.1) | 57.2 | -1.7, 0/20 |
| wavelet_extrapolate | TWave-style Morlet + extrapolation, from paper (ptas_benchmarks has no licence) | | 56.2 (2.7) | | -6.3 |
| ext_causal_phase_chen | Chen streaming cecHT, flank skeleton (BSD-3) | 53.7 | 55.9 (3.6) | 56.1 | -6.6, 0/20 |
| ext_eegepe_mcintosh | py_eegepe FIR + Hilbert + group-delay push (MIT) | | 49.1 (2.7) | | -13.4, 0/20 |
| ext_etp_opitz_v2 | ETP (Shirinpour 2020 JNE) + flank gate (MIT) | | 44.8 (1.9) | | -17.7, 0/20 |
| ext_causal_phase_chen_crossing | Chen's own positive-crossing trigger, no gate | 44.1 | 42.7 (3.3) | 41.3 | -19.8, 0/20 |
| ext_etp_opitz | ETP as published (learned cycle, last peak + cycle) | | 37.6 (1.7) | | -24.8, 0/20 |

Untouched subjects 10-19 (`holdout.py`, 55 ms): ext_eegepe_mcintosh_v2 75.2% vs hybrid 62.6%,
+12.6 [95% CI +11.3, +14.0], 10/10 subjects. All ages (153 nights, 10 half/half splits, 55 ms; run by
the main benchmark thread): McIntosh linear 71.4 ± 0.3% (86% clicked, 90 on-target/h) vs kalman
77.7 ± 0.4%, ridge 67.3%, hybrid 57.1%; kalman - McIntosh +6.3 ± 0.3, 10/10. Ranking at 55 ms: kalman 79.4 > McIntosh linear
74.9 > ridge 71.0 > hybrid 62.5 > everything else. All methods project their estimate forward to play time; what separates them is how
accurately they estimate the **current phase at the window edge** (Kalman state, learned linear
maps) versus edge-sensitive transforms (Hilbert variants), interval rules (ETP) and wavelets. Calibration of ecHT cannot change the score
here because its gain is a constant phase shift that the tuned target absorbs.
Fidelity notes are in each file's docstring (e.g. McIntosh GRU/MLP not ported; Chen's 250 Hz
resampler omitted; Osmers' window/band extrapolated from his alpha settings).

## Files

- `interface.py`: the `Estimator` base class and the data classes your code receives.
- `prepare.py`: builds per-wave data from Sleep-EDF (reuses `src/`).
- `alt_truth.py`: rebuilds the data with a different ground-truth band for robustness checks.
- `holdout.py`: train on subjects 0-9, score once on untouched subjects 10-19.
- `run.py`: scores every `submissions/*.py`, writes `results.csv`, `results_splits.csv`.
- `submissions/`: reference methods (`flank`, `hybrid_flank_echt`, `echt_1s`, `trough_delay`)
  and the ML baseline (`ridge_forecast`).
