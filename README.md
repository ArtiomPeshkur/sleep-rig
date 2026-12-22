# sleep-rig: slow-wave phase estimator benchmark (Sleep-EDF, frontal EEG)

Two things live here:

- **`slowphase`**, a small MIT library: push EEG samples as they arrive, get back when to play a
  click so it lands on the slow-wave up-state. Streaming output is tested to match the offline
  benchmark click-for-click.
- **The benchmark** that chose its method: 12 causal timing methods scored against offline
  ground-truth phase on public sleep data.

```python
from slowphase import PhaseTargeter
pt = PhaseTargeter(fs=256, latency_s=0.055)           # your measured EEG + audio latency
for packet, in_nrem in stream:                         # e.g. 12-sample BLE packets
    for click in pt.push(packet, gate_on=in_nrem):     # gate = your causal NREM detector
        schedule_sound(at_sample=click.play_idx)
```

Install: `pip install git+https://github.com/ArtiomPeshkur/sleep-rig`

## Quickstart (no download)

```
pip install git+https://github.com/ArtiomPeshkur/sleep-rig
python examples/quickstart_synthetic.py      # needs a clone for the example file
```

It builds 10 minutes of synthetic sleep EEG whose true slow-wave phase is known, streams it
through `PhaseTargeter` in 12-sample packets, and prints how many clicks landed within ±45° of
the up-state (about 75% on the default seed). It runs in a few seconds and is checked by
`tests/test_quickstart.py`. It is a smoke test on easy fake data, not a benchmark result.

## Tests

```
pip install -e ".[bench,test]"
pytest                    # runs tests/ (learn/ holds unfinished exercises and is excluded)
```

The streaming-equals-offline checks run on a synthetic night built by the benchmark's own code
(`tests/synthetic.py`), so they need no data. With a prepared Sleep-EDF night in `cache/`,
`waves/` and `lb/` (see `leaderboard/prepare.py`) they also run on real data. Hardware tests
skip without BrainFlow. CI runs the suite on every push and pull request.

## Contributing, support and citing

Bug reports, questions and leaderboard submissions go in
[GitHub issues](https://github.com/ArtiomPeshkur/sleep-rig/issues); see
[CONTRIBUTING.md](CONTRIBUTING.md). Changes are listed in [CHANGELOG.md](CHANGELOG.md). To cite
the software, use [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button).

**Live rig (Muse S Athena → click):** `rig/` wraps slowphase with a BrainFlow/LSL source,
a 256→100 Hz resampler, a crude sleep gate, a drift-tracking clock, wired-audio playback,
latency tests and a Sleep-EDF replay mode. Record-only nights on a real Athena worked on
2026-12-09 and 2026-12-14; the audio test, tap test, sham and stim nights have not been run yet.
See [rig/README.md](rig/README.md) for what is and is not verified.

**v0.3 default: Kalman oscillator tracker, 77.7% ± 0.4 of clicks within ±45° of the up-state at
55 ms nominal latency (applied as 6 samples = 60 ms at 100 Hz) on all 153 Sleep-EDF nights (held-out people, oracle gate), +20.7 points over the
v0.1 hybrid in 10/10 splits, 94 on-target clicks per hour.** Borrowed from GPS carrier tracking:
the raw EEG is modelled as a slow (0.9 Hz) plus a fast (11 Hz) damped rotating oscillator, a
Kalman filter tracks them, and the slow one is rotated forward by the latency to give the phase
when the sound plays (`slowphase/kalman.py`; club leaderboard PR #2). No learned weights, works
for any latency; constants validated at 100 Hz only. Streaming output equals the leaderboard
harness click-for-click (`tests/test_kalman_equivalence.py`).

**It barely degrades with age**, unlike every other method: 79.5% (<=40), 77.1% (41-60),
77.3% (61-80), 76.5% (81+), vs the hybrid's 62.5 / 59.3 / 53.8 / 51.0 (55 ms, all 153 nights,
targets fixed at the values every all-ages split chose: -30 deg Kalman, -40 deg hybrid;
`src/kalman_by_age.py`, `results/kalman_by_age_55ms.csv`). It clicks on fewer armed waves in
older people (77% at 81+ vs 85% at <=40) but still gives 88 on-target clicks/h at 81+ vs 66
for the hybrid.

v0.2: ridge phase forecaster (`timer="ridge"`), 67.3% ± 0.5 of clicks within ±45° of the up-state at
55 ms latency on all 153 Sleep-EDF nights (78 people, ages 25-101, held-out people, oracle
gate).** It predicts the true phase at the moment the sound will play from the last 0.6-1 s of
EEG (leaderboard/submissions/ridge_forecast.py, club leaderboard PR #1). Shipped weights:
`slowphase/models/ridge_sleepedf_fpzcz_100hz_55ms.npz`, fit on all 153 nights (so any further
Sleep-EDF score with these exact weights is in-sample; the 67.3% is from held-out splits).
They are for 100 Hz and 55 ms: resample to 100 Hz, or refit with `scripts/train_ridge.py`
for your latency. Streaming output is tested to equal the leaderboard harness click-for-click
(`tests/test_ridge_equivalence.py`). `timer="echt"` keeps the v0.1 hybrid.

Forecast confidence: keeping only ridge clicks whose (cos, sin) output vector is at least the
running median length that night gives 83.2% within ±45° at half the dose (subjects 0-19,
5 splits; `src/ridge_confidence.py`, `results/ridge_confidence_s0-19.csv`); trough-depth
selection at a similar rule gives 71.0%.

v0.1 (flank + ecHT hybrid): 62.5% ± 3.1 at 55 ms on subjects 0-9. That is +5.0 ± 0.9 points over the
rising-flank trigger alone, better in 20/20 splits.

**All ages (153 nights, 78 people aged 25-101, 10 subject splits): hybrid 57.3% ± 0.8, +8.2 ± 0.6
points over the rising flank (10/10 splits), +10.5 on-target clicks per hour.** By age:
62.9% (<=40), 60.1% (41-60), 53.6% (61-80), 50.9% (81+). Older sleepers stay the hard case.
Gate = expert hypnogram (oracle) throughout; see caveats.

## Blinded STIM/SHAM nights (`trial/`)

Expectation alone can shift deep sleep more than closed-loop sound does, so the Muse nights
are a blinded, randomized n-of-1 trial: sealed permuted-block allocation, sham = same pipeline
with gain 0, outcomes hashed before unblinding. Protocol: `docs/trial/protocol.md`;
preregistration draft: `docs/trial/preregistration.md`; power: `results/trial_power.md`
(32 nights detect a +10% post-click slow-wave power change with 84% power on Sleep-EDF noise).

Week 1 of the closed-loop acoustic stimulation (CLAS) rig: before the Muse S Athena arrives,
measure offline how well different **causal** estimators time a click to the slow-wave up-state
(positive peak) on a forehead-like channel, with realistic end-to-end latency.

## Result (2026-12-07, v0)

At 55 ms latency (Bluetooth EEG + wired audio, the same assumption as closed-loop-sleep),
held-out people, 20 random 5/5 subject splits:

| method | % within ±45° (SD) | 0 ms | 100 ms | waves clicked | on-target clicks / h N2+N3 | mean error | R |
|---|---|---|---|---|---|---|---|
| Rising flank (r=0.5) + delay | **57.5** (3.6) | 56.8 | 56.6 | 88% | 73 | -17° | 0.63 |
| ecHT 1.0 s window | **55.6** (3.0) | 58.9 | 53.0 | 100% | 80 | -9° | 0.54 |
| ecHT 1.5 s window | **54.1** (2.8) | 60.6 | 50.2 | 100% | 78 | -5° | 0.52 |
| ecHT 2.0 s window | **50.6** (3.4) | 56.0 | 47.3 | 100% | 73 | -11° | 0.49 |
| AR forecast at flank | **43.3** (1.4) | 38.4 | 42.9 | 87% | 54 | -14° | 0.34 |
| Phase-locked loop | **41.1** (3.3) | 41.0 | 40.5 | 100% | 59 | -22° | 0.37 |
| Trough + fixed delay | **36.3** (3.0) | 36.0 | 36.5 | 100% | 52 | -24° | 0.30 |
| AR forecast at trough | **27.1** (0.7) | 27.2 | 27.1 | 100% | 39 | -53° | 0.13 |

- **Best hit rate: rising-flank trigger, 57.5% ± 3.6 within ±45°** (chance 25%).
- **ecHT (1 s window) clicks 7.2 ± 1.3 more on-target waves per hour** than the rising flank
  (80 vs 73, better in 20/20 splits) at a 1.9 ± 1.1 point lower hit rate (lower in 20/20),
  because it clicks every armed wave while the flank rule skips the 12% that never climb.
- ecHT is the best at **0 ms latency** (1.5 s window: 60.6%) but loses ~5-10 points per 50 ms of
  latency; the rising flank is flat from 0 to 100 ms. So latency decides which one to use.
- The trough + fixed delay baseline (36.3%) reproduces closed-loop-sleep's Phase 0 number
  (35.5-41.5%), which is the main sanity check that the scoring matches theirs.
- My PLL (41%) and AR-forecast (27-43%) are weak. That is likely my implementation (one
  untuned gain set; AR fit on 25 Hz decimated data), not proof that the methods are bad.
  Ferster et al. 2022 got >70% up-phase triggers with a PLL and a phase vocoder on Fpz-M2.

![benchmark](figures/fig_phase_benchmark.png)

## Negative result: ecology-style simplex forecasting

Sugihara's simplex projection (find the 16 most similar past waves by their last 0.6 s, average
their hindsight time-to-peak) was tested as a timing method, with a library of training
subjects or of earlier waves the same night. **53.7% / 53.3% within ±45° at 55 ms vs 62.1% for
the hybrid on the same 20 splits (-8.5 points, worse in 20/20).** It is also below the plain
rising flank. Kept here so nobody has to rerun it (`src/edm.py`, `src/edm_bench.py`,
`results/edm_simplex.csv`).

## Negative result: gravitational-wave-style template bank (timing)

A LIGO-style bank of 25 time-stretched copies of the mean slow wave, matched to each wave from
0.4 s before its trough up to the rising flank, predicting the up-state from the best match.
**46.1% vs 56.9% for the hybrid, all ages, same 10 splits; it also loses in every age band,
including 81+ (39.9 vs 50.8).** Only the timing use was tested; using the bank to *detect*
small waves in older sleepers (the original LIGO use) is still open. `src/template_bank.py`,
`src/template_bench.py`, `results/template_bank.csv`.

## Five untried ideas vs the Kalman tracker (2026-12-07): all lost or tied

Subjects 0-9, 20 held-out splits, 55 ms, same harness; paired difference to kalman_oscillator
(79.4%). `results/untried_ideas_55ms.csv`, files in `leaderboard/submissions/`.

| entry | idea borrowed from | % within ±45° | vs Kalman (SD) | worse in |
|---|---|---|---|---|
| kalman_10s | warm-up 10 s instead of 3 s | 79.4 | 0.00 (0.00) | 0/20 (identical) |
| kalman_imm | radar IMM: bank of 5 slow frequencies 0.6-1.35 Hz | 79.2 | -0.14 (0.08) | 19/20 |
| kalman_local_freq | GPS FLL: slow frequency per wave from 10 s spectral peak | 78.8 | -0.56 (0.34) | 19/20 |
| kalman_ridge | grey-box: Kalman state as extra ridge features | 77.8 | -1.54 (0.97) | 20/20 |
| kalman_harmonic | 2nd-harmonic oscillator for wave asymmetry | 77.7 | -1.65 (0.18) | 20/20 |

Reading: the single 0.9 Hz tracker is already at the optimum of this model family on this data;
the filter converges in under 3 s, and adapting frequency per wave adds noise rather than
removing lag. The grey-box loses because the ridge regression on (cos, sin) shrinks and blurs a
phase that the Kalman already gets right. Do not spend more time on Kalman variants here; the
remaining error is more likely in the truth definition, the gate, or the data.

## Latency jitter and confidence gating (Kalman)

`src/kalman_jitter_gate.py`, `results/kalman_jitter_gate.csv` (subjects 0-9, 20 splits, 55 ms).

**Jitter:** the sound plays at click + 55 ms + e, e ~ N(0, sd), which the estimator does not know.
Kalman 79.4 / 78.9 / 78.1 / 75.5% at sd 0 / 10 / 20 / 40 ms; hybrid 62.5 / 62.1 / 61.7 / 59.8;
flank 57.5 / 57.2 / 56.8 / 54.7. At 40 ms jitter Kalman still leads the hybrid by +15.8 ± 2.0
(min +12.6 across splits). Kalman loses the most points to jitter (-3.9 vs -2.7) because its
clicks are the tightest, but its lead holds.

**Gating (which waves to click):** keep a Kalman click only if the slow-oscillator amplitude at
play time is >= the running median of earlier clicks that night (causal; first 50 kept).
**86.3% within ±45° at half the dose (61 clicks/h), +7.0 ± 0.8 over all clicks, 20/20 splits**;
a coin flip at the same dose gives 79.2, trough depth gives 79.7. The Kalman variance P is
useless as a confidence signal: it reaches steady state and is identical for every wave.
So: amplitude gating trades 45 on-target clicks/h for 7 points of precision. Which matters
more (dose or precision) is a physiology question the benchmark cannot answer.

## Where the remaining error comes from (2026-12-07, round 2)

**Truth ambiguity is a large part of it** (`src/error_sources.py`, subjects 0-9). An oracle that
clicks exactly at the benchmark peak (0.5-2 Hz truth) is within ±45° of the peak under other
defensible truths only 98.7% (0.5-2 Hz 4th order), 94.0% (0.5-4 Hz, Luna's SO band), 86.3%
(0.3-4 Hz) and 64.5% (0.16-1.25 Hz SO band) of the time. Kalman scores 79.5 / 79.1 / 72.8 /
71.4 / 56.8 under the same truths. So "the peak" is uncertain by roughly 6-14 points before
any causal method starts; a paper should report at least two truths. Misses split 7.7% early,
12.8% late; hit rate is 77% on the shallowest depth quartile vs 81% on the deepest, 77% in N2
vs 81% in N3, and lowest for waves shorter than 0.8 s or longer than 1.6 s (77.5, 75.5%).

**The oracle stage gate does not inflate timing accuracy** (`src/gate_variants.py`, s0-9,
20 splits). Arming in any sleep stage (perfect sleep/wake detector, no NREM detector): Kalman
78.0 (hybrid 60.4); arming everywhere, wake included: 80.0 (hybrid 62.4). But with no gate,
79% of armed waves are outside N2/N3 (6.5% with the sleep-only gate). The gate decides
*whether* clicking is safe, not how well it is timed.

**Per-person calibration does not help** (`src/person_calib.py`, all 75 people with 2 nights).
Tuning the click target (or target + slow frequency) on a person's other night scores 76.8%
vs 77.5% for the population target, -0.6 ± 0.2 SE, better for 20/75 people. Even the best
target chosen on the test night itself only reaches 79.0. People's best targets differ by just
5.8° SD. Skip the calibration night. (Subjects 0-9 alone: +0.1, 5/10.)

**Spindle coupling phase IS a stable personal trait** (`src/coupling_stability.py`, own
implementation, Fpz-Cz, all ages). Preferred SO phase of spindle peaks: population mean -21°
(rising flank just before the peak), circular SD 75° across nights. For the 75 people with two
nights, night 2 is a median 25° from their own night 1, vs 50° from the population mean and
72° from another person; own night 1 is closer for 58/75; circular correlation r = 0.78
(permutation p = 0.0002; young subjects 0-9: r = 0.95). Coupling strength is weak (median MVL
0.13) and less stable (r = 0.41). One night (SC4762E, MVL 0.99) looks like an artifact.
Caveat: both Sleep-EDF nights used the same recording setup, so "person" and "electrode
placement" are confounded.

**The tracker can aim at any phase, if the flank gate is removed** (`src/aim_and_dose.py`, all
153 nights, aim tuned on even subjects, scored on odd and vice versa). With the rising-flank
gate, accuracy falls off before the peak: 77.7 (0°), 74.7 (-30°), 65.3 (-60°), 57.6 (-90°),
42.3 (-150°), because the flank comes too late to aim early. Arming at the trough instead:
81.0 (-120°), 82.0 (-90°), 79.7 (-60°), 76.2 (-30°), 72.1 (0°). So per-person
spindle-phase targeting is technically possible: flank gate for targets near the peak, trough
gate for earlier ones. Whether it changes memory or spindles is untested anywhere we know of.

**Amplitude gating dose curve** (all 153 nights, aim -30°, causal running quantile):

| keep clicks with amplitude >= quantile | 0 | 0.2 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|---|---|---|
| % within ±45° | 77.7 | 81.7 | 84.0 | 84.6 | 85.2 | 85.3 | 84.9 | 82.8 |
| clicks / h N2+N3 | 121 | 97 | 74 | 63 | 52 | 41 | 31 | 21 |
| on-target clicks / h | 94 | 79 | 62 | 53 | 44 | 35 | 26 | 17 |

Precision saturates at ~85% from q = 0.5; past that you only lose dose. q = 0.4 is the knee.

Not run: a particle filter. The tracker's model is linear-Gaussian, where a particle filter
gives the same answer as the Kalman filter; it only helps with a nonlinear model, and the
harmonic-shape model (the obvious nonlinearity) already lost.

## All ages

| age | trough + fixed delay | rising flank | ecHT 1 s | **hybrid** | hybrid on-target clicks/h |
|---|---|---|---|---|---|
| <=40 | 36.1 | 56.2 | 55.3 | **62.9** | 82 |
| 41-60 | 34.9 | 52.0 | 53.9 | **60.1** | 80 |
| 61-80 | 30.1 | 44.0 | 48.8 | **53.6** | 70 |
| 81+ | 25.8 | 42.6 | 45.4 | **50.9** | 66 |
| all | 32.1 | 49.1 | 51.2 | **57.3 ± 0.8** | 75 |

% of clicks within ±45° at 55 ms, held-out subjects, mean of 10 splits (`src/score_ages.py`,
`results/all_ages_splits.csv`). Closest published comparison: closed-loop-sleep Phase 0.7 with
the same oracle gate and its ridge timing model, 56.1 ± 0.9 (its own arming and lockout, so not
the same set of waves).

## Not a head-to-head with closed-loop-sleep's 61.8%

Their 61.8% uses 153 nights of all ages, a learned causal stage gate, the 2-minute sustain rule
and a ridge timing model. Here: 20 nights of 10 people aged 25-34 (young people are the easy
case in their own age table), the **expert hypnogram as the gate (oracle)**, no sustain rule,
and ~145 armed waves per hour of N2+N3 (theirs ~22-66). Different selection = different
denominator. The fair comparison is the next step: run my estimators inside their pipeline.

## Method

- Data: Sleep-EDF Expanded, Sleep Cassette SC4001-SC4092 (subjects 0-9, 2 nights each),
  EEG Fpz-Cz, 100 Hz, from PhysioNet's AWS open-data mirror (`physionet-open` bucket).
- Ground truth: zero-phase 2nd-order Butterworth 0.5-2 Hz (`sosfiltfilt`) + Hilbert on the
  whole night. Phase 0 = positive peak. Score = true phase at the moment the click plays.
- Arming (shared by all methods): causal 0.5-2 Hz Butterworth; inside hypnogram N2/N3, a
  trough deeper than the 5th percentile of all earlier negative half-waves that night
  (adaptive, per person); 2.5 s refractory. Each method then decides when to click within
  1.5 s; it may skip.
- Estimators: trough + fixed delay; rising flank at +0.5 x trough depth + delay; 2nd-order PLL
  on the causal band-pass (0.3 Hz loop bandwidth); endpoint-corrected Hilbert transform
  (Schreglmann et al. 2021) on 1.0/1.5/2.0 s raw windows; Zrenner-style AR forecast of the
  next peak. One parameter per method (delay or target phase) tuned on training subjects.
- Latency: click plays L ms after the last sample used; L = 0, 55, 100 ms, no jitter.

## Next

1. Fair comparison: plug ecHT / flank into closed-loop-sleep's pipeline (same gate, all 153
   nights, all ages).
2. ecHT + flank hybrid (flank arms, ecHT phase + instantaneous frequency schedules) and a
   confidence filter on ecHT amplitude.
3. Fix the PLL (gain sweep) and AR (no decimation, Burg fit) before calling them weak.
4. Latency jitter; Muse Athena montage once the band arrives (record nights with no sound).

## Reproduce

```
pip install -r requirements.txt
bash scripts/download_sleepedf.sh data/sedf           # ~1 GB, subjects 0-9 (edit the SC40 prefix for all 153 nights, ~7 GB)
python -I src/extract.py data/sedf cache waves        # ~2 min
python -I src/score.py waves results/results_splits.csv              # ~8 min
python -I src/figure.py waves results/results_splits.csv figures/fig_phase_benchmark.png
```

Not a medical device. No claim that stimulation improves sleep.
