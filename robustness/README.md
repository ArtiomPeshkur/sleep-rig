# Robustness: latency, arming rule, sleep-stage gate, forehead-like montage

These are the checks a reviewer will run first. Everything here reuses `leaderboard/run.py`
(same estimators, truth, metric, split draw) unchanged; only the input data or the latency changes.
Numbers: % of clicks whose true phase when the sound plays is within ±45° of the up-state peak,
held-out subjects, mean (SD over splits). "Paired" differences use identical splits.

**Latency label.** At 100 Hz the harness rounds latency to whole samples: "55 ms" is 6 samples,
i.e. **60 ms**. The sweep below uses exact multiples of 10 ms except that point.

## 1. Accuracy vs end-to-end latency (`latency_sweep.py`)

Sleep-EDF subjects 0-9, 20 splits (the 55 ms split draw reused at every latency, so each curve is
paired across latencies). Estimators plan with the true latency.

![latency](fig_latency.png)

| latency (ms) | Kalman | McIntosh | hybrid | ecHT 1 s | flank | trough + delay |
|---|---|---|---|---|---|---|
| 0   | 83.4 | 79.9 | 66.0 | 59.3 | 57.4 | 36.3 |
| 20  | 82.6 | | 65.0 | 58.0 | 57.4 | 36.3 |
| 40  | 81.5 | | 64.2 | 56.8 | 57.4 | 36.3 |
| 60 ("55") | 79.4 | 74.9 | 62.5 | 55.6 | 57.5 | 36.3 |
| 80  | 76.1 | | 60.5 | 54.2 | 57.3 | 36.3 |
| 100 | 71.9 | 69.5 | 57.8 | 52.5 | 56.3 | 36.3 |
| 120 | 66.7 | | 54.3 | 50.4 | 53.4 | 36.3 |
| 150 | 58.4 | 58.7 | 48.2 | 47.8 | 48.1 | 36.3 |

Kalman − McIntosh, paired over 20 splits: +3.5 (0 ms, 20/20), +4.4 (60), +2.4 (100, 20/20),
**−0.3 ± 0.9 at 150 ms (Kalman better in 8/20): a tie.**

- Kalman loses ~1 pt per 20 ms up to 60 ms, then ~2-3 pts per 20 ms. At 120 ms it is still above
  the hybrid at 0 ms. It is first up to at least 100 ms; by 150 ms the learned McIntosh map
  (trained for that latency) has caught up. Long delays favour methods trained on the delay.
- TWave-style wavelet: 59.9 at 0 ms (only point run; ~12 min per latency). Ridge not swept.
- McIntosh 60 ms point = the arming-sweep p5 run (identical data and splits).
- Latency **jitter** was already tested in `src/kalman_jitter_gate.py` (PR #4; Gaussian SD up to
  40 ms: Kalman 75.5 vs hybrid 59.8), so it is not repeated here.
- Practical reading: measure the real Muse → laptop → audio delay before night 1. Below ~80 ms the
  choice of method matters far more than the delay; above ~120 ms everything degrades quickly.

## 2. Arming-threshold sweep (`arming_prepare.py`)

Question (PR #8): does the Kalman lead exist only because the default arming (trough deeper than
the 5th percentile) selects large, bursty waves? Rebuilt subjects 0-9 with the adaptive threshold
at p5 (default, reproduces v0 exactly: 14,467 waves), p15, p30, p50 and "all" (any N2/N3 trough,
2.5 s refractory kept).

| threshold | waves | median trough | Kalman | McIntosh | ridge | hybrid | ecHT 1 s | Kalman − McIntosh | Kalman − ecHT |
|---|---|---|---|---|---|---|---|---|---|
| p5 (default) | 14,467 | −57 µV | 79.4 | 74.9 | 71.0 | 62.5 | 55.6 | +4.4 (20/20) | +23.8 (20/20) |
| p15 | 32,886 | −42 µV | 76.9 | 72.6 | 68.0 | 59.6 | 53.6 | +4.3 (20/20) | +23.3 (20/20) |
| p30 | 56,807 | −31 µV | 73.8 | 69.8 | 64.4 | 57.6 | 51.9 | +3.9 (5/5) | +21.9 (10/10) |
| p50 | 88,152 | −21 µV | 70.9 | 67.2 | 61.8 | 56.6 | 51.3 | +3.8 (5/5) | +19.6 (10/10) |
| none (any N2/N3 trough) | 129,928 | −12 µV | 66.9 | 64.0 | 54.9 | 54.5 | 51.2 | +2.9 (5/5) | +15.7 (10/10) |

Splits: p5/p15 20 splits for all methods; p30/p50/none 10 splits for Kalman/hybrid/ecHT and the
first 5 of those for McIntosh/ridge (training on up to 130k waves is slow). Differences are paired
on the same split; (n/m) = splits where Kalman is better. Full table: `results/summary_arming.csv`
(`arming_table.py`).

- **The lead is not an artifact of the arming rule.** Kalman is first at every threshold and beats
  every other method in every paired split, including when every N2/N3 trough is armed.
- **But the rule inflates it.** From p5 to no threshold, Kalman loses 12.5 points; ecHT loses 4.4.
  The lead over ecHT shrinks from +23.8 to +15.7, and over McIntosh from +4.4 to +2.9. This fits
  the synthetic finding (Kalman wins on bursty waves, ecHT on steady ones): large, isolated waves
  suit an oscillator model most. The preprint should report the sweep, not only p5.
- All methods drop as shallower waves are armed. Part of that is the task getting harder, and
  part is that the "true" phase of a 12 µV wave is itself poorly defined (filtfilt truth on noise).

## 3. Realistic (non-oracle) sleep-stage gate (`gate_prepare.py`)

The oracle gate (expert N2/N3) is replaced by a causal EEG-only logistic gate on 7 features of the
last 30 s of Fpz-Cz (relative power in 0.5-2, 2-4, 4-8, 8-12, 12-16, 16-30 Hz + total power),
trained on subjects 0-9 and applied to the **133 nights of subjects 10-82 it never saw**.
Recording window = 30 min before the first to 30 min after the last scored sleep epoch (band put
on at bedtime). 10 subject splits over those 133 nights; Kalman, hybrid, flank only.

| gate | N2/N3 caught | precision | armed waves | armed in W/N1/REM | Kalman | hybrid | flank | Kalman on-target/h |
|---|---|---|---|---|---|---|---|---|
| oracle (expert) | 100% | 100% | 86,279 | 0% | 77.3 (0.4) | 56.9 | 49.1 | 94 |
| posterior > 0.5 | 79.1% | 85.5% | 82,872 | 11.4% | 77.0 (0.3) | 56.9 | 49.2 | 89 |
| posterior > 0.8 | 54.2% | 90.5% | 53,368 | 4.7% | 76.9 (0.5) | 58.3 | 51.1 | 59 |
| no gate | 100% | 43.4% | 217,899 | 61.5% | 77.8 | 58.3 | 50.9 | (206) |

- Phase accuracy barely moves (Kalman -0.3 pts with the realistic gate). The trough rule plus the
  rising flank already select slow-wave-like events wherever they occur.
- The gate's real cost is **safety, not accuracy**: at posterior > 0.5, 11% of armed waves fall in
  wake/N1/REM, where a click can wake the sleeper; > 0.8 cuts that to 4.7% at the price of 37% fewer
  clicks per hour. With no gate, 62% of clicks would land outside N2/N3. On-target/h for "no gate"
  counts clicks outside N2/N3 and is not comparable.
- The preprint can drop "oracle gate" as a threat to the phase result; it should report the
  wake-click rate of whichever gate the device uses.

## 4. Forehead-like montage on a second dataset (`hmc_prepare.py`)

Sleep-EDF has only Fpz-Cz and Pz-Oz. HMC (PhysioNet `hmc-sleep-staging` 1.0.0, 40 of 151
recordings, 256 Hz resampled to 100 Hz, AASM-scored, lights-off to lights-on) has frontal and eye
electrodes, which gives three derivations:

- **F4-M1**: lab frontal channel (reference).
- **E2-M2**: electrode just above the right outer canthus vs mastoid. Nearest public analogue of a
  re-referenced Muse AF8-TP10, but lower and more eye-dominated than AF8, so pessimistic.
- **F4-E2** (= F4-M1 minus E2-M2): short frontal pair ~6-8 cm apart, eye-contaminated. Nearest
  analogue of Muse's native AF8-Fpz. Note it contains F4-M1 by construction.

These are approximations, **not Muse data**. Arming and the estimator use only the derivation
itself. Two truths: the derivation's own filtfilt phase ("own") and the F4-M1 phase ("ref": does
the click land on the lab-channel up-state?). 10 splits of 40 subjects.

| channel | truth | Kalman | McIntosh | ridge | hybrid | flank | Kalman clicked | on-target/h Kalman / McIntosh |
|---|---|---|---|---|---|---|---|---|
| F4-M1 | own = ref | 77.2 (3.9) | 75.4 | 70.4 | 67.1 | 60.8 | 74% | 86 / 92 |
| F4-E2 | own | 77.0 (0.6) | 70.3 | 68.3 | 64.8 | 53.9 | 65% | 77 / 87 |
| F4-E2 | F4-M1 | 66.0 (1.2) | 60.2 | 59.5 | 58.0 | 51.4 | 65% | 67 / 75 |
| E2-M2 | own | 73.6 (5.2) | 69.8 | 65.6 | 62.6 | 52.1 | 66% | 72 / 81 |
| E2-M2 | F4-M1 | 45.6 (3.7) | 43.4 | 43.6 | 43.5 | 43.6 | 66% | 45 / 52 |

- **Second dataset, lab channel:** Kalman still first (77.2), but its lead over McIntosh shrinks
  from +4.5 (Sleep-EDF) to +1.7 ± 5.3 (better in 8/10 splits). Not a robust win on HMC.
- **Kalman clicks fewer waves on HMC** (65-74% vs ~80% for the others), so McIntosh delivers *more*
  on-target clicks per hour on every HMC derivation. On Sleep-EDF Kalman led on both. The preprint
  should report on-target/h next to hit rate, not hit rate alone.
- **Every method tracks its own channel well** (Kalman 74-77% on E2-M2 and F4-E2 own truth).
- **The montage, not the algorithm, is the problem.** Scored against the F4-M1 peak, F4-E2 drops to
  58-66% and E2-M2 collapses to 43-46% for every method (chance 25%). The 0.5-2 Hz signal at the eye
  electrode is only partly the frontal slow wave: in N3, its correlation with F4-M1 is 0.47-0.69 on
  3 checked nights (median phase-locking 0.37 over all N2/N3). No estimator can fix that.
- For the rig: prefer the montage with the largest shared slow wave (try the re-referenced
  forehead-to-ear AF-TP derivation and the native AF-Fpz, and measure both against a lab channel
  if any validation night is possible). Eye movements must be rejected before arming.

## NEMAR nm000287 (Muse sleep onset)

Not reachable from the cloud sandbox (nemar.org 403; S3 buckets access-denied). It is sleep onset
only (mostly N1/N2), so it would test signal quality, not N3 phase accuracy. Needs a laptop download.

## Reproduce

```bash
python -I leaderboard/prepare.py SEDF WORK          # all 153 nights
python -I robustness/arming_prepare.py WORK         # WORK/lb_arm_*
python -I robustness/gate_prepare.py WORK           # WORK/lb_gate_*, gate trained on subjects 0-9
python -I robustness/hmc_prepare.py HMC WORK        # HMC SN001-SN040 + *_sleepscoring.txt
python -I robustness/latency_sweep.py WORK/lb_s09 --latency 0,20,40,55,80,100,120,150 --nsplit 20 --out ...
python robustness/make_figures.py                   # figure + results/summary_*.csv
```
`WORK/lb_s09` = the 20 subject-0-9 nights; `WORK/lb_gate_oracle` = the 133 subject-10+ nights of
`WORK/lb`. HMC download: `https://physionet-open.s3.amazonaws.com/hmc-sleep-staging/1.0.0/recordings/`.
