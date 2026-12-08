# Tracking sleep slow waves as a rotating oscillator: a rerunnable comparison of real-time phase methods on public sleep EEG

> **WORK IN PROGRESS. Not peer reviewed, not posted.** Draft v0.1. Some numbers come from an
> unmerged branch and have not been rerun from one results file; citations marked `[A]`/`[U]`
> are unverified. Do not cite.


**Artiom Peshkur**<sup>1</sup> (first and corresponding author) · [co-authors / acknowledgements TBD]

<sup>1</sup> Department of Biomedical Engineering, University of Miami [confirm wording]

Draft v0.3, 2026-12-08 (v0.3 adds the robustness results of PR #11/#12; v0.2 fixes four issues found while preparing `learn/defend.md`:
latency rounding, all-ages contamination, the live-study conversion, and the steady-wave caveat). Target: arXiv / medRxiv preprint, mid-January 2027.
Status markers used in this draft:
- `[V]` citation whose full text was opened for the claim made here; `[A]` abstract only;
  `[U]` not verified (from memory or a title). Every `[A]`/`[U]` must be checked before posting.
- `[NUM]` number copied from a result file in this repo (listed in `paper/numbers.csv`),
  not rerun for this draft.
- `[TODO]` work still to do before posting.

---

## Abstract

Closed-loop acoustic stimulation (CLAS) plays a short sound during deep sleep timed to the
up-state of the slow oscillation (SO). The timing has to be decided from EEG that has already
arrived, and the sound plays tens of milliseconds later, so a device needs to know the phase the
wave *will* have when the sound reaches the ear. Published methods for this are hard to compare:
most were tested live on private data, each at its own delay and with its own scoring. We built a
rerunnable comparison on a public dataset (Sleep-EDF Expanded, Fpz-Cz, 153 nights, 78 people
aged 25 to 101) in which every method sees the same armed waves, gets the same fixed
end-to-end latency (nominal 55 ms, applied as 6 samples = 60 ms at 100 Hz; 0 and 100 ms also), tunes one parameter on training subjects,
and is scored on held-out subjects against an offline zero-phase phase estimate. We compared
13 methods, including re-implementations of published open-source estimators. A two-oscillator
Kalman tracker in the style of state-space phase estimation (SSPE; Wodeyar et al. 2021), which
had to our knowledge not been evaluated on sleep slow oscillations, placed 79.5% of clicks
within ±45° of the up-state on 10 subjects never used during development (hybrid 62.6%; per-subject
difference +17.0 points, 95% CI +15.5 to +18.4, 10/10 subjects; chance 25%). On the 133 nights
outside the development subjects, pooled across ages 25-101, it scored 77.4% vs 56.5%. Two
learned linear predictors of the play-time phase came second (75.2% and 70.9% on the untouched
subjects). Methods that estimate the
phase from a window ending "now" and then extrapolate scored 49 to 63%. The ranking held under a wider ground-truth band (0.3-4 Hz: Kalman 71.7%, hybrid 43.5%), across age bands (Kalman 76.5-79.5%, hybrid
51.0-62.5%), with a causal sleep-stage gate instead of expert scoring (77.0% vs 77.3%), and at
every arming threshold, although the lead shrinks when shallow waves are armed (over ecHT +23.8
to +15.7 points). On a second dataset (HMC, 40 nights) the Kalman tracker and the McIntosh map
were roughly tied (77.2% vs 75.4%; the map gave more on-target clicks per hour), and on
forehead-like derivations every method lost 11-30 points against the lab-channel up-state,
which points to the montage, not the algorithm, as the next limit. This is an offline replay with an expert-scored sleep-stage gate and an
assumed delay; no sound was played. Code, data pointers
and every number are public at github.com/ArtiomPeshkur/sleep-rig.

---

## 1. Introduction

**What CLAS is.** During slow-wave sleep the EEG shows large waves at about 0.5-2 Hz. Each wave
has a down-state (the trough, when cortical neurons go quiet) and an up-state (the peak, when they
fire together). Ngo et al. 2013 `[U]` showed that clicks timed to the up-state can enlarge the
following slow oscillations and improve overnight memory in young adults, and the method has since
moved into wearables (Debellemanière et al. 2018 `[V]`; Garcia-Molina et al. 2018 `[A]`;
Ferster et al. 2019 `[A]`) and into studies of ageing and Parkinson's disease (Navarrete et al.
2020 `[A]`; [Parkinson's home CLAS, medRxiv 10.1101/2025.01.30.25320306 `[A]`]).

**Why timing is hard.** The device must decide *now*, from EEG it already has, when the click
should play. The click then reaches the ear after a delay: Bluetooth transport, buffering,
processing and audio output. Esfahani et al. 2023 `[V]` list five sources of delay that can add
up to several hundred milliseconds. At 1 Hz, 55 ms is 20° of phase. So the problem is not
"what is the phase now" but "what will the phase be when the sound plays."

**What exists.** There are three families of solutions.

1. *Threshold rules*: wait for the trough (or for the signal to climb back past a threshold), then
   wait a fixed delay (Ngo et al. 2013 `[U]`; the rising-flank rules used in many studies).
2. *Window-based phase estimators*: filter a buffer that ends now and read the phase at its last
   sample, then extrapolate forward at a fixed frequency. This includes the phase-locked loop
   (Santostasi et al. 2016 `[U]`), the endpoint-corrected Hilbert transform (ecHT; Schreglmann
   et al. 2021 `[U]`) and its calibrated form (Osmers & Kolossa 2026 `[V]`), wavelet methods
   (TWave; Li, Wong & Ibrahim 2025 `[A]`), sine fitting (Debellemanière et al. 2018 `[V]`;
   Koller et al. 2025 `[V]`) and cycle-timing rules such as ETP (Shirinpour et al. 2020 `[U]`).
3. *Model-based or learned predictors*: carry a model of the oscillation forward in time, or learn
   a direct map from recent EEG to the future phase. State-space phase estimation (SSPE; Wodeyar
   et al. 2021 `[V]`; Matsuda & Komaki 2017 `[U]`) and its Kalman variants (Onojima & Kitajo
   2021 `[A]`; Makarova et al. 2025 `[V]`) belong here, as do the learned predictors of McIntosh
   & Sajda 2020 `[U]`. These were developed and tested on theta, alpha and mu rhythms.

**The gap.** Comparisons exist. Ferster et al. 2022 `[V]` compared three algorithms on 324 home
recordings; Li et al. 2025 `[A]` released "open-source benchmarking" code with TWave; Liufu et
al. 2025 `[V]` compared ecHT with other Hilbert methods on theta, alpha and tremor; the
closed-loop-sleep repository (Taran-Douley, GitHub, MIT) scores a learned pipeline on the same
public Sleep-EDF nights at 55 ms. We are therefore *not* the first benchmark. What we did not
find is (a) a state-space oscillator tracker evaluated on sleep slow oscillations: of the 62 works
citing Wodeyar et al. 2021, the 33 with method-type titles were screened and none concerned
sleep, and two targeted searches found none (searches run 2026-12-07; absence is not proof), and
(b) a head-to-head in which anyone can download the data and rerun every row, including other
groups' estimators, at a fixed latency. Esfahani et al. 2023 `[V]` state that no direct
comparison of SO-targeting methods exists.

**What this paper does.** We built that rerunnable comparison and report three things:

1. A state-space (Kalman) oscillator tracker beats every other method we tried, by 17 points over
   our best window-based method and by 4.5 points over the best learned predictor, at 55 ms.
2. The split is between methods that *model the phase at play time* and methods that *estimate
   the phase at the end of a window*. The second family is held back by the window edge, which is
   exactly the moment that matters (Section 5.1).
3. The Kalman tracker loses little accuracy with age (76.5% at 81+ vs 79.5% at ≤40), where
   threshold and window methods lose 10 or more points.

---

## 2. Data

**Recordings.** Sleep-EDF Expanded, sleep-cassette study (Kemp et al. 2000 `[U]`; PhysioNet,
Goldberger et al. 2000 `[U]`), downloaded from PhysioNet's open AWS mirror
(`scripts/download_sleepedf.sh`). We used all 153 nights from 78 people aged 25 to 101 that have
a hypnogram (`src/data.py`; later subjects use technician letters F and G in their file names,
which an earlier version of our loader missed). Channel: Fpz-Cz, sampled at 100 Hz.
Sleep stages were scored by experts in 30 s epochs with the Rechtschaffen & Kales rules (the
hypnograms contain stages 1-4, which only R&K has; Kemp et al. 2000 `[U]` for the scoring
details). We merged R&K stages 3 and 4 into N3 (`src/data.py`).

**Subsets.** Methods were developed on subjects 0-9 (20 nights, ages 25-34). Subjects 10-19
(19 nights) were kept untouched until the methods were frozen and used once as a held-out check.
The full 153 nights were used for the all-ages results. Age bands (nights): ≤40 (39), 41-60
(43), 61-80 (39), 81+ (32).

**Why Fpz-Cz.** It is the closest public channel to a forehead headband, but it is not one:
Cz is a central reference, while headbands record forehead against mastoid or ear (Section 6).

---

## 3. Methods

### 3.1 Ground truth: the phase the click should have landed on

For each night we filter the whole recording with a 2nd-order Butterworth band-pass (0.5-2 Hz)
run forwards and backwards (zero phase, `scipy.signal.sosfiltfilt`), take the Hilbert transform,
and read the phase. Phase 0° is the positive peak (up-state); ±180° is the trough. This uses the
future, so no device could compute it live; it is only the answer key.

Any filter-based truth is a choice (Zrenner et al. 2020 `[A]`). We therefore also report every
main result with a wider band, 0.3-4 Hz (`leaderboard/alt_truth.py`). An oracle check shows the
answer key itself carries 6-14 points of ambiguity (Section 4.6); a band-free truth is still to do.

### 3.2 Which waves are candidates ("arming")

All methods see exactly the same candidate waves (`src/extract.py`, unchanged for every method):

- inside an expert-scored N2 or N3 epoch (an *oracle* gate, see Section 6);
- the causally filtered (0.5-2 Hz Butterworth, forward only) signal reaches a trough deeper than
  the 5th percentile of all earlier negative half-waves that night (adaptive, causal threshold);
- at least 2.5 s since the previous armed trough.

This gives 14,467 armed waves on subjects 0-9 and 100,746 on all 153 nights
(`results/kalman_by_age_55ms.csv`, armed column).

### 3.3 What a method may do

After each armed trough, a method is called once per sample for 1.5 s (150 steps at 100 Hz).
At each step it sees only EEG up to and including the current sample (the harness hands it a
read-only copy of the past window) and decides: wait, or click now. If it clicks, the sound
plays `L` samples later (L = 0, 6 or 10 samples for 0, 55 or 100 ms). **Note:** at 100 Hz,
`round(0.055 × 100) = 6`, so every "55 ms" result is really 60 ms. We keep the 55 ms label to
match closed-loop-sleep but state the 60 ms everywhere; a rerun at 5 samples (50 ms) would bracket
it. 60 ms is the harder case, so the label does not flatter the results. A method may skip a wave.
A click that would play more than 1.89 s after the trough counts as no click.

Each method has exactly **one** tunable parameter (usually the target phase), chosen on the
training subjects of each split. Learned methods are refit on the training subjects of each split
only. All other constants were fixed before scoring.

### 3.4 Scoring

- **Hit rate:** % of clicks whose true phase *at the moment the sound plays* is within ±45° of the
  peak. Chance is 25%.
- **Clicks per hour of N2+N3** and **on-target clicks per hour**, because a method can raise its
  hit rate by skipping hard waves. We report both.
- **Splits:** subjects 0-9: 20 random 5/5 subject splits; all 153 nights: 10 random half/half
  subject splits. We report mean ± SD across splits and the paired difference to the hybrid
  reference. Splits overlap, so the SD understates uncertainty; the subject-level bootstrap on
  the untouched subjects (Section 4.3) is the better interval.
- **Age analysis:** clicks pooled over all nights in each age band with the target fixed at the
  value every all-ages split chose (-30° Kalman, -40° hybrid; `src/kalman_by_age.py`). This is
  not a held-out estimate (see Section 6).

**Sanity check.** Our trough-plus-fixed-delay baseline scores 36.3%, inside the 35.5-41.5% that
closed-loop-sleep reports for its equivalent "Phase 0" `[V: their README, read 2026-12-07]`,
which suggests our scoring matches theirs. The leaderboard harness reproduces the original scorer
exactly (max difference 0.0 points in all 20 splits at all three latencies).

### 3.5 Methods compared

All take the same armed waves. Unless stated, the *flank skeleton* is used: a wave becomes
eligible once the causal 0.5-2 Hz signal climbs back to half the trough depth (the "rising
flank"), and the method then clicks as soon as its predicted play-time phase enters
[target, target + 90°).

| # | method | family | source and licence | notes |
|---|---|---|---|---|
| 1 | Trough + fixed delay | threshold | Ngo et al. 2013 style | delay tuned |
| 2 | Rising flank + delay | threshold | common CLAS rule | delay tuned |
| 3 | ecHT, 1 s window | window | Schreglmann et al. 2021 `[U]`; own code | |
| 4 | Flank + ecHT hybrid | window | ours (slowphase v0.1) | |
| 5 | Calibrated ecHT | window | Osmers & Kolossa 2026 `[V]`; re-implemented, no code copied (upstream BSD-3 with no-profit/no-military clause) | band 0.675-1.125 Hz, 5.69 s window, scaled from their alpha settings |
| 6 | Streaming cecHT | window | MeiJinyuChen/causal_eeg_phase_tracking (BSD-3); re-implemented | author's frozen 8 s / 0.8 Hz config; also scored with the author's own crossing trigger |
| 7 | Wavelet + extrapolation | window | TWave-*style*, written from the paper's description (their code has no licence) | not TWave itself |
| 8 | FIR + Hilbert + group-delay push | window | McIntosh & Sajda 2020 `[U]`, py_eegepe (MIT), ported | |
| 9 | ETP, as published and with flank gate | cycle timing | Shirinpour et al. 2020 `[U]`, OpitzLab/CL-phase (MIT), ported | |
| 10 | Ridge play-time forecaster | learned | ours | predicts (cos, sin) of the phase at play time |
| 11 | Linear play-time map | learned | McIntosh & Sajda 2020, py_eegepe linear model (MIT), ported | GRU/MLP not ported |
| 12 | **Kalman oscillator tracker** | state-space | SSPE-style (Wodeyar et al. 2021 `[V]`), ours | see 3.6 |
| 13 | PLL; AR forecast | window / model | own implementations (v0 scorer) | weak, likely under-tuned; reported in supplement only |

Fidelity notes for each port are in the docstring of each file in `leaderboard/submissions/`.

### 3.6 The Kalman oscillator tracker

The idea comes from how a GPS receiver tracks a radio carrier: keep a model of the wave, predict
the next sample, compare it with the sample that arrives, and correct the model by an amount that
depends on how much you trust the model versus the data.

**State.** A sine wave is the shadow of a point rotating on a circle. We track the point:
x = [A cos φ, A sin φ]. The slow wave is one such point rotating at 0.9 Hz. A second point
rotating at 11 Hz absorbs spindles and alpha so that they are not mistaken for slow-wave motion.

**Model, per sample (100 Hz):** each oscillator rotates by 2π·f/fs and shrinks slightly
(damping a = 0.995 slow, 0.97 fast), plus a random kick (process noise q = 0.02 slow, 0.01
fast). The EEG sample is the sum of the two shadows plus white noise (R = 0.3). Input: raw
Fpz-Cz, demeaned and divided by the armed trough's depth.

**Filter.** A standard Kalman filter (predict, then update with the new sample) runs over the 3 s
before the trough and then one sample per step.

**Prediction to play time.** Because the model is a rotating point, the best guess of the phase
L samples ahead is to rotate the current slow-oscillator state forward by L steps at 0.9 Hz,
with no new data. The method clicks when that future phase enters [target, target + 90°).
Tuned parameter: target (grid -180° to +25°, 5° steps); every all-ages split chose -30°.

**What is not new.** This is SSPE (Wodeyar et al. 2021 `[V]`) with fixed rather than
EM-fitted parameters, the same model class as Matsuda & Komaki 2017 `[U]`. Our contribution is
the evaluation on sleep slow oscillations at a fixed latency, not the algorithm.

**Constants.** a, q, R and the two frequencies were set once, on subjects 0-9, before the
untouched and all-ages runs, and never tuned per person. Code: `slowphase/kalman.py` (library)
and `leaderboard/submissions/kalman_oscillator.py` (benchmark), tested to give identical clicks.

---

## 4. Results

**Which number to trust most.** The Kalman constants were set on subjects 0-9, so results on
0-9 (Section 4.1) are development numbers. The clean test is the untouched subjects 10-19
(Section 4.3). The all-ages run (Section 4.4) contains subjects 0-9 (20 of 153 nights), so we
also report it without them.

All numbers below are `[NUM]`: copied from result files in the repo (`paper/numbers.csv` lists
the file for each). The age numbers were recomputed from `results/kalman_by_age_55ms.csv` for
this draft and match the README.

### 4.1 Head-to-head at 55 ms (subjects 0-9, development set)

![Figure 1](figures/fig1_methods_55ms.png)

**Figure 1.** Hit rate at 55 ms (6 samples) latency, subjects 0-9, held-out halves of 20 splits
(±SD). These are development subjects for the Kalman constants; see 4.3 for the clean test.

| method | % within ±45° (SD) | vs hybrid | on-target clicks / h | waves clicked |
|---|---|---|---|---|
| **Kalman oscillator** | **79.4** (1.2) | +16.9, 20/20 splits | [NUM: add from results.csv after rerun; all-ages = 94] | [82-86%] |
| Linear play-time map (McIntosh & Sajda) | 74.9 (2.1) | +12.4, 20/20 | [rerun] | [rerun] |
| Ridge play-time forecaster | 71.0 (2.6) | +8.5, 20/20 | 89 | 87% |
| Flank + ecHT hybrid | 62.5 (3.1) | reference | 79 | 88% |
| Calibrated ecHT | 60.8 (3.1) | -1.7, 0/20 | | |
| Rising flank + delay | 57.5 (3.6) | -5.0, 0/20 | 73 | 88% |
| Wavelet + extrapolation (TWave-style) | 56.2 (2.7) | -6.3 | | |
| Streaming cecHT (Chen) | 55.9 (3.6) | -6.6, 0/20 | | |
| ecHT 1 s | 55.6 (3.0) | -6.9, 0/20 | 80 | 100% |
| FIR + Hilbert + delay push | 49.1 (2.7) | -13.4, 0/20 | | |
| ETP + flank gate | 44.8 (1.9) | -17.7, 0/20 | | |
| Streaming cecHT, author's crossing trigger | 42.7 (3.3) | -19.8, 0/20 | | |
| ETP as published | 37.6 (1.7) | -24.8, 0/20 | | |
| Trough + fixed delay | 36.3 (3.0) | -26.1, 0/20 | 52 | 100% |

`[TODO before posting: leaderboard/results.csv on main has no kalman or external rows; rerun
run.py on all submissions in one go so every row comes from one file, and fill the empty cells.]`

The Kalman tracker also wins on on-target clicks per hour (all nights: 94 vs 85 ridge, 73 hybrid),
so its higher hit rate is not bought by skipping waves, even though it clicks on fewer of them
(82% vs 88%).

### 4.2 Latency

![Figure 2](figures/fig2_latency.png)

**Figure 2.** Hit rate at 0, 55 and 100 ms (subjects 0-9).

| method | 0 ms | 55 ms | 100 ms |
|---|---|---|---|
| Kalman | 83.2 | 79.4 | 72.0 |
| Ridge | 74.8 | 71.0 | 66.1 |
| Hybrid | 65.7 | 62.5 | 58.3 |
| Rising flank | 56.8 | 57.5 | 56.6 |

Every phase-estimating method loses accuracy as delay grows; the Kalman tracker keeps its lead at
all three delays (+17.5, +16.9, +13.7 over the hybrid). The fixed-delay flank rule is flat
because its one parameter is the delay itself. The full 0-150 ms curve is in Section 4.6: Kalman stays first to
100 ms and ties the McIntosh map at 150 ms.

### 4.3 Untouched subjects 10-19

Methods were frozen, trained and tuned on all of subjects 0-9, then scored once on subjects
10-19 at 55 ms (`leaderboard/holdout.py`): Kalman 79.5%, linear play-time map 75.2%, ridge
70.9%, hybrid 62.6%, flank 55.4%. Kalman minus hybrid per subject: **+17.0 points, 95%
bootstrap CI [+15.5, +18.4], better in 10/10 subjects.** Linear map minus hybrid: +12.6 [+11.3,
+14.0], 10/10. This is the headline result: no method was built or tuned while looking at these subjects.

### 4.4 All ages (153 nights, 25-101 years)

10 half/half subject splits, 55 ms: **Kalman 77.7 ± 0.4%**, linear play-time map (McIntosh &
Sajda) 71.4 ± 0.3%, ridge 67.3 ± 0.5%, hybrid 57.1 ± 0.6% (Kalman - hybrid +20.7 ± 0.5, 10/10
splits), rising flank 49.1%. `[TODO: run the other external entries on all 153 nights.]`

These 153 nights include the 20 development nights of subjects 0-9. Pooling clicks over the
other 133 nights (fixed targets, as in the age table): Kalman 77.4% vs hybrid 56.5%, on-target
clicks per hour 94 vs 73. Excluding subjects 0-19 (114 nights): 77.0% vs 55.2%. So the
development subjects do not inflate the all-ages number. `[TODO: rerun the split-based all-ages
score with subjects 0-9 removed, so it is held-out rather than pooled.]`

![Figure 3](figures/fig3_age.png)

**Figure 3.** Hit rate by age band (pooled clicks, fixed targets).

| age | nights | Kalman | hybrid | Kalman on-target / h | hybrid on-target / h | Kalman waves clicked |
|---|---|---|---|---|---|---|
| ≤40 | 39 | 79.5 | 62.5 | 99 | 80 | 85% |
| 41-60 | 43 | 77.1 | 59.3 | 96 | 77 | 85% |
| 61-80 | 39 | 77.3 | 53.8 | 92 | 69 | 81% |
| 81+ | 32 | 76.5 | 51.0 | 88 | 66 | 77% |

The hybrid loses 11.5 points from the youngest to the oldest band; the Kalman tracker loses 3.0.
Part of the Kalman tracker's stability comes from skipping more waves in older people (77% of
armed waves clicked at 81+ vs 85% at ≤40), but it still delivers more on-target clicks per hour
in every band.

### 4.5 A different ground truth (0.3-4 Hz)

![Figure 4](figures/fig4_two_truths.png)

**Figure 4.** Same methods scored against two truth definitions (subjects 0-9, 55 ms; ridge
retrained on each truth).

| method | truth 0.5-2 Hz | truth 0.3-4 Hz | change |
|---|---|---|---|
| Kalman | 79.4 | 71.7 | -7.7 |
| Ridge | 71.0 | 66.4 | -4.6 |
| Hybrid | 62.5 | 43.5 | -19.0 |
| Rising flank | 57.5 | 41.8 | -15.7 |

All methods lose points with a wider band, because the truth phase itself is noisier. The
Kalman tracker stays first (+28.2 over the hybrid, 20/20 splits), so its lead does not depend on
a truth band centred near its 0.9 Hz model frequency. The ridge model loses least, as expected
for a method retrained on each truth. `[TODO: score the linear play-time map and the external
entries on the 0.3-4 Hz truth.]`

### 4.6 Robustness

All from `robustness/README.md` (PR #12) and the repo README "Round 2" section (PR #11), using the
same harness, truth, metric and split draw. `[NUM]` throughout.

**Latency 0-150 ms** (subjects 0-9, 20 paired splits; `robustness/fig_latency.png`).

| latency (ms) | Kalman | McIntosh linear | hybrid | ecHT 1 s | flank |
|---|---|---|---|---|---|
| 0 | 83.4 | 79.9 | 66.0 | 59.3 | 57.4 |
| 60 ("55") | 79.4 | 74.9 | 62.5 | 55.6 | 57.5 |
| 100 | 71.9 | 69.5 | 57.8 | 52.5 | 56.3 |
| 120 | 66.7 | | 54.3 | 50.4 | 53.4 |
| 150 | 58.4 | 58.7 | 48.2 | 47.8 | 48.1 |

Kalman is first up to at least 100 ms (vs McIntosh +2.4, 20/20 splits at 100 ms). At 150 ms the
two tie (-0.3 ± 0.9, Kalman better in 8/20). Long delays favour a map trained for that delay.
Gaussian jitter (SD 40 ms, PR #4): Kalman 75.5% vs hybrid 59.8%.

**Arming threshold** (subjects 0-9). The answer to the steady-vs-bursty concern in 5.1:

| armed troughs | waves | Kalman | McIntosh | ecHT 1 s | Kalman - McIntosh | Kalman - ecHT |
|---|---|---|---|---|---|---|
| deeper than p5 (default) | 14,467 | 79.4 | 74.9 | 55.6 | +4.4 (20/20) | +23.8 (20/20) |
| p15 | 32,886 | 76.9 | 72.6 | 53.6 | +4.3 (20/20) | +23.3 (20/20) |
| p30 | 56,807 | 73.8 | 69.8 | 51.9 | +3.9 (5/5) | +21.9 (10/10) |
| p50 | 88,152 | 70.9 | 67.2 | 51.3 | +3.8 (5/5) | +19.6 (10/10) |
| any N2/N3 trough | 129,928 | 66.9 | 64.0 | 51.2 | +2.9 (5/5) | +15.7 (10/10) |

Kalman is first at every threshold and better in every paired split. The default rule does
inflate the lead: from p5 to no threshold Kalman loses 12.5 points and ecHT 4.4. Part of the drop
is that the "true" phase of a 12 µV wave is itself poorly defined.

**Realistic sleep-stage gate.** A causal EEG-only logistic gate (7 band-power features, last 30 s)
trained on subjects 0-9 and applied to the 133 other nights: Kalman 77.0 ± 0.3% vs 77.3 ± 0.4%
with the expert hypnogram; hybrid 56.9 vs 56.9. Timing accuracy does not depend on the oracle
gate. The cost is safety: at posterior > 0.5, 11.4% of armed waves fall in wake, N1 or REM, where
a click could wake the sleeper (4.7% at > 0.8, with 37% fewer clicks per hour).

**Second dataset and forehead-like derivations** (HMC, PhysioNet hmc-sleep-staging `[U: cite
dataset paper]`, 40 of 151 recordings, AASM-scored, resampled to 100 Hz, 10 splits).

| channel | scored against | Kalman | McIntosh | hybrid | flank | on-target/h Kalman / McIntosh |
|---|---|---|---|---|---|---|
| F4-M1 (lab frontal) | own phase | 77.2 (3.9) | 75.4 | 67.1 | 60.8 | 86 / 92 |
| F4-E2 (short frontal pair) | own phase | 77.0 | 70.3 | 64.8 | 53.9 | 77 / 87 |
| F4-E2 | F4-M1 phase | 66.0 | 60.2 | 58.0 | 51.4 | 67 / 75 |
| E2-M2 (eye-level) | own phase | 73.6 | 69.8 | 62.6 | 52.1 | 72 / 81 |
| E2-M2 | F4-M1 phase | 45.6 | 43.4 | 43.5 | 43.6 | 45 / 52 |

Two findings. First, on HMC the Kalman tracker still has the highest hit rate, but its lead over
McIntosh is small and not robust (+1.7 ± 5.3, 8/10 splits), and because it clicks fewer waves
(65-74%) McIntosh delivers *more* on-target clicks per hour on every HMC channel. So on a second
dataset the two learned/model-based leaders are roughly tied, and which is "best" depends on
whether you value precision or dose. Second, every method tracks its own channel well, but the
forehead-like channels share only part of the frontal slow wave: scored against the F4-M1 up-state,
F4-E2 drops to 58-66% and the eye-level E2-M2 to 43-46% for every method. The montage, not the
algorithm, sets the ceiling there. These derivations approximate a headband; they are not Muse data.

**How uncertain is "the peak"?** An oracle that clicks exactly at the 0.5-2 Hz benchmark peak is
within ±45° of the peak under other reasonable truths 98.7% (0.5-2 Hz, 4th order), 94.0% (0.5-4
Hz), 86.3% (0.3-4 Hz) and 64.5% (0.16-1.25 Hz) of the time (PR #11). So the answer key carries
roughly 6-14 points of ambiguity before any causal method starts, which is why two truths are
reported throughout.

**Smaller checks (PR #4, #11).** Five Kalman variants (longer warm-up, interacting multiple
models, per-wave frequency, Kalman + ridge, second harmonic) tied or lost (77.7-79.2%), so the
base tracker is reported. Fitting per-person settings on night 1 and testing on night 2 (75
people) did not help (-0.6 points vs the population target). Keeping only clicks on
larger-amplitude waves raises Kalman accuracy to about 85-86% at roughly half the dose.

Still open: a band-free truth (zero-crossing up-states), true Muse recordings, and a live test.

---

## 5. Discussion

### 5.1 Why model-based prediction wins

Every window-based method in Figure 1 also extrapolates to play time, so "predicting vs not
predicting" is not the real difference. The difference is how the *current* phase is estimated.
A filter or wavelet applied to a window that ends now is least reliable at its last sample: the
filter needs future data to settle, and the endpoint is exactly the moment that matters
(Schreglmann et al. 2021 `[U]`; Zrenner et al. 2020 `[A]`). The Kalman tracker has no window
edge. It carries a belief about the wave from sample to sample, and "now" is simply its latest
estimate. The learned predictors avoid the problem differently: they are trained directly on the
phase at play time, so whatever bias the edge causes is learned away.

A supporting observation: calibrating ecHT (Osmers & Kolossa 2026) does not change its score in
this harness, because calibration applies a constant phase shift, which the tuned target already
absorbs. What limits the window methods is spread, not bias.

This is an explanation consistent with the results, not a tested mechanism. A direct test would
compare each method's error at the window edge against its error in the middle of the window.

**Steady vs bursty waves.** On simulated EEG (`learn/defend.md`, Session 3), a simple Kalman
tracker *loses* to ecHT on steady sine waves in noise (62% vs 70%) and wins only on large,
bursty waves (83% vs 78%). The real-data arming sweep (4.6) agrees in direction: the lead over
ecHT shrinks from +23.8 to +15.7 points when every N2/N3 trough is armed, but never disappears.
Large, isolated waves suit an oscillator model most; on sustained, steady slow-wave activity a
window method would close more of the gap.

### 5.2 Why age matters less to the Kalman tracker

Older sleepers have smaller and fewer slow waves (Navarrete et al. 2020 `[A]`; Wunderlin et al.
2022 `[V]` showed amplitude thresholds fail in older adults). Threshold rules depend on
amplitude directly. The Kalman tracker scales its input by the armed trough depth and weighs each
sample against its model, so a smaller wave changes its confidence more than its phase estimate.
`[Hypothesis.]` Partly consistent: across depth quartiles the Kalman hit rate varies only from
77% (shallowest) to 81% (deepest) on subjects 0-9 (PR #11), but the arming sweep (4.6) shows a
larger drop when very shallow waves are armed.

### 5.3 How this compares with live studies

Published live SO targeting reports errors of about 47-53° SD: Dreem 45 ± 52°
(Debellemanière et al. 2018 `[V]`), Ferster et al. 2019 44.6 ± 46.8° `[A]`, M-CLNS
5.9 ± 52.8° (Koller et al. 2025 `[V]`). Converting these to "% within ±45° of the up-state"
depends on what the mean is measured from, which we have not confirmed for each study. Under a
wrapped-normal assumption (our approximation): if the mean is the offset from the up-state,
Dreem's 45 ± 52° gives about 46% and Ferster's 44.6 ± 46.8° about 48%; if only the spread
counts (mean on the intended target), they give about 61% and 66%. M-CLNS (5.9 ± 52.8°, target
0°) gives about 60% under either reading. Our 77.7% corresponds to about 37° SD with zero
offset. `[TODO: check in each paper whether the mean is relative to the up-state or to the
authors' target, and whether the SD is circular SD or angular deviation; put the formula in the
supplement.]` These comparisons are
**indirect**: live studies include real hardware delay, real staging errors and their own
montages, and score per stimulus. They tell us the offline numbers are in a plausible range, not
that the Kalman tracker would beat those systems live.

### 5.4 Practical use

The tracker needs no training data, runs in a few lines per sample and works at any latency by
changing one rotation. It is available as `pip install git+https://github.com/ArtiomPeshkur/sleep-rig`
(`slowphase`, MIT), and its streaming output matches the benchmark click-for-click
(`tests/test_kalman_equivalence.py`).

---

## 6. Limitations

Stated plainly, because these are what a reviewer will raise.

1. **Offline replay; no sound was played.** Hitting the up-state is a means. Whether better
   timing changes slow-wave enhancement or memory was not tested (Koller et al. 2025 `[V]` found
   slow oscillations up but fast spindles down with accurate timing).
2. **Sleep-stage gate.** Main results use expert-scored N2/N3. A causal gate gives the same
   timing accuracy (4.6), but arms 5-11% of waves outside N2/N3, a safety cost a device must report.
3. **Assumed latency, no jitter.** 55 ms follows closed-loop-sleep's assumption, not a
   measurement on our hardware, and is applied as 6 samples (60 ms) at 100 Hz.
4. **Fpz-Cz is not a forehead montage.** HMC derivations approximate one (4.6) and show the
   montage limits accuracy against a lab-channel up-state. No Muse data were tested.
5. **Ground truth is a definition.** Two filter bands are reported; a band-free truth is pending.
6. **Our implementations of others' methods.** External methods were ported, not run from their
   original code, and some were adapted from alpha to slow-wave settings. TWave itself was not run
   (its code has no licence); our wavelet method is only TWave-style. PLL and AR forecasts are
   our own and likely under-tuned (Ferster et al. 2022 `[V]` report >70% up-phase triggers with
   a PLL on their data).
7. **Age results are pooled with fixed targets**, not held out per split.
8. **Selection.** Hit rate is computed on the clicks a method chose to make; on-target clicks per
   hour is reported alongside so that skipping waves cannot hide.
9. **Development choices.** Kalman constants were set on subjects 0-9; the ridge model had one
   earlier version that was dropped after scoring (53.5%), so held-out data were looked at twice
   for it. The untouched subjects 10-19 guard against both. The all-ages run contains subjects
   0-9; excluding them changes the Kalman number by 0.3 points (Section 4.4).
10. **The lead depends on the arming rule and the dataset.** It shrinks when shallow waves are
   armed and, on HMC, the Kalman tracker and the McIntosh map are roughly tied (4.6).

---

## 7. Data and code availability

Sleep-EDF Expanded is public (PhysioNet, ODC-BY `[U: confirm licence]`). All code, the
leaderboard harness, every method in Table 1, result files and figure script are at
github.com/ArtiomPeshkur/sleep-rig (MIT; external ports carry their own licence notes). To
reproduce: `bash scripts/download_sleepedf.sh`, `python -I leaderboard/prepare.py`,
`python -I leaderboard/run.py`, `python paper/make_figures.py`. New methods can be submitted as
a single file (`leaderboard/README.md`).

## Acknowledgements

[TBD: advisors, anyone who reviewed the code, Miami Neuromodulators club.] AI assistance:
[state how Claude was used for code and drafting, per the venue's policy; check arXiv/medRxiv
rules before posting].

## References

See `paper/references.md` (with verification status for each).
