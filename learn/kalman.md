# How the Kalman phase tracker works (and why it beats the others)

Session 3, part 1 of the learning path (`learn/README.md`). Read this, then do
`learn/exercise_kalman.py`. Part 2 is `learn/s3_kalman_race.md`.

## 1. Intuition: a GPS receiver for slow waves

A GPS receiver has to know the exact phase of a weak radio carrier buried in noise. It does not
filter the signal and look at it. It keeps a **model** of the carrier ("a sine at roughly this
frequency"), predicts where the carrier should be next, compares that prediction with the noisy
sample that actually arrives, and nudges its model by the right amount. Prediction, correction,
repeat, every sample.

The slow wave is our carrier. The difference from everything else we tried:

- **Filters (ecHT, causal Butterworth)** must wait for data to see a wave, so they are always late,
  and they are worst exactly at the end of the window, which is "now", the only moment we care about.
- **The Kalman tracker** carries a running belief about the wave. "Now" is just its latest
  prediction, and it can say where the wave *will be* 55 ms from now without waiting.

## 2. The state: a point going round a circle

A sine wave is the shadow of a point rotating on a circle. Track the point, not the shadow:

```
state x = [x1, x2]          x1 = A cos(phase),  x2 = A sin(phase)
what the EEG shows  y = x1 + noise
phase = atan2(x2, x1)       (0 = peak, ±180° = trough, the repo's convention)
```

Each sample (10 ms at 100 Hz) the point rotates by `2π · 0.9 Hz / 100 = 3.2°` and shrinks a
little (`a = 0.995`), so an old wave fades unless the data keep feeding it:

```
x_next = a · R(3.2°) · x  +  w        w = random kick (size q) = "real waves wander"
```

slowphase runs **two** of these: a 0.9 Hz one (the slow wave) and an 11 Hz one that absorbs
spindles and alpha, so they do not get mistaken for slow-wave motion. The EEG sample is
modelled as the sum of both shadows plus noise (`R_OBS`).

## 3. The two steps, every sample

**Predict.** Rotate the state forward one sample. Your uncertainty grows (`P = F P Fᵀ + Q`),
because the wave may have drifted.

**Update.** A new EEG sample `y` arrives. The *innovation* is `y − (predicted x1 of both
oscillators)`: how wrong the prediction was. Correct the state by `K · innovation`, where the
**Kalman gain** `K` decides how much to trust the new sample:

- your uncertainty `P` is large vs the noise `R`: trust the sample, big correction;
- `P` small: trust your model, small correction.

`K = P Hᵀ / (H P Hᵀ + R)` is the formula that makes this trade-off optimally (lowest mean
squared error) if the model is right. Then shrink `P`, since you just learned something.

That is the whole algorithm: about 10 lines in `slowphase/kalman.py:_update`.

## 4. Why "rotate forward by the latency" works

The sound plays L = 55 ms after our decision. A filter tells you the phase *now*; we need the
phase *at play time*. Because the model is a rotating point, the best guess for 55 ms ahead is
just to rotate the current state forward by 5.5 samples × 3.2° ≈ 18° with no new data:

```
z = R(0.9 Hz, L samples) · [x1, x2]      phase at play = atan2(z2, z1)
```

We click as soon as that *future* phase enters [−30°, +60°). The −30° target is the one number
tuned on training subjects (every one of the 10 all-ages splits chose −30°).

## 5. What it costs and where it can break

- **Fixed 0.9 Hz.** It tracks waves from about 0.5-1.5 Hz because each update pulls the phase
  toward the data, but it does not learn each person's frequency. Older people's slower waves
  are a likely weak spot: check the by-age numbers before claiming anything for them.
- **Constants were chosen once on subjects 0-9** (a, q, R, frequencies), then frozen. They held on
  untouched subjects 10-19 and on all 153 nights, but they were never tuned per person.
- **Ground truth is itself a definition** (0.5-2 Hz zero-phase Hilbert). With a 0.3-4 Hz truth
  the Kalman tracker still leads (71.7% vs ridge 66.4%, hybrid 43.5%, subjects 0-9).
- **It skips more waves** (clicks on 82% of armed waves vs 88% for the hybrid). On-target clicks
  per hour are still higher (94 vs 73), so this is not just selection.
- **Patent note** (from docs/patents, unverified by us): the Elemind/MIT patent claims ecHT-driven
  stimulation. The Kalman path does not use ecHT.

## 6. Say it in one breath (for the paper or an interview)

"We track the slow wave as a noisy rotating oscillator with a Kalman filter, the way a GPS
receiver tracks a carrier, and rotate the state forward by the measured audio latency to predict
the phase when the sound actually plays. On 153 public nights it puts 78% of clicks within 45°
of the up-state, versus 57% for filter-based timing."

## Sources to read

- Wodeyar, Schatza, Widge, Eden, Kramer (2021), "A state space modeling approach to real-time
  phase estimation," eLife 10:e68803.
- Matsuda & Komaki (2017), "Time series decomposition into oscillation components and phase
  estimation," Neural Computation 29(2).
- Any intro to the Kalman filter (e.g. the "Kalman and Bayesian Filters in Python" book).
