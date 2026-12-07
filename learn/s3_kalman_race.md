# Session 3, part 2: race the Kalman tracker against ecHT, then break it

Do `kalman.md` and `exercise_kalman.py` first (part 1). This part uses *your* `track()`.
45-60 min.

**Goal:** be able to say *when* the Kalman tracker beats a window method and when it does not.
"It won by 20 points on Sleep-EDF" is a result; "here is why, and here is where it would lose"
is understanding.

## The race

`s3_kalman_vs_window.py` has two TODOs: turn ecHT's phase-now into a play-time phase, and run
your tracker + rotate forward. Then it races them on five fake conditions at 55 ms. What I got
with the reference solution (yours should be within a point or two):

| condition | Kalman (yours) | ecHT + extrapolate |
|---|---|---|
| A. steady sine-like waves, every sample scored | ~62% | ~70% |
| B. bursty waves (fresh amplitude every cycle), every sample | ~55% | ~63% |
| C. bursty waves, only samples on the biggest 20% of waves | ~83% | ~78% |
| D. slower waves (0.65 Hz), model still at 0.9 Hz | ~59% | ~44% |
| E. same slow night, model set to 0.65 Hz | ~61% | |

## What to notice

- **A and B: the Kalman tracker loses.** On a steady wave in pink noise, a band-pass window does
  well, and a one-oscillator Kalman with no band-pass lets slow drift (<0.5 Hz noise) push its
  state around. So "Kalman beats filters" is not a law.
- **C: it wins on big waves.** The benchmark only arms on deep troughs (paper 3.2). After a
  big trough the Kalman state has locked on; the window method still has the edge problem.
  This is closer to what the paper measures, and the paper's tracker also has a second
  oscillator at 11 Hz and scales each wave by its trough depth, which yours does not.
- **D: slower waves hurt ecHT far more.** ecHT's band-pass shifts 0.65 Hz waves a lot (you
  measured +64° at 0.6 Hz in Session 1) and its 1 s window holds less than one cycle. Your
  Kalman barely notices because every sample pulls its phase toward the data. This *may* be part of
  the paper's age result (Section 4.4): older sleepers have smaller waves, and if theirs are
  also slower (not checked in our data yet), this is the mechanism in miniature. Checking the
  slow-wave frequency by age band on Sleep-EDF would test it.
- **E: telling the Kalman the right frequency adds only ~1.5 points.** The update step does
  most of the work; the model frequency matters less than you'd think. (This is also why the
  "per-wave frequency" Kalman variant in PR #4 did not help.)

## Self-check

1. Condition A is the Kalman tracker's *worst* case here. Give two reasons.
2. Why does scoring only big waves (C) change the winner?
3. Your one-oscillator tracker lacks two things the paper's has. Name them and say what each
   protects against.
4. A reviewer writes: "The Kalman advantage may be an artifact of your arming rule." Using A-C,
   is that a fair worry? What experiment would answer it on real data?
5. In the GPS analogy, what plays the role of the "carrier", and what does the Kalman gain do?

<details><summary>Answers</summary>

1. (a) No band-pass, so drifts below 0.5 Hz enter the state; ecHT throws them away. (b) The
   wave is steady, so a window method has a clean, regular signal to fit, which is its best case.
2. On big waves the signal-to-noise is high, so the Kalman state locks on and its "no window
   edge" advantage shows; on small waves both methods are mostly guessing and the band-pass
   wins on noise rejection.
3. A second (11 Hz) oscillator that soaks up spindles/alpha so they are not mistaken for slow
   wave motion; and scaling by trough depth (plus a 3 s warm-up before each trough) so the
   noise settings (`q`, `R`) mean the same thing for big and small waves.
4. Fair: on fake data the winner flips with what you score. To answer it on real data: score
   all methods on a different arming rule (e.g., every N2/N3 trough with no depth threshold,
   or a causal stager instead of the oracle) and see whether the ranking holds. Paper 4.6
   lists the causal gate; add "arming threshold sweep" too.
5. The carrier is the slow oscillation (the rotating point). The gain decides, sample by sample,
   how far to move the estimate toward the new noisy measurement versus keeping the model's
   prediction.
</details>

## Write it back (`my-notes/s3.md`)

Five sentences: when the Kalman tracker should win, when it should not, and why.
