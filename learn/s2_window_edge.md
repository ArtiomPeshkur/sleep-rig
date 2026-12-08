# Session 2: why filters fail at "now"

**Goal:** explain Section 5.1 of the paper ("window-based methods are held back by the window
edge") with a figure you made yourself. 60-75 min.

## 1. The device's view: a window that ends now

Live, the device only has the last N samples. A window method (ecHT, wavelet, sine fit,
PLL) asks: "what is the phase at the last sample of this window?" and then adds
`360° × f × latency` to guess the phase when the sound plays.

The trouble: a filter's output at any sample is built from samples on *both* sides of it
(zero-phase) or from the past only, with a delay (forward-only). In the middle of a window both
sides exist. At the last sample, the future side is missing, and the estimate goes bad exactly
there. "Now" is the worst moment, and it is the only moment the device cares about.

## 2. ecHT: a patch for the edge

The endpoint-corrected Hilbert transform (Schreglmann et al. 2021) takes the FFT of the window,
applies the band-pass *in the frequency domain* along with the Hilbert step, and reads the last
sample. The design trick reduces the edge distortion a lot. It does not remove the basic
problem that the window has no future: errors still spread with wave-to-wave changes.

## 3. Bias vs spread

Two kinds of error:

- **Bias:** every estimate is off by about the same angle. Easy to fix: the benchmark tunes one
  target phase per method, which absorbs any constant bias.
- **Spread:** errors scatter in both directions. Tuning cannot fix it.

The paper's claim (5.1): what limits window methods is spread, not bias. That is why
"calibrated ecHT" (which removes a bias) did not improve its score. In the exercise you check
this by removing the circular mean error and seeing how little the hit rate changes.

**Circular mean.** You cannot average angles with `np.mean`: the average of +170° and −170°
is 180°, not 0°. Average the unit vectors `exp(i·angle)` and take the angle of the result.
Session 5 goes deeper.

## Exercise: `s2_window_edge.py`

Three TODOs. It slides a 2 s window along fake EEG, computes phase inside each window as if
nothing else existed, and measures error at every position.

Numbers to expect (30 min of fake data): plain Hilbert **~90% in the middle, ~35% at the last
sample**. ecHT (1 s) at the last sample **~75%**, and removing its bias moves it by about
**1 point**. Open `learn/out/s2.png`: the curve falls off a cliff at "now".

Note: ecHT scores 75% here but 56% on real Sleep-EDF (paper Table 1). Fake data is easier.
Session 3 shows another way the fake data differs from real data.

**Hint if stuck:** `E[i]` is one row; `wrap()` is in `synth.py`.

## Self-check

1. Draw (on paper) the hit-rate-vs-position curve before looking at your figure. Where is it
   highest and why?
2. Why does tuning the target phase fix bias but not spread?
3. The paper says the edge explanation "is not a tested mechanism". What did your exercise test,
   and what would still need to be done on *real* EEG to call it tested?
4. A window method extrapolates at a fixed 0.9 Hz. What happens to the extrapolation error when
   the real wave is 0.6 Hz and latency is 55 ms? (Compute: degrees.)

<details><summary>Answers</summary>

1. Highest in the middle (both sides available), lower at the start, lowest at the last
   sample: only one side, and that is "now".
2. Tuning chooses one number for all waves; a constant error is cancelled by a constant
   offset. Scattered errors have no single offset that cancels them.
3. It showed the edge effect on fake data where the truth is known. On real EEG you would
   compute each method's phase error against the answer key at the last sample vs at the middle
   of the same windows, on Sleep-EDF (paper 5.1 lists exactly this test). Doing it would turn
   a "plausible explanation" into a result. Good first contribution of your own.
4. Assumed advance 360 × 0.9 × 0.055 = 17.8°; real 360 × 0.6 × 0.055 = 11.9°; error ≈ 6°.
   Small. Most of the window method's error is the edge estimate, not the extrapolation.
</details>

## Write it back (`my-notes/s2.md`)

Explain Figure `out/s2.png` in five sentences as if presenting it in lab meeting.
