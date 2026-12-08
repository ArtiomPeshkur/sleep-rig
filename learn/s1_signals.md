# Session 1: signals, filters and Hilbert phase

**Goal:** explain, without notes, how the paper's "answer key" phase is computed (Section 3.1)
and why a device cannot compute it live. 60-75 min.

## 1. What the device sees

The EEG arrives as numbers, 100 per second at Fpz-Cz in Sleep-EDF (`fs = 100 Hz`). One sample
every 10 ms. A slow wave at ~0.9 Hz lasts ~1.1 s, so ~110 samples per wave. Everything else on
the channel (spindles at 12-14 Hz, alpha, muscle, slow drifts, line noise) is mixed in.

**Phase** says *where in its cycle* the wave is: 0° at the peak (the up-state, neurons firing
together), ±180° at the trough (the down-state, neurons silent), −90° halfway up the rising
side, +90° halfway down. Phase only makes sense for one rhythm at a time, so first we isolate
the slow wave.

## 2. Band-pass filter: keep 0.5-2 Hz

A band-pass filter keeps frequencies inside a band and shrinks the rest. The paper uses a
2nd-order Butterworth, 0.5-2 Hz (`scipy.signal.butter`). Two things every filter does to a
wave it keeps:

- changes its **size** (barely, inside the band), and
- **shifts it in time**, i.e. shifts its phase. How much depends on the wave's frequency.

That second point is the whole story of this project. In the exercise you will measure it:
the forward-only filter shifts a 0.6 Hz wave by about +64°, a 1.0 Hz wave by 0°, and a 1.3 Hz
wave by about −30°. Real slow waves wobble between those, so the shift is not a constant you
can subtract. It is a *spread*.

**Zero-phase trick (`sosfiltfilt`).** Run the filter forward, then run it again backward over
the result. The backward pass undoes the forward pass's shift exactly. Cost: the backward pass
needs samples from the *future*. Fine offline, impossible live.

## 3. Hilbert transform: from a wave to an angle

A filtered slow wave looks like `A(t) cos(φ(t))`. We want `φ`. The Hilbert transform builds
the matching `A sin(φ)` (the same wave shifted by a quarter cycle). Put the two together as a
point `(A cos φ, A sin φ)` and its angle `atan2(sin part, cos part)` is the phase. In code:
`np.angle(signal.hilbert(y))`. Note: this is the same "point going round a circle" picture
the Kalman tracker uses in Session 3.

The Hilbert transform is computed with an FFT over the whole array, so it also uses the
future. Near the end of the array it gets worse (Session 2).

## 4. The answer key

`truth = angle(hilbert(sosfiltfilt(bandpass, whole night)))`. Uses the past and the future,
so it is the best guess we have of "the phase the click actually landed on". But it is a
*definition*, not a measurement: a different band gives a different answer key (the paper's
Section 4.5 reruns everything with 0.3-4 Hz for that reason).

## Exercise: `s1_signals.py`

Three TODOs: the answer key, a forward-only version, and the filter's phase shift at a given
frequency. Run it, open `learn/out/s1.png`.

Numbers to expect (seed 0): the answer key gets **~90%** of samples within ±45° of the *true*
fake phase; forward-only gets **~74%**.

**Hint if stuck:** `signal.sosfreqz(sos, worN=[f], fs=FS)` returns `(freqs, h)`; `h` is a
complex number whose angle is the phase shift.

## Self-check (answer before opening)

1. Why can't a headband compute the paper's ground truth while you sleep?
2. On fake data the answer key is only ~90% right. What does that mean for every number in the
   paper, and why is it still fair to compare methods against it?
3. Your filter shifts 0.6 Hz waves by +64° and 1.3 Hz waves by −30°. Why can't you fix that by
   tuning one "target phase" number?
4. In one sentence: what is phase?

<details><summary>Answers</summary>

1. `sosfiltfilt` runs backward from the future, and `hilbert` uses the whole array. Both need
   samples that have not arrived yet.
2. Every hit rate is measured against an imperfect key, so absolute numbers are fuzzy (a
   perfect method would not score 100%). The *ranking* is fair because every method is graded
   by the same key; and the paper checks the ranking with a second key (0.3-4 Hz). A reviewer
   may still ask for a key that is not filter-based at all (paper 4.6 lists this as open).
3. One number can only remove a constant shift. The shift changes wave by wave with the wave's
   frequency, so it spreads the errors out. Spread is what costs hit rate.
4. Where in its cycle a rhythm is, as an angle: 0° peak, ±180° trough.
</details>

## Write it back (`my-notes/s1.md`)

Explain the paper's ground truth to a friend in five sentences, including why it needs the
future.
