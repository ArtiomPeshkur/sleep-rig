# Session 4: how the benchmark scores a method (and three ways a score can lie)

**Goal:** explain paper Sections 3.3, 3.4 and 4.3 well enough to defend the numbers in
Table 1 against "your scoring flatters you". 60-75 min.

## 1. One wave, step by step (the real harness: `src/extract.py`, `src/score.py`)

1. **Arm.** A wave becomes a candidate when, inside expert-scored N2/N3, the causally filtered
   signal makes a trough deeper than the 5th percentile of earlier troughs that night, and it
   has been ≥2.5 s since the last armed wave. Every method sees the *same* armed waves.
2. **Decide.** For 1.5 s after the trough, the method is asked every 10 ms: click now or wait?
   It sees only the past.
3. **Play.** If it clicks at sample `j`, the sound lands at `j + L` (L = 6 samples = 55 ms).
4. **Grade.** Look up the answer-key phase at `j + L`. Hit if within ±45° of the peak.

**Why ±45° and why chance is 25%.** ±45° is a 90° slice of a 360° circle. A click at a random
moment lands in it 90/360 = 25% of the time. You will check this in the exercise.

## 2. Three ways a score can lie, and the paper's defence

| trap | what it looks like | paper's defence |
|---|---|---|
| **Tuning on the test people** | pick the target phase that scores best on the people you report | tune on training subjects of each split only; subjects 10-19 were untouched until methods froze (4.3) |
| **Skipping hard waves** | click only when confident; hit rate up, useful clicks down | report on-target clicks per hour next to hit rate (3.4) |
| **Overconfident error bars** | 20 splits of the same 10 people look like 20 experiments | splits overlap, so the SD understates uncertainty; use a bootstrap over *people* on the untouched set (4.3: +17.0, 95% CI [+15.5, +18.4]) |

## 3. Splits vs bootstrap, in plain words

- A **split** = randomly put half the people in "train", half in "test". Repeating 20 times
  shows how much the result depends on *which* people landed in test.
- A **bootstrap over people** = pretend your test people are the population, resample them with
  replacement thousands of times, recompute the mean each time. The middle 95% of those means is
  the confidence interval. It answers "if I had recruited different people like these, how
  much would the mean move?"
- Resample **people, not clicks.** Clicks from one person are not independent; resampling
  clicks makes intervals far too narrow.

## Exercise: `s4_scoring.py`

A tiny harness on 10 fake people. Three TODOs: the scorer, train-then-test tuning, and the
bootstrap. Expected output (reference solution):

```
1. trough + 0.47 s, tuned on train, scored on test: 53.4% (273 on-target clicks/h)
2. same method tuned ON THE TEST people (not allowed): 55.3%  <- optimistic
3. clicks at random times: 24.4%  (chance = 90/360 = 25%)
4. cherry-picker (most regular 30% of waves): 57.5% but 95 on-target clicks/h vs 273
5. 20 overlapping splits: 48.3 +- 2.9 (SD)   bootstrap over 5 test people: 95% CI [51.9, 55.5]
```

(Clicks per hour are much higher than the paper's because the fake arming rule is looser.
Look at the ratios, not the absolute numbers.)

Line 5 is worth staring at: the 20-split mean (48.3) sits *below* the bootstrap interval of
one split (51.9-55.5). That split's test people happened to be easy. Neither number alone
tells you the whole story; that is why the paper has the untouched-subjects check.

## Self-check

1. Why must all methods see exactly the same armed waves?
2. A method scores 85% hit rate and 40 on-target clicks/h; another scores 78% and 94/h. Which
   is better for a sleep device, and why does the answer depend on the goal?
3. Why is the paper's age analysis (4.4) weaker evidence than 4.3, by the rules above?
4. The paper reports "+16.9 points, 20/20 splits". Why is "20/20" less impressive than it sounds?
5. Line 2 of your output is only ~2 points above line 1. Why is the gap so small here, and when
   would it be large?

<details><summary>Answers</summary>

1. Otherwise a method could look better because it got easier waves. Same waves = the only
   difference is timing.
2. Usually the second: a device needs enough well-timed clicks per night to change sleep;
   85% of very few clicks may do less. If wrong-phase clicks do harm, a higher hit rate may matter more. (I believe Ngo et al. 2013
   found out-of-phase clicks did not help; whether they actively hurt is worth checking in
   the paper itself.) State the goal.
3. Age bands pool all nights with the target fixed at the value the all-ages splits chose. It
   is not held out per band (paper says so in limitation 7).
4. The splits reuse the same 10 people, so they are not 20 independent wins. The bootstrap on
   untouched people (10/10 subjects, CI +15.5 to +18.4) is the stronger statement.
5. The method has one parameter and the people are similar, so there is little to overfit.
   The gap grows with more parameters (e.g. learned models), fewer people, or very different
   people.
</details>

## Write it back (`my-notes/s4.md`)

How would you explain to Dr. Prasad, in five sentences, why the 79.4% is not cherry-picked?
