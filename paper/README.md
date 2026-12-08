# Preprint draft: real-time slow-wave phase methods on Sleep-EDF

> **WORK IN PROGRESS. Not peer reviewed, not posted.** Draft v0.1. Some numbers come from an
> unmerged branch and have not been rerun from one results file; citations marked `[A]`/`[U]`
> are unverified. Do not cite.


- `preprint.md`: the draft (v0.1, 2026-12-07). Target: post mid-January 2027.
- `references.md`: every citation with V / A / U verification status.
- `numbers.csv`: every number in the draft, with the result file it came from.
- `make_figures.py`: draws `figures/` from `numbers.csv` and `results/kalman_by_age_55ms.csv`
  (`pip install matplotlib pandas`; does not rerun the benchmark).

## The claim, in one sentence

On public sleep EEG at a fixed 55 ms delay (6 samples = 60 ms at 100 Hz), on 10 subjects never used in development, a Kalman oscillator tracker (SSPE-style, not new as
an algorithm) times clicks to the slow-wave up-state better than every other method we could run,
including other groups' estimators, and it barely degrades with age. New: first evaluation of this
tracker family on sleep slow oscillations, in a comparison anyone can rerun. Not new: benchmarking
itself (Ferster 2022, TWave 2025, closed-loop-sleep), the Kalman method (Wodeyar 2021).

## Before posting (in order)

1. Merge the external-entries branch (`claude/leaderboard-external-1796676436`, McIntosh/Osmers/
   Chen/ETP), then rerun `leaderboard/run.py` on every submission so all rows of Table 1 come
   from one results file; fill the empty cells.
2. Fill Section 4.6 (robustness, other thread): latency sweep + jitter, causal gate, band-free
   truth, second dataset.
3. Run the linear play-time map and external entries on all 153 nights and on the 0.3-4 Hz truth.
4. Verify every `[A]` / `[U]` reference, and what each live study's mean error is measured from (5.3).
4b. Arming-threshold sweep on real data (does the Kalman lead survive non-bursty waves? 5.1).
5. Artiom reads it aloud and rewrites anything he can't explain in his own words (see below).
6. Find an arXiv endorser (q-bio.NC or eess.SP) or post to medRxiv/bioRxiv instead; check the
   venue's AI-use policy and fill the acknowledgement.

## What the first author must be able to explain without notes

- Why the click needs the phase *at play time*, and what 55 ms is in degrees at 1 Hz (about 20°).
- Ground truth: why zero-phase filtering uses the future, and why we report two bands.
- The Kalman tracker: state = rotating point; predict, compare, correct; what the gain trades
  off; why rotating the state forward by L samples gives the future phase (`learn/kalman.md`,
  `learn/exercise_kalman.py`).
- Why window-based methods lose: the endpoint of a window is where a filter is worst (5.1).
- Why calibrated ecHT scores the same as ecHT here (constant shift absorbed by the tuned target).
- Why hit rate alone can mislead and on-target clicks per hour is reported.
- The limits in Section 6, especially the oracle gate and that no sound was played.
