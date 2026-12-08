# Blinded STIM/SHAM nights: how to run it

**Short version.** Some nights the clicks are real, some are silent, and a sealed file decides
which. You don't know until the end. Each night: `python -m trial start`, sleep, then
`python -m trial morning` before you look at any sleep app. After about 32 nights: `compute`,
`lock`, `unblind`. This is a **personal pilot**: it tells you whether the rig works on you.
It is not publishable human-subjects data (no IRB determination was requested).

Why blind: expectation alone moves deep sleep by more than closed-loop sound does. Hypnotic
suggestion raised slow-wave sleep from 16.9% to 30.6% of a nap in highly suggestible people
(Cordi et al. 2014, Sleep, n=14) and by 32% in Beck, Cordi & Rasch 2021 (n=33). CLAS
whole-night effects are much smaller. If you know which nights have clicks, a "better" Whoop
deep-sleep number on those nights means nothing. So every night runs the same software, the
same headband, the same headphones, and only a sealed file knows whether the sound is on.

Tooling: `trial/` in this repo. Night data stays in `~/sleep-trial/` and `runs/` on your
laptop: never in the public repo, never in the OneDrive vault.

## Phase 0: before the Muse is ever worn for this (one evening)

1. `python -m trial init --blocks 12` creates 48 sealed sessions (12 permuted blocks of 4:
   two STIM and two SHAM in random order inside every block) and prints a commitment hash.
   Do not open `~/.sleep-trial/allocation.key`. Back it up somewhere you won't look.
2. Paste the hash into the preregistration (`preregistration.md`, section "Randomization")
   and register it on OSF (embargo is fine). Optional: send the hash to Lorcan or Oleg too.
3. Turn OFF Muse's own Deep Sleep Boost / any built-in audio for the whole study.

## Phase 1: setup (awake, before night 1)

- Latency: the live-pipeline thread's latency test gives the number for `latency_s`.
- Volume: 50 ms pink-noise click. Set it so you hear it clearly but softly when lying awake
  in a quiet room. Write the level down; it never changes during the randomized phase.
- Same sleep headphones every night (wired band), both arms.

## Phase 2: adaptation (5 nights, not randomized, not analyzed for the effect)

- A01-A03: pipeline runs with gain 0 (tracking only). Purpose: get used to the headband
  (first-night effect), check signal quality, and fix the slow-wave threshold:
  `python -m trial calibrate --runs runs A01 A02 A03 --channel <targeted channel>`.
- O01-O02: open-label STIM (you know the sound is on). Purpose: safety and go/no-go.
  - GO if, averaged over O01-O02, the post-click slow wave is visible (P1 above the A-night
    mean) and no more than one click-induced awakening per night is reported.
  - NO-GO: lower volume 5 dB and repeat O-nights once; if still no-go, stop and rethink.
- Re-run `python -m trial.power` on A01-A03 to check the Muse's night-to-night noise. If it
  needs more nights than 48 sealed sessions, amend the preregistration BEFORE session 1.

## Phase 3: randomized nights

Each night:
1. Decide whether tonight is a session BEFORE starting (skip if >2 drinks, sick, travelling,
   all-nighter). Arms belong to session numbers, not dates, so skipping is free and unbiased.
2. `python -m trial start` prints the session stem, e.g. `S007`. Start the live runner with
   that stem and the blinded player (code below). Wear Whoop as usual.
3. Morning, before touching your phone's sleep apps: `python -m trial morning`.
4. Do not open `runs/`, `~/sleep-trial/`, or Muse-app hypnograms until the lock.

```python
from trial import SealedAllocation, BlindedPlayer, open_session
from rig.players import SoundDevicePlayer          # live-pipeline thread, PR pending
alloc = SealedAllocation(os.path.expanduser("~/sleep-trial/allocation.sealed.json"))
s = open_session("~/sleep-trial", alloc)
player = BlindedPlayer(lambda gain: SoundDevicePlayer(dev, sr, dbfs, extra_latency_s, gain=gain),
                       alloc, s.number)
# pass `player` and stem=s.stem to rig.live.run(...): identical call on every night
```

`gain=0.0` writes an all-zero waveform of the same length through the same open stream, so
timing, CPU and logs are identical on both arms. The runner prints only sample count, click
count and gate state.

Stop the randomized phase at the end of the block in which 32 valid nights are reached,
or at 48 sessions, or on 2027-03-31, whichever comes first.

## Phase 4: lock, unblind, write up

1. `python -m trial compute --runs runs --vault "<vault path>"` (blind table).
2. `python -m trial lock`, then commit `lock.json` (hashes only) to the repo and push, so the
   lock has a public timestamp before you know any arm.
3. `python -m trial unblind` writes `results.md`, `unblinded.csv`, and checks the commitment.

## What this does not protect against

- You hold the key. The seal stops accidental reading, not deliberate cheating. The morning
  guess log measures whether blinding held (Bang index); report it whatever it shows.
- Hearing clicks during brief awakenings will unblind some STIM nights. That shows up as a
  positive Bang index on STIM, and it's itself a result (arousals = volume too high).
- You know the hypothesis. Blinding protects which-night, not what-you-expect.
