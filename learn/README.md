# learn/: understand your own preprint, one session at a time

You are first author on `paper/preprint.md`. A reviewer, an interviewer or Dr. Prasad will ask
you *why* things work, not just what the numbers are. This folder is six sessions of 60-90
minutes that take you from "what is phase" to "here is how I would defend every claim".

Every session has the same shape:

1. **Read** the session's `.md` (about 20 min). Plain language, with the exact paper section it
   supports.
2. **Code** the exercise (`sN_*.py`, 30-50 min). Fill in the `TODO`s. Each file is runnable as a
   script and also as a notebook (VS Code / Jupyter treat every `# %%` line as a cell).
   Everything runs on **fake EEG whose true phase is known** (`synth.py`), so no downloads.
3. **Check**: `python -m pytest -q learn/test_sN_*.py` must pass. Do not open `slowphase/` or
   ask an AI for the TODO lines; the struggle is the point. If stuck for 15 minutes, read the
   hint in the `.md`, then move on and come back.
4. **Self-check questions** at the end of the `.md`. Answer out loud or on paper *before*
   opening the hidden answers.
5. **Write it back** (10 min): 5 sentences in your own words in `learn/my-notes/sN.md`,
   committed. That file is what you will reread before a talk.

## The path

| # | when (suggested) | session | exercise | paper section it defends |
|---|---|---|---|---|
| 1 | Thu Dec 10 | [Signals, filters, Hilbert phase](s1_signals.md) | `s1_signals.py` | 3.1 ground truth |
| 2 | Fri Dec 11 | [Why filters fail at "now"](s2_window_edge.md) | `s2_window_edge.py` | 5.1 the window edge |
| 3 | Sat Dec 12 + Sun Dec 13 | [The Kalman tracker](kalman.md), then [the race](s3_kalman_race.md) | `exercise_kalman.py`, then `s3_kalman_vs_window.py` | 3.6, 4.4 |
| 4 | Mon Dec 14 | [How the benchmark scores](s4_scoring.md) | `s4_scoring.py` | 3.3, 3.4, 4.3 |
| 5 | Tue Dec 15 | [Statistics on a circle](s5_circular.md) | `s5_circular.py` | 5.3 live-study comparison |
| 6 | Wed Dec 16 | [Designing the STIM/SHAM experiment](s6_design.md) | `s6_design.py` | 6 limitations; what comes next |
| ✓ | Thu Dec 17 | [Defend the paper](defend.md) | write answers | all |

Every other day is fine too. Order matters more than dates: each session uses the one before.

## Setup (once, 5 min)

```bash
git clone https://github.com/ArtiomPeshkur/sleep-rig && cd sleep-rig
pip install numpy scipy matplotlib pytest
python -m pytest -q learn        # everything fails with NotImplementedError: that is your to-do list
```

## Four things building this found that matter for the paper

They are in `defend.md` as ⚑ questions. Check them yourself; don't take my word.

1. **On a steady, sine-like fake signal, ecHT beats the Kalman tracker** (70% vs 62% at 55 ms,
   Session 3). The Kalman tracker only wins on *big, bursty* waves (83% vs 78%), which is what
   the benchmark arms on. So the paper's lead is about real slow waves and how they are armed,
   not "Kalman always wins". You need to be able to say why.
2. **Section 5.3 drops the mean error of the live studies.** Dreem's 45 ± 52° gives ~61%
   within ±45° only if the 45° is ignored; with it, ~46% (Session 5). Check what each study's
   mean is measured from before posting.
3. **Ten STIM and ten SHAM nights on yourself will probably not detect a modest effect**
   (power ~25-55% for the placeholder numbers in Session 6). The first self-experiment
   should be framed as a pilot that measures night-to-night spread.
4. **"55 ms" is 60 ms in the code.** At 100 Hz, `int(round(5.5)) = 6` samples. Say so in the
   paper or rerun; small, but a reviewer can find it.

## Files

- `synth.py`: the fake-EEG generator every exercise uses (true phase known).
- `sN_*.md` / `sN_*.py` / `test_sN_*.py`: reading, exercise, check.
- `kalman.md`, `exercise_kalman.py`, `test_exercise_kalman.py`: Session 3 part 1 (written earlier).
- `defend.md`: the reviewer questions.
- `out/` (ignored by git): figures the exercises save.
