# Contributing to sleep-rig / slowphase

Thanks for looking. This is a small research project maintained by one person, so the rules are
short.

## Ways to help

- **Report a bug or ask a question:** open a
  [GitHub issue](https://github.com/ArtiomPeshkur/sleep-rig/issues). Include your OS, Python
  version, `slowphase.__version__`, what you ran and the full error.
- **Submit a phase estimator to the leaderboard:** see `leaderboard/README.md` for the interface
  (`leaderboard/interface.py`) and add one file under `leaderboard/submissions/`. Submissions must
  not read data themselves; the harness gives them causal windows only.
- **Fix or improve code:** open an issue first for anything larger than a small fix, so we can
  agree on the approach before you spend time on it.

## Setting up

```
git clone https://github.com/ArtiomPeshkur/sleep-rig && cd sleep-rig
pip install -e ".[bench,test]"       # add ,live for the Muse rig (BrainFlow, sounddevice)
pytest                                # tests/ only; needs no data and no hardware
```

Real-data checks need Sleep-EDF (`scripts/download_sleepedf.sh`, then
`leaderboard/prepare.py`); they skip when the prepared files are missing.

## Pull requests

- One change per pull request, with a short description of what and why.
- Add or update a test for any change to `slowphase/`. The streaming code must keep matching the
  offline benchmark click-for-click (`tests/test_*equivalence.py`).
- Results that change a number in the README or `paper/` need the command that reproduces them.
- CI must pass.
- Add a line to `CHANGELOG.md` under "Unreleased".

## Support expectations

Maintainer: Artiom Peshkur (GitHub `ArtiomPeshkur`). Issues and pull requests normally get a
first reply within a week; slower during university exam periods. There is no paid support.

## Conduct

Be kind and specific. Critique methods and code, not people.
