# Task 01 (artiom): SO-spindle coupling phase for one night with Luna

Goal: for one Sleep-EDF night, find the slow-oscillation phase at which that person's
spindles peak. Later this becomes a per-person click target instead of the fixed peak.

Licence note: lunapi is GPL-3.0-or-later. Code in `analysis/luna/` may import it; code in
`slowphase/` (MIT) must not.

Steps
1. `pip install lunapi` and run Luna's SPINDLES command with the `so` option on
   SC4001E0-PSG.edf, channel `EEG Fpz-Cz`, N2+N3 epochs only (use the hypnogram).
   Docs: https://zzz.bwh.harvard.edu/luna/ref/spindles-so
2. Write `coupling.py` with `coupling_phase(edf_path, hyp_path) -> float` returning the mean
   SO phase at spindle peaks in degrees, converted to this repo's convention
   (0 = positive peak, +-180 = trough). Luna's convention: 0/360 = positive-to-negative
   zero crossing, 90 = negative peak, 270 = positive peak. Work the conversion out on paper first.
3. `pytest analysis/luna` must pass.

Done = the test passes and the PR is merged. Ask Tairn for review, not for the code.
