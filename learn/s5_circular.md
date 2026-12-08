# Session 5: statistics on a circle

**Goal:** be able to convert between the two ways phase accuracy is reported ("mean ± SD in
degrees" vs "% within ±45°") and catch the mistake this session found in paper Section 5.3.
60 min.

## 1. Angles are not numbers on a line

359° and 1° are 2° apart, but `np.mean([359, 1]) = 180`. Every statistic on phase must respect
the wrap-around.

**The fix: average arrows.** Turn each angle into a unit arrow `exp(iθ)` (a point on the unit
circle). Average the arrows.

- The **direction** of the average arrow = the **circular mean**.
- Its **length R** (0 to 1) = how clustered the angles are. R = 1: all identical. R ≈ 0: spread
  all round (or split into opposite clumps: R alone cannot tell those apart, so always plot).

## 2. Two "SDs" that papers mix up

- **Circular SD** = √(−2 ln R). For a wrapped normal distribution it equals the σ you put in.
- **Angular deviation** = √(2(1 − R)). Smaller than the circular SD for the same data (for
  σ = 52°: 47°).

When a live study reports "45 ± 52°", check which one it is. It changes the conversion.

## 3. From mean ± SD to "% within ±45°"

If errors are wrapped-normal with mean μ and SD σ (both measured from the *peak*), the fraction
within ±45° can be simulated: draw errors, wrap, count. With μ = 0: σ = 52° → 61%, and 77.7% →
σ ≈ 37°. Those are the paper's numbers, and they check out.

**But μ is not 0 in two of the three studies.** The paper quotes Dreem 45 ± 52° and Ferster
44.6 ± 46.8°, then converts using the SD alone. If those means are offsets from the up-state,
the fraction within ±45° of the up-state drops to about 46% and 48%. If the means are measured
from each study's *own* target (which may not have been the peak), the paper's comparison is
fine but needs a sentence saying so. Either way, Section 5.3 must say which. Open the two
papers and find out: this is a concrete fix you can make to your own preprint.

## 4. Is there any phase preference at all? (Rayleigh test)

Before saying "clicks cluster near the up-state", show they cluster at all. The Rayleigh test
asks: could these angles be uniform? Its statistic is n·R². With hundreds of clicks almost
anything is significant, so report R and the % within ±45°, not just p.

## Exercise: `s5_circular.py`

Three TODOs: circular mean, R, and the Monte-Carlo conversion. Then it checks the paper's 5.3
numbers. Expected:

```
SD 52, mean 0  -> 61.2% within 45 (paper says ~60%)
77.7% within 45 -> SD 36.9 deg (paper says ~37)
Dreem 2018   mean  45.0 SD 52.0: ignoring the mean 61.2%, WITH the mean 45.8%
Ferster 2019 mean  44.6 SD 46.8: ignoring the mean 66.3%, WITH the mean 47.6%
M-CLNS 2025  mean   5.9 SD 52.8: ignoring the mean 60.5%, WITH the mean 60.2%
```

## Self-check

1. Two clicks at +90° and −90°. Circular mean? R? What does that R tell you?
2. Why does the benchmark tune a target phase instead of reporting the circular mean error?
3. A study reports "R = 0.66, n = 2000, Rayleigh p < 10⁻¹⁰⁰". Is that good targeting?
4. Rewrite the Dreem sentence of Section 5.3 so that it is correct whatever the 45° turns out to
   be measured from.

<details><summary>Answers</summary>

1. The arrows cancel: R = 0 and the mean is undefined. R says "no single preferred phase",
   which hides that the clicks are actually in two tight clumps. Plot your data.
2. A constant offset is fixable (tune the target), so the benchmark removes it and scores what
   cannot be fixed: the spread. Reporting % within ±45° after tuning is the honest summary
   of a method's usefulness.
3. It means "not uniform", nothing more. R = 0.66 is σ ≈ 52°, about 61% within ±45° if the
   mean is on target. Judge by R and the hit rate.
4. Something like: "Debellemanière et al. 2018 report 45 ± 52° [measured from X]. If the
   errors were wrapped-normal and centred on the up-state, a 52° SD would correspond to about
   61% within ±45°; with the reported 45° offset from the up-state, about 46%."
</details>

## Write it back (`my-notes/s5.md`)

Explain R to someone who has only seen ordinary averages. Then state what you found about
Section 5.3 and what you will change.
