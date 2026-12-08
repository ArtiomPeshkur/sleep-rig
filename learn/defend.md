# Defend the paper: questions a reviewer will ask

Do this after Sessions 1-6. For each question, write your answer (3-5 sentences) in
`my-notes/defend.md` **without** looking at the preprint first, then check against it. Mark
each answer:

- **A** = I can answer it now and the paper backs me.
- **W** = the honest answer is "we haven't done that yet": say what would answer it.
- **F** = this shows something in the paper that should be fixed before posting.

"Where to look" points at the paper section and the session that prepares you. Questions with
⚑ are ones where I think the current draft is weak or wrong; you should check, not trust me.

## A. Is it new?

1. "Phase-targeted CLAS has been benchmarked before (Ferster 2022, TWave 2025, closed-loop-sleep).
   What is new here?" (§1 The gap)
2. "SSPE is from 2021. Isn't this just applying an existing method?" (§3.6 "What is not new")
3. "How do you know nobody has applied a state-space tracker to sleep slow oscillations?"
   (§1: screened 33 of 62 citers + 2 searches; absence is not proof. Say exactly that.)

## B. Is the answer key fair?

4. "Your ground truth is a zero-phase Butterworth + Hilbert. Why should I believe it is the
   true phase?" (§3.1, §4.5; Session 1: on fake data the key itself is ~90% right)
5. "Does the 0.5-2 Hz band favour a tracker centred at 0.9 Hz?" (§4.5: ranking holds with
   0.3-4 Hz; Session 3 condition D)
6. "Why not a band-free truth, e.g. up-states from zero crossings?" (§4.6, W)

## C. Is the comparison fair to other methods?

7. "Your PLL and AR are weak; Ferster 2022 report >70% up-phase with a PLL. Did you strawman
   them?" (§3.5 row 13, limitation 6)
8. "You did not run TWave itself. Why, and does it matter?" (§3.5 row 7)
9. "External methods were tuned for alpha/theta and rescaled. Would their authors accept your
   settings?" (§3.5 fidelity notes; consider emailing one author)
10. "Every method has one tuned parameter, but the Kalman has five hand-set constants
    (a, q, R, two frequencies) chosen on subjects 0-9. Isn't that more tuning?" (§3.6
    Constants, limitation 9)
11. ⚑ "Subjects 0-9 were used to set the Kalman constants and are also inside the 153-night
    all-ages evaluation. Is the all-ages number contaminated?" (§4.4, limitation 9 says the
    all-ages run guards against development choices; it contains the development subjects.
    The untouched 10-19 result is the clean one. Consider reporting all-ages without 0-9.)

## D. Is the score honest?

12. "Hit rate is computed on clicks the method chose to make. Doesn't skipping hard waves
    inflate it?" (§3.4, §4.1 on-target/h; Session 4 cherry-picker)
13. "20/20 splits sounds strong, but the splits reuse 10 people. What is your real uncertainty?"
    (§3.4, §4.3 bootstrap; Session 4)
14. "Is the age analysis held out?" (§4.4, limitation 7: no)
15. "13 methods, many comparisons. Did you correct for multiple testing?" (the effect is ~17
    points with a CI of ±1.5, so correction does not change the conclusion; say so)
16. ⚑ "You report 55 ms, but at 100 Hz the latency is rounded to 6 samples. Isn't every '55 ms'
    result actually 60 ms?" (`int(round(55/1000*100)) = 6` in `src/score.py` and
    `leaderboard/run.py`. Either say "55 ms (6 samples = 60 ms at 100 Hz)" or rerun at 5 and 6
    samples. Small, but a careful reviewer will find it.)

## E. Why does it work?

17. "Why does the Kalman tracker beat window methods?" (§5.1; Session 2 and 3)
18. ⚑ "On a stationary sine in noise a band-pass window method should do well. Is your
    advantage specific to your arming rule?" (Session 3: on fake steady waves ecHT wins 70 vs
    62; only on big bursty waves does the Kalman win, 83 vs 78. The paper does not say this.
    An arming-threshold sweep on real data would answer it.)
19. "Is the age robustness about amplitude, frequency, or the Kalman simply skipping more
    waves in older people?" (§4.4: clicks on 77% vs 85% of waves; §5.2 is a hypothesis; W)
20. "Section 5.1 calls the window edge 'an explanation consistent with the results'. Can you
    test it?" (Session 2 did on fake data; on real data: error at the last sample vs the middle
    of the window, per method. W, and a good thing to just do.)

## F. Will it work in a real device?

21. "Fpz-Cz is not a forehead headband. Will the ranking transfer?" (§2, limitation 4, W)
22. "You used the expert hypnogram to arm waves. What happens with a causal stager's errors?"
    (limitation 2, §4.6, W)
23. "Bluetooth latency jitters. What happens with jitter, and at what latency does the lead
    vanish?" (§4.2, §4.6 preliminary: 75.5 vs 59.8 at 40 ms SD jitter; W for the full sweep)
24. "Your constants are per-sample at 100 Hz. Does the tracker work at 256 Hz (Muse)?" (README:
    validated at 100 Hz only. The damping 0.995 *per sample* means something different at
    256 Hz; it must be rescaled, e.g. 0.995^(100/256). W.)
25. "No sound was played. Does better timing change slow waves or memory?" (limitation 1;
    Session 6 is the plan, W)

## G. Live-study comparison

26. ⚑ "Section 5.3 converts '45 ± 52°' to ~60% within ±45° using the SD only. What about the
    45° mean?" (Session 5: with the mean as an offset from the up-state, 46%. Find out what each
    study's mean is measured from and whether its SD is circular SD or angular deviation.)
27. "Offline replay vs live closed loop: why compare at all?" (§5.3: indirect, plausible range
    only. Say it before they do.)

## H. You

28. "What did you do, and what did the AI do?" Be ready with a specific, true answer: who chose
    the questions, who wrote and checked the code, who verified each number and citation. The
    venue's AI policy must be followed (§Acknowledgements; check arXiv/medRxiv rules).
29. "Walk me through one armed wave, from trough to score, without slides." (Session 4 §1)
30. "If you had one more month, what single experiment would you run?" (Pick one from W answers
    above and say why it matters most.)

## When you're done

Count your A / W / F. Every F is a fix for the preprint before mid-January: open an issue or
a PR for each. Every W either goes into §6 Limitations (if it isn't there already) or becomes
the next analysis.
