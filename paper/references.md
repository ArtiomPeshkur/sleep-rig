# References and verification status

`[V]` full text opened for the claim used in the draft (by this project, 2026-12-03..07).
`[A]` abstract only. `[U]` unverified: from memory, a title, or a code comment. Check every
`[A]` and `[U]` (authors, year, venue, volume, pages, DOI, and that the paper says what we
cite it for) before posting. Details for `[V]`/`[A]` entries come from the literature map:
https://claude.ai/artifact/8uP5s72NYNh6Sih6B5tESy

| key | reference (as known; complete before posting) | status | cited for |
|---|---|---|---|
| Bruegger2021 | Bruegger & Abegg 2021, J Neurosci Methods (sine fit, theta) | V | supplement only |
| Coon2025 | Coon et al. 2025, arXiv (StARS forehead patch) | V | forehead CLAS, no phase validation |
| Debellemaniere2018 | Debellemanière et al. 2018, Front Hum Neurosci (Dreem) | V | 45 ± 52° live; forehead prior art |
| Esfahani2023 | Esfahani et al. 2023, Neurosci Biobehav Rev (CLAS review) | V | delay sources; "no direct comparison" |
| Ferster2019 | Ferster et al. 2019, IEEE Sensors Letters | A | 44.6 ± 46.8° |
| Ferster2022 | Ferster et al. 2022, IEEE TBME; arXiv 2203.02354 | V (arXiv) | prior benchmark, PLL >70% |
| GarciaMolina2018 | Garcia-Molina et al. 2018, J Neural Eng (Philips) | A | wearable precedent |
| Goldberger2000 | Goldberger et al. 2000, Circulation (PhysioNet) | U | data source |
| Kemp2000 | Kemp et al. 2000, IEEE TBME 47(9) (Sleep-EDF) | U | data source, scoring |
| Koller2025 | Koller et al. 2025, bioRxiv (M-CLNS, Fpz-M1) | V | 5.9 ± 52.8°; SO up, spindles down |
| Li2025 | Li, Wong & Ibrahim 2025, J Neurosci Methods 423:110543 (TWave) | A (closed access) | "open-source benchmarking"; TWave-style method |
| Liufu2025 | Liufu et al. 2025, J Neural Eng (ecHT comparison) | V | ecHT never tested on SO |
| Makarova2025 | Makarova et al. 2025, NeuroImage (HarPULL, colored-noise Kalman) | V (preprint) | Kalman phase prior art (mu) |
| MatsudaKomaki2017 | Matsuda & Komaki 2017, Neural Computation (oscillator state-space model) | U | model class |
| McIntoshSajda2020 | McIntosh & Sajda 2020, J Neural Eng 17:034002; github.com/jrmxn/py_eegepe | U (paper); code read | ported methods 8 and 11 |
| Navarrete2020 | Navarrete et al. 2019/2020, Sleep (optimal click timing, young vs older) | A | age dependence |
| Ngo2013 | Ngo et al. 2013, Neuron | U (title) | origin of CLAS |
| OnojimaKitajo2021 | Onojima & Kitajo 2021, J Neural Eng | A | Kalman phase prior art |
| OsmersKolossa2026 | Osmers & Kolossa 2026, arXiv 2601.13962 (cecHT); github.com/eikeosmers/cecHT | V | method 5; calibration = constant shift |
| PD_CLAS2025 | Zurich home CLAS in Parkinson's, medRxiv 10.1101/2025.01.30.25320306 | A | clinical use |
| Santostasi2016 | Santostasi et al. 2016, J Neurosci Methods (PLL) | U (title) | PLL family |
| Schreglmann2021 | Schreglmann et al. 2021, Nat Commun (ecHT, tremor) | U (title) | ecHT origin; endpoint problem |
| Shirinpour2020 | Shirinpour et al. 2020, J Neural Eng (ETP); github.com/OpitzLab/CL-phase | U (paper); code read | method 9 |
| TaranDouley | Taran-Douley, closed-loop-sleep, GitHub (MIT) | V (README) | same data at 55 ms; Phase 0 sanity check |
| Chen2026 | Mei Chen, causal_eeg_phase_tracking, GitHub (BSD-3) | V (code/README) | method 6 |
| Wodeyar2021 | Wodeyar et al. 2021, eLife (SSPE) | V | the method our tracker instantiates |
| Wunderlin2022 | Wunderlin et al. 2022, J Sleep Res | V | thresholds fail in older adults |
| Zrenner2020 | Zrenner et al. 2020, NeuroImage ("shaky ground truth") | A | truth is a filter choice |

Not cited on purpose: hypnosis / suggestion work (Cordi et al. 2014 Sleep; Faerman, Spiegel,
Williams et al. 2024 Nature Mental Health). It belongs to a separate study question, not this
methods paper.
