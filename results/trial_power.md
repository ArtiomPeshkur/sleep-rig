# Trial power estimate

Sleep-EDF nights: 20 (SC40*), Fpz-Cz, oracle N2/N3 gate, slowphase v0.3 default (Kalman, 55 ms) events with no sound = what a SHAM night looks like.

| night | events (clean) | gate h | P1 log10 ratio | S1 log10 uV^2 | S2 waves/h | phase acc % |
|---|---|---|---|---|---|---|
| SC4001E | 527 | 3.92 | 0.330 | 2.647 | 1163 | 78.6 |
| SC4002E | 725 | 5.58 | 0.315 | 2.733 | 1259 | 78.6 |
| SC4011E | 646 | 5.56 | 0.282 | 2.243 | 441 | 75.5 |
| SC4012E | 716 | 6.30 | 0.300 | 2.212 | 379 | 79.5 |
| SC4021E | 676 | 5.33 | 0.368 | 2.166 | 391 | 81.1 |
| SC4022E | 560 | 4.34 | 0.362 | 2.383 | 645 | 82.1 |
| SC4031E | 594 | 4.52 | 0.259 | 2.155 | 329 | 79.0 |
| SC4032E | 573 | 4.42 | 0.282 | 2.584 | 907 | 76.4 |
| SC4041E | 613 | 5.61 | 0.436 | 2.020 | 184 | 77.3 |
| SC4042E | 608 | 5.07 | 0.378 | 2.205 | 349 | 74.8 |
| SC4051E | 458 | 2.93 | 0.311 | 2.507 | 826 | 77.9 |
| SC4052E | 629 | 6.08 | 0.408 | 2.206 | 357 | 80.8 |
| SC4061E | 743 | 4.53 | 0.454 | 2.720 | 972 | 83.8 |
| SC4062E | 594 | 4.55 | 0.446 | 2.206 | 499 | 82.7 |
| SC4071E | 539 | 4.71 | 0.375 | 2.325 | 573 | 76.4 |
| SC4072E | 633 | 5.12 | 0.351 | 2.545 | 846 | 76.1 |
| SC4081E | 622 | 5.10 | 0.307 | 2.803 | 1677 | 83.1 |
| SC4082E | 722 | 5.09 | 0.422 | 3.077 | 1781 | 85.2 |
| SC4091E | 506 | 6.09 | 0.393 | 2.256 | 480 | 77.5 |
| SC4092E | 560 | 5.16 | 0.355 | 2.407 | 638 | 80.0 |

## Within-person, between-night SD (consecutive night pairs)

| outcome | SD | pairs |
|---|---|---|
| p1_evoked_rel_log10 | 0.0382 | 10 |
| evoked_swp_abs_log10 | 0.1982 | 10 |
| s1_nrem_swa_log10 | 0.1968 | 10 |
| s2_sw_per_h | 222.7022 | 10 |

## Nights needed (total randomized, blocks of 4, 80% power, two-sided alpha .05)

Effects are scenarios, not literature values. All EEG outcomes are log10 power: +5% = 0.021, +10% = 0.041, +20% = 0.079, +30% = 0.114.

| outcome | scenario | delta | SD | nights | power at 24 | power at 32 | power at 48 |
|---|---|---|---|---|---|---|---|
| p1_evoked_rel_log10 | +5% | 0.021 | 0.038 | 104 | 0.26 | 0.33 | 0.47 |
| p1_evoked_rel_log10 | +10% | 0.041 | 0.038 | 32 | 0.72 | 0.84 | 0.96 |
| p1_evoked_rel_log10 | +20% | 0.079 | 0.038 | 12 | 1.00 | 1.00 | 1.00 |
| evoked_swp_abs_log10 | +10% | 0.041 | 0.198 | None | 0.08 | 0.09 | 0.11 |
| evoked_swp_abs_log10 | +20% | 0.079 | 0.198 | 200 | 0.15 | 0.19 | 0.27 |
| evoked_swp_abs_log10 | +30% | 0.114 | 0.198 | 100 | 0.27 | 0.35 | 0.50 |
| s1_nrem_swa_log10 | +5% | 0.021 | 0.197 | None | 0.06 | 0.06 | 0.07 |
| s1_nrem_swa_log10 | +10% | 0.041 | 0.197 | None | 0.08 | 0.09 | 0.11 |

## Whoop deep sleep

Computed from the participant's own Whoop nights with `--vault`; kept out of this public repo.

Check: Monte Carlo power of the actual block randomization test, P1 +10%, 16 nights: 0.54 vs t approximation 0.52.
