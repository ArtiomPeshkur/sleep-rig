# Preregistration draft: blinded n-of-1 trial of closed-loop acoustic stimulation with a consumer EEG headband

Format: OSF Preregistration template headings. Reporting guide for the write-up: CENT 2015
(CONSORT extension for N-of-1 trials). Status: DRAFT, not registered. Fill the bracketed items,
then register on OSF before randomized session 1.

## 1. Study information

**Title.** Phase-targeted sound during sleep vs silent sham, blinded and randomized within one
person, using a Muse S Athena headband and the open `slowphase` targeter.

**Investigator and participant.** artiom (same person). [Faculty advisor, if HSRO requires one.]

**Research questions.**
- RQ1 (primary, mechanism): do clicks timed by `slowphase` to the slow-wave up-state increase
  slow-wave power in the 0.5-2.0 s after the click, compared with identical silent events?
- RQ2 (secondary): does whole-night NREM slow-wave activity, slow-wave count, Whoop deep
  sleep, or morning feel change on STIM nights?
- RQ3 (blinding): can the participant tell STIM from SHAM nights?

**Hypotheses.**
- H1: P1 (below) is higher on STIM than SHAM nights (two-sided test).
- H2: no directional prediction for whole-night outcomes; published CLAS effects on
  whole-night measures are small and inconsistent, so these are estimated, not confirmed.

## 2. Design plan

**Design.** Single-participant randomized crossover (n-of-1), night = unit of randomization
and analysis. Two conditions: STIM (50 ms pink-noise click at [level] dB, at each `slowphase`
event during the NREM gate) and SHAM (the same pipeline and audio stream, gain 0: identical
events, zero-amplitude waveform).

**Blinding.** Participant and outcome computation are blind. The allocation is encrypted at
rest; the running software prints and logs nothing that differs by arm. Outcomes are
computed, then hashed and the hash publicly committed (git push) before unblinding; the
unblinding tool refuses if the files changed. Limitation stated up front: the participant
holds the key (self-experiment), and clicks heard during awakenings can unblind STIM nights;
blinding success is therefore measured nightly (guess + confidence) and reported.

**Randomization.** Permuted blocks of 4 (2 STIM, 2 SHAM), generated with the OS CSPRNG
(`trial/allocation.py`), 48 sessions sealed. SHA-256 commitment of the sequence + salt:
`[paste output of python -m trial init]`. Arms are bound to session numbers; the participant
decides whether a night is a session before starting it, without knowledge of its arm.

## 3. Sampling plan

**Existing data.** None of the randomized-phase data exist at registration. Adaptation nights
(below) may exist and are used only for calibration and noise estimation.

**Data collection.** Muse S Athena raw EEG streamed to a laptop running the `rig/` live
pipeline and `slowphase` v0.3 (Kalman timer, target -30 deg, latency = measured value
[ms]); Whoop strap worn as usual; morning questionnaire (`trial/morning.py`).

**Phases.** (1) 3 adaptation nights with gain 0 (A01-A03); (2) 2 open-label STIM nights
(O01-O02) for safety and go/no-go; (3) randomized sessions. Only phase 3 enters the
confirmatory analysis.

**Sample size.** Target 32 valid randomized nights (8 blocks), up to 48 sessions.

**Justification.** Night-to-night SD of P1 estimated on Sleep-EDF (10 people x 2 consecutive
nights, Fpz-Cz, `slowphase` events without sound): 0.038 log10 units. With 32 nights, power
(two-sided alpha 0.05) is 0.84 for a +10% effect, 1.00 for +20%, 0.33 for +5%. A Monte Carlo
check of the actual block randomization test agrees with the t approximation (0.54 vs 0.52 at
16 nights, +10%). Whole-night outcomes are underpowered: with the participant's pre-trial Whoop night-to-night SD of deep sleep [SD, from `python -m trial.power --vault`], only an effect of roughly half an hour or more is detectable in 32 nights. Full table:
`results/trial_power.md`. Muse dry-electrode noise is likely higher than Sleep-EDF; the SD is
re-estimated on A01-A03 and, if 48 sessions would give under 80% power for +10%, the target is
amended and re-registered before session 1.

**Stopping rule.** Stop at the end of the block in which the 32nd valid night occurs, or at
48 sessions, or on 2027-03-31, whichever is first. No efficacy interim analysis. Safety and
feasibility rules use blinded counts only:
- Pause 7 days and lower volume 5 dB (logged as a deviation) if "a sound woke me" is reported
  on 3 sessions in total, or headache/ear discomfort on 2 mornings.
- Pause and fix hardware if 4 of the first 8 randomized sessions are invalid.
- Stop for good on any symptom that persists into the day for 2+ days.

## 4. Variables

**Manipulated.** Arm (STIM/SHAM) per session.

**Validity of a night (decided blind, before unblinding).** At least 1.0 h of clean NREM-gate
time and at least 100 clean events. Clean = no |0.3-30 Hz| sample above 500 uV in -1..+3 s
around the event (events) or in the 30 s epoch (gate time).

**Primary outcome, P1.** log10 of mean 0.5-4 Hz power (zero-phase 2nd-order Butterworth) in
0.5-2.0 s after each clean first-click play time, minus log10 of mean 0.5-4 Hz power over the
night's clean gate-on 30 s epochs. Channel: the channel `slowphase` targets, fixed on A-nights
[channel]. 100 Hz. Code: `trial/outcomes.py:night`.

**Secondary outcomes.**
- Absolute post-event slow-wave power (log10 uV^2).
- S1: whole-night NREM-gate slow-wave activity (log10 uV^2).
- S2: slow waves per gate-on hour (0.5-2 Hz half-waves of 0.25-1.0 s with trough at or below
  the threshold fixed on A01-A03 as the 20th percentile of their troughs).
- Whoop deep sleep (h) and sleep efficiency (%), night ending on the wake date.
- Morning sleep quality (0-10) and Karolinska sleepiness (1-9).

**Manipulation check.** Percent of events whose offline 0.5-2 Hz Hilbert phase at play time
is within +-45 deg of the up-state (Sleep-EDF reference: 75-85% per night, this pipeline).

**Blinding.** Nightly guess (stim/sham/don't know) and confidence (50-100).

**Covariates recorded, not adjusted in the primary model.** Alcohol, late caffeine, lights-out
time (Whoop), looked-at-data-first flag.

## 5. Analysis plan

**Primary test.** Mean(P1 | STIM) - mean(P1 | SHAM) over valid nights. Two-sided p from a
randomization test that re-draws the permuted-block allocation 20,000 times (the actual design;
invalid nights keep their place in the block). Alpha 0.05. Report the difference, its ratio
form (10^diff - 1), Hedges g and a Welch 95% CI.

**Secondary.** Same test for each secondary; Holm correction across secondaries. Report all.

**Blinding.** Bang blinding index per arm, with don't-know counted. If STIM BI > 0.2, report
the primary result also restricted to nights guessed "sham" or "dk" (exploratory).

**Exploratory (labelled as such).**
- Expectation vs sound: outcomes by guessed arm crossed with true arm (2 x 2). Tests whether
  belief tracks Whoop deep sleep or morning ratings independently of the sound.
- Evoked waveform, STIM vs SHAM, -1 to +3 s.
- Dose: P1 vs number of clicks within STIM nights.

**Missing data.** Invalid or unrecorded nights are excluded from EEG outcomes; Whoop and
morning ratings for those sessions are still analyzed if present. No imputation.

**Deviations.** Logged with date in `~/sleep-trial/deviations.md` and reported.

## 6. Ethics, privacy, devices

- **IRB.** Federal rules treat a researcher who experiments on themselves as a human subject
  when the work is research (Johns Hopkins IRB guidance says self-experimentation needs IRB
  approval before enrollment). UM HSRO offers a "Not Human Subjects
  Research Self Certification Tool"; for anything to be published it asks you to email the
  report and protocol to HSROletterrequest@miami.edu for a written opinion, and states that
  publications must not claim IRB approval on the basis of the tool alone. Plan: request a
  written HSRO determination before randomized session 1. Personal use without publication
  needs nothing, but determinations cannot be obtained after the fact. [Result: ...]
- **Privacy.** Raw EEG, morning logs and Whoop data stay on the participant's laptop; only
  hashes, aggregated results and code are public.
- **Device.** Consumer headband and off-the-shelf audio at a quiet level; no electrical
  stimulation.

## 7. Other

Analysis code is frozen at commit [hash] of github.com/ArtiomPeshkur/sleep-rig at registration.
