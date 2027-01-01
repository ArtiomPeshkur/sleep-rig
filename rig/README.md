# rig: live closed-loop clicks from a Muse S Athena

```
Athena (BLE) ──BrainFlow──┐
OpenMuse ──LSL────────────┼─> derivation ─> resample 256→100 Hz ─> sleep gate ─> slowphase.PhaseTargeter ─> scheduler ─> wired audio
recorded night / Sleep-EDF┘   (Fpz−mastoid)   (causal, ~5 ms)        (causal)      (Kalman, unchanged)       (perf_counter)   (sounddevice)
```

`slowphase` is used through its public API only (`PhaseTargeter.push`). Nothing in `slowphase/`
is changed here.

**Status: record-only on a real Athena works (artiom's laptop, Windows 11, Python 3.14,
first nights 2026-12-09 and 12-14).** No audio test, tap test, sham or stim night has been run.
It also runs end to end on replayed Sleep-EDF nights and BrainFlow's synthetic board. The list
of what is and is not verified is at the bottom.

## Before the band: lessons from the first nights

- **Peel the clear protective film off the sensors.** With it on, every channel sits at the
  ±725 µV rail with 60 Hz mains hum: it looks exactly like a decoding bug, and isn't.
- Charge the band fully. A blinking red pod is a low battery: it still connects over Bluetooth
  but sends no data.
- Close the Muse app (it holds the band's single connection). Don't wear the band on its
  charging cable: it couples mains hum into every channel.
- Pass the MAC (`--mac`) as printed by a BLE scan; it is lowercased for BrainFlow, which
  never matched the uppercase form on Windows.
- Good contact looks like: nothing at ±725, AF7/AF8 around 10 µV and TP9/TP10 around 20 µV
  (0.5-40 Hz SD, awake, still), blinks as large AF deflections.
- If the band goes silent mid-night (low battery, Bluetooth drop), `live` reconnects after
  20 s with no samples and keeps writing the same files; the count is `reconnects` in the
  summary. The first night lost all but 11 minutes to a silent stall before this existed.

## Install (Windows)

```
git clone https://github.com/ArtiomPeshkur/sleep-rig && cd sleep-rig
pip install -e ".[live,test]"          # numpy, scipy, brainflow>=5.24, sounddevice, pytest
pytest tests/test_rig.py               # no hardware needed
```

Optional LSL route: `pip install -e ".[lsl]"` and OpenMuse from GitHub
(`pip install https://github.com/DominiqueMakowski/OpenMuse/zipball/main`). Do **not**
`pip install openmuse`: that PyPI name is an unrelated AI-agent package (checked: openmuse 0.6.0,
"Open-source version of Meta's Muse").

## One-click night (record only)

Double-click `start-night.cmd` in the repo folder (or run `python -m rig night`). It never plays
a sound and never decides anything; it runs `rig live --mode record` in the background and:

1. searches until the band is found (up to 15 min), on preset p21 (EEG only, longest battery);
2. asks for 10 hard blinks and shows **CLEAN** or **NOT CLEAN**, naming the bad sensor;
3. asks Windows not to idle-sleep while it runs (no power setting is changed; a closed lid still
   sleeps the laptop if Windows is set that way) and warns if the charger is out;
4. restarts the recorder if it dies, into a new file (`..._2`);
5. records until Ctrl+C in the window, or 12 h, then prints hours, dropouts and % at the limit.

CLEAN = in the last 20 s, all 4 channels under 1% at ±725 µV, neither flat nor noisy, and at
least 6 blinks (AF7/AF8 up, TP9 and TP10 both down more than 25 µV).

| checked | how |
|---|---|
| CLEAN appears on real blinks | two real nights (12-24, 12-25), replayed offline; thresholds were set on these same nights |
| no false CLEAN | 0 of 322 windows of the first night, lying awake and asleep |
| start, second copy refused, killed recorder restarts, Ctrl+C | end to end on BrainFlow's synthetic board, Windows 11 |
| the whole thing on a real Athena | **not yet run** |
| keep-awake through a full night | **not yet run** (the request is accepted by Windows) |

## Morning report

`python -m rig morning [runs/<name>]` (default: newest recording) reads the night, restarts
(`_2`, `_3`) included, and prints hours of samples, dropouts, reconnects, % at the ±725 limit and
% usable 30 s epochs per channel, then hour by hour, and a CLEAN / NOT CLEAN verdict (≥ 4 h and
≥ 80% of epochs usable on TP9+TP10). It saves `<name>_morning.txt`. If YASA is installed it adds
a sleep-stage **guess** on Fpz−M (YASA was trained on C4−M1) and `<name>_hypnogram.csv`.
Checked on the 12-25 night: 7.99 h, 66.9% usable, hours 7-8 at 0% (band off or railing).

## Why BrainFlow first

BrainFlow 5.24 ships `BoardIds.MUSE_S_ATHENA_BOARD` (id 67). From the wheel itself: 256 Hz EEG,
channels TP9, AF7, AF8, TP10, IMU at 52 Hz, optics at 64 Hz. Its docs list Windows 10 build
19041+ as supported, default command `p1041` with `low_latency=true` (sends Muse's `L1`).
It talks BLE natively in the same process, so there is no LSL hop. OpenMuse is the fallback
(its README says it decodes Athena and streams over LSL; its own roadmap still lists
"validate timestamping accuracy" as not done).

## First night with the band: order of operations

1. **Audio latency**: earbud pressed against the laptop mic (or a headphone→mic cable), then
   `python -m rig audio-test`. Gives round-trip latency and a `--audio-extra` correction.
2. **Radio latency**: wear the band, `python -m rig tap-test`, tap the TP9 electrode (behind the
   left ear) with a fingernail ~20 times, 2 s apart, near the mic. Gives `--dmin`.
3. **A record-only night** (no sound) to see whether slow waves are visible on the derivation:
   `python -m rig live --mode record`. The summary prints samples per read and read
   intervals (reads every ~4 ms, so bursts = BLE packets): **the single most important unknown** (see the replay table below).
4. Then sham/stim nights via the blinded-trial wrapper (separate thread), e.g.
   `python -m rig live --mode sham --dmin <d> --audio-extra <e>`.

Every live run writes `runs/<time>.bin/.json` (all channels + host arrival time per packet,
append-only, survives a crash), `_clicks.csv`, `_gate.csv`, `_summary.json`. A recorded night
can be re-run offline with its real packet timing: `--source recording --recording runs/<stem>`.

Defaults: click = 50 ms pink noise, 5 ms ramps, −30 dBFS (anything above −10 dBFS is refused);
dB SPL at the ear is not measured by anything here. Single click per armed wave;
`--second-click 1.075` gives Ngo-style pairs.

## Derivation: Fpz minus mastoid

Each Muse channel is referenced to Fpz. Fpz−mastoid, the classic CLAS montage, is therefore
`-(TP9 + TP10) / 2` (`--deriv fpz-m`, default). AF7/AF8 minus Fpz (`af-mean`) is a short
bipolar pair over the same frontal field, so I expect it to cancel most of the slow wave. Both
are reasoning, not measurement: the record-only night decides it, and if TP9/TP10 lose contact
when lying on one side, `fpz-tp9` / `fpz-tp10` are there.

## Replay results (2 nights, before hardware)

`python -m rig replay SC4001E --budget 0.055 0.1`: Sleep-EDF Fpz-Cz, cropped to sleep ±30 min,
upsampled to 256 Hz, cut into BLE packets with simulated delay (15 ms + exponential 10 ms mean),
20 ms audio latency, expert hypnogram as the gate. Score = true phase (benchmark truth) when the
sound plays, % within ±45° of the up-state.

| path | SC4001E | SC4002E |
|---|---|---|
| benchmark path (100 Hz, ideal fixed 55 ms) | 78.6 | 78.6 |
| live path, 1-sample packets, no delay, 100 ms budget | 69.9 | |
| benchmark path, ideal fixed 100 ms | 69.0 | |
| **live, 12-sample packets, 55 ms budget, late clicks play ASAP** | **76.1** | **75.9** |
| live, 12-sample packets, 100 ms budget (6-7% late) | 69.9 | 68.7 |
| live, 6-sample packets, 55 ms budget | 77.0 | 76.0 |

What this says (2 nights, one young subject; directions, not final numbers):

- The resampler and scheduler cost nothing measurable: the live path at an ideal 100 ms equals
  the benchmark path at 100 ms (69.9 vs 69.0).
- **Latency is what costs.** Kalman hit rate falls ~0.4 points per ms past 55 ms (78.6 → 74.7 →
  69.0 → 54.7 at 55/80/100/150 ms, SC4001E). So the design choice I started with, padding the
  budget until no click is late, is wrong: it lost ~6-7 points vs keeping the budget at 55 ms
  and letting slow packets play late. Default budget is 55 ms.
- **Packet size matters**: with 12-sample packets the real sample→sound latency was 66-70 ms
  median (95th pct ~96 ms); 6-sample packets brought it to ~57 ms and +1 point. Athena's packet
  size is unknown until step 3 above.
- Possible gain for slowphase (not done here, it owns that code): when a packet arrives late, the
  crossing was found on an old sample. Re-rotating the Kalman state by the *actual* remaining time
  (a `phase_at_play(latency)` argument) instead of a fixed budget would remove most of the late
  penalty. Worth a benchmark entry.

### Crude sleep gate

There is no causal sleep stager yet. `HeuristicGate` (slow-band RMS ≥ 1.6× the first 15 min,
16-30 Hz RMS ≤ baseline, no ±400 µV artifact in 2 s) is a placeholder; replay numbers are below.

| night (55 ms, 12-sample packets) | gate | clicks | % within ±45° | on-target clicks / h N2+N3 | % of clicks in N2/N3 |
|---|---|---|---|---|---|
| SC4001E | expert hypnogram | 527 | 76.1 | 102 | 100 |
| SC4001E | heuristic | 200 | 81.0 | 41 | 100 |
| SC4002E | expert hypnogram | 725 | 75.9 | ~99 | 100 |
| SC4002E | heuristic | 418 | 77.8 | 58 | 98.8 |

It is conservative: almost no clicks outside N2/N3 (the failure that would wake someone), but
it reaches only 40-60% of the on-target clicks the expert gate allows. On Fpz-Cz from 2 nights;
thresholds are untuned and will need re-checking on Athena data. A real causal stager is the
obvious next piece.

## Verified vs not

| claim | status |
|---|---|
| BrainFlow 5.24 has an Athena board, 256 Hz, TP9/AF7/AF8/TP10 | checked in the wheel |
| Athena connects from artiom's laptop (Windows 11, BrainFlow 5.24, Python 3.14) | **yes**, 12-09 and 12-14 (MAC must be lowercase; now automatic) |
| Athena packet size | reads of 2/4/6/8 samples most often (1-min test, 12-09), read interval p50 14 ms, p99 46 ms, effective 259 Hz; BLE packet size itself not isolated |
| µV scaling | plausible (awake SD 10-20 µV, rail at ±725); **not checked** against a reference amplifier |
| Dropouts over a full night | **unverified**; 12-09 stalled silently after 11 min (reconnect added since) |
| OpenMuse LSL stream works on Windows, its units | streams (12-09); units differ from BrainFlow (0..1450 vs ±725, an offset), not checked further |
| Full path runs, files written | record mode on a real Athena; sham/stim only on synthetic board (Linux) + replay |
| Resampler/scheduler add no phase error | replay, 2 nights |
| Clock tracks 50 ppm drift with jittered packets to <3 ms | unit test, simulated |
| `SoundDevicePlayer` timing (PortAudio DAC time on WASAPI/MME) | **unverified**, never run with a sound card |
| audio-test / tap-test produce sane numbers | **unverified**, never run |
| Fpz−mastoid shows slow waves on a worn Athena | **unverified**, reasoning only |
| Heuristic gate on Athena data | **unverified**; replay on Fpz-Cz only |
| 15 ms radio delay, 20 ms audio, 12-sample packets in replay | assumptions, not measurements |

Not a medical device. No claim that stimulation improves sleep.
