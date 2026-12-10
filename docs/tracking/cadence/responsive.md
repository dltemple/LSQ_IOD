# Should an unusual reading trigger a radar request?

**The readings carried useful timing information. Neither test established an advantage over fixed radar at second 90.** At one common alarm threshold, triggering on the readings saved **1.48 s** and **1.30 s** relative to a clock that sampled similar appointment times without seeing the readings. Neither draw had a net increase in false alarms in that comparison. Against fixed radar at second 90, the measured changes were **0.61 s faster** and **0.10 s slower**, with both paired intervals crossing zero.

[![Timing gains and false-alarm changes in two held-out radar tests](figures/responsive-radar.png)](figures/responsive-radar.pdf)

[Frozen follow-up protocol](responsive-protocol.md) · [Calibrated rule and clock distribution](radar-reference/radar-lock.json) · [All comparisons](radar-reference/radar-results.json) · [Earlier fixed-appointment study](README.md)

This study used two **new** samples, each with 512 burns and 1,536 matched nonburn passes. Every radar policy could buy one range reading. The evidence policy watched the free readings until the posterior odds that a burn had already happened reached **1.5 times the prior odds**. It then requested a measurement six seconds later. If no cue qualified, or the historical alarm had already fired, it used the late radar appointment. The rule saw no true onset, labels or unacquired readings.

The clock-only control sampled a slot from the evidence policy's *validation* distribution, including its late fallback, independently of the observed pass. It used the same appointment for all four worlds of a parent orbit. In contrast, the evidence rule bought an early range on 465 and 451 of the 512 burns, but on only 154 and 140 of the 512 clean passes. This is how a cue can be useful even when it does not beat a good fixed appointment.

| Policy | Capped mean delay, s (draw 1 / 2) | False alarms per 1,536 nonburn passes | Position RMSE, km |
| --- | ---: | ---: | ---: |
| Ordinary late appointment | 46.98 / 47.77 | 23 / 26 | 4.76 / 4.88 |
| Fixed radar at 90 s | 45.33 / 45.91 | 26 / 31 | 4.84 / 5.05 |
| Clock-matched radar | 47.52 / 48.12 | 14 / 21 | 4.67 / 4.81 |
| Evidence-triggered radar | 44.71 / 46.01 | 22 / 33 | 4.78 / 4.81 |

The table uses each policy's independently calibrated threshold. Against ordinary, the selected rule saved 2.27 s (95% paired interval 1.51–3.07) and 1.77 s (1.10–2.42). It did not meet the 3 s adoption threshold on either draw and added seven false alarms on the second. At the common historical threshold, its gains over the clock-only control were 1.48 s (0.94–2.04) and 1.30 s (0.57–2.02). Zero false alarms changed in the first comparison; two were gained and two lost in the second. **The ordinary schedule remains the default.**

Reproduce the locked experiment on local CPU from the repository root. This command does not need PyTorch:

```sh
python -m pip install -e .
orbit-tracker radar --settings docs/tracking/cadence/radar-reference --output tracking-runs/radar-replay
```

Omit `--settings` to repeat calibration and validation before testing. To exercise the experimental policy in another simulator, give `RadarRequest(nominal_state, odds_ratio=1.5)` from `lsq_iod.tracking.responsive` the routine sightings as they arrive. Its `observe` method returns a single requested acquisition time or `None`. No real station was tasked. The six-second response time, possible maneuver windows and noise laws are simulation assumptions; the two published measurement passes cannot test this scheduling claim.
