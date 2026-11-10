# Four satellites, one radar slot

**Keep round robin as the default.** A Bayesian policy that bought the most informative range reduced mean burn-detection delay by **1.48 s** and **1.46 s** on two independent draws. Both intervals excluded zero. It did not reach the prespecified 3 s margin, and added one false alarm on the second draw. A GRU trained to predict the benefit of range did not reliably beat the Bayesian policy.

[View the chart](../figures/fleet-allocation.png) · [Spend the radar slot in the interactive replay](demo.html) · [Protocol](protocol.md) · [Frozen models, thresholds and validation scores](reference/lock.json) · [All test and stress results](reference/results.json)

## What one slot buys

All four satellites in a scene cross the same ground network at the same absolute epoch. Each target gets 17 routine optical readings, staggered so no telescope is asked to take two at once. At second 90 the single radar can see all four above a 5° elevation mask but measures only one. A clean pass, one bad optical exposure, an impulse, or a drifting pointing residual on a particular track are equally likely and independent across satellites. Some scenes consequently have no burn and others several. This benchmark models target-local optical errors, not a station-wide failure or real slew and integration constraints.

The same blind Bayesian filter processes every track, including the three without range. One orbit after a common 204 s cutoff, we score each track's position. For burns we also score elapsed time from onset to the first alarm. An early alarm, a miss or a delay longer than 120 s costs 120 s. Each policy's threshold was set on separate calibration scenes against the same 1% nonburn-track false-alarm budget.

| Policy | Mean capped delay, seconds (draw 1 / draw 2) | False alarms (1,514 / 1,559 nonburn tracks) | All-track 3D position RMSE, km |
| --- | ---: | ---: | ---: |
| Round robin | 52.05 / 53.43 | 6 / 4 | 9.30 / 9.25 |
| Highest burn probability | 50.71 / 51.62 | 6 / 7 | 9.19 / 9.14 |
| Greatest expected information | 50.57 / 51.97 | 4 / 5 | 9.03 / 9.05 |
| Greatest immediate correct-alarm opportunity | 50.74 / 51.76 | 4 / 5 | 8.97 / 9.12 |
| Shared GRU | 51.04 / 51.71 | 5 / 5 | 9.03 / 9.19 |

Each draw contained 512 scenes, 2,048 tracks and exactly 512 acquired ranges. There were **534 and 489 burns** across all tracks. The first draw had 160 scenes with no burn and 152 with multiple burns; the second had 171 and 124. The time saved by information-based allocation versus rotation had paired 95% intervals **0.75–2.25 s** and **0.73–2.25 s**. Resampling entire four-track scenes preserves the shared budget and their varying numbers of burns.

At the *same* historical alarm threshold, the two methods can differ only because of who got the range. Information-based allocation saved **1.62 s** and **1.34 s**, with one fewer false alarm than rotation on each draw. The mechanism is visible in the traces: the highest-probability rule spent 145 and 124 of its 512 slots on tracks already alarmed at that threshold; the information rule spent **4 and 7**. Its predicted range distributions quantify how much the reading might change the burn inference, without access to the measured range.

## Did learning help?

A single GRU scores every track from its observed optical history and the proposed range geometry and precision. Training labels are paired differences in cost with and without range, available only in the simulator. No satellite index, cause, future residual or true onset enters a decision. Three seeds trained for 24 epochs each on 512 scenes; their predictions were averaged. Calibration used 256 other scenes. Among classical methods meeting the round-robin false-alarm and forecast guards on 128 validation scenes, expected information had the lowest capped delay. The choice, thresholds and checkpoints were frozen before either test.

The GRU saved **1.02 and 1.72 s** versus rotation. Compared with the frozen information rule, its savings were **−0.46 s** (−1.02 to +0.10) and **+0.26 s** (−0.40 to +0.88). A development-only diagnostic given all counterfactual outcomes saved 3.28 s per burn versus rotation on validation at the common threshold, but increased position RMSE by 11.5%. It demonstrates a tradeoff in these scenes; it is not a deployable policy.

In a separate 256-scene stress draw with 5% rather than 25% burn prevalence, 50 of 1,024 tracks actually burned. The filter and thresholds stayed frozen. Information-based allocation saved 1.74 s versus rotation (0.00–4.76), at two false alarms for each. Fifty burns give a much less precise comparison than the main draws. Neither experiment establishes performance on real satellites.

## Replay or select a track

```sh
python -m pip install -e '.[tracking]'
orbit-tracker fleet --models docs/tracking/observatory/fleet/reference --output tracking-runs/fleet
```

Omit `--models` to repeat training, calibration, validation and testing. Use an empty output directory. Saved JSONL files include all matched track paths, the one acquisition selected by each policy and actual scene composition. The NPZ files contain the public decision inputs used to independently replay all learned choices.

```python
from lsq_iod.tracking.fleet import FleetAllocator, simulate_fleet

scene = next(simulate_fleet("train", 1, 54))
allocator = FleetAllocator(policy="information")
index = allocator.choose(scene.public_tracks(), turn=scene.turn)
acquired = scene.radar[index]
```

An experimental learned allocator is available with `FleetAllocator("docs/tracking/observatory/fleet/reference", policy="gru")`. Omitting the policy loads the recorded default. A real observer would supply four public `TrackView` objects and receive one index; the simulator's unused counterfactual readings are for scoring only.
