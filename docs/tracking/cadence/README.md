# Does an earlier sighting catch a burn sooner?

**Timing helped. Switching telescopes did not show a clear benefit.** Moving the same optical telescope from about 200 seconds into a simulated pass to second 90 saved **2.01 s** and **1.67 s** across two independent tests at a common alarm threshold. Switching telescopes while holding the appointment at second 90 changed mean delay by **−0.02 s** and **+0.17 s**; both intervals included zero.

Neither the fixed schedules nor the learned schedulers earned a change to the ordinary late appointment under the [frozen decision rule](protocol.md). A [second experiment](responsive.md) then tested whether the tracker could request radar when the readings gave a reason, using two further untouched draws.

[Explore one paired pass](demo.html) · [Download the figure](figures/observation-cadence.pdf) · [Held-out results](reference/results.json) · [Selection and alarm thresholds](reference/lock.json)

[![Timing, false alarms and one-orbit forecast error on two independent draws](figures/observation-cadence.png)](figures/observation-cadence.svg)

## Same orbit, six possible observations

The [blind tracker](../blind/README.md) takes 17 scheduled measurements. Each policy gets exactly one more. At the decision point, the last optical station defines “repeat”; the other site defines “second telescope.” These are public identities, unrelated to which telescope the simulator has biased. We replay both telescopes and radar at 90 s and at the ordinary late appointment (198–202 s). The ordinary policy rotates its late instrument by parent orbit.

Each test draw contains 512 distinct orbits, each simulated as a clean pass, an isolated faulty exposure, a burn and a drifting telescope. The branches share the routine readings, measurement noise and truth within each world. The new measurement of a drifting telescope uses the same latent pointing-error path as the original readings. The isolated fault stays on its original exposure. All models forecast from the same 204 s cutoff to one nominal revolution later.

| Policy | Mean capped delay, s (draw 1 / 2) | False alarms per 1,536 nonburn passes | Position RMSE, km |
| --- | ---: | ---: | ---: |
| Ordinary late appointment | 51.07 / 50.44 | 8 / 18 | 4.61 / 5.02 |
| Second telescope at 90 s | 47.88 / 47.69 | 13 / 23 | 4.80 / 5.31 |
| Radar at 90 s (validation choice) | 48.80 / 48.27 | 9 / 18 | 4.77 / 5.09 |
| GRU scheduler | 49.67 / 49.66 | 7 / 16 | 4.77 / 5.16 |
| Transformer scheduler | 47.39 / 47.54 | 13 / 24 | 4.76 / 5.25 |

Delay is time from the actual burn to the first alarm, averaged over **all** burns. Missed burns, first alarms before onset and delays beyond 120 s count as 120 s. Each policy had its own threshold calibrated against a 1% nonburn false-alarm budget. Actual false counts on new data can differ even when calibration budgets match.

The direct second-telescope intervention saved **3.19 s** (paired 95% interval 2.64–3.78) and **2.75 s** (2.19–3.38), at the cost of five extra false alarms on *each* draw. In the first sample seven new false alarms appeared and two disappeared; in the second it was eight and three. Keeping both policies at ordinary's calibrated threshold instead gave **1.88 s** and **1.85 s**. The remainder, **1.31 s** and **0.89 s**, came from the different alarm cutoff, which can change a call even before the additional sighting arrives.

The pure timing and site contrasts at the top of this page use a third comparison: the **same historical threshold** and the **same instrument** across early and late arms, then different sites at exactly the same time. The timing intervals were 1.48–2.56 s and 1.14–2.17 s. This isolates a schedule change under the simulated instrument/noise laws.

## What the networks learned to do

A small [KVAE-style GRU and causal Transformer](../../../src/lsq_iod/tracking/cadence_policy.py) each scored four feasible actions: wait, observe early with the last telescope, use the second one, or buy radar. Before the decision they saw only acquired measurements, the filter's prediction errors and cause probabilities, and public precision and geometry for the offers. Simulated alternatives supplied counterfactual training targets; their observed values never entered a policy at inference. The filter that inferred the orbit and called the burn was identical for all schedules.

Each architecture trained for 24 epochs on the same 512 orbit groups with three matched seeds; action scores were averaged across its three checkpoints. Calibration used 256 separate groups. On 128 validation groups the Transformer was fastest but raised the false-alarm count. Early radar was fastest among the candidates satisfying the alarm and forecast limits. Its settings and all six [model checkpoints](reference/policy-models.json) were committed before either test.

On test, early radar saved **2.27 s** and **2.17 s**, below the 3 s adoption threshold on both. The Transformer saved **3.68 s** and **2.91 s** but added five and six false alarms. The GRU saved **1.40 s** and **0.79 s**, with one and two fewer false alarms. These are different operating tradeoffs. The [64-orbit stress replay](reference/stress.json) removes routine radar while keeping a single paid range feasible; the early radar choice then cut position RMSE from 8.43 to 7.27 km on those development orbits.

## Reproduce the comparison

```sh
python -m pip install -e '.[tracking]'
orbit-tracker cadence --models docs/tracking/cadence/reference --output tracking-runs/cadence-replay
```

Omit `--models` to train both architectures and repeat selection, calibration and testing. Use an empty output directory. The command writes raw compressed per-orbit trajectories, decision inputs, policy actions, both factorial comparisons, stress scores and an offline demo. To use a scheduler on a stream, pass `CadenceScheduler(reference).choose(nominal_state, acquired_prefix, early_looks, late_looks, ordinary_index)` the public offers in physical station order (telescope 0, telescope 1, radar). It returns one `Look` to buy. The default ordinary policy requires no PyTorch; request `policy="gru"` or `policy="transformer"` to try the frozen neural alternatives.

All efficacy numbers here use synthetic, bound two-body orbits under the stated instrument availability and onset-window assumptions. The published optical and radar passes lack burn labels and alternative acquisitions, so they cannot validate alarm timing or a scheduling benefit.
