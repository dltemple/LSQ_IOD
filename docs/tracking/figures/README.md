# Orbit tracking figures

[Download all three figures as a vector PDF](orbit-tracker-figures.pdf). The PNGs are 1600 × 900; the SVGs have editable text. The figures use the synthetic benchmark, not satellite observations with a known truth orbit.

### One observation, four trackers

![Primary forecast RMSE for fixed versus adaptive scheduling and paired confidence intervals for the Bayesian bank](forecast.png)

[PNG](forecast.png) · [SVG](forecast.svg). Each method's fixed choice was selected on validation. The primary and confirmation samples each contain three scenarios per orbit; the intervals resample whole orbits.

### Which readings indicate a maneuver?

![Primary ROC curves and primary and confirmation AUCs for distinguishing a maneuver from a sensor fault](discrimination.png)

[PNG](discrimination.png) · [SVG](discrimination.svg). Each curve uses every simulated fault and maneuver, ranking by the conditional probability of a maneuver under the method's chosen look. The confirmation scores use a separate set of orbits. The single robust filter does not output cause probabilities.

### How much uncertainty is enough?

![Coverage of maneuver positions versus size of the Bayesian bank's uncertainty regions](calibration.png)

[PNG](calibration.png) · [SVG](calibration.svg). The horizontal axis uses the median size of the region across all causes; the vertical axis is coverage within the maneuver subset. All calibration multipliers were fitted on separate calibration orbits.

### Regenerate

From the repository root, produce the two per-episode files with the saved checkpoints. The renderer checks that each ROC area agrees with the committed [primary](../reference/metrics.json) and [confirmation](../reference/confirmation.json) scores.

```sh
orbit-tracker score --models docs/tracking/reference --output tracking-runs/primary --seed 71 --test-orbits 256
orbit-tracker score --models docs/tracking/reference --output tracking-runs/confirmation --seed 91771 --test-orbits 256
uv run --no-project --with matplotlib==3.11.2 python docs/tracking/figures/render.py tracking-runs/primary/episodes.jsonl tracking-runs/confirmation/episodes.jsonl
```
