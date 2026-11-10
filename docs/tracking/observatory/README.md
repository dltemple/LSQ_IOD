# What predicts an orbit after observations stop?

A gravity model selected on one day of Sentinel-3A data predicted the spacecraft's position one revolution later with **1.19 m RMS error in February, 1.08 m in May and 1.18 m in August 2017**. An independent set of ground laser measurements put its range error below one metre on all three arcs. These are retrospective forecasts for one civilian spacecraft; August uses a different GNSS processing series.

[Compare all three arcs](figures/sentinel-replication.png) · [Read the historical study](sentinel/README.md) · [Browse all figures and vector downloads](figures/README.md)

| Experiment | What changed | What the tests support |
| --- | --- | --- |
| [Historical spacecraft forecasts](sentinel/README.md) | Fit the same earlier hour with either 10×10 or 36×36 Earth gravity. Freeze the model and a 1.80 m error radius on February 1. | The higher-resolution field reduced one-orbit position error from about 30 m to 1.1–1.2 m. The radius contained 43/47, 65/70 and 62/70 positions. |
| [Learning an unobserved force](dynamics/README.md) | A KVAE-style GRU or a linear model learns twelve future drag values from two observed revolutions. Both start at the same noisy position and velocity. | On two sets of 384 simulated orbits, the GRU reached 36.8–37.4 m and the linear model 37.5–38.1 m. Neither paired comparison distinguished them. Keep the linear model as the default. |
| [Uncertainty during a disturbance](dynamics/disturbance.md) | Allow the uncertainty region to stretch in the directions affected by an unseen change in drag. Keep the point forecast fixed. | The directional GRU region covered 368/384 and 359/384 disturbed futures. Its volume-equivalent radius was 20.3% smaller than uniform inflation, although its longest axis grew. |
| [One shared observation](fleet/README.md) | Four simulated satellites share one range measurement. Rotate the choice, estimate its information value, or let a GRU choose. | The information rule saved 1.48 and 1.46 s per simulated maneuver against rotation. It missed the prespecified 3 s threshold; the GRU did not reliably improve on it. [Try the recorded scene.](fleet/demo.html) |

The cleanest next learning experiment is to predict the *remaining error of the 36×36 model* from real, independent navigation histories. The current simulator-trained GRU made the matched, gravity-only forecast worse on Sentinel-3A. Keep these dates as reported evidence; reserve new dates and another spacecraft before developing a real-data model. A useful model must beat the physical forecast while preserving uncertainty coverage and agreement with independent laser ranges.
