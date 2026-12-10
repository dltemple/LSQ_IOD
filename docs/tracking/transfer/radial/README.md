# Learning just the radial part of the orbit

The frozen linear correction reduced radial RMSE **63.8% on Sentinel-3A and 62.8% on Sentinel-3B** across the first three days of February, June and October 2020. Both the linear and recurrent models passed every registered safeguard. Ridge regression had lower radial error on each spacecraft, so it is the recommended method for this historical task.

[See the altitude result](../atlas/radial-altitude.png) · [Vector figure](../atlas/radial-altitude.svg) · [Print-quality PDF](../atlas/radial-altitude.pdf)

The [2019 experiment](../README.md) suggested the idea. Its dates were not used to validate it. We [registered six new spacecraft-months](../radial-protocol.md), reused the original 2019 weights, projected corrections onto the modeled radial axis and set separate 90% radial intervals and 3D spheres on August 2019 3A alone. The [sealed settings](reference/radial-lock.json) include the source fingerprints. No forecast changed the along-track or cross-track coordinate. The same radial correction was applied along the predicted trajectory when evaluating lasers.

Radial means along the vector from Earth's centre to the modeled spacecraft. The centimetre scores compare that component against later GNSS-derived positions. They are not direct measurements of altitude above the local sea surface.

| 2020 method | Radial RMSE, 3A / 3B | 3D RMSE, 3A / 3B | Independent laser RMS, 3A / 3B | Inside radial interval, 3A / 3B | Radial half-width |
| --- | ---: | ---: | ---: | ---: | ---: |
| Physical gravity | 33.4 / 35.7 cm | 1.126 / 1.207 m | 0.776 / 0.825 m | 169/209 · 155/207 | 44.4 cm |
| Physics + radial ridge | **12.1 / 13.3 cm** | **1.083 / 1.161 m** | **0.783 / 0.818 m** | **201/209 · 196/207** | **25.2 cm** |
| Physics + radial GRU | 14.0 / 14.6 cm | 1.085 / 1.163 m | 0.783 / 0.821 m | 193/209 · 187/207 | 23.8 cm |

The ridge model lowered radial error in every test block. Its paired 95% intervals for the radial reduction were **59.8–67.8% on 3A** and **58.2–67.1% on 3B**, resampling whole UTC target days. Each spacecraft supplies only nine dates from three short arcs. Its 1.914 m 3D radius covered 196/209 and 191/207 targets. The 3D gain is much smaller than the radial gain because most remaining error lies along the orbit.

The laser results use **1,390** independent ground measurements on 3A and **1,140** on 3B. They guard against degrading an independently observed range; they do not independently measure the entire radial component. For 3A laser RMS increased by 0.007 m and for 3B it fell by 0.007 m. The [per-block results](reference/results.json) retain all checks and [individual records](reference/records.json). Four February one-orbit endpoints lacked sufficient GNSS support (one on 3A, three on 3B). Their available laser predictions remained eligible. Early laser readings without a full prefix and sufficient lead are counted separately. The [source audit](../data/README.md) explains the effects of archive gaps and anomalous station/date residuals.

Copernicus uses satellite altimetry to measure [ocean surface topography](https://sentiwiki.copernicus.eu/web/s3-altimetry-instruments). A more accurate radial orbit could matter when converting altimeter range to surface height. This experiment withheld spacecraft navigation fixes, not ocean observations, and did not use measured altimeter range, tide corrections or ocean crossovers. [A proposed crossover experiment](../ideas.md) specifies how to test that application.
