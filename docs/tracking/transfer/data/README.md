# The Sentinel-3A and 3B observation archives

The [initial 2019 calendar](../protocol.md) contains **103,618 real GNSS-derived positions and 4,414 independent laser normal points** from 319 sessions at 18 ground stations, across twelve spacecraft-months. The [2020 radial follow-up](../radial-protocol.md) adds six new spacecraft-months, with **51,051 positions and 2,596 laser normal points** from 201 sessions at 21 stations. One fixture contains the first three UTC days of one month for one spacecraft. Both studies use retrospective navigation solutions and measured ranges on two related civil spacecraft.

| Month (2019) | Role | 3A: positions / laser points | 3B: positions / laser points |
| --- | --- | ---: | ---: |
| January | Training | [8,634 / 265](s3a/2019-01-01.metadata.json) | |
| February | Training | [8,630 / 260](s3a/2019-02-01.metadata.json) | |
| March | Training | [8,638 / 227](s3a/2019-03-01.metadata.json) | |
| April | Training | [8,639 / 373](s3a/2019-04-01.metadata.json) | |
| May | Training | [8,636 / 494](s3a/2019-05-01.metadata.json) | |
| June | Training | [8,639 / 582](s3a/2019-06-01.metadata.json) | |
| July | Model selection | [8,640 / 691](s3a/2019-07-01.metadata.json) | |
| August | Uncertainty calibration | [8,632 / 439](s3a/2019-08-01.metadata.json) | |
| September | Test | [8,627 / 281](s3a/2019-09-01.metadata.json) | [8,627 / 231](s3b/2019-09-01.metadata.json) |
| November | Test | [8,638 / 288](s3a/2019-11-01.metadata.json) | [8,638 / 283](s3b/2019-11-01.metadata.json) |

| New test month (2020) | 3A: positions / laser points | 3B: positions / laser points |
| --- | ---: | ---: |
| February | [8,261 / 244](s3a/2020-02-01.metadata.json) | [8,250 / 252](s3b/2020-02-01.metadata.json) |
| June | [8,639 / 815](s3a/2020-06-01.metadata.json) | [8,640 / 575](s3b/2020-06-01.metadata.json) |
| October | [8,625 / 376](s3a/2020-10-01.metadata.json) | [8,636 / 334](s3b/2020-10-01.metadata.json) |

All six follow-up blocks were available. Their 1,531,320 native GNSS epochs were within 0.103 microseconds of a whole UTC second. On 3 February the archive is sparse for both vehicles: 2,501 out of 2,880 possible 30-second grid positions on A and 2,491 on B, with maximum internal gaps of 240 and 270 seconds over the respective blocks. No missing grid positions were filled. The [2020 input audit](intake-audit-2020.json) independently reproduced the coordinates and all laser timestamps before outcome scoring.

The table counts the observations in the files. A forecast also needs a complete earlier hour and a supported target. Warm-up and gaps can reduce its denominator. The laser ranges in the development files do not supply training targets or tune a station bias.

## Time, frames and independence

Both spacecraft use the same [TU Graz operational GNSS processing series](https://ftp.tugraz.at/pub/ITSG/satelliteOrbitProducts/operational/README.txt), specifically each spacecraft's **kinematicOrbit** files. The inputs are metre coordinates in a quasi-inertial celestial frame, at receiver-clock-corrected GPS epochs. The [processing paper](https://doi.org/10.1016/j.asr.2022.03.014) describes fitting onboard GNSS code and carrier observations; laser returns validate these solutions separately. The [author's dissertation, §5.2](https://repository.tugraz.at/publications/c23ww-bch83), identifies the kinematic spacecraft position as its mass center. Credit the Institute of Geodesy, Graz University of Technology. The provider's word *operational* names the processing series: these files do not establish what a live receiver knew at a forecast cutoff.

For both years, subtract 18 seconds from GPS to obtain UTC. Of 3,108,544 native positions in 2019, keep the measurements on the 30-second UTC grid; no missing observation is synthesized. Reading the timestamp text as exact decimals found no native sample more than 0.807 microseconds from a whole second. Each stored UTC MJD comes from the original epoch. With IAU 2006/2000A rotation and dated IERS Earth orientation, convert the original celestial positions to terrestrial coordinates for the common loader. A separately implemented inverse rotation recovered every retained source vector in both years to better than one micrometre. This numerical check verifies the representation, not the physical accuracy of the published orbit.

The [reference-frame notice](https://ftp.tugraz.at/pub/ITSG/satelliteOrbitProducts/operational/README_referenceFrames.txt) describes alignment of the GNSS ground network with ITRF2020/IGS20 and a space-fixed terrestrial-mass-center frame. That geocenter convention is separate from the spacecraft's own mass center. We retain the earlier benchmark's SLRF2014 ground stations and standard Earth orientation. Differences of geocenter realization, station loading, celestial-pole corrections and spacecraft attitude limit interpretation at centimetre scale.

## Laser measurements and spacecraft geometry

The EUROLAS Data Center archives the [3A](https://edc.dgfi.tum.de/pub/slr/data/npt_crd/sentinel3a/2019/) and [3B](https://edc.dgfi.tum.de/pub/slr/data/npt_crd/sentinel3b/2019/) station normal points. Please credit the [ILRS, contributing stations and data centers](https://doi.org/10.5067/SLR/SLR_DATA_MONTHLY_NPT_001). Select the spacecraft using the COSPAR identifier in each CRD target header: **1601101** for 3A, **1803901** for 3B, as listed in the [ILRS mission table](https://ilrs.gsfc.nasa.gov/missions/satellite_missions/current_missions/sn3b_general.html). Satellite IDs restrict acquisition and splitting; the learner does not receive them.

Sessions must start in the three-day window, using ground transmit epochs and two-way time of flight. Of 330 distinct normal-point session headers in 2019, the inherited quality-code-zero rule rejected eleven source-flagged sessions containing 88 returns before any residual was calculated. All 201 sessions passed this rule in 2020. All retained returns were inside their UTC blocks, with station delay already corrected. The observation is half the round-trip light distance. Use the dated [SLRF2014b position/velocity solution](https://ilrs.gsfc.nasa.gov/docs/2020/SLRF2014_POS+VEL_2030.0_200428.snx) for the station monument and the dated [XYZ eccentricity](https://ilrs.gsfc.nasa.gov/docs/2026/slrecc.260527.ILRS.xyz.snx) for the station-system optical reference point. Keep session weather, wavelength, correction flags, release and station occupation identifiers. A normal point aggregates returns; points within a session are correlated.

The two spacecraft do **not** share an identical reflector origin. In the [Copernicus spacecraft properties document](https://sentiwiki.copernicus.eu/__attachments/a_1ed4ca2feaa3d0002931ef21880c85c82e6ee9e465a77fe4cc3b3088bbf2c6c0/GMV-GMESPOD-TN-0027%20-%20Sentinel-3%20Properties%20for%20GPS%20POD%202022%20-%202.0.pdf?cb=692631c8526a7188f967a82368df6fb0), Table 3-8 places their mechanical origins at **(1.134030, 0.647905, 0.801180) m for A**, **(1.134030, 0.637905, 0.801180) m for B**. Subtract each satellite's own [dated mass history](https://sentiwiki.copernicus.eu/web/altimetry-processing) to get the body-frame lever arm. For B's September arc the center was (1.491, 0.213, 0.012) m; in November it was (1.492, 0.213, 0.012) m. Sections 2.1–2.2 give the common nominal geodetic yaw-steering convention: body X opposes the local ground track, body Z points toward the ellipsoid, and Y completes the right-handed frame. The optical operator uses that nominal attitude and the mechanical origin. Observed spacecraft quaternions and the angle-dependent corner-cube correction are not part of this replay.

## Verify the inputs

The NPZ files work offline. Each has a sibling `.sources.json` with the original URLs, sizes and SHA-256 digests and a `.metadata.json` with the fixture digest, counts by UTC day, gap size and dated body vectors. The [2019 archive audit](intake-audit.json) independently compared all selected navigation vectors, laser times of flight, station occupation identifiers and UTC epochs with the original text. The first six 3A files are training data, July selects among models and August calibrates uncertainty. Two-sided interpolation on the eight development arcs reproduced 3,331 laser readings at **0.118 m RMS**; [per-arc diagnostic](development-geometry.json). That interpolation uses later positions and measures common observation geometry, not forecast accuracy.

After the 2019 model was frozen, a [separate optical calculation](check_geometry.py) checked all **1,083** held-out laser returns against the full-rate original GNSS trajectories. It uses quintic interpolation, an independent ERFA frame rotation and separate numerical roots for both optical paths. Full-rate range RMS in September / November was **0.038 / 0.077 m for A** and **0.075 / 0.074 m for B**. The same calculation on the 30-second fixture gave **0.039 / 0.077 m for A** and **0.041 / 0.074 m for B**. Four September A returns failed the eight-fix, 30-second interpolation-support rule but had complete one-second support in the original data. In September B, six station 1873 returns straddled a 62-second native GNSS gap. The two spline fits differed inside it: the full-rate fit gave 0.393 m RMS on those six, versus 0.018 m on the 30-second grid; the other 225 gave 0.041 m on either grid. These numbers describe sensitivity of the interpolation across a gap. No forecast, station bias or eligibility rule was changed. See the [counts and residuals by station and day](heldout-geometry-2019.json).

The same independent check covered **all 2,596 returns** from the 2020 follow-up after its separate calibration lock. On the full-rate original navigation series, February / June / October range RMS was **0.047 / 0.173 / 0.081 m for A** and **0.083 / 0.209 / 0.110 m for B**. The June increase is visible on both interpolation grids. At station 1873 in June, signed observed-minus-reference means were −0.843 m on A (17 points in one session) and −0.481 m on B (57 points in three sessions). These account for 49% and 86% of the respective June sums of squared reference errors. The affected records carry the ordinary archive quality flag. This localizes a discrepancy to a place and time without identifying its cause; all those points remain in the results. The [complete per-station and per-day ledger](heldout-geometry-2020.json) also records the larger GNSS gaps in February. These are two-sided observation-geometry diagnostics, separate from the radial forecast comparison.

To rebuild one fixture after installing the project, run this from the repository root:

```sh
python docs/tracking/transfer/data/rebuild.py --raw-root raw-sentinel-2019 \
  --output rebuilt-sentinel-2019 --satellite s3b --start 2019-09-01 --fetch
```

Omit the spacecraft and date to rebuild all eighteen, or use `--year 2019` for the original twelve and `--year 2020` for the six new arcs. Omit `--fetch` to require a local raw-file cache with the names in the manifests. The script restores the exact archived Earth-orientation and spacecraft mass-history inputs from [compressed originals](reference/); those upstream files can change. It verifies every raw digest before processing, checks the resulting fixture hash, and refuses changed downloads. Keep the original daily orbit and monthly CRD files when preserving full source provenance: providers can publish revised historical data.

With the four 2019 test arcs in the source cache, `python docs/tracking/transfer/data/check_geometry.py --raw-root raw-sentinel-2019 --output geometry-2019.json` independently recomputes individual optical residuals on both grids without loading or fitting a forecasting model. Use `--year 2020` and the six follow-up source blocks to repeat the check for the radial study.
