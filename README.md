# LSQ_IOD

Estimate a satellite's position and velocity from one ground station's observations. Three sightings give a starting orbit. A weighted least-squares fit then uses every azimuth and elevation, plus slant range when the station measures it.

## Run a pass

From the repository root, with Python 3.10 or later:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
lsq-iod radar
lsq-iod optical
pytest
```

Both fits work offline after installation. The radar pass has 18 azimuth, elevation and range observations from January 29, 1995. The optical pass has 41 angle pairs from February 23, 2020. The CLI reports the fitted state at the middle sighting, residuals in arcseconds and metres, and why the optimizer stopped. The original `src/test_LSQ_GEO.py` and `src/test_LSQ_LEO.py` script paths run the radar and optical passes, respectively.

## Experiments

[![Radial error fell to 12–13 cm after one orbit, from 33–36 cm with physics alone, on Sentinel-3A and Sentinel-3B in 2020.](docs/tracking/transfer/atlas/radial-altitude.png)](https://www.dwght.com/lsq-iod/)

How far off will a forecast be one orbit after the last reading, and can a learned model fix it? I wrote about this result in [Which part of an orbit should I correct?](https://www.dwght.com/lsq-iod/) The [research guide](docs/tracking/transfer/README.md) has the protocols, models, observation sources, and offline verification command. It also tries the same idea at two coastal gauges.

- [Fault or maneuver?](docs/tracking/README.md) A Bayesian filter, GRU, and Transformer use the same observations to distinguish a sensor fault from a maneuver and decide which station should look next.
- [Persistent telescope bias](docs/tracking/persistent-bias/README.md) adds a fourth cause: a telescope that stays misaligned across sightings. The Bayesian filter gave the lowest position error on both test samples. Accounting for orbital curvature brought its maneuver uncertainty much closer to the intended 90% coverage.
- [Blind tracking](docs/tracking/blind/README.md) makes the tracker recognize a burn without an alert. Knowing the true onset and drift rate reduced simulated forecast error by only 0.52%.
- [Observation timing](docs/tracking/cadence/README.md) trains a GRU and Transformer to choose when and where to observe. A [separate radar study](docs/tracking/cadence/responsive.md) tests whether a suspicious reading can trigger a useful earlier request. Both include locked replay settings and results from two new simulated test draws.
- [Orbit forecasting](docs/tracking/observatory/README.md) tests what happens when observations stop. A physics model predicted Sentinel-3A one revolution ahead with 1.08–1.19 m RMS error across [three historical arcs](docs/tracking/observatory/figures/sentinel-replication.png). The companion experiments show where a learned force model helps in simulation and where it fails on the real spacecraft.

Five pages are interactive. GitHub shows them as code, so download the repository and open them in a browser. They work offline.

- `docs/tracking/transfer/atlas/index.html`
- `docs/tracking/demo.html`
- `docs/tracking/blind/demo.html`
- `docs/tracking/cadence/demo.html`
- `docs/tracking/observatory/fleet/demo.html`

## Fit your own observations

```python
from lsq_iod import AuxParam, fit_orbit

params = AuxParam(Mjd_UTC=epoch, eopdata=eop, Cnm=c, Snm=s, n_a=10, m_a=10)
fit = fit_orbit(
    mjd_utc,
    observations,
    site=(latitude, longitude, height),
    sigma=sigma,
    params=params,
)
```

- `mjd_utc`: one Modified Julian Date (UTC) per observation. `epoch` is the UTC MJD of the returned Cartesian state, in GCRS, with position in metres and velocity in metres/second.
- `observations`: one row per sighting: azimuth clockwise from north and elevation in radians, optionally followed by slant range in metres. `sigma` gives the standard deviation per channel, or per observation and channel, in those same units. Errors are weighted independently.
- `site`: WGS84 geodetic latitude and east longitude in radians and ellipsoidal height in metres.
- `eop`: the 13-column daily Earth-orientation format shown in [eop.txt](src/lsq_iod/data/eop.txt), **transposed** to one column per day. Supply consecutive daily records spanning the state epoch and the observations. `c` and `s` are fully normalized gravity coefficient matrices indexed by degree and order.

By default, the fitter estimates its starting orbit from three sightings. To refine an existing orbit or bypass a failed initialization, supply `initial_state` at `epoch`. The default initializer assumes a low Earth orbit.

If you only have three inertial unit sight lines and their station positions, `double_r(mjd_utc, sight_lines, station_positions)` estimates the middle position and velocity. See [the example runner](src/lsq_iod/examples.py) for the full path from measurements to fitted state.

## Model and data

The state and its derivatives propagate together in the same Earth gravity field. Station geometry and gravity use the same celestial-to-terrestrial rotation from [ERFA](https://github.com/liberfa/erfa/blob/master/src/c2t06a.c). The examples use a static Earth gravity field through degree and order 10. They omit drag, third-body gravity, light-time and refraction corrections.

The [radar](src/lsq_iod/data/geo.csv) and [optical](src/lsq_iod/data/leo.csv) files preserve every observation, in its original units, from [the upstream examples](https://github.com/dltemple/LSQ_IOD/tree/dc68a143c0b3984bba01e85677caee578aac155f/src). The optical table does not identify a catalog frame; its RA/Dec angles use the upstream mean-sidereal-time conversion to azimuth and elevation. Neither table contains a truth orbit. Their residuals measure agreement with those observations, not absolute position accuracy.

- [Gravity coefficients](src/lsq_iod/data/itg_grace03.txt): the first 66 fully normalized coefficients of Mayer-Gürr, Eicker and Ilk's [ITG-Grace03 static field](https://icgem.gfz.de/getmodel/gfc/aa45aad8427a87efdb462fe0b5910b44920ad705962de0fa58376e914ad21f28/ITG-Grace03.gfc). Reference radius 6,378,136.6 m; GM 3.986004415 × 10¹⁴ m³/s².
- [Earth orientation](src/lsq_iod/data/eop.txt): [IERS C04](https://data.iers.org/eop.php) pole coordinates and UT1−UTC on each observation day and the following midnight, extracted from `astropy-iers-data` 0.2026.11.9.0.35.9. TAI−UTC is 29 s for the radar pass and 37 s for the optical pass. The unused dψ and dε columns are zero. These four rows cover only the two published passes.

To see the residual for each input row, run `lsq-iod optical --residuals`. The 33rd optical elevation differs from the fitted value by about 1.22°. All 41 observations remain in the fit. For an accuracy check with known positions and velocities, see the [independent orbit tests](tests/test_fit.py).

The numerical implementation lives in [src/lsq_iod](src/lsq_iod). The original module names remain importable. The historical Cython helpers are optional; to rebuild them, install Cython and setuptools, then run `python setup.py build_ext --inplace` from `src/`.
