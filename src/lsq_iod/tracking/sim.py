"""Paired, synthetic near-Earth passes with an ambiguous first surprise.

All modes share a nominal orbit, prior error, schedule and measurement noise.
The fault copies exactly one measurement from the impulsive trajectory. Truth
is a nonlinear Kepler orbit; the estimator sees only tangent observations and
the linear response of the nominal circular orbit. The target is one nominal
period after the impulse opportunity, not necessarily a visible station pass.
Visibility is geometric (elevation above five degrees); sunlight, weather,
station scheduling and tracking-rate limits are outside this benchmark.
"""

from importlib.resources import files

import numpy as np

from ..constants import Constants
from ..coordinates import station_geometry
from ..eop import as_eop_table
from ..gravity import GM
from .kepler import positions as _positions
from .types import Episode, Look, Sighting

OFFER_NAMES = ("immediate-optical", "second-optical", "range")
BIAS_DURATIONS_S = (35.0, 70.0, 115.0)

# Latitude/longitude of the network centre (degrees) and altitude bands (km).
# Interleaved bands prevent overlap while keeping all three splits in LEO.
_NETWORKS = {
    "train": ((31, -106), ((480, 520), (620, 660), (760, 800))),
    "val": ((-21, 133), ((525, 550), (665, 690), (805, 830))),
    "test": ((48, 15), ((555, 590), (695, 730), (835, 870))),
}
_SURPRISE = 4
_HISTORY = _SURPRISE + 1


def _circular_map(state, times):
    """d(position at t)/d(epoch state) in GCRS, about a circular reference.

    The Hill/Clohessy-Wiltshire solution is in rotating radial, along-track,
    cross-track axes. An inertial epoch velocity error therefore also needs
    the -omega × delta_position term before applying that solution.
    """
    r, v = state[:3], state[3:]
    radial = r / np.linalg.norm(r)
    along = v / np.linalg.norm(v)
    normal = np.cross(radial, along)
    basis = np.column_stack((radial, along, normal))
    n = np.linalg.norm(v) / np.linalg.norm(r)
    phase = n * times
    cs, sn = np.cos(phase), np.sin(phase)
    omc = 2 * np.sin(phase / 2) ** 2
    count = len(times)
    rotating = np.zeros((count, 3, 6))
    rotating[:, 0, 0] = 1 + 3 * omc
    rotating[:, 0, 3] = sn / n
    rotating[:, 0, 4] = 2 * omc / n
    rotating[:, 1, 0] = 6 * (sn - phase)
    rotating[:, 1, 1] = 1
    rotating[:, 1, 3] = -2 * omc / n
    rotating[:, 1, 4] = (4 * sn - 3 * phase) / n
    rotating[:, 2, 2] = cs
    rotating[:, 2, 5] = sn / n
    to_local = np.kron(np.eye(2), basis.T)
    to_local[3:5, :3] = n * np.stack((along, -radial))
    end_basis = np.stack(
        (
            cs[:, None] * radial + sn[:, None] * along,
            -sn[:, None] * radial + cs[:, None] * along,
            np.broadcast_to(normal, (count, 3)),
        ),
        axis=2,
    )
    return end_basis @ rotating @ to_local


def _network(split, rng):
    (lat0, lon0), bands = _NETWORKS[split]
    lat = np.deg2rad(lat0 + rng.uniform(-1, 1))
    lon = np.deg2rad(lon0 + rng.uniform(-1, 1))
    sites = [(lat, lon, 0.0)]
    for _ in range(2):
        bearing = rng.uniform(0, 2 * np.pi)
        separation = rng.uniform(0.025, 0.065)
        sites.append(
            (lat + separation * np.cos(bearing), lon + separation * np.sin(bearing) / np.cos(lat), 0.0)
        )
    lo, hi = bands[rng.integers(len(bands))]
    return sites, 1000 * rng.uniform(lo, hi)


def _project(vectors, frame, position_map, kind):
    """Observe two true sight lines relative to a nominal one; inputs are GCRS metres."""
    distance = np.linalg.norm(vectors, axis=1)
    if np.any(vectors @ frame[2] < np.sin(np.deg2rad(5)) * distance):
        raise ValueError("tracking schedule generated a look below five degrees elevation")
    ray = vectors[0] / distance[0]
    if kind == "radar":
        return ray[None, :] @ position_map, (distance[1:] - distance[0])[:, None]
    # Project local east into the nominal tangent plane (well-defined at
    # zenith). Truth uses exact angular offsets instead of H @ state_error.
    east = frame[0] - (frame[0] @ ray) * ray
    east /= np.linalg.norm(east)
    tangent = np.stack((east, np.cross(ray, east)))
    angles = np.arctan2(vectors[1:] @ tangent.T, (vectors[1:] @ ray)[:, None])
    return tangent @ position_map / distance[0], angles


def _schedule(rng, persistent):
    if not persistent:
        times = np.array([-110, -65, -28, 0, 18, 31, 97, 82], dtype=float)
        times += rng.uniform(-1, 1, size=times.size) * [8, 7, 4, 0, 3, 3, 18, 10]
        return times, np.array([0, 2, 1, 0, 0, 0, 1, 2]), _HISTORY

    alert_site = int(rng.integers(2))
    other_site = 1 - alert_site
    pre = np.array([-110, -65, -28, 0]) + rng.uniform(-1, 1, 4) * [8, 7, 4, 0]
    alert = rng.uniform(15, 21)
    passive = rng.uniform([14, 30, 47], [18, 34, 53])
    followups = rng.uniform([67, 90, 81], [87, 113, 95])
    times = np.r_[pre, alert, alert + passive, alert + followups]
    # Both optical stations contribute passive evidence before the decision.
    # Only the three subsequent opportunities cost the one-look budget.
    sensors = np.r_[
        alert_site,
        2,
        other_site,
        alert_site,
        alert_site,
        rng.permutation([alert_site, other_site]),
        alert_site,
        alert_site,
        other_site,
        2,
    ]
    return times, sensors, _HISTORY + len(passive)


def _orbit(rng, split, orbit_id, eop, *, persistent=False):
    sites, altitude = _network(split, rng)
    epoch = 58902 + rng.uniform(0.15, 0.75)
    times, sensors, history_len = _schedule(rng, persistent)
    stations = np.empty((len(times), 3))
    rotations = np.empty((len(times), 3, 3))
    for k, site in enumerate(sites):
        which = sensors == k
        stations[which], rotations[which] = station_geometry(
            epoch + times[which] / Constants.DAYSEC, site, eop
        )

    # Place the nominal orbit near the primary site's zenith at epoch, then
    # randomize the offset and heading. Candidate geometry never uses truth.
    radial = stations[3] / np.linalg.norm(stations[3]) + rng.uniform(-0.015, 0.015, 2) @ rotations[3, :2]
    radial /= np.linalg.norm(radial)
    heading = rng.uniform(0, 2 * np.pi)
    along = np.array([np.cos(heading), np.sin(heading)]) @ rotations[3, :2]
    along -= (along @ radial) * radial
    along /= np.linalg.norm(along)
    radius = Constants.RE + altitude
    nominal = np.r_[radial * radius, along * np.sqrt(GM / radius)]
    period = 2 * np.pi * np.sqrt(radius**3 / GM)
    grid = np.append(times, period)
    reference = _positions(nominal, grid)
    maps = _circular_map(nominal, grid)

    initial = nominal + rng.normal(size=6) * [150, 150, 150, 0.75, 0.75, 0.75]
    burned = initial.copy()
    burned[3:] += rng.normal(0, 5.0, 3)
    coast = _positions(initial, grid)
    burn = _positions(burned, grid)
    burn[grid <= 0] = coast[grid <= 0]

    shared, maneuver = [], []
    for i, t in enumerate(times):
        vectors = np.stack((reference[i], coast[i], burn[i])) - stations[i]
        if sensors[i] == 2:
            kind = "radar"
            sigma = np.array([rng.uniform(15, 65)])
        else:
            kind = "optical"
            sigma = np.full(2, rng.uniform(4, 25 if i >= history_len else 14) * Constants.AS2R)
        h, values = _project(vectors, rotations[i], maps[i], kind)
        if i == _SURPRISE:
            # Same two local tangent coordinates at each sighting of this telescope.
            offset = values[1] - values[0]
        look = Look(t, int(sensors[i]), kind, h, sigma)
        noise = rng.normal(size=len(sigma)) * sigma
        shared.append(Sighting(look, values[0] + noise))
        maneuver.append(Sighting(look, values[1] + noise))
    fault = shared.copy()
    fault[_SURPRISE] = maneuver[_SURPRISE]
    worlds = [(shared, coast[-1]), (fault, coast[-1]), (maneuver, burn[-1])]
    if persistent:
        duration = rng.choice(BIAS_DURATIONS_S)
        stationary_bias = fault.copy()
        for i in range(_SURPRISE + 1, len(shared)):
            if sensors[i] == sensors[_SURPRISE] and times[i] - times[_SURPRISE] < duration:
                obs = shared[i]
                stationary_bias[i] = Sighting(obs.look, obs.residual + offset)
        worlds.append((stationary_bias, coast[-1]))
    offers = tuple(s.look for s in shared[history_len:])
    for mode, (track, future) in enumerate(worlds):
        yield Episode(
            history=tuple(track[:history_len]),
            surprise=_SURPRISE,
            offers=offers,
            outcomes=tuple(track[history_len:]),
            forecast_map=maps[-1],
            truth=future - reference[-1],
            mode=mode,
            orbit_id=orbit_id,
            nominal_state=nominal,
            horizon_s=float(period),
        )


def simulate(split: str, n_orbits: int, seed: int = 0) -> list[Episode]:
    """Generate one matched triplet per orbit; split on physical orbit families and sites.

    Position and velocity prior errors are independent zero-mean Gaussians
    (150 m and 0.75 m/s per axis). Burn components have a 5 m/s Gaussian
    scale. Optical residuals are tangent-plane radians; radar is range only
    in metres. All sensors measure relative to the same nominal orbit.
    """
    return _simulate(split, n_orbits, seed, persistent=False)


def simulate_bias(split: str, n_orbits: int, seed: int = 0) -> list[Episode]:
    """Generate paired coasting, one-off fault, burn and persistent-bias worlds.

    At the first post-opportunity sighting, the two faults have exactly the
    same observed angles as a real burn. The persistent telescope offset
    then stays fixed in its two local tangent channels for 35, 70 or 115 s
    (equiprobable, from the first affected reading). Other stations remain
    unbiased. All worlds receive the same three subsequent passive sightings
    and can purchase one additional reading at the same or another station.
    """
    return _simulate(split, n_orbits, seed, persistent=True)


def _simulate(split, n_orbits, seed, *, persistent):
    if split not in _NETWORKS:
        raise ValueError("split must be 'train', 'val' or 'test'")
    if not isinstance(n_orbits, (int, np.integer)) or n_orbits <= 0:
        raise ValueError("n_orbits must be a positive integer")
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    with files("lsq_iod").joinpath("data", "eop.txt").open() as stream:
        eop = as_eop_table(np.loadtxt(stream).T)
    split_no = tuple(_NETWORKS).index(split)
    episodes = []
    for i in range(n_orbits):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), split_no, i]))
        # Pair (seed, i) injectively; the low trit uniquely identifies the split.
        key = int(seed) + i
        orbit_id = (key * (key + 1) // 2 + i) * 3 + split_no
        episodes.extend(_orbit(rng, split, orbit_id, eop, persistent=persistent))
    return episodes
