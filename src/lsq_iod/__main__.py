"""Run either original pass with the data installed with the package."""

import argparse

import numpy as np

from .examples import run_example


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("radar", "optical"), help="radar: az/el/range; optical: angles only")
    parser.add_argument(
        "--residuals", action="store_true", help="show observed minus fitted values for each sighting"
    )
    args = parser.parse_args(argv)
    try:
        fit = run_example(args.case)
    except (ValueError, RuntimeError) as error:
        parser.exit(1, f"Fit failed: {error}\n")
    angular_rms = np.rad2deg(np.sqrt(np.mean(fit.residuals[:, :2] ** 2, axis=0))) * 3600
    print(f"{args.case}: {len(fit.residuals)} observations, epoch MJD {fit.epoch_mjd_utc:.9f} UTC")
    print(f"Position (GCRS, m):     {np.array2string(fit.state[:3], precision=3)}")
    print(f"Velocity (GCRS, m/s):   {np.array2string(fit.state[3:], precision=6)}")
    print(f"RMS az/el (arcsec):     {angular_rms[0]:.2f}, {angular_rms[1]:.2f}")
    if fit.residuals.shape[1] == 3:
        print(f"RMS range (m):          {np.sqrt(np.mean(fit.residuals[:, 2] ** 2)):.2f}")
    print(f"Weighted RMS (sigma):   {fit.initial_weighted_rms:.3f} -> {fit.weighted_rms:.3f}")
    print(
        f"Optimizer:              {'converged' if fit.converged else 'stopped'} after {fit.iterations} accepted corrections"
    )
    if not fit.converged:
        print(fit.message)
    if args.residuals:
        has_range = fit.residuals.shape[1] == 3
        print("Sighting   Az (arcsec)   El (arcsec)" + ("   Range (m)" if has_range else ""))
        for i, row in enumerate(fit.residuals, start=1):
            az, el = np.rad2deg(row[:2]) * 3600
            print(f"{i:8d} {az:13.2f} {el:13.2f}" + (f" {row[2]:11.2f}" if has_range else ""))
    return 0 if fit.converged else 1


if __name__ == "__main__":
    raise SystemExit(main())
