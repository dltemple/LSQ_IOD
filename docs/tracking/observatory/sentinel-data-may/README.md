# Sentinel-3A, 1–3 May 2017: same-product replication

The [May fixture](sentinel3a-20170501-03.npz) contains **8,633 GPS-derived positions and 802 measured laser normal points in 55 sessions at 14 stations**. The [protocol addendum](../sentinel/replication-addendum.md) fixed these dates before the files were downloaded: they are the first three days of the last complete month available in the [TU Graz TVGOGO v3 catalogue](https://ftp.tugraz.at/pub/ITSG/tvgogo/orbits/Sentinel3A/v3/). This is the same GPS processing series used in February.

The [source manifest](sources.json) pins eight original files by URL, length and SHA-256. The [metadata](metadata.json) gives per-day populations and correction flags. The daily orbit headers specify GPS MJD and Earth-fixed IGS14 positions in metres. Of 258,978 native fixes, 8,633 fell on the 30-second UTC grid; no missing position was interpolated. Two intervals are 60 s and two are 90 s. The [May laser file](https://edc.dgfi.tum.de/pub/slr/data/npt_crd/sentinel3a/2017/sentinel3a_201705.npt) supplied 225, 324 and 253 normal points respectively. All are two-way ground-transmit observations, retained without looking at errors.

The [original preparation and attribution](../sentinel-data/README.md) apply: the GPS orbit does not ingest the laser measurements; dated station solution and eccentricity, session weather, and measured Earth orientation are included. For May, SLRF2014 optical points are propagated at the actual laser epochs, EOP covers MJD 57873–57878, and the dated spacecraft CoM is `(+1.493,+0.218,+0.009) m` in the body frame. Nominal CoM-to-reflector is `(-0.358970,+0.429905,+0.792180) m`. Permanent-tide convention, station loading and measured spacecraft quaternions remain limitations. The source products were finalized retrospectively.

```sh
python -m lsq_iod.tracking.sentinel_data path/to/may-source-files sentinel3a-20170501-03.npz \
  --start 2017-05-01 --product tvgogo-v3 --manifest docs/tracking/observatory/sentinel-data-may/sources.json
```

Rebuilt fixture SHA-256: `1e61e3e2e3f7feb713f2e2b11be8a5815793ea5c9abd2f728d6ad6bcb487863e`.
