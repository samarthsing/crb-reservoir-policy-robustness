# Reproducibility notes for the repository draft

## Scope and validation

The six files in `code/` are copies of the current local figure sources; their
SHA256 digests and original source names are recorded in `source_manifest.json`.
The runner is copied from the raw-data packaging work and uses a separate
`--data-root` and code directory.

Repository assembly checks Python syntax, exact source-copy hashes, archive
contents, and runner dry-run path/dependency planning. Earlier runner tests used
small synthetic fixtures to exercise the stage sequence and fresh-intermediate
behavior. Such checks do not establish numerical agreement with manuscript
figures. A full run on the original data and comparison against the manuscript
remain outstanding.

## Existing timing conventions

The Figure 6 source averages ten September 1–August 31 years after dropping
an initialization row when present. The operation/storage and aligned energy
figures use the same September-start plotting convention.

The preserved `code/s1.py` contains these settings:

```python
TRIM_START = 122
TRIM_END_FROM_BACK = 243
SEASONAL_YEAR_START_MONTH = "Oct"
CENTROID_DAY_CONVENTION = "water_year_oct1"
WATER_YEAR_START_INDEX = 273
```

These settings were retained in the source to match its legacy input caches.
The fresh runner rebuilds those inputs using that source logic. They should be
reconciled with the intended September-start convention before labeling this a
final fully consistent manuscript reproduction. Merely changing plot labels
would not resolve the input-window and centroid calculation differences.

## Sensitivity interpretation

Figure 5 requests `S1` from `SALib.analyze.delta.analyze`, passing
`method="sobol"` when supported. It does not plot the moment-independent delta
index. The source adapts to older SALib signatures, which may calculate both
indices internally. The scenario drivers are correlated, so these S1 values
should not be described as additive independent variance contributions.

The runner fixes the source's sensitivity seed to `20261016` and the number of
resamples to `100`.

## Environment information

The original logs identify:

```text
Python 3.7.7
NumPy 1.21.5
pandas 0.24.2
Matplotlib 3.5.3
```

They do not establish the complete environment or SALib/SciPy versions. The
provided Python 3.11 environment is a proposed compatibility target with pinned
direct dependencies, not a recovered lockfile. Validate its numerical outputs
and formatting before a paper release.

The runner sets a non-interactive Matplotlib backend. Individual source files
retain original cluster-path defaults, while the runner overrides their input
directories to point at the supplied data root.

## Release metadata

Published Zenodo URLs/DOIs, the final paper citation, repository URL, and the
authors' chosen software license remain to be supplied. The dataset IDs and
software metadata must refer to confirmed records; no DOI was inferred from a
draft upload number.
