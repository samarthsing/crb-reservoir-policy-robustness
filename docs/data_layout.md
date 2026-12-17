# Data layout

Extract the two original dataset archives into the same external directory.
The archive roots supply the four directories used by the runner:

| Root | Policies | Scenario IDs |
|---|---:|---|
| `over_historical_data` | 0–51 | historical reference 2 |
| `resimulate_over_all` | 0–51 | 0–290 |
| `previous_over_all` | 0–40 | 0–290 |

Within the policy directories, the selected raw file families are:

```text
objectives<scenario>.txt
inflow<scenario>.txt
discharge_hyssr<scenario>.txt
storage_hyssr<scenario>.txt
total_inflow<scenario>.txt
powerflow_hyssr<scenario>.txt
spill_hyssr<scenario>.txt
flood_level_sim<scenario>.txt
pnw_surrogate<scenario>.txt
SD<scenario>.txt
```

Pareto tables:

```text
over_historical_data/pareto_front_resimulated_historical.txt
resimulate_over_all/pareto_front.txt
previous_over_all/pareto_front.txt
```

The archives may retain additional original objective/Pareto files required by
older loaders. Their input manifests give the authoritative selected inventory.

Temperature/weather inputs:

```text
data/climate_files/datafiles/ClimateFilesAll/<scenario>/synth_weather.txt
data/optimize_four_1000/2/synth_weather.txt
```

The scripts read the relevant columns and objective rows directly; keep the raw
file contents and names. `TDA_UF` is read from inflow column 47 and `TDA_RF` from
regulated-discharge column 41 in the Figure 6 source (zero-based indices).

If an archive was downloaded as numbered binary upload pieces, first join all
pieces according to that record's README, verify the original archive checksum,
and then extract the reconstructed tar.gz file. Numbered pieces cannot be
extracted individually.

No raw data, previous plotting cache, or computed figure outputs are included
in this GitHub code package.
