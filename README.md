# Columbia River Basin reservoir policy robustness

Analysis and plotting code for the Columbia River Basin paper on reservoir
operations under coupled climate and energy futures. This repository contains
the current scripts for manuscript Figures 4–9 and a runner that builds their
intermediate tables from the original simulation outputs.

The raw datasets are distributed separately through two Zenodo records. Add
their published record URLs/DOIs to `data_sources.json` and this README when
available. The data are not bundled with this code.

## Status

This is a repository draft assembled from the current figure scripts. Source
copies are recorded in `source_manifest.json`. The proposed environment pins
the direct analysis dependencies; it is not an export of the original Rivanna
environment. Full numerical reproduction on the entire raw dataset has not
been verified for this repository draft.

An existing timing-convention difference is documented in
[docs/reproducibility_notes.md](docs/reproducibility_notes.md): the current S1
script uses an October-start convention, whereas the operational seasonality
scripts use September 1–August 31. Review that difference before a final paper
release. The supplied figure source files retain their current calculations.

## Set up Python

From the repository directory:

```bash
conda env create -f environment.yml
conda activate crb-paper-figures
```

Alternatively, use Python 3.11 in a virtual environment and install:

```bash
python -m pip install -r requirements.txt
```

The pinned packages are a proposed Python 3.11 compatibility environment. They
have not been verified as a replacement for the exact environment that produced
every manuscript result. See the reproducibility notes for the versions known
from the original cluster logs.

## Obtain the data

Download both Zenodo archives and extract them into the same directory. The
resulting layout must be:

```text
crb_data/
  over_historical_data/
    pareto_front_resimulated_historical.txt
    policy0/
    ...
  previous_over_all/
    pareto_front.txt
    policy0/
    ...
  resimulate_over_all/
    pareto_front.txt
    policy0/
    ...
  data/
    climate_files/datafiles/ClimateFilesAll/<scenario>/synth_weather.txt
    optimize_four_1000/2/synth_weather.txt
```

Part 1 supplies `over_historical_data/` and `previous_over_all/`; Part 2 supplies
`resimulate_over_all/` and `data/`. Keep the internal names and policy/scenario
structure. The inventory previously reviewed for these archives totals about
330 GiB before generated outputs, so choose a machine with sufficient space.

The policy sets contain 52 historical policies and 41 re-optimized policies.
Future simulations cover scenario IDs 0–290; the historical reference uses
scenario 2. See [docs/data_layout.md](docs/data_layout.md) for the input families.

## Rebuild Figures 4–9

First check paths without reading the raw simulation files:

```bash
python reproduce_figures.py --data-root /path/to/crb_data --dry-run
```

Then run the analysis with a new output directory:

```bash
python reproduce_figures.py --data-root /path/to/crb_data --output-dir /path/to/new_figure_run
```

On Windows, quote paths containing spaces:

```powershell
python reproduce_figures.py --data-root "D:\crb_data" --output-dir "D:\crb_figures_run01"
```

The output directory must not already exist. The runner starts from the raw
inputs, creates new intermediates during that run, and records a log for each
stage and a `reproduction_run.json` file. Pre-existing figure caches are not
required.

For selected figures, specify their numbers:

```bash
python reproduce_figures.py --data-root /path/to/crb_data --output-dir /path/to/new_energy_run --figures 9
```

The runner adds prerequisite stages when needed. It executes a full run in the
order **6 → 7 → 4 → 5 → 8 → 9**: the Pareto plot reads the objective table made
by Figure 7, which in turn reads the seasonal curves made by Figure 6.

## Figure-to-script map

| Figure | Analysis | Script in `code/` |
|---|---|---|
| 4 | Pareto performance across three policy/condition sets | `pareto_front_three_states.py` |
| 5 | First-order S1 sensitivity across policy sets | `s1.py` |
| 6 | TDA unregulated-flow seasonality and regulated-minus-unregulated flows | `tda_release_minus_tda_arf_three_panels_optimized_leftspan.py` |
| 7 | Integrated seasonal redistribution versus objective performance | `tda_redistribution_area_vs_objectives.py` |
| 8 | Reservoir storage and system seasonal variables | `storage_system_historical_pareto_vs_robust_future.py` |
| 9 | Hydropower and energy-system seasonal outcomes | `hydro_energy_5x2_historical_pareto_vs_robust_future_shared_cmap.py` |

The originals retain their historical filenames. Use the runner to supply
portable input/output paths. Individual scripts have their original cache
defaults, so running them directly is different from a fresh full reproduction.

## Rivanna example

From the repository directory, submit the supplied template with three
arguments: environment Python, extracted data root, and a new output directory.

```bash
sbatch run_figures_rivanna.sbatch "$HOME/.conda/envs/crb-paper-figures/bin/python" /project/quinnlab/ss9vz/CRB_Opt1 /project/quinnlab/ss9vz/CRB_Opt1/paper_figures_run01
```

The template uses the study's `quinnlab` allocation. Adapt partition/account and
resource requests for another cluster or allocation. File parsing and S1
estimation can be substantial; this example does not establish a runtime bound.

## Citation, data links, and license

Add the final paper citation, both published Zenodo dataset DOIs, and an agreed
software license before the public paper release. The draft `CITATION.cff`
credits the manuscript authors and currently has no DOI or release date.

- Zenodo Part 1: publication link to be added.
- Zenodo Part 2: publication link to be added.
- Paper: final citation/DOI to be added.
- Software license: not yet selected in this repository draft.

This repository reproduces the analysis figures from simulation outputs. It
does not contain the reservoir/power-system simulator, optimization runs,
scenario-generation pipeline, or source code for Figures 1–3.
