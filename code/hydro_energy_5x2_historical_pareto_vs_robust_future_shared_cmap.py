#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
hydro_energy_5x2_historical_pareto_vs_reoptimized_future.py

Creates a 5x2 energy-system comparison figure:

  Left column:
    Historical Pareto-optimal policies evaluated over historical conditions.

  Right column:
    Re-optimized Pareto-optimal policies evaluated over future climate projections.

  Historical Pareto-optimal policies evaluated over future climate projections
  are added in gray to both columns as the projection-change reference.

Rows:
  1) Hydropower, with mean net demand overlaid as a dashed black line
  2) Net sales / purchases
  3) Average prices
  4) BPA revenue
  5) Fossil fuel generation

Coloring:
  Historical Pareto policies over historical conditions use blue shades.
  Re-optimized policies over future projections use red shades.
  Historical Pareto policies over future projections are gray.

Cache:
  Reuses the version-2 cache from the September-start plotting script.
  A one-time migration rotates only cached SD seasonal means from Jan-Dec
  to Sep-Aug. The original cache is backed up before replacement.
  Missing or incompatible caches stop the run instead of silently rereading
  raw files. FORCE_REBUILD_CACHE=1 explicitly permits a raw rebuild.

The figure shows seasonal climatologies, not individual continuous years.
PNW retains its 10-year mean and SD its 9-year mean. The cache conversion
does not reconstruct the eight complete water years shared by both sources.
"""

import os
import pickle
import glob
import shutil
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter


# =========================================================
# CONFIG
# =========================================================

PROJECT_ROOT = "/project/quinnlab/ss9vz/CRB_Opt1"

HISTORICAL_PARETO_DIR = os.environ.get(
    "HISTORICAL_PARETO_DIR",
    os.path.join(PROJECT_ROOT, "over_historical_data")
)

ROBUST_FUTURE_DIR = os.environ.get(
    "ROBUST_FUTURE_DIR",
    os.path.join(PROJECT_ROOT, "previous_over_all")
)

HISTORICAL_FUTURE_DIR = os.environ.get(
    "HISTORICAL_FUTURE_DIR",
    os.path.join(PROJECT_ROOT, "resimulate_over_all")
)

OUT_DIR = os.environ.get(
    "FIG_OUT_DIR",
    os.path.join(ROBUST_FUTURE_DIR, "Figures", "Hydro_Energy_Combined")
)

CACHE_DIR = os.environ.get(
    "FIG_CACHE_DIR",
    os.path.join(OUT_DIR, "cache")
)

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

CACHE_VERSION = 3
LEGACY_CACHE_VERSION = 2
FORCE_REBUILD_CACHE = os.environ.get(
    "FORCE_REBUILD_CACHE",
    "0"
).strip().lower() in {"1", "true", "yes", "y"}
SAVE_PDF = True
PLOT_REVISION = "fig9-zero-spacing-larger-two-line-labels-5"
AXIS_LABEL_FONT_SIZE = 14
TICK_LABEL_FONT_SIZE = 13
PANEL_LABEL_FONT_SIZE = 14
NET_DEMAND_FONT_SIZE = 14

CACHE_PATH = os.path.join(
    CACHE_DIR,
    "hydro_energy_5x2_historical_pareto_vs_robust_future_shared_cmap.pkl"
)

HISTORICAL_POLICY_IDS = list(range(52))
ROBUST_POLICY_IDS = list(range(41))
NUM_FUTURE_SCENARIOS = 291

DAYS_PER_YEAR = 365
YEARS_TO_USE = 10
EXPECTED_ROWS_WITH_INITIAL = YEARS_TO_USE * DAYS_PER_YEAR + 1
SD_YEARS_TO_USE = YEARS_TO_USE - 1
SD_VARIABLES = ("net_sales", "bpa_revenue")
POLICY_DATASETS = ("historical", "historical_future", "robust_future")
# Number of days before September 1 in the model's 365-day calendar.
SD_SEPTEMBER_OFFSET = 243

OBJECTIVE_REVENUE_ROW = 2

# Historical Pareto objective file used in earlier scripts.
HISTORICAL_PARETO_OBJECTIVES_FILE = os.environ.get(
    "HISTORICAL_PARETO_OBJECTIVES_FILE",
    os.path.join(HISTORICAL_PARETO_DIR, "pareto_front_resimulated_historical.txt")
)

# Historical Pareto files
HIST_PNW_PATTERN = os.path.join(
    HISTORICAL_PARETO_DIR,
    "policy{policy}",
    "pnw_surrogate2.txt"
)

HIST_SD_PATTERN = os.path.join(
    HISTORICAL_PARETO_DIR,
    "policy{policy}",
    "SD2.txt"
)

# Re-optimized future files
ROBUST_PNW_PATTERN = os.path.join(
    ROBUST_FUTURE_DIR,
    "policy{policy}",
    "pnw_surrogate{scenario}.txt"
)

ROBUST_SD_PATTERN = os.path.join(
    ROBUST_FUTURE_DIR,
    "policy{policy}",
    "SD{scenario}.txt"
)

ROBUST_OBJECTIVES_PATTERN = os.path.join(
    ROBUST_FUTURE_DIR,
    "policy{policy}",
    "objectives{scenario}.txt"
)

# Historical Pareto policies evaluated over future projections
HIST_FUTURE_PNW_PATTERN = os.path.join(
    HISTORICAL_FUTURE_DIR,
    "policy{policy}",
    "pnw_surrogate{scenario}.txt"
)

HIST_FUTURE_SD_PATTERN = os.path.join(
    HISTORICAL_FUTURE_DIR,
    "policy{policy}",
    "SD{scenario}.txt"
)


# =========================================================
# COLUMN DEFINITIONS
# =========================================================

# Historical pnw_surrogate2.txt columns
HIST_COLS = {
    "demands": 0,
    "solar": 3,
    "wind": 4,
    "hydro": 5,
    "price": 8,
    "fossils": 7,
}

# Future pnw_surrogate{scenario}.txt columns
FUTURE_COLS = {
    "demands": 0,
    "solar": 5,
    "wind": 6,
    "hydro": 7,
    "price": 10,
    "fossils": 9,
}

# SD columns
SD_COLS = {
    "net_sales_a": 3,
    "net_sales_b": 4,
    "bpa_revenue": 5,
}

VAR_ORDER = [
    "hydro",
    "net_sales",
    "price",
    "bpa_revenue",
    "fossils",
]

VAR_LABELS = {
    "hydro": "Hydropower / Net\nDemand (MWh)",
    "net_sales": "Net Sales (+) /\nPurchases (-) ($M)",
    "price": "Average Prices\n($/MWh)",
    "bpa_revenue": "BPA Revenue\n($M)",
    "fossils": "Fossil Fuel\nGeneration (MWh)",
}

SEASONAL_YEAR_START_MONTH = "Sep"
MONTH_TICKS = [15, 106, 196, 288]
MONTH_LABELS = ["Sep", "Dec", "Mar", "Jun"]

REPORTED_LENGTH_KINDS = set()
UNEXPECTED_LENGTH_WARNINGS = set()
MAX_UNEXPECTED_LENGTH_WARNINGS = 20


# =========================================================
# HELPERS
# =========================================================

def read_df(path):
    if not os.path.exists(path):
        return None

    try:
        df = pd.read_csv(path, header=None, sep=r"\s+")
    except Exception as error:
        print("Failed reading:", path, "error:", error)
        return None

    if df.shape[1] > 1 and df.iloc[:, -1].isna().all():
        df = df.iloc[:, :-1]

    # PNW is Sep-Aug; SD is Jan-Dec. Retain their native daily order here.
    # SD is reordered only after calculating its 365-day seasonal mean.
    report_raw_length(path, df)
    df = prepare_water_year_df(df)

    return df


def file_kind(path):
    name = os.path.basename(path)
    if name.startswith("pnw_surrogate"):
        return "pnw_surrogate"
    if name.startswith("SD"):
        return "SD"
    return "time_series"


def report_raw_length(path, df):
    if df is None:
        return

    kind = file_kind(path)
    n_rows = int(df.shape[0])

    if kind not in REPORTED_LENGTH_KINDS:
        print(
            "Length check for {}: {} rows in {}".format(
                kind,
                n_rows,
                path
            )
        )
        REPORTED_LENGTH_KINDS.add(kind)

    expected_rows = (
        SD_YEARS_TO_USE if kind == "SD" else YEARS_TO_USE
    ) * DAYS_PER_YEAR
    expected_lengths = {expected_rows, expected_rows + 1}

    warning_key = (kind, n_rows)
    if (
        n_rows not in expected_lengths
        and warning_key not in UNEXPECTED_LENGTH_WARNINGS
        and len(UNEXPECTED_LENGTH_WARNINGS) < MAX_UNEXPECTED_LENGTH_WARNINGS
    ):
        print(
            "WARNING: expected {} or {} rows for {}, got {} in {}".format(
                expected_rows,
                expected_rows + 1,
                kind,
                n_rows,
                path
            )
        )
        UNEXPECTED_LENGTH_WARNINGS.add(warning_key)


def prepare_water_year_df(df):
    if df is None or df.shape[0] == 0:
        return None

    if df.shape[0] == EXPECTED_ROWS_WITH_INITIAL or (df.shape[0] % DAYS_PER_YEAR) == 1:
        df = df.iloc[1:, :].reset_index(drop=True)

    usable_rows = min(df.shape[0], YEARS_TO_USE * DAYS_PER_YEAR)
    usable_rows = (usable_rows // DAYS_PER_YEAR) * DAYS_PER_YEAR

    if usable_rows <= 0:
        return None

    return df.iloc[:usable_rows, :].reset_index(drop=True)


def read_objective_df(path):
    if not os.path.exists(path):
        return None

    try:
        return pd.read_csv(path, header=None, sep=r",|\s+", engine="python")
    except Exception as error:
        print("Failed reading objective file:", path, "error:", error)
        return None


def numeric_col(df, col):
    return pd.to_numeric(df.iloc[:, col], errors="coerce").values


def seasonal(values):
    values = np.asarray(values, dtype=float)

    years = len(values) // DAYS_PER_YEAR
    if years == 0:
        return None

    values = values[:years * DAYS_PER_YEAR]
    return np.nanmean(values.reshape(years, DAYS_PER_YEAR), axis=0)


def sd_curve_to_water_year(curve):
    if curve is None:
        return None

    curve = np.asarray(curve, dtype=float)
    if curve.shape != (DAYS_PER_YEAR,):
        raise ValueError("Expected a 365-day SD seasonal curve, got {}.".format(curve.shape))

    return np.roll(curve, -SD_SEPTEMBER_OFFSET)


def seasonal_sd(values):
    return sd_curve_to_water_year(seasonal(values))


def mean_curve(curves):
    curves = [curve for curve in curves if curve is not None]

    if len(curves) == 0:
        return None

    return np.nanmean(np.vstack(curves), axis=0)


def signed_revenue_to_positive(value):
    if not np.isfinite(value):
        return np.nan

    # Revenue objectives are often stored negative because revenue is maximized.
    return -float(value) if value < 0 else float(value)


def objective_values_from_file(path):
    df = read_objective_df(path)

    if df is None:
        return None

    flat = pd.to_numeric(
        pd.Series(df.values.ravel()),
        errors="coerce"
    ).to_numpy(dtype=float)

    flat = flat[np.isfinite(flat)]

    if len(flat) == 0:
        return None

    return flat


def read_historical_pareto_revenue():
    """
    Historical Pareto revenue is usually stored as one row per policy in
    pareto_front_resimulated_historical.txt. If that file is not present,
    fall back to policy*/objectives*.txt files.
    """
    revenue = {}

    if os.path.exists(HISTORICAL_PARETO_OBJECTIVES_FILE):
        df = read_objective_df(HISTORICAL_PARETO_OBJECTIVES_FILE)

        if df is not None and df.shape[1] > OBJECTIVE_REVENUE_ROW:
            for pid in HISTORICAL_POLICY_IDS:
                if pid >= df.shape[0]:
                    continue

                raw_value = pd.to_numeric(
                    df.iloc[pid, OBJECTIVE_REVENUE_ROW],
                    errors="coerce"
                )

                revenue[pid] = signed_revenue_to_positive(float(raw_value))

            if len(revenue) > 0:
                return revenue

    print("Historical Pareto objective matrix not found or unusable.")
    print("Falling back to policy*/objectives*.txt under:")
    print(" ", HISTORICAL_PARETO_DIR)

    for pid in HISTORICAL_POLICY_IDS:
        policy_dir = os.path.join(HISTORICAL_PARETO_DIR, "policy{}".format(pid))
        objective_files = sorted(glob.glob(os.path.join(policy_dir, "objectives*.txt")))

        vals = []

        for path in objective_files:
            flat = objective_values_from_file(path)
            if flat is None or len(flat) <= OBJECTIVE_REVENUE_ROW:
                continue

            vals.append(float(flat[OBJECTIVE_REVENUE_ROW]))

        if len(vals) > 0:
            revenue[pid] = signed_revenue_to_positive(float(np.nanmean(vals)))
        else:
            revenue[pid] = np.nan

    return revenue


def read_robust_future_revenue():
    revenue = {}

    for pid in ROBUST_POLICY_IDS:
        vals = []

        for scenario in range(NUM_FUTURE_SCENARIOS):
            path = ROBUST_OBJECTIVES_PATTERN.format(
                policy=pid,
                scenario=scenario
            )

            flat = objective_values_from_file(path)

            if flat is None or len(flat) <= OBJECTIVE_REVENUE_ROW:
                continue

            vals.append(float(flat[OBJECTIVE_REVENUE_ROW]))

        if len(vals) > 0:
            revenue[pid] = signed_revenue_to_positive(float(np.nanmean(vals)))
        else:
            revenue[pid] = np.nan

    return revenue


def net_demand_from_pnw(df, cols):
    required = [
        cols["demands"],
        cols["solar"],
        cols["wind"],
    ]

    if any(col >= df.shape[1] for col in required):
        return None

    demands = numeric_col(df, cols["demands"])
    solar = numeric_col(df, cols["solar"])
    wind = numeric_col(df, cols["wind"])

    return demands - solar - wind


def finite_values(values):
    return np.asarray(
        [value for value in values if np.isfinite(value)],
        dtype=float
    )


def padded_limits(values, pad_fraction=0.05):
    vals = finite_values(values)

    if vals.size == 0:
        return None

    ymin = float(np.nanmin(vals))
    ymax = float(np.nanmax(vals))

    if ymin == ymax:
        pad = 1.0 if ymin == 0 else abs(ymin) * pad_fraction
    else:
        pad = (ymax - ymin) * pad_fraction

    return ymin - pad, ymax + pad


# =========================================================
# CACHE METADATA
# =========================================================

def legacy_cache_metadata():
    return {
        "cache_version": LEGACY_CACHE_VERSION,
        "historical_pareto_dir": HISTORICAL_PARETO_DIR,
        "historical_future_dir": HISTORICAL_FUTURE_DIR,
        "reoptimized_future_dir": ROBUST_FUTURE_DIR,
        "historical_policy_ids": HISTORICAL_POLICY_IDS,
        "reoptimized_policy_ids": ROBUST_POLICY_IDS,
        "num_future_scenarios": NUM_FUTURE_SCENARIOS,
        "days_per_year": DAYS_PER_YEAR,
        "expected_rows_with_initial": EXPECTED_ROWS_WITH_INITIAL,
        "years_to_use": YEARS_TO_USE,
        "seasonal_year_start_month": SEASONAL_YEAR_START_MONTH,
        "hist_cols": HIST_COLS,
        "future_cols": FUTURE_COLS,
        "sd_cols": SD_COLS,
        "var_order": VAR_ORDER,
        "net_demand_definition": "PNW demand - PNW solar - PNW wind",
        "historical_revenue_source": HISTORICAL_PARETO_OBJECTIVES_FILE,
        "reoptimized_future_revenue_source": ROBUST_OBJECTIVES_PATTERN,
    }


def cache_metadata():
    metadata = legacy_cache_metadata()
    metadata.update({
        "cache_version": CACHE_VERSION,
        "pnw_input_year_start_month": "Sep",
        "sd_input_year_start_month": "Jan",
        "sd_curve_year_start_month": "Sep",
        "sd_years_to_use": SD_YEARS_TO_USE,
        "sd_alignment": "rotate_365_day_climatology_left_243",
    })
    return metadata


def metadata_matches(cached_meta):
    return cached_meta == cache_metadata()


# =========================================================
# FUTURE-SCENARIO POLICY LOADER
# =========================================================

def load_future_scenario_policy(pid, pnw_pattern, sd_pattern):
    curve_lists = {name: [] for name in VAR_ORDER}
    curve_lists["net_demand"] = []

    for scenario in range(NUM_FUTURE_SCENARIOS):
        pnw_path = pnw_pattern.format(
            policy=pid,
            scenario=scenario
        )

        df_pnw = read_df(pnw_path)

        if df_pnw is not None:
            for name in ["hydro", "price", "fossils"]:
                col = FUTURE_COLS[name]

                if col < df_pnw.shape[1]:
                    curve = seasonal(numeric_col(df_pnw, col))

                    if curve is not None:
                        curve_lists[name].append(curve)

            net_demand = net_demand_from_pnw(df_pnw, FUTURE_COLS)
            if net_demand is not None:
                curve = seasonal(net_demand)

                if curve is not None:
                    curve_lists["net_demand"].append(curve)

        sd_path = sd_pattern.format(
            policy=pid,
            scenario=scenario
        )

        df_sd = read_df(sd_path)

        if df_sd is not None:
            if SD_COLS["net_sales_b"] < df_sd.shape[1]:
                net_sales = (
                    numeric_col(df_sd, SD_COLS["net_sales_a"])
                    +
                    numeric_col(df_sd, SD_COLS["net_sales_b"])
                )

                curve = seasonal_sd(net_sales)
                if curve is not None:
                    curve_lists["net_sales"].append(curve)

            if SD_COLS["bpa_revenue"] < df_sd.shape[1]:
                curve = seasonal_sd(numeric_col(df_sd, SD_COLS["bpa_revenue"]))

                if curve is not None:
                    curve_lists["bpa_revenue"].append(curve)

    curves = {
        name: mean_curve(curve_lists[name])
        for name in VAR_ORDER + ["net_demand"]
    }

    if all(curves[name] is None for name in VAR_ORDER + ["net_demand"]):
        return None

    return curves


# =========================================================
# LOAD HISTORICAL PARETO DATA
# =========================================================

def load_historical_policy(pid):
    curves = {name: None for name in VAR_ORDER}
    curves["net_demand"] = None

    pnw_path = HIST_PNW_PATTERN.format(policy=pid)
    df_pnw = read_df(pnw_path)

    if df_pnw is not None:
        for name in ["hydro", "price", "fossils"]:
            col = HIST_COLS[name]

            if col < df_pnw.shape[1]:
                curves[name] = seasonal(numeric_col(df_pnw, col))

        net_demand = net_demand_from_pnw(df_pnw, HIST_COLS)
        if net_demand is not None:
            curves["net_demand"] = seasonal(net_demand)

    sd_path = HIST_SD_PATTERN.format(policy=pid)
    df_sd = read_df(sd_path)

    if df_sd is not None:
        if SD_COLS["net_sales_b"] < df_sd.shape[1]:
            net_sales = (
                numeric_col(df_sd, SD_COLS["net_sales_a"])
                +
                numeric_col(df_sd, SD_COLS["net_sales_b"])
            )
            curves["net_sales"] = seasonal_sd(net_sales)

        if SD_COLS["bpa_revenue"] < df_sd.shape[1]:
            curves["bpa_revenue"] = seasonal_sd(
                numeric_col(df_sd, SD_COLS["bpa_revenue"])
            )

    if all(curves[name] is None for name in VAR_ORDER + ["net_demand"]):
        return None

    return curves


def load_historical_data():
    policy_curves = {}

    for pid in HISTORICAL_POLICY_IDS:
        print("Reading historical Pareto policy {}".format(pid))
        curves = load_historical_policy(pid)

        if curves is not None:
            policy_curves[pid] = curves

    return policy_curves


# =========================================================
# LOAD HISTORICAL PARETO OVER FUTURE DATA
# =========================================================

def load_historical_future_policy(pid):
    return load_future_scenario_policy(
        pid,
        HIST_FUTURE_PNW_PATTERN,
        HIST_FUTURE_SD_PATTERN
    )


def load_historical_future_data():
    policy_curves = {}

    for pid in HISTORICAL_POLICY_IDS:
        print("Reading historical Pareto over projections policy {}".format(pid))
        curves = load_historical_future_policy(pid)

        if curves is not None:
            policy_curves[pid] = curves

    return policy_curves


# =========================================================
# LOAD RE-OPTIMIZED FUTURE DATA
# =========================================================

def load_robust_future_policy(pid):
    return load_future_scenario_policy(
        pid,
        ROBUST_PNW_PATTERN,
        ROBUST_SD_PATTERN
    )


def load_robust_future_data():
    policy_curves = {}

    for pid in ROBUST_POLICY_IDS:
        print("Reading re-optimized future policy {}".format(pid))
        curves = load_robust_future_policy(pid)

        if curves is not None:
            policy_curves[pid] = curves

    return policy_curves


# =========================================================
# CACHE
# =========================================================

def validate_processed_data(processed):
    if len(processed["historical"]) == 0:
        raise RuntimeError("No historical Pareto data were loaded.")

    if len(processed.get("historical_future", {})) == 0:
        raise RuntimeError("No historical Pareto over projections data were loaded.")

    if len(processed["robust_future"]) == 0:
        raise RuntimeError("No re-optimized future data were loaded.")

    hist_revenue = finite_values(processed["historical_revenue"].values())
    robust_revenue = finite_values(processed["robust_revenue"].values())

    if hist_revenue.size == 0:
        raise RuntimeError("No finite historical Pareto revenue values were loaded.")

    if robust_revenue.size == 0:
        raise RuntimeError("No finite re-optimized future revenue values were loaded.")

    for dataset in POLICY_DATASETS:
        for pid, curves in processed[dataset].items():
            for name in VAR_ORDER + ["net_demand"]:
                curve = curves.get(name)
                if curve is not None and np.asarray(curve).shape != (DAYS_PER_YEAR,):
                    raise RuntimeError(
                        "Invalid cached curve: {} policy {} {}, expected 365 days.".format(
                            dataset, pid, name
                        )
                    )


def save_processed_cache(processed):
    temporary_path = CACHE_PATH + ".tmp"
    with open(temporary_path, "wb") as cache_file:
        pickle.dump(processed, cache_file, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary_path, CACHE_PATH)


def migrate_legacy_cache(cached):
    if cached.get("metadata", {}) != legacy_cache_metadata():
        raise RuntimeError("Only an unconverted version-2 cache can be migrated.")
    validate_processed_data(cached)
    migrated = dict(cached)

    for dataset in POLICY_DATASETS:
        migrated[dataset] = {}
        count = 0
        for pid, curves in cached[dataset].items():
            aligned = dict(curves)
            for name in SD_VARIABLES:
                aligned[name] = sd_curve_to_water_year(curves.get(name))
                if aligned[name] is not None:
                    count += 1
            migrated[dataset][pid] = aligned
        print("Aligned {} SD curves in {} from Jan-Dec to Sep-Aug.".format(count, dataset))

    migrated["metadata"] = cache_metadata()
    validate_processed_data(migrated)

    backup_path = CACHE_PATH + ".before_sd_water_year_v2.bak"
    if not os.path.exists(backup_path):
        shutil.copy2(CACHE_PATH, backup_path)
    save_processed_cache(migrated)
    print("Original cache backup:", backup_path)
    print("Migrated cache saved. No raw time-series or objective files were read.")
    return migrated


def build_processed_data():
    print("Loading historical Pareto BPA revenue values...")
    historical_revenue = read_historical_pareto_revenue()

    print("Loading re-optimized future BPA revenue values...")
    robust_revenue = read_robust_future_revenue()

    print("Loading historical Pareto time series from raw files...")
    historical = load_historical_data()

    print("Loading historical Pareto over projections time series from raw files...")
    historical_future = load_historical_future_data()

    print("Loading re-optimized future time series from raw files...")
    robust_future = load_robust_future_data()

    processed = {
        "metadata": cache_metadata(),
        "historical_revenue": historical_revenue,
        "robust_revenue": robust_revenue,
        "historical": historical,
        "historical_future": historical_future,
        "robust_future": robust_future,
    }

    validate_processed_data(processed)

    save_processed_cache(processed)

    print("Saved processed cache:")
    print(" ", CACHE_PATH)

    return processed


def load_or_build_processed_data():
    if FORCE_REBUILD_CACHE:
        print("FORCE_REBUILD_CACHE=True, rebuilding processed data from raw files...")
        return build_processed_data()

    if not os.path.exists(CACHE_PATH):
        raise RuntimeError(
            "Processed cache not found: {}. No raw files were read. "
            "Point FIG_CACHE_DIR to the existing cache folder, or explicitly set "
            "FORCE_REBUILD_CACHE=1 to build from raw files.".format(CACHE_PATH)
        )

    print("Checking processed cache:")
    print(" ", CACHE_PATH)
    try:
        with open(CACHE_PATH, "rb") as cache_file:
            cached = pickle.load(cache_file)
    except Exception as error:
        raise RuntimeError(
            "Could not load processed cache. No raw files were read; "
            "check the cache path and Python environment. Error: {}".format(error)
        ) from error

    cached_meta = cached.get("metadata", {})
    if metadata_matches(cached_meta):
        validate_processed_data(cached)
        print("Using processed cache; SD is already Sep-Aug. No additional rotation.")
        return cached

    if cached_meta == legacy_cache_metadata():
        print("Using version-2 cache; migrating only the two SD seasonal curves...")
        return migrate_legacy_cache(cached)

    differing_keys = sorted(
        key for key in set(cached_meta) | set(cache_metadata())
        if cached_meta.get(key) != cache_metadata().get(key)
    )
    raise RuntimeError(
        "Incompatible processed cache (version {}). Differing metadata: {}. "
        "No raw files were read. This script accepts the version-2 September-start "
        "cache from your previous script, or its version-3 migrated cache. "
        "Check the configured source paths and cache folder before considering "
        "FORCE_REBUILD_CACHE=1.".format(
            cached_meta.get("cache_version"), ", ".join(differing_keys)
        )
    )


# =========================================================
# PLOTTING
# =========================================================

def plot_curves(
    ax,
    data,
    order,
    revenue,
    norm,
    cmap,
    var_name,
    fixed_color=None,
    linewidth=1.0,
    alpha=0.85,
    zorder=3,
    linestyle="-"
):
    x = np.arange(1, DAYS_PER_YEAR + 1)

    for pid in order:
        if pid not in data:
            continue

        if fixed_color is None:
            if pid not in revenue or not np.isfinite(revenue[pid]):
                continue

            color = cmap(norm(revenue[pid]))
        else:
            color = fixed_color

        curve = data[pid].get(var_name)

        if curve is None:
            continue

        ax.plot(
            x,
            curve,
            color=color,
            linewidth=linewidth,
            alpha=alpha,
            zorder=zorder,
            linestyle=linestyle
        )


def mean_net_demand_curve(data, order):
    curves = []

    for pid in order:
        if pid not in data:
            continue

        curve = data[pid].get("net_demand")

        if curve is not None:
            curves.append(np.asarray(curve, dtype=float))

    if len(curves) == 0:
        return None

    return np.nanmean(np.vstack(curves), axis=0)


def plot_net_demand(ax, data, order, label=True):
    x = np.arange(1, DAYS_PER_YEAR + 1)
    curve = mean_net_demand_curve(data, order)

    if curve is None:
        return

    ax.plot(
        x,
        curve,
        color="black",
        linestyle="--",
        linewidth=1.6,
        alpha=0.90,
        label="Net demand" if label else None,
        zorder=10
    )


def set_row_ylim(ax_left, ax_right, datasets, var_name):
    values = []

    for data, order in datasets:
        for pid in order:
            if pid not in data:
                continue

            curve = data[pid].get(var_name)

            if curve is not None:
                arr = np.asarray(curve, dtype=float)
                values.extend(arr[np.isfinite(arr)].tolist())

            if var_name == "hydro":
                net_curve = data[pid].get("net_demand")

                if net_curve is not None:
                    arr = np.asarray(net_curve, dtype=float)
                    values.extend(arr[np.isfinite(arr)].tolist())

    if var_name == "net_sales":
        values.append(0.0)

    lims = padded_limits(values, pad_fraction=0.05)

    if lims is None:
        return

    ax_left.set_ylim(*lims)
    ax_right.set_ylim(*lims)


def format_million_dollars(value, position):
    return "{:g}".format(value / 1e6)


def make_figure(processed):
    historical = processed["historical"]
    historical_future = processed["historical_future"]
    robust_future = processed["robust_future"]
    historical_revenue = processed["historical_revenue"]
    robust_revenue = processed["robust_revenue"]

    historical_policies = [
        pid
        for pid in sorted(historical.keys())
        if pid in historical_revenue and np.isfinite(historical_revenue[pid])
    ]

    robust_policies = [
        pid
        for pid in sorted(robust_future.keys())
        if pid in robust_revenue and np.isfinite(robust_revenue[pid])
    ]

    historical_future_policies = [
        pid
        for pid in sorted(historical_future.keys())
    ]

    if len(historical_policies) == 0:
        raise RuntimeError("No historical Pareto policies with revenue values were found.")

    if len(robust_policies) == 0:
        raise RuntimeError("No re-optimized future policies with revenue values were found.")

    if len(historical_future_policies) == 0:
        raise RuntimeError("No historical Pareto over projections policies were found.")

    historical_revenue_values = finite_values(
        [historical_revenue[pid] for pid in historical_policies]
    )

    robust_revenue_values = finite_values(
        [robust_revenue[pid] for pid in robust_policies]
    )

    historical_norm = Normalize(
        vmin=float(np.nanmin(historical_revenue_values)),
        vmax=float(np.nanmax(historical_revenue_values))
    )

    robust_norm = Normalize(
        vmin=float(np.nanmin(robust_revenue_values)),
        vmax=float(np.nanmax(robust_revenue_values))
    )

    historical_cmap = plt.cm.PuBu
    robust_cmap = plt.cm.OrRd
    historical_future_color = "0.55"
    historical_future_alpha = 0.45

    historical_order = sorted(
        historical_policies,
        key=lambda pid: historical_revenue[pid]
    )

    robust_order = sorted(
        robust_policies,
        key=lambda pid: robust_revenue[pid]
    )

    historical_future_order = sorted(historical_future_policies)

    fig, axes = plt.subplots(
        5,
        2,
        figsize=(12, 14),
        sharex=True
    )

    axes[0, 0].set_title(
        "Historical Conditions",
        fontsize=12.5,
        fontweight="bold"
    )

    axes[0, 1].set_title(
        "Future Scenarios",
        fontsize=12.5,
        fontweight="bold"
    )

    panel = 0

    for row, var_name in enumerate(VAR_ORDER):
        ax_hist = axes[row, 0]
        ax_future = axes[row, 1]

        plot_curves(
            ax_hist,
            historical_future,
            historical_future_order,
            historical_revenue,
            historical_norm,
            historical_cmap,
            var_name,
            fixed_color=historical_future_color,
            linewidth=0.9,
            alpha=historical_future_alpha,
            zorder=1,
            linestyle="-"
        )

        plot_curves(
            ax_hist,
            historical,
            historical_order,
            historical_revenue,
            historical_norm,
            historical_cmap,
            var_name,
            linewidth=1.05,
            alpha=0.88,
            zorder=3
        )

        plot_curves(
            ax_future,
            historical_future,
            historical_future_order,
            historical_revenue,
            historical_norm,
            historical_cmap,
            var_name,
            fixed_color=historical_future_color,
            linewidth=0.9,
            alpha=historical_future_alpha,
            zorder=1,
            linestyle="-"
        )

        plot_curves(
            ax_future,
            robust_future,
            robust_order,
            robust_revenue,
            robust_norm,
            robust_cmap,
            var_name,
            linewidth=1.05,
            alpha=0.88,
            zorder=3
        )

        if var_name == "hydro":
            plot_net_demand(
                ax_hist,
                historical,
                historical_order,
                label=True
            )

            plot_net_demand(
                ax_future,
                robust_future,
                robust_order,
                label=True
            )

            for ax in (ax_hist, ax_future):
                ax.legend(
                    frameon=False,
                    fontsize=NET_DEMAND_FONT_SIZE,
                    loc="upper left",
                    bbox_to_anchor=(0.12, 1.0),
                    borderaxespad=0.2
                )

        if var_name == "net_sales":
            ax_hist.axhline(
                0,
                color="black",
                linestyle="--",
                linewidth=0.9
            )

            ax_future.axhline(
                0,
                color="black",
                linestyle="--",
                linewidth=0.9
            )

        set_row_ylim(
            ax_hist,
            ax_future,
            [
                (historical, historical_order),
                (historical_future, historical_future_order),
                (robust_future, robust_order),
            ],
            var_name
        )

        for ax in [ax_hist, ax_future]:
            ax.set_ylabel(
                VAR_LABELS[var_name],
                fontsize=AXIS_LABEL_FONT_SIZE
            )

            ax.grid(alpha=0.2)
            ax.set_xlim(1, DAYS_PER_YEAR)
            ax.set_xticks(MONTH_TICKS)
            ax.tick_params(axis="both", which="major", labelsize=TICK_LABEL_FONT_SIZE)
            ax.tick_params(axis="x", bottom=(row == len(VAR_ORDER) - 1), labelbottom=(row == len(VAR_ORDER) - 1))
            # Pruning boundary ticks prevents touching rows from sharing overlapping numbers.
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, prune="both"))
            if var_name in SD_VARIABLES:
                ax.yaxis.set_major_formatter(FuncFormatter(format_million_dollars))
            ax.yaxis.get_offset_text().set_fontsize(TICK_LABEL_FONT_SIZE)

            ax.text(
                0.02,
                0.92,
                "({})".format(chr(97 + panel)),
                transform=ax.transAxes,
                fontsize=PANEL_LABEL_FONT_SIZE,
                fontweight="bold",
                ha="left",
                va="top"
            )

            panel += 1

            if row == len(VAR_ORDER) - 1:
                ax.set_xticklabels(MONTH_LABELS)
            else:
                ax.set_xticklabels([])

    fig.subplots_adjust(
        left=0.16,
        right=0.98,
        top=0.92,
        bottom=0.18,
        wspace=0,
        hspace=0
    )

    hist_colorbar_axis = fig.add_axes([0.18, 0.050, 0.30, 0.018])
    robust_colorbar_axis = fig.add_axes([0.56, 0.050, 0.30, 0.018])

    hist_scalar_mappable = ScalarMappable(
        norm=historical_norm,
        cmap=historical_cmap
    )
    hist_scalar_mappable.set_array([])

    hist_colorbar = fig.colorbar(
        hist_scalar_mappable,
        cax=hist_colorbar_axis,
        orientation="horizontal"
    )

    hist_colorbar.set_label(
        "Historical BPA revenue ($M)",
        fontsize=13
    )
    hist_colorbar.ax.tick_params(labelsize=12)

    robust_scalar_mappable = ScalarMappable(
        norm=robust_norm,
        cmap=robust_cmap
    )
    robust_scalar_mappable.set_array([])

    robust_colorbar = fig.colorbar(
        robust_scalar_mappable,
        cax=robust_colorbar_axis,
        orientation="horizontal"
    )

    robust_colorbar.set_label(
        "Re-optimized BPA revenue ($M)",
        fontsize=13
    )
    robust_colorbar.ax.tick_params(labelsize=12)

    gray_legend_handle = [
        Line2D(
            [],
            [],
            color=historical_future_color,
            linewidth=2.8,
            alpha=0.80,
            linestyle="-",
            label="Historical Pareto over future scenarios"
        )
    ]

    gray_legend = fig.legend(
        handles=gray_legend_handle,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.095),
        ncol=1,
        frameon=False,
        fontsize=14
    )
    for text in gray_legend.get_texts():
        text.set_color("black")

    fig.suptitle(
        "Energy outcomes for historical Pareto and re-optimized Pareto policy sets",
        fontsize=15,
        y=0.975
    )

    output_png = os.path.join(
        OUT_DIR,
        "hydro_energy_5x2_historical_pareto_vs_robust_future_shared_cmap.png"
    )

    output_pdf = os.path.join(
        OUT_DIR,
        "hydro_energy_5x2_historical_pareto_vs_robust_future_shared_cmap.pdf"
    )

    # Apply last so later axis formatting cannot restore the right-column numbers.
    for ax in axes[:, 1]:
        ax.set_ylabel("")
        ax.yaxis.set_major_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="y", which="both", labelleft=False, labelright=False)
        ax.yaxis.get_offset_text().set_visible(False)

    fig.savefig(output_png, dpi=300, bbox_inches="tight")

    if SAVE_PDF:
        fig.savefig(output_pdf, dpi=600, bbox_inches="tight")

    plt.close(fig)

    print("Saved:")
    print(" ", output_png)

    if SAVE_PDF:
        print(" ", output_pdf)

    print("Historical revenue color scale:")
    print(
        "  BPA revenue = {:.2f} to {:.2f} $M".format(
            float(np.nanmin(historical_revenue_values)),
            float(np.nanmax(historical_revenue_values))
        )
    )

    print("Re-optimized revenue color scale:")
    print(
        "  BPA revenue = {:.2f} to {:.2f} $M".format(
            float(np.nanmin(robust_revenue_values)),
            float(np.nanmax(robust_revenue_values))
        )
    )

    print("Historical Pareto policies plotted:", len(historical_policies))
    print("Historical Pareto over projections policies plotted:", len(historical_future_policies))
    print("Re-optimized future policies plotted:", len(robust_policies))


# =========================================================
# MAIN
# =========================================================

def main():
    print("Plot revision:", PLOT_REVISION)
    print("Layout: hspace=0, wspace=0; two-line y labels and enlarged Net demand legend.")
    print("Historical Pareto directory:", HISTORICAL_PARETO_DIR)
    print("Historical Pareto over projections directory:", HISTORICAL_FUTURE_DIR)
    print("Re-optimized future directory:", ROBUST_FUTURE_DIR)
    print("Historical objective file:", HISTORICAL_PARETO_OBJECTIVES_FILE)
    print("Output directory:", OUT_DIR)
    print("Cache path:", CACHE_PATH)
    print("FORCE_REBUILD_CACHE:", FORCE_REBUILD_CACHE)
    print("Display: Sep 1-Aug 31; PNW unchanged, only SD seasonal means reordered.")
    print("Averaging periods retained: PNW 10 years; SD 9 years.")

    processed = load_or_build_processed_data()

    print("Historical Pareto policies cached:", len(processed["historical"]))
    print("Historical Pareto over projections policies cached:", len(processed["historical_future"]))
    print("Re-optimized future policies cached:", len(processed["robust_future"]))
    print("Historical revenue values cached:", len(processed["historical_revenue"]))
    print("Re-optimized revenue values cached:", len(processed["robust_revenue"]))

    make_figure(processed)

    print("Done.")
    print("Processed cache:", CACHE_PATH)


if __name__ == "__main__":
    main()
