#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
storage_system_historical_pareto_vs_robust_future.py

Creates a 4x4 storage/system-variable diagnostic figure comparing:

  - Historical Pareto-optimal policies evaluated over historical conditions
  - Historical Pareto-optimal policies evaluated over future scenarios
  - Re-optimized Pareto-optimal policies evaluated over future scenarios

Figure layout:
  column 1: historical-policy storage over historical conditions
  column 2: re-optimized-policy storage over future scenarios
  column 3: historical-policy system variables over historical conditions
  column 4: re-optimized-policy system variables over future scenarios

Historical policies over historical conditions use blue BPA-revenue shades.
Re-optimized policies over future scenarios use red BPA-revenue shades.
Historical policies over future scenarios are shown in gray in all panels.

The script caches only processed seasonal curves and revenue values so that
future figure formatting changes do not require rereading all raw files.

Raw daily files are already Sep 1-Aug 31 ordered. Remove an initialization
row when present and average the next ten complete water years directly.
"""

import os
import pickle
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.ticker import MaxNLocator, NullFormatter


# =========================================================
# CONFIG
# =========================================================

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT",
    "/project/quinnlab/ss9vz/CRB_Opt1"
)

HISTORICAL_DIR = os.environ.get(
    "HISTORICAL_DIR",
    os.path.join(PROJECT_ROOT, "over_historical_data")
)

FUTURE_DIR = os.environ.get(
    "FUTURE_DIR",
    os.path.join(PROJECT_ROOT, "previous_over_all")
)

HISTORICAL_FUTURE_DIR = os.environ.get(
    "HISTORICAL_FUTURE_DIR",
    os.path.join(PROJECT_ROOT, "resimulate_over_all")
)

OUT_DIR = os.environ.get(
    "FIG_OUT_DIR",
    os.path.join(FUTURE_DIR, "Figures", "Storage_System_OptimizedComparison")
)

CACHE_DIR = os.environ.get(
    "FIG_CACHE_DIR",
    os.path.join(OUT_DIR, "cache")
)

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

CACHE_VERSION = 3
FORCE_REBUILD_CACHE = os.environ.get(
    "FORCE_REBUILD_CACHE", "0"
).strip().lower() in {"1", "true", "yes", "y"}
SAVE_PDF = True
PLOT_REVISION = "fig8-zero-row-gaps-touching-column-pairs-2"

AXIS_LABEL_FONT_SIZE = 14
TICK_LABEL_FONT_SIZE = 13
PANEL_LABEL_FONT_SIZE = 14
IN_PANEL_LABEL_FONT_SIZE = 12.5
LEGEND_FONT_SIZE = 14
COLORBAR_LABEL_FONT_SIZE = 14
COLORBAR_TICK_FONT_SIZE = 12.5

CACHE_PATH = os.path.join(
    CACHE_DIR,
    "storage_system_historical_pareto_vs_robust_future_water_year_full10.pkl"
)

OUT_PNG = os.path.join(
    OUT_DIR,
    "storage_system_historical_pareto_vs_robust_future_water_year.png"
)

OUT_PDF = os.path.join(
    OUT_DIR,
    "storage_system_historical_pareto_vs_robust_future_water_year.pdf"
)

# Historical Pareto set has 52 policies; re-optimized future Pareto set has 41.
HISTORICAL_POLICY_IDS = list(range(52))
FUTURE_POLICY_IDS = list(range(41))

FUTURE_SCENARIO_START = 0
FUTURE_NUM_SCENARIOS = 291
HISTORICAL_SCENARIO_ID = 2

DAYS_PER_YEAR = 365
YEARS_TO_USE = 10
ROWS_TO_USE = YEARS_TO_USE * DAYS_PER_YEAR

STORAGE_COLS = [2, 5, 9, 12]
RES_NAMES = ["LIB", "HGH", "GCL", "DWR"]

SYSTEM_NAMES = [
    "GCL Inflow",
    "Powerflow",
    "Spills",
    "Vancouver WL"
]

SYSTEM_YLABELS = [
    "GCL Inflow\n(cfs)",
    "Powerflow\n(cfs)",
    "Spills\n(cfs)",
    "Vancouver Water Level\n(ft)"
]

SYSTEM_COLS = [9, 9, 9, 0]

SEASONAL_YEAR_START_MONTH = "Sep"
MONTH_TICKS = [15, 106, 196, 288]
MONTH_LABELS = ["Sep", "Dec", "Mar", "Jun"]

OBJECTIVE_REVENUE_ROW = 2


# =========================================================
# FILE PATTERNS
# =========================================================

HIST_STORAGE_PATTERN = os.path.join(
    HISTORICAL_DIR,
    "policy{policy}",
    "storage_hyssr{scenario}.txt"
)

HIST_SYSTEM_PATTERNS = [
    os.path.join(HISTORICAL_DIR, "policy{policy}", "total_inflow{scenario}.txt"),
    os.path.join(HISTORICAL_DIR, "policy{policy}", "powerflow_hyssr{scenario}.txt"),
    os.path.join(HISTORICAL_DIR, "policy{policy}", "spill_hyssr{scenario}.txt"),
    os.path.join(HISTORICAL_DIR, "policy{policy}", "flood_level_sim{scenario}.txt"),
]

HIST_OBJECTIVES_PATTERN = os.path.join(
    HISTORICAL_DIR,
    "policy{policy}",
    "objectives{scenario}.txt"
)

HIST_PARETO_FILE = os.path.join(
    HISTORICAL_DIR,
    "pareto_front_resimulated_historical.txt"
)

FUTURE_STORAGE_PATTERN = os.path.join(
    FUTURE_DIR,
    "policy{policy}",
    "storage_hyssr{scenario}.txt"
)

FUTURE_SYSTEM_PATTERNS = [
    os.path.join(FUTURE_DIR, "policy{policy}", "total_inflow{scenario}.txt"),
    os.path.join(FUTURE_DIR, "policy{policy}", "powerflow_hyssr{scenario}.txt"),
    os.path.join(FUTURE_DIR, "policy{policy}", "spill_hyssr{scenario}.txt"),
    os.path.join(FUTURE_DIR, "policy{policy}", "flood_level_sim{scenario}.txt"),
]

HIST_FUTURE_STORAGE_PATTERN = os.path.join(
    HISTORICAL_FUTURE_DIR,
    "policy{policy}",
    "storage_hyssr{scenario}.txt"
)

HIST_FUTURE_SYSTEM_PATTERNS = [
    os.path.join(HISTORICAL_FUTURE_DIR, "policy{policy}", "total_inflow{scenario}.txt"),
    os.path.join(HISTORICAL_FUTURE_DIR, "policy{policy}", "powerflow_hyssr{scenario}.txt"),
    os.path.join(HISTORICAL_FUTURE_DIR, "policy{policy}", "spill_hyssr{scenario}.txt"),
    os.path.join(HISTORICAL_FUTURE_DIR, "policy{policy}", "flood_level_sim{scenario}.txt"),
]

FUTURE_OBJECTIVES_PATTERN = os.path.join(
    FUTURE_DIR,
    "policy{policy}",
    "objectives{scenario}.txt"
)

FUTURE_PARETO_FILE = os.path.join(
    FUTURE_DIR,
    "pareto_front.txt"
)


# =========================================================
# HELPERS
# =========================================================

def safe_read_txt(path, comma_ok=False):
    if path is None or not os.path.exists(path):
        return None

    try:
        if comma_ok:
            return pd.read_csv(
                path,
                header=None,
                sep=r",|\s+|\t+",
                engine="python"
            )

        return pd.read_csv(
            path,
            header=None,
            sep=r"\s+|\t+",
            engine="python"
        )

    except Exception as e:
        print("Failed reading:", path, "error:", e)
        return None


def trim_df(df):
    if df is None or df.shape[0] == 0:
        return None

    if df.shape[1] > 1 and df.iloc[:, -1].isna().all():
        df = df.iloc[:, :-1]

    if (df.shape[0] % DAYS_PER_YEAR) == 1:
        df = df.iloc[1:, :].reset_index(drop=True)

    # Keep the existing helper name so all original callers stay unchanged.
    # Remaining rows start Sep 1; no calendar trimming or rotation is needed.
    if df.shape[0] < ROWS_TO_USE:
        print(
            "WARNING: need {} daily rows for ten water years, got {}; "
            "skipping this time series.".format(ROWS_TO_USE, df.shape[0])
        )
        return None

    return df.iloc[:ROWS_TO_USE].reset_index(drop=True)


def seasonal_mean_curve(series):
    x = np.asarray(series, dtype=float)

    years = len(x) // DAYS_PER_YEAR
    if years <= 0:
        return None

    x = x[:years * DAYS_PER_YEAR]
    mat = x.reshape(years, DAYS_PER_YEAR)

    if np.all(~np.isfinite(mat)):
        return None

    return np.nanmean(mat, axis=0)


def load_trimmed_column(path, col):
    df = trim_df(safe_read_txt(path))

    if df is None or col >= df.shape[1]:
        return None

    return pd.to_numeric(
        df.iloc[:, col],
        errors="coerce"
    ).to_numpy(dtype=float)


def mean_curve(curves):
    curves = [c for c in curves if c is not None]

    if len(curves) == 0:
        return None

    return np.nanmean(np.vstack(curves), axis=0)


def signed_revenue_to_positive(value):
    if not np.isfinite(value):
        return np.nan
    return -float(value) if float(value) < 0 else float(value)


def read_objective_revenue(path):
    df = safe_read_txt(path, comma_ok=True)

    if df is None:
        return np.nan

    vals = pd.to_numeric(
        pd.Series(df.values.ravel()),
        errors="coerce"
    ).to_numpy(dtype=float)

    vals = vals[np.isfinite(vals)]

    if len(vals) <= OBJECTIVE_REVENUE_ROW:
        return np.nan

    return signed_revenue_to_positive(vals[OBJECTIVE_REVENUE_ROW])


def read_pareto_revenues(path):
    if not os.path.exists(path):
        return {}

    try:
        df = pd.read_csv(path, header=None, sep=r",|\s+|\t+", engine="python")
    except Exception as e:
        print("Failed reading pareto file:", path, "error:", e)
        return {}

    if df.shape[1] < 3:
        return {}

    revenue = {}

    for i in range(df.shape[0]):
        rev = pd.to_numeric(df.iloc[i, OBJECTIVE_REVENUE_ROW], errors="coerce")
        revenue[i] = signed_revenue_to_positive(float(rev))

    return revenue


def padded_limits(values, pad_frac=0.04):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]

    if arr.size == 0:
        return None

    lo = float(np.nanmin(arr))
    hi = float(np.nanmax(arr))

    if lo == hi:
        pad = 1.0 if lo == 0 else abs(lo) * 0.05
    else:
        pad = (hi - lo) * pad_frac

    return lo - pad, hi + pad


def curve_values(data, group_name, row):
    vals = []

    for policy_data in data.values():
        curve = policy_data[group_name][row]
        if curve is None:
            continue
        vals.extend(curve[np.isfinite(curve)].tolist())

    return vals


# =========================================================
# DATA LOADING
# =========================================================

def load_historical_policy(pid):
    storage_curves = [None] * 4
    system_curves = [None] * 4

    storage_path = HIST_STORAGE_PATTERN.format(
        policy=pid,
        scenario=HISTORICAL_SCENARIO_ID
    )

    df = trim_df(safe_read_txt(storage_path))

    if df is not None:
        for i, col in enumerate(STORAGE_COLS):
            if col < df.shape[1]:
                vals = pd.to_numeric(
                    df.iloc[:, col],
                    errors="coerce"
                ).to_numpy(dtype=float)
                storage_curves[i] = seasonal_mean_curve(vals)

    for i, pattern in enumerate(HIST_SYSTEM_PATTERNS):
        path = pattern.format(
            policy=pid,
            scenario=HISTORICAL_SCENARIO_ID
        )

        series = load_trimmed_column(path, SYSTEM_COLS[i])
        if series is not None:
            system_curves[i] = seasonal_mean_curve(series)

    if all(c is None for c in storage_curves) and all(c is None for c in system_curves):
        return None

    return {
        "storage": storage_curves,
        "system": system_curves
    }


def load_future_policy_from_patterns(pid, storage_pattern, system_patterns):
    storage_lists = [[] for _ in range(4)]
    system_lists = [[] for _ in range(4)]

    for scenario in range(FUTURE_SCENARIO_START, FUTURE_SCENARIO_START + FUTURE_NUM_SCENARIOS):
        storage_path = storage_pattern.format(
            policy=pid,
            scenario=scenario
        )

        df = trim_df(safe_read_txt(storage_path))

        if df is not None:
            for i, col in enumerate(STORAGE_COLS):
                if col < df.shape[1]:
                    vals = pd.to_numeric(
                        df.iloc[:, col],
                        errors="coerce"
                    ).to_numpy(dtype=float)
                    curve = seasonal_mean_curve(vals)
                    if curve is not None:
                        storage_lists[i].append(curve)

        for i, pattern in enumerate(system_patterns):
            path = pattern.format(
                policy=pid,
                scenario=scenario
            )

            series = load_trimmed_column(path, SYSTEM_COLS[i])
            if series is not None:
                curve = seasonal_mean_curve(series)
                if curve is not None:
                    system_lists[i].append(curve)

    storage_curves = [mean_curve(curves) for curves in storage_lists]
    system_curves = [mean_curve(curves) for curves in system_lists]

    if all(c is None for c in storage_curves) and all(c is None for c in system_curves):
        return None

    return {
        "storage": storage_curves,
        "system": system_curves
    }


def load_historical_future_policy(pid):
    return load_future_policy_from_patterns(
        pid,
        HIST_FUTURE_STORAGE_PATTERN,
        HIST_FUTURE_SYSTEM_PATTERNS
    )


def load_future_policy(pid):
    return load_future_policy_from_patterns(
        pid,
        FUTURE_STORAGE_PATTERN,
        FUTURE_SYSTEM_PATTERNS
    )


def load_historical_data():
    data = {}

    for i, pid in enumerate(HISTORICAL_POLICY_IDS, start=1):
        print(
            "Reading historical-policy data {} ({}/{})".format(
                pid,
                i,
                len(HISTORICAL_POLICY_IDS)
            )
        )

        policy_data = load_historical_policy(pid)

        if policy_data is not None:
            data[pid] = policy_data

    return data


def load_historical_future_data():
    data = {}

    for i, pid in enumerate(HISTORICAL_POLICY_IDS, start=1):
        print(
            "Reading historical-policy over future scenarios data {} ({}/{})".format(
                pid,
                i,
                len(HISTORICAL_POLICY_IDS)
            )
        )

        policy_data = load_historical_future_policy(pid)

        if policy_data is not None:
            data[pid] = policy_data

    return data


def load_future_data():
    data = {}

    for i, pid in enumerate(FUTURE_POLICY_IDS, start=1):
        print(
            "Reading re-optimized future-policy data {} ({}/{})".format(
                pid,
                i,
                len(FUTURE_POLICY_IDS)
            )
        )

        policy_data = load_future_policy(pid)

        if policy_data is not None:
            data[pid] = policy_data

    return data


def load_historical_revenue():
    revenue = {}

    for pid in HISTORICAL_POLICY_IDS:
        path = HIST_OBJECTIVES_PATTERN.format(
            policy=pid,
            scenario=HISTORICAL_SCENARIO_ID
        )
        revenue[pid] = read_objective_revenue(path)

    missing = [p for p, v in revenue.items() if not np.isfinite(v)]

    if len(missing) > 0:
        pareto_revenue = read_pareto_revenues(HIST_PARETO_FILE)
        for pid in missing:
            if pid in pareto_revenue:
                revenue[pid] = pareto_revenue[pid]

    return revenue


def load_future_revenue():
    revenue = {}

    for pid in FUTURE_POLICY_IDS:
        vals = []

        for scenario in range(FUTURE_SCENARIO_START, FUTURE_SCENARIO_START + FUTURE_NUM_SCENARIOS):
            path = FUTURE_OBJECTIVES_PATTERN.format(
                policy=pid,
                scenario=scenario
            )

            rev = read_objective_revenue(path)
            if np.isfinite(rev):
                vals.append(rev)

        if len(vals) > 0:
            revenue[pid] = float(np.nanmean(vals))
        else:
            revenue[pid] = np.nan

    missing = [p for p, v in revenue.items() if not np.isfinite(v)]

    if len(missing) > 0:
        pareto_revenue = read_pareto_revenues(FUTURE_PARETO_FILE)
        for pid in missing:
            if pid in pareto_revenue:
                revenue[pid] = pareto_revenue[pid]

    return revenue


# =========================================================
# CACHE
# =========================================================

def cache_metadata():
    return {
        "cache_version": CACHE_VERSION,
        "historical_dir": HISTORICAL_DIR,
        "future_dir": FUTURE_DIR,
        "historical_future_dir": HISTORICAL_FUTURE_DIR,
        "historical_policy_ids": HISTORICAL_POLICY_IDS,
        "future_policy_ids": FUTURE_POLICY_IDS,
        "future_scenario_start": FUTURE_SCENARIO_START,
        "future_num_scenarios": FUTURE_NUM_SCENARIOS,
        "historical_scenario_id": HISTORICAL_SCENARIO_ID,
        "days_per_year": DAYS_PER_YEAR,
        "years_to_use": YEARS_TO_USE,
        "rows_to_use": ROWS_TO_USE,
        "seasonal_year_start_month": SEASONAL_YEAR_START_MONTH,
        "processing": "drop_optional_initial_row_then_first_3650_no_rotation",
        "storage_cols": STORAGE_COLS,
        "system_cols": SYSTEM_COLS,
        "hist_storage_pattern": HIST_STORAGE_PATTERN,
        "future_storage_pattern": FUTURE_STORAGE_PATTERN,
        "hist_future_storage_pattern": HIST_FUTURE_STORAGE_PATTERN,
        "hist_system_patterns": HIST_SYSTEM_PATTERNS,
        "future_system_patterns": FUTURE_SYSTEM_PATTERNS,
        "hist_future_system_patterns": HIST_FUTURE_SYSTEM_PATTERNS,
        "hist_objectives_pattern": HIST_OBJECTIVES_PATTERN,
        "future_objectives_pattern": FUTURE_OBJECTIVES_PATTERN,
    }


def metadata_matches(cached):
    return cached.get("metadata", {}) == cache_metadata()


def build_processed_data():
    print("Loading historical-policy revenue values...")
    historical_revenue = load_historical_revenue()

    print("Loading re-optimized future-policy revenue values...")
    future_revenue = load_future_revenue()

    print("Loading historical-policy seasonal curves...")
    historical_data = load_historical_data()

    print("Loading historical-policy over future-scenarios seasonal curves...")
    historical_future_data = load_historical_future_data()

    print("Loading re-optimized future-policy seasonal curves...")
    future_data = load_future_data()

    processed = {
        "metadata": cache_metadata(),
        "historical_revenue": historical_revenue,
        "future_revenue": future_revenue,
        "historical_data": historical_data,
        "historical_future_data": historical_future_data,
        "future_data": future_data
    }

    tmp_path = CACHE_PATH + ".tmp"

    try:
        with open(tmp_path, "wb") as f:
            pickle.dump(processed, f, protocol=pickle.HIGHEST_PROTOCOL)

        os.replace(tmp_path, CACHE_PATH)

        print("Saved processed cache:")
        print(" ", CACHE_PATH)

    except OSError as e:
        print("WARNING: could not save processed cache.")
        print("Cache error:", e)
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    return processed


def save_processed_cache(processed):
    tmp_path = CACHE_PATH + ".tmp"

    try:
        with open(tmp_path, "wb") as f:
            pickle.dump(processed, f, protocol=pickle.HIGHEST_PROTOCOL)

        os.replace(tmp_path, CACHE_PATH)

        print("Saved processed cache:")
        print(" ", CACHE_PATH)

    except OSError as e:
        print("WARNING: could not save processed cache.")
        print("Cache error:", e)
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def ensure_historical_future_data(processed):
    if len(processed.get("historical_future_data", {})) > 0:
        return processed

    print(
        "Cached data is missing historical policies over future scenarios; "
        "loading only that gray comparison layer..."
    )

    processed["historical_future_data"] = load_historical_future_data()
    save_processed_cache(processed)

    return processed


def load_or_build_processed_data():
    if os.path.exists(CACHE_PATH) and not FORCE_REBUILD_CACHE:
        print("Checking processed cache:")
        print(" ", CACHE_PATH)

        try:
            with open(CACHE_PATH, "rb") as f:
                cached = pickle.load(f)

            if metadata_matches(cached):
                cached = ensure_historical_future_data(cached)
                print("Using processed cache.")
                return cached

            print("Cache metadata changed. Rebuilding...")

        except Exception as e:
            print("Could not load processed cache. Rebuilding...")
            print("Cache error:", e)

    return build_processed_data()


# =========================================================
# PLOTTING
# =========================================================

def plot_policy_curves(
    ax,
    data,
    revenue,
    policy_order,
    norm,
    cmap,
    group_name,
    row,
    fixed_color=None,
    linewidth=1.0,
    alpha=0.82,
    zorder=3
):
    x = np.arange(1, DAYS_PER_YEAR + 1)

    for pid in policy_order:
        if pid not in data:
            continue

        if fixed_color is None:
            if pid not in revenue or not np.isfinite(revenue[pid]):
                continue

            color = cmap(norm(revenue[pid]))
        else:
            color = fixed_color

        curve = data[pid][group_name][row]

        if curve is None:
            continue

        ax.plot(
            x,
            curve,
            color=color,
            lw=linewidth,
            alpha=alpha,
            zorder=zorder
        )


def apply_shared_row_limits(axes, historical_data, historical_future_data, future_data):
    for row in range(4):
        storage_vals = []
        storage_vals.extend(curve_values(historical_data, "storage", row))
        storage_vals.extend(curve_values(historical_future_data, "storage", row))
        storage_vals.extend(curve_values(future_data, "storage", row))

        storage_lims = padded_limits(storage_vals, pad_frac=0.04)
        if storage_lims is not None:
            axes[row, 0].set_ylim(*storage_lims)
            axes[row, 1].set_ylim(*storage_lims)

        system_vals = []
        system_vals.extend(curve_values(historical_data, "system", row))
        system_vals.extend(curve_values(historical_future_data, "system", row))
        system_vals.extend(curve_values(future_data, "system", row))

        system_lims = padded_limits(system_vals, pad_frac=0.04)
        if system_lims is not None:
            axes[row, 2].set_ylim(*system_lims)
            axes[row, 3].set_ylim(*system_lims)


def make_figure(processed):
    historical_data = processed["historical_data"]
    historical_future_data = processed["historical_future_data"]
    future_data = processed["future_data"]
    historical_revenue = processed["historical_revenue"]
    future_revenue = processed["future_revenue"]

    historical_policies = [
        p for p in HISTORICAL_POLICY_IDS
        if p in historical_data and p in historical_revenue and np.isfinite(historical_revenue[p])
    ]

    future_policies = [
        p for p in FUTURE_POLICY_IDS
        if p in future_data and p in future_revenue and np.isfinite(future_revenue[p])
    ]

    historical_future_policies = [
        p for p in HISTORICAL_POLICY_IDS
        if p in historical_future_data
    ]

    if len(historical_policies) == 0:
        raise RuntimeError("No historical policies with both data and revenue were found.")

    if len(future_policies) == 0:
        raise RuntimeError("No re-optimized future policies with both data and revenue were found.")

    if len(historical_future_policies) == 0:
        raise RuntimeError("No historical policies over future scenarios were found.")

    historical_revenue_values = np.asarray(
        [historical_revenue[p] for p in historical_policies],
        dtype=float
    )

    historical_revenue_values = historical_revenue_values[np.isfinite(historical_revenue_values)]

    future_revenue_values = np.asarray(
        [future_revenue[p] for p in future_policies],
        dtype=float
    )

    future_revenue_values = future_revenue_values[np.isfinite(future_revenue_values)]

    historical_norm = Normalize(
        vmin=float(np.nanmin(historical_revenue_values)),
        vmax=float(np.nanmax(historical_revenue_values))
    )

    future_norm = Normalize(
        vmin=float(np.nanmin(future_revenue_values)),
        vmax=float(np.nanmax(future_revenue_values))
    )

    historical_cmap = plt.cm.PuBu
    future_cmap = plt.cm.OrRd
    historical_future_color = "0.55"
    historical_future_alpha = 0.45

    historical_order = sorted(historical_policies, key=lambda p: historical_revenue[p])
    future_order = sorted(future_policies, key=lambda p: future_revenue[p])
    historical_future_order = sorted(historical_future_policies)

    fig = plt.figure(figsize=(18, 12))
    # Close each column pair independently, retaining space for the system y labels.
    groups = GridSpec(
        1, 2,
        left=0.065,
        right=0.985,
        top=0.90,
        bottom=0.19,
        wspace=0.22
    )
    axes = np.empty((4, 4), dtype=object)
    pairs = [
        GridSpecFromSubplotSpec(4, 2, subplot_spec=groups[0, group], hspace=0, wspace=0)
        for group in range(2)
    ]
    for row in range(4):
        for col in range(4):
            axes[row, col] = fig.add_subplot(pairs[col // 2][row, col % 2])

    column_titles = [
        "Historical Storage",
        "Future Storage",
        "Historical System Variable",
        "Future System Variable"
    ]

    for col, title in enumerate(column_titles):
        axes[0, col].set_title(
            title,
            fontsize=13,
            fontweight="bold",
            pad=12
        )

    panel = 0

    for row in range(4):
        plot_policy_curves(
            axes[row, 0],
            historical_future_data,
            historical_revenue,
            historical_future_order,
            historical_norm,
            historical_cmap,
            "storage",
            row,
            fixed_color=historical_future_color,
            linewidth=0.9,
            alpha=historical_future_alpha,
            zorder=1
        )

        plot_policy_curves(
            axes[row, 0],
            historical_data,
            historical_revenue,
            historical_order,
            historical_norm,
            historical_cmap,
            "storage",
            row,
            linewidth=1.0,
            alpha=0.86,
            zorder=3
        )

        plot_policy_curves(
            axes[row, 1],
            historical_future_data,
            historical_revenue,
            historical_future_order,
            historical_norm,
            historical_cmap,
            "storage",
            row,
            fixed_color=historical_future_color,
            linewidth=0.9,
            alpha=historical_future_alpha,
            zorder=1
        )

        plot_policy_curves(
            axes[row, 1],
            future_data,
            future_revenue,
            future_order,
            future_norm,
            future_cmap,
            "storage",
            row,
            linewidth=1.0,
            alpha=0.86,
            zorder=3
        )

        plot_policy_curves(
            axes[row, 2],
            historical_future_data,
            historical_revenue,
            historical_future_order,
            historical_norm,
            historical_cmap,
            "system",
            row,
            fixed_color=historical_future_color,
            linewidth=0.9,
            alpha=historical_future_alpha,
            zorder=1
        )

        plot_policy_curves(
            axes[row, 2],
            historical_data,
            historical_revenue,
            historical_order,
            historical_norm,
            historical_cmap,
            "system",
            row,
            linewidth=1.0,
            alpha=0.86,
            zorder=3
        )

        plot_policy_curves(
            axes[row, 3],
            historical_future_data,
            historical_revenue,
            historical_future_order,
            historical_norm,
            historical_cmap,
            "system",
            row,
            fixed_color=historical_future_color,
            linewidth=0.9,
            alpha=historical_future_alpha,
            zorder=1
        )

        plot_policy_curves(
            axes[row, 3],
            future_data,
            future_revenue,
            future_order,
            future_norm,
            future_cmap,
            "system",
            row,
            linewidth=1.0,
            alpha=0.86,
            zorder=3
        )

        axes[row, 0].set_ylabel(
            "{} Storage\n(kAF)".format(RES_NAMES[row]),
            fontsize=AXIS_LABEL_FONT_SIZE,
            fontweight="bold"
        )

        axes[row, 2].set_ylabel(
            SYSTEM_YLABELS[row],
            fontsize=AXIS_LABEL_FONT_SIZE,
            fontweight="bold"
        )

        row_labels = [
            RES_NAMES[row],
            RES_NAMES[row],
            SYSTEM_NAMES[row],
            SYSTEM_NAMES[row]
        ]

        for col in range(4):
            ax = axes[row, col]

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

            ax.text(
                0.98,
                0.92,
                row_labels[col],
                transform=ax.transAxes,
                fontsize=IN_PANEL_LABEL_FONT_SIZE,
                ha="right",
                va="top"
            )

            panel += 1

            ax.set_xlim(1, DAYS_PER_YEAR)
            ax.set_xticks(MONTH_TICKS)
            ax.tick_params(axis="both", which="major", labelsize=TICK_LABEL_FONT_SIZE)
            ax.tick_params(axis="x", bottom=(row == 3), labelbottom=(row == 3))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.yaxis.get_offset_text().set_fontsize(TICK_LABEL_FONT_SIZE)

            if row == 3:
                ax.set_xticklabels(MONTH_LABELS)
            else:
                ax.set_xticklabels([])

            ax.grid(alpha=0.18)

    apply_shared_row_limits(axes, historical_data, historical_future_data, future_data)

    sm_hist = ScalarMappable(norm=historical_norm, cmap=historical_cmap)
    sm_hist.set_array([])

    cax_hist = fig.add_axes([0.24, 0.060, 0.24, 0.020])
    cbar_hist = fig.colorbar(sm_hist, cax=cax_hist, orientation="horizontal")
    cbar_hist.set_label("Historical BPA revenue ($M)", fontsize=COLORBAR_LABEL_FONT_SIZE)
    cbar_hist.ax.tick_params(labelsize=COLORBAR_TICK_FONT_SIZE)

    sm_future = ScalarMappable(norm=future_norm, cmap=future_cmap)
    sm_future.set_array([])

    cax_future = fig.add_axes([0.56, 0.060, 0.24, 0.020])
    cbar_future = fig.colorbar(sm_future, cax=cax_future, orientation="horizontal")
    cbar_future.set_label("Re-optimized BPA revenue ($M)", fontsize=COLORBAR_LABEL_FONT_SIZE)
    cbar_future.ax.tick_params(labelsize=COLORBAR_TICK_FONT_SIZE)

    gray_legend = [
        Line2D(
            [],
            [],
            color=historical_future_color,
            lw=2.5,
            alpha=0.80,
            label="Historical policies over future scenarios"
        )
    ]

    fig.legend(
        handles=gray_legend,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.095),
        frameon=False,
        fontsize=LEGEND_FONT_SIZE
    )

    fig.suptitle(
        "Historical and Future Storage/System Seasonal Time Series across Policies",
        fontsize=14,
        y=0.965
    )

    # Keep the shared scales and grids, but show numbers only in columns 1 and 3.
    for row in range(4):
        for col in (1, 3):
            ax = axes[row, col]
            ax.yaxis.set_major_formatter(NullFormatter())
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(axis="y", which="both", labelleft=False, labelright=False)
            ax.yaxis.get_offset_text().set_visible(False)

    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    print("Saved:")
    print(" ", OUT_PNG)

    if SAVE_PDF:
        fig.savefig(OUT_PDF, dpi=600, bbox_inches="tight")
        print(" ", OUT_PDF)

    plt.close(fig)

    print("Historical policies plotted:", len(historical_policies))
    print("Historical policies over future scenarios plotted:", len(historical_future_policies))
    print("Re-optimized future policies plotted:", len(future_policies))
    print(
        "Historical BPA revenue range:",
        float(np.nanmin(historical_revenue_values)),
        "to",
        float(np.nanmax(historical_revenue_values))
    )
    print(
        "Re-optimized BPA revenue range:",
        float(np.nanmin(future_revenue_values)),
        "to",
        float(np.nanmax(future_revenue_values))
    )


# =========================================================
# MAIN
# =========================================================

def main():
    print("Plot revision:", PLOT_REVISION)
    print("Layout: hspace=0; touching column pairs with a separate middle gutter.")
    print("Historical-policy directory:")
    print(" ", HISTORICAL_DIR)
    print("Re-optimized future-policy directory:")
    print(" ", FUTURE_DIR)
    print("Output directory:")
    print(" ", OUT_DIR)
    print("Cache path:")
    print(" ", CACHE_PATH)
    print("FORCE_REBUILD_CACHE:", FORCE_REBUILD_CACHE)

    processed = load_or_build_processed_data()

    print("Historical policies cached:", len(processed["historical_data"]))
    print("Re-optimized future policies cached:", len(processed["future_data"]))

    make_figure(processed)

    print("Done.")


if __name__ == "__main__":
    main()
