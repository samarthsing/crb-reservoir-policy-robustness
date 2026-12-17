#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
tda_rf_minus_tda_uf_four_panels_optimized_2x2

Creates a 2x2 diagnostic figure:

  (a) Historical TDA_UF hydrograph in black, with future-scenario
      TDA_UF hydrographs colored by their TDA_UF centroid.

  (b) Contour map of TDA_UF centroid day as a function of average
      temperature and average TDA_UF.

  (c) Historical-policy TDA_RF - TDA_UF over historical data.

  (d) Re-optimized-policy TDA_RF - TDA_UF over future scenarios.

Definitions:
  TDA_UF = TDA unregulated flow, read from inflow*.txt column 47.
  TDA_RF = TDA regulated flow, read from discharge_hyssr*.txt column 41.

Optimized-policy data:
  Historical Pareto policies evaluated over historical data:
    /project/quinnlab/ss9vz/CRB_Opt1/over_historical_data

  Historical Pareto policies evaluated over future climate scenarios:
    /project/quinnlab/ss9vz/CRB_Opt1/resimulate_over_all

  Re-optimized policies evaluated over future scenarios:
    /project/quinnlab/ss9vz/CRB_Opt1/previous_over_all

Coloring:
  - Panel (a) future scenarios are colored by TDA_UF centroid day using a
    reversed centroid colormap.
  - Panel (c) historical policies over historical conditions are colored by BPA revenue
    using a blue scale.
  - Panel (d) re-optimized policies over future scenarios are colored by BPA revenue
    using a red scale.
  - Historical policies over future scenarios are added to both bottom panels
    in gray.
  - Panel (b) uses the same centroid color scale as panel (a).

Caching:
  Saves processed seasonal curves so the figure can be remade without
  rereading all raw files.

Figure formatting:
  Enlarged axis labels, ticks, legends, annotations, and colorbar text.
  The policy legend is in the lower-left corner of panel (d), with wrapped
  entries. Titles and all data-processing/cache settings are unchanged.

Water-year convention:
  Daily inflow/release files are already Sep 1-Aug 31 ordered. Drop an
  initialization row when present, then average the next ten water years
  directly. The original circular centroid method uses Sep 1 as day 1.
"""

import os
import pickle
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable


# =========================================================
# CONFIG
# =========================================================

BASE_DIR = "."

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

HISTORICAL_PROJECTION_DIR = os.environ.get(
    "HISTORICAL_PROJECTION_DIR",
    os.path.join(PROJECT_ROOT, "resimulate_over_all")
)

OUT_DIR = os.environ.get(
    "FIG_OUT_DIR",
    os.path.join(FUTURE_DIR, "Figures", "TDASeasonality_Optimized")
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
PLOT_REVISION = "fig6-larger-text-lower-left-panel-d-legend-1"
AXIS_LABEL_FONT_SIZE = 14
TICK_LABEL_FONT_SIZE = 12
LEGEND_FONT_SIZE = 13
ANNOTATION_FONT_SIZE = 13
COLORBAR_LABEL_FONT_SIZE = 12.5
COLORBAR_TICK_FONT_SIZE = 12

CACHE_PATH = os.path.join(
    CACHE_DIR,
    "tda_rf_minus_tda_uf_four_panels_optimized_water_year_sep1_full10.pkl"
)

# Historical Pareto set has 52 policies; re-optimized future Pareto set has 41.
HISTORICAL_POLICY_IDS = list(range(52))
FUTURE_POLICY_IDS = list(range(41))

# Used only for panel (a) and panel (b). TDA_UF inputs should be identical
# across policies, but the script will fall back to the first policy with
# readable TDA_UF data.
POLICY_REF = 3

NUM_SCENARIOS = 291
SCENARIO_START = 0
HIST_SCENARIO_ID = 2

DAYS_PER_YEAR = 365
YEARS_TO_USE = 10
ROWS_TO_USE = YEARS_TO_USE * DAYS_PER_YEAR
SEASONAL_YEAR_START_MONTH = "Sep"
CENTROID_DAY_CONVENTION = "water_year_sep1"

TDA_UF_INFLOW_COL = 47
TDA_RELEASE_COL = 41

CLIMATE_SCENARIO_ID_OFFSET = 0

CLIMATE_PATTERN = os.environ.get(
    "CLIMATE_PATTERN",
    os.path.join(
        PROJECT_ROOT,
        "data",
        "climate_files",
        "datafiles",
        "ClimateFilesAll",
        "{scenario_id}",
        "synth_weather.txt"
    )
)

HISTORICAL_CLIMATE_PATH = os.environ.get(
    "HISTORICAL_CLIMATE_PATH",
    os.path.join(
        PROJECT_ROOT,
        "data",
        "optimize_four_1000",
        str(HIST_SCENARIO_ID),
        "synth_weather.txt"
    )
)

# Matches the previous TDA_UF centroid contour diagnostic.
TEMP_COLS = slice(0, 34, 2)
TEMP_START = 25 * 365 + 365 + 243
TEMP_N_DAYS = 10 * 365

FUTURE_INFLOW_PATTERN = os.path.join(
    FUTURE_DIR,
    "policy{policy}",
    "inflow{scenario}.txt"
)

FUTURE_RELEASE_PATTERN = os.path.join(
    FUTURE_DIR,
    "policy{policy}",
    "discharge_hyssr{scenario}.txt"
)

FUTURE_OBJECTIVES_PATTERN = os.path.join(
    FUTURE_DIR,
    "policy{policy}",
    "objectives{scenario}.txt"
)

HISTORICAL_INFLOW_PATTERN = os.path.join(
    HISTORICAL_DIR,
    "policy{policy}",
    "inflow{scenario}.txt"
)

HISTORICAL_RELEASE_PATTERN = os.path.join(
    HISTORICAL_DIR,
    "policy{policy}",
    "discharge_hyssr{scenario}.txt"
)

HISTORICAL_OBJECTIVES_PATTERN = os.path.join(
    HISTORICAL_DIR,
    "policy{policy}",
    "objectives{scenario}.txt"
)

HISTORICAL_PROJECTION_INFLOW_PATTERN = os.path.join(
    HISTORICAL_PROJECTION_DIR,
    "policy{policy}",
    "inflow{scenario}.txt"
)

HISTORICAL_PROJECTION_RELEASE_PATTERN = os.path.join(
    HISTORICAL_PROJECTION_DIR,
    "policy{policy}",
    "discharge_hyssr{scenario}.txt"
)

HISTORICAL_PARETO_FILE = os.path.join(
    HISTORICAL_DIR,
    "pareto_front_resimulated_historical.txt"
)

FUTURE_PARETO_FALLBACK_FILES = [
    os.path.join(FUTURE_DIR, "pareto_front.txt"),
    os.path.join(BASE_DIR, "pareto_front.txt"),
]

OBJECTIVE_REVENUE_ROW = 2

MONTH_LABELS = [
    "Sep", "Oct", "Nov", "Dec", "Jan", "Feb",
    "Mar", "Apr", "May", "Jun", "Jul", "Aug"
]

MONTH_TICKS = np.array(
    [15, 46, 76, 107, 138, 168, 197, 227, 258, 288, 319, 350]
)


# =========================================================
# HELPERS
# =========================================================

def scenario_ids():
    return range(SCENARIO_START, SCENARIO_START + NUM_SCENARIOS)


def climate_scenario_id(scenario):
    return scenario + CLIMATE_SCENARIO_ID_OFFSET


def safe_read(path):
    if not os.path.exists(path):
        return None

    try:
        return pd.read_csv(path, header=None, sep=r"\s+|\t+", engine="python")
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

    # Keep the helper name and original callers. Files already start Sep 1.
    # No calendar-year trimming or rotation is applied.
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

    if years == 0:
        return None

    x = x[:years * DAYS_PER_YEAR]
    mat = x.reshape(years, DAYS_PER_YEAR)

    if np.all(~np.isfinite(mat)):
        return None

    return np.nanmean(mat, axis=0)


def centroid_doy(seasonal):
    if seasonal is None:
        return np.nan

    s = np.asarray(seasonal, dtype=float)
    s[~np.isfinite(s)] = 0.0
    s[s < 0] = 0.0

    total = np.sum(s)

    if total <= 0:
        return np.nan

    weights = s / total
    theta = 2.0 * np.pi * (np.arange(DAYS_PER_YEAR) / DAYS_PER_YEAR)

    c = np.sum(weights * np.cos(theta))
    ss = np.sum(weights * np.sin(theta))

    angle = np.arctan2(ss, c)

    if angle < 0:
        angle += 2.0 * np.pi

    return float(1.0 + angle * DAYS_PER_YEAR / (2.0 * np.pi))


def finite_limits(values, pad_frac=0.04):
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


def fit_quadratic_surface(x, y, z):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)

    good = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)

    if np.sum(good) < 6:
        return None

    xg = x[good]
    yg = y[good]
    zg = z[good]

    x_mean = float(np.mean(xg))
    y_mean = float(np.mean(yg))
    x_std = float(np.std(xg))
    y_std = float(np.std(yg))

    if x_std == 0.0 or y_std == 0.0:
        return None

    xs = (xg - x_mean) / x_std
    ys = (yg - y_mean) / y_std

    design = np.column_stack([
        np.ones_like(xs),
        xs,
        ys,
        xs ** 2,
        xs * ys,
        ys ** 2
    ])

    beta, _, _, _ = np.linalg.lstsq(design, zg, rcond=None)

    zhat = design @ beta
    ss_res = np.sum((zg - zhat) ** 2)
    ss_tot = np.sum((zg - np.mean(zg)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else np.nan

    return {
        "beta": beta,
        "x_mean": x_mean,
        "y_mean": y_mean,
        "x_std": x_std,
        "y_std": y_std,
        "r2": float(r2)
    }


def predict_quadratic_surface(surface, x_grid, y_grid):
    beta = surface["beta"]
    xs = (x_grid - surface["x_mean"]) / surface["x_std"]
    ys = (y_grid - surface["y_mean"]) / surface["y_std"]

    return (
        beta[0]
        + beta[1] * xs
        + beta[2] * ys
        + beta[3] * xs ** 2
        + beta[4] * xs * ys
        + beta[5] * ys ** 2
    )


def load_column_series(path, col):
    df = trim_df(safe_read(path))

    if df is None:
        return None

    if col >= df.shape[1]:
        print(
            "Not enough columns:",
            path,
            "ncols=",
            df.shape[1],
            "needed=",
            col + 1
        )
        return None

    return pd.to_numeric(
        df.iloc[:, col],
        errors="coerce"
    ).to_numpy(dtype=float)


def load_tda_uf_series(path):
    return load_column_series(path, TDA_UF_INFLOW_COL)


def load_tda_release_series(path):
    return load_column_series(path, TDA_RELEASE_COL)


def load_average_temperature_from_path(path):
    if not os.path.exists(path):
        print("Missing climate file:", path)
        return np.nan

    data = safe_read(path)

    if data is None:
        return np.nan

    end = TEMP_START + TEMP_N_DAYS

    if data.shape[0] < end:
        print(
            "Climate file too short:",
            path,
            "nrows=",
            data.shape[0],
            "needed=",
            end
        )
        return np.nan

    temp_data = data.iloc[TEMP_START:end, TEMP_COLS]
    temp = temp_data.apply(pd.to_numeric, errors="coerce").mean(axis=1)

    return float(np.nanmean(temp.to_numpy(dtype=float)))


def load_average_temperature(scenario):
    scenario_id = climate_scenario_id(scenario)
    path = CLIMATE_PATTERN.format(scenario_id=scenario_id)

    return load_average_temperature_from_path(path)


def signed_revenue_to_positive(value):
    if not np.isfinite(value):
        return np.nan

    # The BPA revenue objective is usually stored as negative because it is a
    # maximization objective in a minimization formulation.
    return -float(value) if value < 0 else float(value)


def read_objective_revenue(path):
    if not os.path.exists(path):
        return np.nan

    try:
        df = pd.read_csv(
            path,
            header=None,
            sep=r",|\s+|\t+",
            engine="python"
        )
    except Exception as e:
        print("Failed reading objective file:", path, "error:", e)
        return np.nan

    flat = pd.to_numeric(
        pd.Series(df.values.ravel()),
        errors="coerce"
    ).to_numpy(dtype=float)

    flat = flat[np.isfinite(flat)]

    if len(flat) <= OBJECTIVE_REVENUE_ROW:
        return np.nan

    return signed_revenue_to_positive(float(flat[OBJECTIVE_REVENUE_ROW]))


def read_pareto_revenues(path, policy_ids):
    if not os.path.exists(path):
        return {}

    try:
        df = pd.read_csv(
            path,
            header=None,
            sep=r",|\s+|\t+",
            engine="python"
        )
    except Exception as e:
        print("Failed reading fallback pareto file:", path, "error:", e)
        return {}

    if df.shape[1] <= OBJECTIVE_REVENUE_ROW:
        return {}

    revenue = {}

    for pid in policy_ids:
        if pid >= len(df):
            continue

        value = pd.to_numeric(
            df.iloc[pid, OBJECTIVE_REVENUE_ROW],
            errors="coerce"
        )
        revenue[pid] = signed_revenue_to_positive(float(value))

    return revenue


def load_future_revenue_from_objectives(policy):
    vals = []

    for scenario in scenario_ids():
        path = FUTURE_OBJECTIVES_PATTERN.format(
            policy=policy,
            scenario=scenario
        )

        value = read_objective_revenue(path)

        if np.isfinite(value):
            vals.append(value)

    if len(vals) == 0:
        return np.nan

    return float(np.nanmean(vals))


def load_future_revenue_from_pareto_fallback():
    for path in FUTURE_PARETO_FALLBACK_FILES:
        revenue = read_pareto_revenues(path, FUTURE_POLICY_IDS)

        if len(revenue) > 0:
            print("Using fallback revenue values from:", path)
            return revenue

    return {}


def load_historical_policy_revenue():
    revenue = {}

    for pid in HISTORICAL_POLICY_IDS:
        path = HISTORICAL_OBJECTIVES_PATTERN.format(
            policy=pid,
            scenario=HIST_SCENARIO_ID
        )
        revenue[pid] = read_objective_revenue(path)

    missing = [
        pid for pid in HISTORICAL_POLICY_IDS
        if pid not in revenue or not np.isfinite(revenue[pid])
    ]

    if len(missing) > 0:
        fallback = read_pareto_revenues(
            HISTORICAL_PARETO_FILE,
            HISTORICAL_POLICY_IDS
        )

        for pid in missing:
            if pid in fallback and np.isfinite(fallback[pid]):
                revenue[pid] = fallback[pid]

    return revenue


def load_future_policy_revenue():
    revenue = {}

    for i, pid in enumerate(FUTURE_POLICY_IDS, start=1):
        print("Reading BPA revenue for re-optimized policy {} ({}/{})".format(
            pid,
            i,
            len(FUTURE_POLICY_IDS)
        ))

        revenue[pid] = load_future_revenue_from_objectives(pid)

    missing = [
        pid for pid in FUTURE_POLICY_IDS
        if pid not in revenue or not np.isfinite(revenue[pid])
    ]

    if len(missing) > 0:
        fallback = load_future_revenue_from_pareto_fallback()

        for pid in missing:
            if pid in fallback and np.isfinite(fallback[pid]):
                revenue[pid] = fallback[pid]

    return revenue


# =========================================================
# DATA BUILDERS
# =========================================================

def choose_panel_a_policy():
    candidate_policies = [POLICY_REF] + [
        p for p in FUTURE_POLICY_IDS
        if p != POLICY_REF
    ]

    for policy in candidate_policies:
        found_projection = False

        for scenario in scenario_ids():
            path = FUTURE_INFLOW_PATTERN.format(
                policy=policy,
                scenario=scenario
            )

            tda_uf = load_tda_uf_series(path)

            if tda_uf is not None:
                found_projection = True
                break

        hist_path = HISTORICAL_INFLOW_PATTERN.format(
            policy=policy,
            scenario=HIST_SCENARIO_ID
        )

        found_historical = load_tda_uf_series(hist_path) is not None

        if found_projection and found_historical:
            return policy

    return POLICY_REF


def load_panel_a_tda_uf_data():
    policy_ref = choose_panel_a_policy()

    hist_path = HISTORICAL_INFLOW_PATTERN.format(
        policy=policy_ref,
        scenario=HIST_SCENARIO_ID
    )

    hist_tda_uf = load_tda_uf_series(hist_path)
    hist_curve = seasonal_mean_curve(hist_tda_uf) if hist_tda_uf is not None else None
    hist_centroid = centroid_doy(hist_curve)

    projection_curves = []
    projection_centroids = []

    for scenario in scenario_ids():
        path = FUTURE_INFLOW_PATTERN.format(
            policy=policy_ref,
            scenario=scenario
        )

        tda_uf = load_tda_uf_series(path)

        if tda_uf is None:
            continue

        curve = seasonal_mean_curve(tda_uf)
        c = centroid_doy(curve)

        if curve is not None and np.isfinite(c):
            projection_curves.append(curve)
            projection_centroids.append(c)

    return {
        "policy_ref": policy_ref,
        "historical_curve": hist_curve,
        "historical_centroid": hist_centroid,
        "projection_curves": projection_curves,
        "projection_centroids": np.asarray(projection_centroids, dtype=float)
    }


def load_centroid_surface_data(policy_ref):
    rows = []

    for scenario in scenario_ids():
        path = FUTURE_INFLOW_PATTERN.format(
            policy=policy_ref,
            scenario=scenario
        )

        tda_uf = load_tda_uf_series(path)

        if tda_uf is None:
            continue

        curve = seasonal_mean_curve(tda_uf)
        centroid = centroid_doy(curve)
        mean_tda_uf = float(np.nanmean(tda_uf))
        avg_temp = load_average_temperature(scenario)

        if (
            np.isfinite(centroid)
            and np.isfinite(mean_tda_uf)
            and np.isfinite(avg_temp)
        ):
            rows.append({
                "scenario": scenario,
                "climate_scenario_id": climate_scenario_id(scenario),
                "mean_temperature": avg_temp,
                "mean_tda_uf_cfs": mean_tda_uf,
                "tda_uf_centroid_doy": centroid,
                "inflow_path": path,
                "climate_path": CLIMATE_PATTERN.format(
                    scenario_id=climate_scenario_id(scenario)
                )
            })

    if len(rows) == 0:
        raise RuntimeError(
            "No future-scenario records were loaded for the TDA_UF centroid "
            "surface. Check climate paths and the TDA_UF inflow column."
        )

    hist_inflow_path = HISTORICAL_INFLOW_PATTERN.format(
        policy=policy_ref,
        scenario=HIST_SCENARIO_ID
    )
    hist_tda_uf = load_tda_uf_series(hist_inflow_path)

    if hist_tda_uf is None:
        historical = {
            "mean_temperature": np.nan,
            "mean_tda_uf_cfs": np.nan,
            "tda_uf_centroid_doy": np.nan,
            "inflow_path": hist_inflow_path,
            "climate_path": HISTORICAL_CLIMATE_PATH,
        }
    else:
        historical_curve = seasonal_mean_curve(hist_tda_uf)
        historical = {
            "mean_temperature": load_average_temperature_from_path(
                HISTORICAL_CLIMATE_PATH
            ),
            "mean_tda_uf_cfs": float(np.nanmean(hist_tda_uf)),
            "tda_uf_centroid_doy": centroid_doy(historical_curve),
            "inflow_path": hist_inflow_path,
            "climate_path": HISTORICAL_CLIMATE_PATH,
        }

    return {
        "policy_ref": policy_ref,
        "scenario_df": pd.DataFrame(rows),
        "historical_condition": historical,
    }


def load_historical_net_curve(policy):
    tda_uf = load_tda_uf_series(
        HISTORICAL_INFLOW_PATTERN.format(
            policy=policy,
            scenario=HIST_SCENARIO_ID
        )
    )

    release = load_tda_release_series(
        HISTORICAL_RELEASE_PATTERN.format(
            policy=policy,
            scenario=HIST_SCENARIO_ID
        )
    )

    if tda_uf is None or release is None:
        return None

    n = min(len(tda_uf), len(release))

    return seasonal_mean_curve(release[:n] - tda_uf[:n])


def load_projection_net_curve(policy):
    curves = []

    for scenario in scenario_ids():
        tda_uf = load_tda_uf_series(
            FUTURE_INFLOW_PATTERN.format(
                policy=policy,
                scenario=scenario
            )
        )

        release = load_tda_release_series(
            FUTURE_RELEASE_PATTERN.format(
                policy=policy,
                scenario=scenario
            )
        )

        if tda_uf is None or release is None:
            continue

        n = min(len(tda_uf), len(release))
        curve = seasonal_mean_curve(release[:n] - tda_uf[:n])

        if curve is not None:
            curves.append(curve)

    if len(curves) == 0:
        return None

    return np.nanmedian(np.vstack(curves), axis=0)


def load_historical_projection_net_curve(policy):
    curves = []

    for scenario in scenario_ids():
        tda_uf = load_tda_uf_series(
            HISTORICAL_PROJECTION_INFLOW_PATTERN.format(
                policy=policy,
                scenario=scenario
            )
        )

        release = load_tda_release_series(
            HISTORICAL_PROJECTION_RELEASE_PATTERN.format(
                policy=policy,
                scenario=scenario
            )
        )

        if tda_uf is None or release is None:
            continue

        n = min(len(tda_uf), len(release))
        curve = seasonal_mean_curve(release[:n] - tda_uf[:n])

        if curve is not None:
            curves.append(curve)

    if len(curves) == 0:
        return None

    return np.nanmedian(np.vstack(curves), axis=0)


def load_net_data():
    historical = {}
    historical_projection = {}
    climate = {}

    for i, pid in enumerate(HISTORICAL_POLICY_IDS, start=1):
        print("Reading historical policy {} ({}/{})".format(
            pid,
            i,
            len(HISTORICAL_POLICY_IDS)
        ))

        hist_curve = load_historical_net_curve(pid)

        if hist_curve is not None:
            historical[pid] = hist_curve

    for i, pid in enumerate(HISTORICAL_POLICY_IDS, start=1):
        print("Reading historical policy over future scenarios {} ({}/{})".format(
            pid,
            i,
            len(HISTORICAL_POLICY_IDS)
        ))

        hist_projection_curve = load_historical_projection_net_curve(pid)

        if hist_projection_curve is not None:
            historical_projection[pid] = hist_projection_curve

    for i, pid in enumerate(FUTURE_POLICY_IDS, start=1):
        print("Reading re-optimized policy {} ({}/{})".format(
            pid,
            i,
            len(FUTURE_POLICY_IDS)
        ))

        clim_curve = load_projection_net_curve(pid)

        if clim_curve is not None:
            climate[pid] = clim_curve

    return historical, historical_projection, climate


# =========================================================
# CACHE
# =========================================================

def cache_metadata():
    return {
        "cache_version": CACHE_VERSION,
        "historical_policy_ids": HISTORICAL_POLICY_IDS,
        "future_policy_ids": FUTURE_POLICY_IDS,
        "policy_ref": POLICY_REF,
        "num_scenarios": NUM_SCENARIOS,
        "scenario_start": SCENARIO_START,
        "hist_scenario_id": HIST_SCENARIO_ID,
        "days_per_year": DAYS_PER_YEAR,
        "years_to_use": YEARS_TO_USE,
        "rows_to_use": ROWS_TO_USE,
        "seasonal_year_start_month": SEASONAL_YEAR_START_MONTH,
        "centroid_day_convention": CENTROID_DAY_CONVENTION,
        "centroid_method": "circular",
        "processing": "drop_optional_initial_row_then_first_3650_no_rotation",
        "tda_uf_inflow_col": TDA_UF_INFLOW_COL,
        "tda_release_col": TDA_RELEASE_COL,
        "historical_dir": HISTORICAL_DIR,
        "historical_projection_dir": HISTORICAL_PROJECTION_DIR,
        "future_dir": FUTURE_DIR,
        "historical_inflow_pattern": HISTORICAL_INFLOW_PATTERN,
        "historical_release_pattern": HISTORICAL_RELEASE_PATTERN,
        "historical_objectives_pattern": HISTORICAL_OBJECTIVES_PATTERN,
        "historical_projection_inflow_pattern": HISTORICAL_PROJECTION_INFLOW_PATTERN,
        "historical_projection_release_pattern": HISTORICAL_PROJECTION_RELEASE_PATTERN,
        "future_inflow_pattern": FUTURE_INFLOW_PATTERN,
        "future_release_pattern": FUTURE_RELEASE_PATTERN,
        "future_objectives_pattern": FUTURE_OBJECTIVES_PATTERN,
        "climate_scenario_id_offset": CLIMATE_SCENARIO_ID_OFFSET,
        "climate_pattern": CLIMATE_PATTERN,
        "historical_climate_path": HISTORICAL_CLIMATE_PATH,
        "temp_cols": [TEMP_COLS.start, TEMP_COLS.stop, TEMP_COLS.step],
        "temp_start": TEMP_START,
        "temp_n_days": TEMP_N_DAYS,
        "net_definition": "tda_rf_minus_tda_uf",
    }


def metadata_matches(cached):
    metadata = cached.get("metadata", {})

    required_matches = {
        "cache_version": CACHE_VERSION,
        "historical_policy_ids": HISTORICAL_POLICY_IDS,
        "future_policy_ids": FUTURE_POLICY_IDS,
        "policy_ref": POLICY_REF,
        "num_scenarios": NUM_SCENARIOS,
        "scenario_start": SCENARIO_START,
        "hist_scenario_id": HIST_SCENARIO_ID,
        "days_per_year": DAYS_PER_YEAR,
        "years_to_use": YEARS_TO_USE,
        "rows_to_use": ROWS_TO_USE,
        "seasonal_year_start_month": SEASONAL_YEAR_START_MONTH,
        "centroid_day_convention": CENTROID_DAY_CONVENTION,
        "centroid_method": "circular",
        "processing": "drop_optional_initial_row_then_first_3650_no_rotation",
        "temp_start": TEMP_START,
        "temp_n_days": TEMP_N_DAYS,
        "historical_dir": HISTORICAL_DIR,
        "future_dir": FUTURE_DIR,
        "net_definition": "tda_rf_minus_tda_uf",
    }

    for key, expected in required_matches.items():
        if metadata.get(key) != expected:
            print(
                "Cache metadata mismatch for {}: cached={!r}, expected={!r}"
                .format(key, metadata.get(key), expected)
            )
            return False

    optional_matches = {
        "historical_projection_dir": HISTORICAL_PROJECTION_DIR,
        "historical_projection_inflow_pattern": HISTORICAL_PROJECTION_INFLOW_PATTERN,
        "historical_projection_release_pattern": HISTORICAL_PROJECTION_RELEASE_PATTERN,
    }

    for key, expected in optional_matches.items():
        if key in metadata and metadata.get(key) != expected:
            print(
                "Cache metadata mismatch for {}: cached={!r}, expected={!r}"
                .format(key, metadata.get(key), expected)
            )
            return False

    return True


def validate_processed_data(processed):
    n_panel_a = len(processed["panel_a"]["projection_curves"])
    n_hist = len(processed["historical_net"])
    n_hist_projection = len(processed["historical_projection_net"])
    n_clim = len(processed["climate_net"])
    n_surface = len(processed["centroid_surface"]["scenario_df"])

    if n_panel_a == 0:
        raise RuntimeError("No panel A future-scenario TDA_UF curves were loaded.")

    if n_hist == 0:
        raise RuntimeError("No historical TDA_RF-minus-TDA_UF curves were loaded.")

    if n_hist_projection == 0:
        raise RuntimeError(
            "No historical-policy-over-future-scenarios TDA_RF-minus-TDA_UF curves were loaded."
        )

    if n_clim == 0:
        raise RuntimeError("No climate TDA_RF-minus-TDA_UF curves were loaded.")

    if n_surface < 6:
        raise RuntimeError("Need at least 6 records for the TDA_UF centroid surface.")


def save_processed_cache(processed):
    tmp_path = CACHE_PATH + ".tmp"

    with open(tmp_path, "wb") as f:
        pickle.dump(processed, f, protocol=pickle.HIGHEST_PROTOCOL)

    os.replace(tmp_path, CACHE_PATH)


def build_processed_data():
    print("Loading historical-policy BPA revenue values...")
    historical_revenue = load_historical_policy_revenue()

    print("Loading re-optimized-policy BPA revenue values...")
    future_revenue = load_future_policy_revenue()

    print("Loading panel A TDA_UF hydrographs...")
    panel_a = load_panel_a_tda_uf_data()

    print("Loading TDA_UF centroid surface data...")
    centroid_surface = load_centroid_surface_data(panel_a["policy_ref"])

    print("Loading optimized historical and climate TDA_RF-minus-TDA_UF curves...")
    historical_net, historical_projection_net, climate_net = load_net_data()

    processed = {
        "metadata": cache_metadata(),
        "historical_revenue": historical_revenue,
        "future_revenue": future_revenue,
        "panel_a": panel_a,
        "centroid_surface": centroid_surface,
        "historical_net": historical_net,
        "historical_projection_net": historical_projection_net,
        "climate_net": climate_net
    }

    validate_processed_data(processed)
    save_processed_cache(processed)

    print("Saved processed cache:")
    print(" ", CACHE_PATH)

    return processed


def ensure_historical_projection_net(processed):
    if len(processed.get("historical_projection_net", {})) > 0:
        return processed

    print(
        "Cached data is missing historical policies over future scenarios; "
        "loading only that comparison layer..."
    )

    historical_projection_net = {}

    for i, pid in enumerate(HISTORICAL_POLICY_IDS, start=1):
        print("Reading historical policy over future scenarios {} ({}/{})".format(
            pid,
            i,
            len(HISTORICAL_POLICY_IDS)
        ))

        hist_projection_curve = load_historical_projection_net_curve(pid)

        if hist_projection_curve is not None:
            historical_projection_net[pid] = hist_projection_curve

    processed["historical_projection_net"] = historical_projection_net
    processed["metadata"] = cache_metadata()
    validate_processed_data(processed)
    save_processed_cache(processed)

    print("Updated processed cache with historical-over-future-scenario curves:")
    print(" ", CACHE_PATH)

    return processed


def load_or_build_processed_data():
    if os.path.exists(CACHE_PATH) and not FORCE_REBUILD_CACHE:
        print("Checking processed cache:")
        print(" ", CACHE_PATH)

        try:
            with open(CACHE_PATH, "rb") as f:
                cached = pickle.load(f)

            if metadata_matches(cached):
                cached = ensure_historical_projection_net(cached)
                validate_processed_data(cached)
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

def plot_net_policy_curves(
    ax,
    data,
    order,
    revenue=None,
    norm=None,
    cmap=None,
    fixed_color=None,
    linewidth=1.3,
    alpha=0.88,
    zorder=3
):
    x = np.arange(1, DAYS_PER_YEAR + 1)

    for pid in order:
        if pid not in data:
            continue

        if fixed_color is None:
            if revenue is None or norm is None or cmap is None:
                continue

            if pid not in revenue or not np.isfinite(revenue[pid]):
                continue

            color = cmap(norm(revenue[pid]))
        else:
            color = fixed_color

        curve = data[pid]

        ax.plot(
            x,
            curve,
            color=color,
            lw=linewidth,
            alpha=alpha,
            zorder=zorder
        )


def add_historical_centroid_marker(cbar, historical_centroid):
    if not np.isfinite(historical_centroid):
        return

    trans = cbar.ax.get_xaxis_transform()

    cbar.ax.axvline(
        historical_centroid,
        color="black",
        lw=2.0,
        ymin=0.0,
        ymax=1.0,
        clip_on=False
    )

    cbar.ax.annotate(
        "Historical",
        xy=(historical_centroid, 1.0),
        xycoords=trans,
        xytext=(0, 9),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=ANNOTATION_FONT_SIZE,
        color="black",
        arrowprops=dict(
            arrowstyle="-|>",
            color="black",
            lw=0.9,
            shrinkA=0,
            shrinkB=2
        ),
        clip_on=False
    )


def make_figure(processed):
    historical_revenue = processed["historical_revenue"]
    future_revenue = processed["future_revenue"]
    panel_a = processed["panel_a"]
    centroid_surface = processed["centroid_surface"]
    historical_net = processed["historical_net"]
    historical_projection_net = processed["historical_projection_net"]
    climate_net = processed["climate_net"]

    x = np.arange(1, DAYS_PER_YEAR + 1)

    cmap_centroid = plt.cm.viridis_r
    cmap_historical_revenue = plt.cm.PuBu
    cmap_future_revenue = plt.cm.OrRd
    gray_projection_color = "0.55"
    gray_projection_alpha = 0.50

    centroids = panel_a["projection_centroids"]
    historical_centroid = panel_a["historical_centroid"]

    if centroids.size == 0:
        raise RuntimeError("No future-scenario TDA_UF centroids found for panel A.")

    scenario_df = centroid_surface["scenario_df"].copy()
    historical_condition = centroid_surface["historical_condition"]

    x_temp = pd.to_numeric(
        scenario_df["mean_temperature"],
        errors="coerce"
    ).to_numpy(dtype=float)

    y_flow = pd.to_numeric(
        scenario_df["mean_tda_uf_cfs"],
        errors="coerce"
    ).to_numpy(dtype=float)

    z_centroid = pd.to_numeric(
        scenario_df["tda_uf_centroid_doy"],
        errors="coerce"
    ).to_numpy(dtype=float)

    surface_good = (
        np.isfinite(x_temp)
        &
        np.isfinite(y_flow)
        &
        np.isfinite(z_centroid)
    )

    if np.sum(surface_good) < 6:
        raise RuntimeError("Need at least 6 valid records for the contour surface.")

    x_temp = x_temp[surface_good]
    y_flow = y_flow[surface_good]
    z_centroid = z_centroid[surface_good]

    surface = fit_quadratic_surface(x_temp, y_flow, z_centroid)

    if surface is None:
        raise RuntimeError("Could not fit the TDA_UF centroid contour surface.")

    historical_temp = float(historical_condition.get("mean_temperature", np.nan))
    historical_flow = float(historical_condition.get("mean_tda_uf_cfs", np.nan))
    historical_surface_centroid = float(
        historical_condition.get("tda_uf_centroid_doy", np.nan)
    )

    historical_surface_good = (
        np.isfinite(historical_temp)
        and np.isfinite(historical_flow)
        and np.isfinite(historical_surface_centroid)
    )

    centroid_values_for_scale = centroids[np.isfinite(centroids)]
    centroid_values_for_scale = np.concatenate([
        centroid_values_for_scale,
        z_centroid[np.isfinite(z_centroid)]
    ])

    if np.isfinite(historical_centroid):
        centroid_values_for_scale = np.append(
            centroid_values_for_scale,
            historical_centroid
        )

    if historical_surface_good:
        centroid_values_for_scale = np.append(
            centroid_values_for_scale,
            historical_surface_centroid
        )

    centroid_lims = finite_limits(centroid_values_for_scale, pad_frac=0.03)
    temp_for_limits = x_temp
    flow_for_limits = y_flow

    if historical_surface_good:
        temp_for_limits = np.append(temp_for_limits, historical_temp)
        flow_for_limits = np.append(flow_for_limits, historical_flow)

    temp_lims = finite_limits(temp_for_limits, pad_frac=0.04)
    flow_lims = finite_limits(flow_for_limits, pad_frac=0.04)

    centroid_norm = Normalize(vmin=centroid_lims[0], vmax=centroid_lims[1])

    historical_policies_to_plot = [
        p for p in HISTORICAL_POLICY_IDS
        if (
            p in historical_net
            and p in historical_revenue
            and np.isfinite(historical_revenue[p])
        )
    ]

    future_policies_to_plot = [
        p for p in FUTURE_POLICY_IDS
        if (
            p in climate_net
            and p in future_revenue
            and np.isfinite(future_revenue[p])
        )
    ]

    historical_projection_policies_to_plot = [
        p for p in HISTORICAL_POLICY_IDS
        if p in historical_projection_net
    ]

    if len(historical_policies_to_plot) == 0:
        raise RuntimeError("No historical policies with both data and revenue were found.")

    if len(historical_projection_policies_to_plot) == 0:
        raise RuntimeError(
            "No historical policies over future scenarios were found for the gray comparison layer."
        )

    if len(future_policies_to_plot) == 0:
        raise RuntimeError("No future policies with both data and revenue were found.")

    historical_revenue_vals = np.asarray(
        [historical_revenue[p] for p in historical_policies_to_plot],
        dtype=float
    )

    future_revenue_vals = np.asarray(
        [future_revenue[p] for p in future_policies_to_plot],
        dtype=float
    )

    historical_revenue_norm = Normalize(
        vmin=float(np.nanmin(historical_revenue_vals)),
        vmax=float(np.nanmax(historical_revenue_vals))
    )

    future_revenue_norm = Normalize(
        vmin=float(np.nanmin(future_revenue_vals)),
        vmax=float(np.nanmax(future_revenue_vals))
    )

    historical_order = sorted(
        historical_policies_to_plot,
        key=lambda p: historical_revenue[p]
    )
    future_order = sorted(
        future_policies_to_plot,
        key=lambda p: future_revenue[p]
    )
    historical_projection_order = sorted(historical_projection_policies_to_plot)

    fig = plt.figure(figsize=(14.5, 10.3))

    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.0, 1.0],
        height_ratios=[1.0, 1.0]
    )

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1], sharex=ax3)

    fig.subplots_adjust(
        left=0.09,
        right=0.985,
        top=0.90,
        bottom=0.19,
        wspace=0.30,
        hspace=0.40
    )

    # -----------------------------------------------------
    # PANEL A: TDA_UF seasonality
    # -----------------------------------------------------
    for curve, c in zip(
        panel_a["projection_curves"],
        panel_a["projection_centroids"]
    ):
        ax1.plot(
            x,
            curve,
            color=cmap_centroid(centroid_norm(c)),
            lw=1.0,
            alpha=0.72
        )

    hist_curve = panel_a["historical_curve"]

    if hist_curve is not None:
        ax1.plot(
            x,
            hist_curve,
            color="black",
            lw=2.8,
            label="Historical"
        )

    ax1.set_title("(a) TDA_UF seasonality", loc="left", fontweight="bold")
    ax1.set_ylabel("TDA_UF\n(cfs)", fontsize=AXIS_LABEL_FONT_SIZE)
    ax1.set_xlim(1, DAYS_PER_YEAR)
    ax1.set_xticks(MONTH_TICKS)
    ax1.set_xticklabels(MONTH_LABELS, rotation=35, ha="right")
    ax1.grid(alpha=0.25)
    ax1.legend(frameon=False, loc="best", fontsize=LEGEND_FONT_SIZE)

    # -----------------------------------------------------
    # PANEL C: historical RF-UF
    # -----------------------------------------------------
    plot_net_policy_curves(
        ax3,
        historical_projection_net,
        historical_projection_order,
        fixed_color=gray_projection_color,
        linewidth=1.0,
        alpha=gray_projection_alpha,
        zorder=1
    )

    plot_net_policy_curves(
        ax3,
        historical_net,
        historical_order,
        historical_revenue,
        historical_revenue_norm,
        cmap_historical_revenue,
        linewidth=1.35,
        alpha=0.88,
        zorder=3
    )

    ax3.axhline(0, color="black", lw=1.0)
    ax3.set_title("(c) Historical Conditions", loc="left", fontweight="bold")
    ax3.set_ylabel("TDA_RF - TDA_UF\n(cfs)", fontsize=AXIS_LABEL_FONT_SIZE)
    ax3.set_xlim(1, DAYS_PER_YEAR)
    ax3.set_xticks(MONTH_TICKS)
    ax3.set_xticklabels(MONTH_LABELS, rotation=35, ha="right")
    ax3.grid(alpha=0.25)

    # -----------------------------------------------------
    # PANEL D: re-optimized future-scenario RF-UF
    # -----------------------------------------------------
    plot_net_policy_curves(
        ax4,
        historical_projection_net,
        historical_projection_order,
        fixed_color=gray_projection_color,
        linewidth=1.0,
        alpha=gray_projection_alpha,
        zorder=1
    )

    plot_net_policy_curves(
        ax4,
        climate_net,
        future_order,
        future_revenue,
        future_revenue_norm,
        cmap_future_revenue,
        linewidth=1.35,
        alpha=0.88,
        zorder=3
    )

    ax4.axhline(0, color="black", lw=1.0)
    ax4.set_title("(d) Future Scenarios", loc="left", fontweight="bold")
    ax4.set_ylabel("TDA_RF - TDA_UF\n(cfs)", fontsize=AXIS_LABEL_FONT_SIZE)
    ax4.set_xlim(1, DAYS_PER_YEAR)
    ax4.set_xticks(MONTH_TICKS)
    ax4.set_xticklabels(MONTH_LABELS, rotation=35, ha="right")
    ax4.grid(alpha=0.25)

    net_legend_handles = [
        mlines.Line2D(
            [],
            [],
            color=cmap_historical_revenue(0.82),
            lw=2.0,
            label="Historical policies over\nhistorical conditions"
        ),
        mlines.Line2D(
            [],
            [],
            color=gray_projection_color,
            lw=2.0,
            alpha=gray_projection_alpha,
            label="Historical policies over\nfuture scenarios"
        ),
        mlines.Line2D(
            [],
            [],
            color=cmap_future_revenue(0.72),
            lw=2.0,
            label="Re-optimized policies over\nfuture scenarios"
        ),
    ]

    ax4.legend(
        handles=net_legend_handles,
        frameon=True,
        fontsize=LEGEND_FONT_SIZE,
        loc="lower left",
        bbox_to_anchor=(0.02, 0.02),
        borderaxespad=0.4,
        framealpha=0.95,
        facecolor="white"
    )

    # -----------------------------------------------------
    # PANEL B: centroid contour
    # -----------------------------------------------------
    xg = np.linspace(temp_lims[0], temp_lims[1], 140)
    yg = np.linspace(flow_lims[0], flow_lims[1], 140)
    XG, YG = np.meshgrid(xg, yg)
    ZG = predict_quadratic_surface(surface, XG, YG)
    ZG_fill = np.clip(ZG, centroid_norm.vmin, centroid_norm.vmax)

    levels = np.linspace(centroid_norm.vmin, centroid_norm.vmax, 16)

    cf = ax2.contourf(
        XG,
        YG,
        ZG_fill,
        levels=levels,
        cmap=cmap_centroid,
        norm=centroid_norm,
        alpha=0.78
    )

    ax2.contour(
        XG,
        YG,
        ZG,
        levels=levels,
        colors="black",
        linewidths=0.45,
        alpha=0.30
    )

    ax2.scatter(
        x_temp,
        y_flow,
        c=z_centroid,
        cmap=cmap_centroid,
        norm=centroid_norm,
        s=31,
        edgecolors="black",
        linewidths=0.25,
        alpha=0.85
    )

    if historical_surface_good:
        ax2.scatter(
            [historical_temp],
            [historical_flow],
            c=[historical_surface_centroid],
            cmap=cmap_centroid,
            norm=centroid_norm,
            marker="*",
            s=240,
            edgecolors="black",
            linewidths=1.0,
            zorder=7,
            label="Historical"
        )

    ax2.text(
        0.03,
        0.95,
        "surface $R^2$ = {:.2f}".format(surface["r2"]),
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=ANNOTATION_FONT_SIZE,
        bbox=dict(
            facecolor="white",
            edgecolor="none",
            alpha=0.80
        )
    )

    ax2.set_title("(b) TDA_UF centroid surface", loc="left", fontweight="bold")
    ax2.set_xlabel("Average temperature", fontsize=AXIS_LABEL_FONT_SIZE)
    ax2.set_ylabel("Average TDA_UF\n(cfs)", fontsize=AXIS_LABEL_FONT_SIZE)
    ax2.set_xlim(*temp_lims)
    ax2.set_ylim(*flow_lims)
    ax2.grid(alpha=0.20)

    if historical_surface_good:
        ax2.legend(frameon=True, fontsize=LEGEND_FONT_SIZE, loc="upper right")

    # Keep variable alive for Matplotlib versions that warn otherwise.
    _ = cf

    # Keep panels C and D on the same y-axis range.
    net_y = []

    for curve in historical_net.values():
        net_y.extend(curve[np.isfinite(curve)].tolist())

    for curve in historical_projection_net.values():
        net_y.extend(curve[np.isfinite(curve)].tolist())

    for curve in climate_net.values():
        net_y.extend(curve[np.isfinite(curve)].tolist())

    net_lims = finite_limits(net_y, pad_frac=0.04)

    if net_lims is not None:
        ax3.set_ylim(*net_lims)
        ax4.set_ylim(*net_lims)

    for ax in (ax1, ax2, ax3, ax4):
        ax.tick_params(axis="both", which="major", labelsize=TICK_LABEL_FONT_SIZE)
        ax.yaxis.get_offset_text().set_fontsize(TICK_LABEL_FONT_SIZE)

    # -----------------------------------------------------
    # COLORBARS
    # -----------------------------------------------------
    cax1 = fig.add_axes([0.09, 0.075, 0.25, 0.024])
    cax2 = fig.add_axes([0.395, 0.075, 0.22, 0.024])
    cax3 = fig.add_axes([0.685, 0.075, 0.22, 0.024])

    sm1 = ScalarMappable(norm=centroid_norm, cmap=cmap_centroid)
    sm1.set_array([])
    cbar1 = fig.colorbar(sm1, cax=cax1, orientation="horizontal")
    cbar1.set_label(
        "TDA_UF centroid water-year day\n(Sep 1 = 1)",
        fontsize=COLORBAR_LABEL_FONT_SIZE
    )
    add_historical_centroid_marker(cbar1, historical_centroid)

    sm2 = ScalarMappable(norm=historical_revenue_norm, cmap=cmap_historical_revenue)
    sm2.set_array([])
    cbar2 = fig.colorbar(sm2, cax=cax2, orientation="horizontal")
    cbar2.set_label("Historical BPA revenue\n(million USD)", fontsize=COLORBAR_LABEL_FONT_SIZE)

    sm3 = ScalarMappable(norm=future_revenue_norm, cmap=cmap_future_revenue)
    sm3.set_array([])
    cbar3 = fig.colorbar(sm3, cax=cax3, orientation="horizontal")
    cbar3.set_label("Re-optimized BPA revenue\n(million USD)", fontsize=COLORBAR_LABEL_FONT_SIZE)

    for cbar in (cbar1, cbar2, cbar3):
        cbar.ax.tick_params(labelsize=COLORBAR_TICK_FONT_SIZE)

    fig.suptitle(
        "TDA_UF seasonality and TDA_RF-minus-TDA_UF across optimized policies",
        fontsize=14,
        y=0.965
    )

    out_png = os.path.join(
        OUT_DIR,
        "tda_rf_minus_tda_uf_four_panels_optimized_2x2_water_year.png"
    )

    out_surface_data = os.path.join(
        OUT_DIR,
        "tda_rf_minus_tda_uf_four_panels_optimized_centroid_surface_data_water_year.csv"
    )

    out_historical = os.path.join(
        OUT_DIR,
        "tda_rf_minus_tda_uf_four_panels_optimized_historical_condition_water_year.csv"
    )

    out_stats = os.path.join(
        OUT_DIR,
        "tda_rf_minus_tda_uf_four_panels_optimized_stats_water_year.csv"
    )

    fig.savefig(out_png, dpi=300, bbox_inches="tight")

    scenario_df.to_csv(out_surface_data, index=False)
    pd.DataFrame([historical_condition]).to_csv(out_historical, index=False)

    pd.DataFrame([
        {
            "panel_a_policy_ref": panel_a["policy_ref"],
            "seasonal_year_start_month": SEASONAL_YEAR_START_MONTH,
            "centroid_day_convention": CENTROID_DAY_CONVENTION,
            "centroid_method": "circular",
            "years_to_use": YEARS_TO_USE,
            "centroid_surface_policy_ref": centroid_surface["policy_ref"],
            "historical_policy_count_plotted": len(historical_policies_to_plot),
            "historical_projection_policy_count_plotted": len(
                historical_projection_policies_to_plot
            ),
            "reoptimized_policy_count_plotted": len(future_policies_to_plot),
            "n_future_scenarios_surface": int(np.sum(surface_good)),
            "quadratic_surface_r2": surface["r2"],
            "historical_bpa_revenue_min": float(np.nanmin(historical_revenue_vals)),
            "historical_bpa_revenue_max": float(np.nanmax(historical_revenue_vals)),
            "reoptimized_bpa_revenue_min": float(np.nanmin(future_revenue_vals)),
            "reoptimized_bpa_revenue_max": float(np.nanmax(future_revenue_vals)),
            "mean_temperature_min": float(np.nanmin(x_temp)),
            "mean_temperature_max": float(np.nanmax(x_temp)),
            "mean_tda_uf_cfs_min": float(np.nanmin(y_flow)),
            "mean_tda_uf_cfs_max": float(np.nanmax(y_flow)),
            "tda_uf_centroid_doy_min": float(np.nanmin(z_centroid)),
            "tda_uf_centroid_doy_max": float(np.nanmax(z_centroid)),
            "historical_mean_temperature": historical_temp,
            "historical_mean_tda_uf_cfs": historical_flow,
            "historical_tda_uf_centroid_doy": historical_surface_centroid,
        }
    ]).to_csv(out_stats, index=False)

    print("Saved:")
    print(" ", out_png)
    print(" ", out_surface_data)
    print(" ", out_historical)
    print(" ", out_stats)

    if SAVE_PDF:
        out_pdf = os.path.join(
            OUT_DIR,
            "tda_rf_minus_tda_uf_four_panels_optimized_2x2_water_year.pdf"
        )

        fig.savefig(out_pdf, dpi=600, bbox_inches="tight")

        print(" ", out_pdf)

    plt.close(fig)


# =========================================================
# MAIN
# =========================================================

def main():
    print("Plot revision:", PLOT_REVISION)
    processed = load_or_build_processed_data()

    print("Panel A policy ref:", processed["panel_a"]["policy_ref"])
    print("Panel A TDA_UF future-scenario curves:", len(processed["panel_a"]["projection_curves"]))
    print(
        "Centroid surface future-scenario records:",
        len(processed["centroid_surface"]["scenario_df"])
    )
    print("Historical-policy TDA_RF-minus-TDA_UF policies:", len(processed["historical_net"]))
    print(
        "Historical-policy-over-future-scenarios TDA_RF-minus-TDA_UF policies:",
        len(processed["historical_projection_net"])
    )
    print("Re-optimized-policy TDA_RF-minus-TDA_UF policies:", len(processed["climate_net"]))

    make_figure(processed)

    print("Done.")
    print("Outputs in:", OUT_DIR)
    print("Processed cache:", CACHE_PATH)


if __name__ == "__main__":
    main()
