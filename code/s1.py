#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
s1.py

Compare first-order S1 sensitivity indices for:
  1. Historical policies evaluated over future scenarios.
  2. Re-optimized policies evaluated over future scenarios.

Bars show the median across policies.
Whiskers show the 25th-75th percentiles across policies.

Uses the existing cached driver and objective tables by default.
No raw daily files are read unless INPUT_CACHE_ONLY=0 is explicitly set.

Modern SALib:
    delta.analyze(method="sobol"), extracting Si["S1"].

Older SALib:
    delta.analyze() calculates both Delta and S1.
    Only Si["S1"] is retained.

S1 outputs are saved separately from existing Delta outputs.

Figure formatting:
    Larger axis labels, tick labels, and policy-set legend.
    Variable labels appear only on the bottom row.
    Titles, sensitivity calculations, and cache settings are unchanged.

Important:
    Existing cached centroid values are reused unchanged.
    The current cache configuration uses an October-based water year.

Environment options:
    FORCE_REBUILD_S1=1:
        Recalculate S1 from the cached input tables.

    SENSITIVITY_INDEX=delta:
        Run the previous Delta analysis instead.

    FIG_CACHE_DIR:
        Override the input-cache directory.

    FIG_OUT_DIR:
        Override the output directory.
"""

import hashlib
import inspect
import json
import os
import pickle

try:
    from importlib.metadata import version
except ImportError:
    try:
        from importlib_metadata import version
    except ImportError:
        def version(package_name):
            import importlib
            module = importlib.import_module(package_name)
            return getattr(module, "__version__", "unknown")

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# =========================================================
# CONFIGURATION
# =========================================================

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT",
    "/project/quinnlab/ss9vz/CRB_Opt1"
)

HISTORICAL_FUTURE_DIR = os.environ.get(
    "HISTORICAL_FUTURE_DIR",
    os.path.join(PROJECT_ROOT, "resimulate_over_all")
)

REOPTIMIZED_FUTURE_DIR = os.environ.get(
    "REOPTIMIZED_FUTURE_DIR",
    os.path.join(PROJECT_ROOT, "previous_over_all")
)

OUT_DIR = os.environ.get(
    "FIG_OUT_DIR",
    os.path.join(
        REOPTIMIZED_FUTURE_DIR,
        "Figures",
        "DeltaSensitivity_Resimulated_vs_Reoptimized"
    )
)

CACHE_DIR = os.environ.get(
    "FIG_CACHE_DIR",
    os.path.join(OUT_DIR, "cache")
)

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)


def env_flag(name, default=False):
    value = os.environ.get(name)

    if value is None:
        return default

    return value.strip().lower() in (
        "1", "true", "yes", "y", "on"
    )


_index_choice = os.environ.get(
    "SENSITIVITY_INDEX", "S1"
).strip().lower()

if _index_choice not in ("s1", "delta"):
    raise ValueError(
        "SENSITIVITY_INDEX must be S1 or delta"
    )

INDEX_KEY = "S1" if _index_choice == "s1" else "delta"
INDEX_SLUG = "s1" if INDEX_KEY == "S1" else "delta"
INDEX_LABEL = "S1" if INDEX_KEY == "S1" else "Delta"

INPUT_CACHE_ONLY = env_flag(
    "INPUT_CACHE_ONLY",
    INDEX_KEY == "S1"
)

FORCE_REBUILD_CACHE = env_flag(
    "FORCE_REBUILD_CACHE",
    False
)

FORCE_REBUILD_INDEX = env_flag(
    "FORCE_REBUILD_S1"
    if INDEX_KEY == "S1"
    else "FORCE_REBUILD_DELTA",
    FORCE_REBUILD_CACHE
)

SENSITIVITY_SEED = int(
    os.environ.get("SENSITIVITY_SEED", "20261016")
)

SENSITIVITY_RESAMPLES = int(
    os.environ.get("SENSITIVITY_RESAMPLES", "100")
)

if SENSITIVITY_RESAMPLES < 2:
    raise ValueError(
        "SENSITIVITY_RESAMPLES must be at least 2"
    )

SAVE_PDF = env_flag("SAVE_PDF", True)

SHOW_IQR_ERRORBARS = env_flag(
    "SHOW_IQR_ERRORBARS",
    True
)

PLOT_REVISION = "fig5-larger-text-bottom-row-variable-labels-1"
AXIS_LABEL_FONT_SIZE = 14
TICK_LABEL_FONT_SIZE = 13
LEGEND_FONT_SIZE = 14
PANEL_LABEL_FONT_SIZE = 16

CACHE_VERSION = 1

NUM_FUTURE_SCENARIOS = int(
    os.environ.get("NUM_FUTURE_SCENARIOS", "291")
)

SCENARIO_START = int(
    os.environ.get("SCENARIO_START", "0")
)

HISTORICAL_POLICY_IDS = list(range(52))
REOPTIMIZED_POLICY_IDS = list(range(41))

POLICY_SETS = [
    {
        "key": "historical_over_future",
        "label": "Historical policies over future scenarios",
        "short_label": "Historical over future",
        "directory": HISTORICAL_FUTURE_DIR,
        "policy_ids": HISTORICAL_POLICY_IDS,
        "hatch": "",
        "alpha": 0.62,
        "legend_facecolor": "0.70",
    },
    {
        "key": "reoptimized_over_future",
        "label": "Re-optimized policies over future scenarios",
        "short_label": "Re-optimized over future",
        "directory": REOPTIMIZED_FUTURE_DIR,
        "policy_ids": REOPTIMIZED_POLICY_IDS,
        "hatch": "////",
        "alpha": 0.95,
        "legend_facecolor": "0.70",
    },
]

# Preserve the settings used to build the existing input caches.
DAYS_PER_YEAR = 365
TRIM_START = 122
TRIM_END_FROM_BACK = 243
SEASONAL_YEAR_START_MONTH = "Sep"
CENTROID_DAY_CONVENTION = "water_year_sep1"
WATER_YEAR_START_INDEX = 244

PNW_COLS = {
    "pnw_demand": 0,
    "pnw_solar": 5,
    "pnw_wind": 6,
}

TDA_UF_COL = 47

OBJECTIVE_ROWS = {
    "spill": 0,
    "flood": 1,
    "bpa_revenue": 2,
    "fossils": 3,
}

OBJECTIVES = [
    ("flood", "Flooding"),
    ("spill", "Spill violations"),
    ("bpa_revenue", "BPA Revenue"),
    ("fossils", "Fossil fuel generation"),
]

FEATURES = [
    ("pnw_demand", "PNW demand"),
    ("pnw_solar", "PNW solar"),
    ("pnw_wind", "PNW wind"),
    ("temperature", "Temperature"),
    ("tda_uf_mean", "Mean TDA_UF"),
    ("tda_uf_q99", "Q99 TDA_UF"),
    (
        "tda_uf_centroid_wy",
        "TDA_UF centroid\n(water-year day)"
    ),
]

FEATURE_COLS = [item[0] for item in FEATURES]
FEATURE_LABELS = [item[1] for item in FEATURES]

FEATURE_COLORS = {
    "pnw_demand": "#4D4D4D",
    "pnw_solar": "#FFD21F",
    "pnw_wind": "#8C8C8C",
    "temperature": "#D62728",
    "tda_uf_mean": "#1F77B4",
    "tda_uf_q99": "#08306B",
    "tda_uf_centroid_wy": "#9ECAE1",
}

CLIMATE_PATTERN = os.path.join(
    PROJECT_ROOT,
    "data",
    "climate_files",
    "datafiles",
    "ClimateFilesAll",
    "{scenario}",
    "synth_weather.txt"
)

# Keep these input-cache names unchanged.
DRIVER_TABLE_CACHE = os.path.join(
    CACHE_DIR,
    "delta_sensitivity_future_scenario_driver_table.pkl"
)

OBJECTIVE_TABLE_CACHE = os.path.join(
    CACHE_DIR,
    "delta_sensitivity_policy_objective_table.pkl"
)

METADATA_JSON = os.path.join(
    CACHE_DIR,
    "delta_sensitivity_cache_metadata.json"
)

# S1 results have separate names from Delta results.
INDEX_POLICY_CSV = os.path.join(
    OUT_DIR,
    (
        "{}_sensitivity_policy_values_"
        "resimulated_vs_reoptimized.csv"
    ).format(INDEX_SLUG)
)

INDEX_SUMMARY_CSV = os.path.join(
    OUT_DIR,
    (
        "{}_sensitivity_summary_"
        "resimulated_vs_reoptimized.csv"
    ).format(INDEX_SLUG)
)

INDEX_METADATA_JSON = os.path.join(
    CACHE_DIR,
    "{}_sensitivity_result_metadata.json".format(
        INDEX_SLUG
    )
)

OUT_PNG = os.path.join(
    OUT_DIR,
    (
        "{}_sensitivity_resimulated_vs_"
        "reoptimized_grouped_bars.png"
    ).format(INDEX_SLUG)
)

OUT_PDF = os.path.join(
    OUT_DIR,
    (
        "{}_sensitivity_resimulated_vs_"
        "reoptimized_grouped_bars.pdf"
    ).format(INDEX_SLUG)
)


# =========================================================
# RAW DATA HELPERS
#
# These are only used if INPUT_CACHE_ONLY=0 explicitly
# permits rebuilding the input tables.
# =========================================================

def scenario_ids():
    return range(
        SCENARIO_START,
        SCENARIO_START + NUM_FUTURE_SCENARIOS
    )


def safe_read_txt(path):
    if path is None or not os.path.exists(path):
        return None

    try:
        return pd.read_csv(
            path,
            header=None,
            sep=r"\s+|,|\t+",
            engine="python"
        )
    except Exception as error:
        print(
            "Failed reading:",
            path,
            "error:",
            error
        )
        return None


def trim_df(df):
    if df is None or df.shape[0] == 0:
        return None

    if (
        df.shape[1] > 1
        and df.iloc[:, -1].isna().all()
    ):
        df = df.iloc[:, :-1]

    if (df.shape[0] % DAYS_PER_YEAR) == 1:
        df = df.iloc[1:, :].reset_index(drop=True)

    n = df.shape[0]
    end = n - TRIM_END_FROM_BACK

    if end <= TRIM_START:
        return None

    return df.iloc[TRIM_START:end].reset_index(
        drop=True
    )


def to_numeric_array(series):
    return pd.to_numeric(
        series,
        errors="coerce"
    ).to_numpy(dtype=float)


def to_full_years_1d(values):
    arr = np.asarray(values, dtype=float)
    years = len(arr) // DAYS_PER_YEAR

    if years <= 0:
        return None, 0

    return arr[:years * DAYS_PER_YEAR], years


def to_water_year_curve(curve):
    arr = np.asarray(curve, dtype=float)

    if arr.size != DAYS_PER_YEAR:
        return arr

    return np.concatenate([
        arr[WATER_YEAR_START_INDEX:],
        arr[:WATER_YEAR_START_INDEX],
    ])


def seasonal_mean_curve(values):
    vals, years = to_full_years_1d(values)

    if vals is None:
        return None

    mat = vals.reshape(years, DAYS_PER_YEAR)

    if np.all(~np.isfinite(mat)):
        return None

    return to_water_year_curve(
        np.nanmean(mat, axis=0)
    )


def centroid_day_from_seasonal_curve(curve):
    if curve is None:
        return np.nan

    s = np.asarray(curve, dtype=float)
    s[~np.isfinite(s)] = 0.0
    s[s < 0.0] = 0.0

    total = np.sum(s)

    if total <= 0.0:
        return np.nan

    weights = s / total

    theta = (
        2.0
        * np.pi
        * np.arange(DAYS_PER_YEAR)
        / DAYS_PER_YEAR
    )

    cval = np.sum(weights * np.cos(theta))
    sval = np.sum(weights * np.sin(theta))
    angle = np.arctan2(sval, cval)

    if angle < 0.0:
        angle += 2.0 * np.pi

    return float(
        1.0
        + angle * DAYS_PER_YEAR / (2.0 * np.pi)
    )


def signed_revenue_to_positive(value):
    if not np.isfinite(value):
        return np.nan

    value = float(value)

    return -value if value < 0.0 else value


def policy_file(
    base_dir,
    policy_id,
    prefix,
    scenario_id
):
    return os.path.join(
        base_dir,
        "policy{}".format(policy_id),
        "{}{}.txt".format(prefix, scenario_id)
    )


def find_driver_file(prefix, scenario_id):
    for policy_set in POLICY_SETS:
        base_dir = policy_set["directory"]

        for policy_id in policy_set["policy_ids"]:
            path = policy_file(
                base_dir,
                policy_id,
                prefix,
                scenario_id
            )

            if os.path.exists(path):
                return path

    return None


def load_temperature_mean(scenario_id):
    path = CLIMATE_PATTERN.format(
        scenario=scenario_id
    )

    if not os.path.exists(path):
        return np.nan

    try:
        data = pd.read_csv(
            path,
            sep=r"\s+|\t+",
            header=None,
            engine="python"
        )

        start = 25 * 365 + 365 + 243
        end = start + 10 * 365

        if data.shape[0] < end:
            return np.nan

        data = data.iloc[start:end, :]
        temp_columns = data.iloc[:, 0:34:2]
        mean_temperature = temp_columns.mean(axis=1)

        return float(mean_temperature.mean())

    except Exception as error:
        print(
            "Failed reading climate file for scenario",
            scenario_id,
            "error:",
            error
        )
        return np.nan


def load_pnw_driver_values(scenario_id):
    path = find_driver_file(
        "pnw_surrogate",
        scenario_id
    )

    df = trim_df(safe_read_txt(path))

    out = {
        "pnw_demand": np.nan,
        "pnw_solar": np.nan,
        "pnw_wind": np.nan,
    }

    if df is None:
        return out

    for name, col in PNW_COLS.items():
        if col >= df.shape[1]:
            continue

        vals = to_numeric_array(df.iloc[:, col])
        out[name] = float(np.nanmean(vals))

    return out


def load_tda_uf_driver_values(scenario_id):
    path = find_driver_file(
        "inflow",
        scenario_id
    )

    df = trim_df(safe_read_txt(path))

    empty = {
        "tda_uf_mean": np.nan,
        "tda_uf_q99": np.nan,
        "tda_uf_centroid_wy": np.nan,
    }

    if (
        df is None
        or TDA_UF_COL >= df.shape[1]
    ):
        return empty

    x = to_numeric_array(
        df.iloc[:, TDA_UF_COL]
    )

    xf = x[np.isfinite(x)]

    if xf.size == 0:
        return empty

    seasonal = seasonal_mean_curve(x)

    return {
        "tda_uf_mean": float(np.nanmean(xf)),
        "tda_uf_q99": float(
            np.nanpercentile(xf, 99)
        ),
        "tda_uf_centroid_wy":
            centroid_day_from_seasonal_curve(
                seasonal
            ),
    }


def load_objectives(
    base_dir,
    policy_id,
    scenario_id
):
    path = policy_file(
        base_dir,
        policy_id,
        "objectives",
        scenario_id
    )

    df = safe_read_txt(path)

    empty = {
        "spill": np.nan,
        "flood": np.nan,
        "bpa_revenue": np.nan,
        "fossils": np.nan,
    }

    if df is None:
        return empty

    vals = pd.to_numeric(
        pd.Series(df.values.ravel()),
        errors="coerce"
    ).to_numpy(dtype=float)

    vals = vals[np.isfinite(vals)]

    if vals.size < 4:
        return empty

    return {
        "spill": float(
            vals[OBJECTIVE_ROWS["spill"]]
        ),
        "flood": float(
            vals[OBJECTIVE_ROWS["flood"]]
        ),
        "bpa_revenue":
            signed_revenue_to_positive(
                float(
                    vals[
                        OBJECTIVE_ROWS[
                            "bpa_revenue"
                        ]
                    ]
                )
            ),
        "fossils": float(
            vals[OBJECTIVE_ROWS["fossils"]]
        ),
    }


# =========================================================
# INPUT CACHE MANAGEMENT
# =========================================================

def cache_metadata():
    return {
        "cache_version": CACHE_VERSION,
        "project_root": PROJECT_ROOT,
        "historical_future_dir":
            HISTORICAL_FUTURE_DIR,
        "reoptimized_future_dir":
            REOPTIMIZED_FUTURE_DIR,
        "num_future_scenarios":
            NUM_FUTURE_SCENARIOS,
        "scenario_start": SCENARIO_START,
        "historical_policy_ids":
            HISTORICAL_POLICY_IDS,
        "reoptimized_policy_ids":
            REOPTIMIZED_POLICY_IDS,
        "days_per_year": DAYS_PER_YEAR,
        "trim_start": TRIM_START,
        "trim_end_from_back":
            TRIM_END_FROM_BACK,
        "seasonal_year_start_month":
            SEASONAL_YEAR_START_MONTH,
        "centroid_day_convention":
            CENTROID_DAY_CONVENTION,
        "water_year_start_index":
            WATER_YEAR_START_INDEX,
        "tda_uf_col": TDA_UF_COL,
        "pnw_cols": PNW_COLS,
        "objective_rows": OBJECTIVE_ROWS,
        "features": FEATURES,
        "objectives": OBJECTIVES,
    }


def normalized_metadata():
    # Match JSON's tuple-to-list conversion.
    return json.loads(
        json.dumps(
            cache_metadata(),
            sort_keys=True
        )
    )


def metadata_matches():
    if not os.path.exists(METADATA_JSON):
        return False

    try:
        with open(
            METADATA_JSON,
            "r",
            encoding="utf-8"
        ) as stream:
            old_metadata = json.load(stream)
    except Exception:
        return False

    return old_metadata == normalized_metadata()


def save_metadata():
    tmp_path = METADATA_JSON + ".tmp"

    with open(
        tmp_path,
        "w",
        encoding="utf-8"
    ) as stream:
        json.dump(
            normalized_metadata(),
            stream,
            indent=2,
            sort_keys=True
        )

    os.replace(tmp_path, METADATA_JSON)


def save_pickle_atomic(obj, path):
    tmp_path = path + ".tmp"

    with open(tmp_path, "wb") as stream:
        pickle.dump(
            obj,
            stream,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    os.replace(tmp_path, path)


def load_pickle(path):
    with open(path, "rb") as stream:
        return pickle.load(stream)


def build_driver_table():
    rows = []

    for i, scenario_id in enumerate(
        scenario_ids(),
        start=1
    ):
        if (
            i == 1
            or i % 25 == 0
            or i == NUM_FUTURE_SCENARIOS
        ):
            print(
                "Reading scenario drivers {} ({}/{})"
                .format(
                    scenario_id,
                    i,
                    NUM_FUTURE_SCENARIOS
                )
            )

        row = {"scenario": scenario_id}

        row.update(
            load_pnw_driver_values(scenario_id)
        )

        row.update(
            load_tda_uf_driver_values(scenario_id)
        )

        row["temperature"] = (
            load_temperature_mean(scenario_id)
        )

        rows.append(row)

    return pd.DataFrame(rows)


def build_objective_table():
    rows = []

    for policy_set in POLICY_SETS:
        label = policy_set["short_label"]
        policy_ids = policy_set["policy_ids"]

        for i, policy_id in enumerate(
            policy_ids,
            start=1
        ):
            print(
                "Reading objectives for {} policy {} ({}/{})"
                .format(
                    label,
                    policy_id,
                    i,
                    len(policy_ids)
                )
            )

            for scenario_id in scenario_ids():
                row = {
                    "policy_set":
                        policy_set["key"],
                    "policy_set_label":
                        policy_set["label"],
                    "policy": policy_id,
                    "scenario": scenario_id,
                }

                row.update(
                    load_objectives(
                        policy_set["directory"],
                        policy_id,
                        scenario_id
                    )
                )

                rows.append(row)

    return pd.DataFrame(rows)


def load_or_build_tables():
    caches_exist = (
        os.path.exists(DRIVER_TABLE_CACHE)
        and os.path.exists(OBJECTIVE_TABLE_CACHE)
        and metadata_matches()
    )

    if (
        caches_exist
        and not FORCE_REBUILD_CACHE
    ):
        print(
            "Using cached driver/objective tables:"
        )
        print(" ", DRIVER_TABLE_CACHE)
        print(" ", OBJECTIVE_TABLE_CACHE)

        return (
            load_pickle(DRIVER_TABLE_CACHE),
            load_pickle(OBJECTIVE_TABLE_CACHE),
            False,
        )

    if INPUT_CACHE_ONLY:
        raise RuntimeError(
            "Input-cache-only mode: the two "
            "driver/objective pickle caches or "
            "their matching metadata are missing "
            "or incompatible in {}. "
            "No raw files were read. "
            "Use FIG_CACHE_DIR to select the cache "
            "used for the Delta figure, with the "
            "same input configuration. "
            "Unset FORCE_REBUILD_CACHE if it was "
            "left enabled. Only set "
            "INPUT_CACHE_ONLY=0 if you intend to "
            "rebuild from raw data."
            .format(CACHE_DIR)
        )

    print(
        "Building driver/objective tables from raw files."
    )

    driver_df = build_driver_table()
    objective_df = build_objective_table()

    save_pickle_atomic(
        driver_df,
        DRIVER_TABLE_CACHE
    )

    save_pickle_atomic(
        objective_df,
        OBJECTIVE_TABLE_CACHE
    )

    save_metadata()

    print("Saved caches:")
    print(" ", DRIVER_TABLE_CACHE)
    print(" ", OBJECTIVE_TABLE_CACHE)

    return driver_df, objective_df, True


# =========================================================
# SENSITIVITY ESTIMATION
# =========================================================

def complete_case_arrays(
    df,
    feature_cols,
    objective_col
):
    cols = list(feature_cols) + [objective_col]
    work = df[cols].copy()

    for col in cols:
        work[col] = pd.to_numeric(
            work[col],
            errors="coerce"
        )

    work = work.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    if work.shape[0] < 20:
        return None, None, []

    active_features = []

    for col in feature_cols:
        vals = work[col].to_numpy(dtype=float)

        if np.nanmax(vals) > np.nanmin(vals):
            active_features.append(col)

    if len(active_features) == 0:
        return None, None, []

    return (
        work[active_features].to_numpy(
            dtype=float
        ),
        work[objective_col].to_numpy(
            dtype=float
        ),
        active_features,
    )


def analyze_first_order(
    delta_module,
    problem,
    x,
    y
):
    parameters = inspect.signature(
        delta_module.analyze
    ).parameters

    accepts_kwargs = any(
        parameter.kind
        == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )

    options = {
        "method": "sobol",
        "seed": SENSITIVITY_SEED,
        "num_resamples": SENSITIVITY_RESAMPLES,
        "print_to_console": False,
    }

    options = {
        name: value
        for name, value in options.items()
        if name in parameters or accepts_kwargs
    }

    # Legacy SALib may lack both method and seed.
    random_state = np.random.get_state()

    try:
        np.random.seed(SENSITIVITY_SEED)

        return delta_module.analyze(
            problem,
            x,
            y,
            **options
        )
    finally:
        np.random.set_state(random_state)


def sensitivity_for_policy(
    policy_df,
    objective_col
):
    try:
        from SALib.analyze import delta
    except Exception as error:
        raise RuntimeError(
            "SALib is required for sensitivity "
            "analysis. Install/load SALib in the "
            "cluster environment before running "
            "this script."
        ) from error

    x, y, active_features = complete_case_arrays(
        policy_df,
        FEATURE_COLS,
        objective_col
    )

    output = {
        feature_col: np.nan
        for feature_col in FEATURE_COLS
    }

    if x is None or y is None:
        return output

    if np.max(y) == np.min(y):
        print(
            "Skipping constant objective {}: "
            "sensitivity is undefined."
            .format(objective_col)
        )
        return output

    problem = {
        "num_vars": len(active_features),
        "names": active_features,
        "bounds": [
            [
                float(np.nanmin(x[:, i])),
                float(np.nanmax(x[:, i]))
            ]
            for i in range(x.shape[1])
        ],
    }

    try:
        if INDEX_KEY == "S1":
            si = analyze_first_order(
                delta,
                problem,
                x,
                y
            )
        else:
            si = delta.analyze(
                problem,
                x,
                y,
                print_to_console=False
            )

        values = np.asarray(
            si[INDEX_KEY],
            dtype=float
        )

    except Exception as error:
        if INDEX_KEY == "S1":
            raise RuntimeError(
                "S1 estimation failed for {}: {}"
                .format(
                    objective_col,
                    error
                )
            ) from error

        print(
            "Delta analysis failed for objective "
            "{} with error: {}"
            .format(
                objective_col,
                error
            )
        )
        return output

    for feature_col, value in zip(
        active_features,
        values
    ):
        output[feature_col] = float(value)

    return output


def build_sensitivity_policy_values(full_df):
    rows = []

    for policy_set in POLICY_SETS:
        policy_key = policy_set["key"]
        policy_label = policy_set["label"]

        policy_df_all = full_df[
            full_df["policy_set"] == policy_key
        ]

        for policy_id in policy_set["policy_ids"]:
            policy_df = policy_df_all[
                policy_df_all["policy"] == policy_id
            ]

            if policy_df.empty:
                continue

            print(
                "Computing {} indices for {} policy {}"
                .format(
                    INDEX_LABEL,
                    policy_set["short_label"],
                    policy_id
                )
            )

            for objective_col, objective_label in OBJECTIVES:
                indices = sensitivity_for_policy(
                    policy_df,
                    objective_col
                )

                for feature_col, feature_label in FEATURES:
                    rows.append({
                        "policy_set": policy_key,
                        "policy_set_label":
                            policy_label,
                        "policy": policy_id,
                        "objective":
                            objective_col,
                        "objective_label":
                            objective_label,
                        "feature": feature_col,
                        "feature_label":
                            feature_label.replace(
                                "\n", " "
                            ),
                        INDEX_KEY:
                            indices[feature_col],
                    })

    return pd.DataFrame(rows)


def summarize_sensitivity_values(index_df):
    group_cols = [
        "policy_set",
        "policy_set_label",
        "objective",
        "objective_label",
        "feature",
        "feature_label",
    ]

    rows = []

    # Explicit aggregation supports older pandas versions.
    for keys, group in index_df.groupby(group_cols):
        vals = pd.to_numeric(
            group[INDEX_KEY],
            errors="coerce"
        ).to_numpy(dtype=float)

        vals = vals[np.isfinite(vals)]

        row = {
            col: value
            for col, value in zip(
                group_cols,
                keys
            )
        }

        if vals.size == 0:
            row.update({
                "median_" + INDEX_KEY: np.nan,
                "mean_" + INDEX_KEY: np.nan,
                "q25_" + INDEX_KEY: np.nan,
                "q75_" + INDEX_KEY: np.nan,
                "n_policies": 0,
            })
        else:
            row.update({
                "median_" + INDEX_KEY:
                    float(np.nanmedian(vals)),
                "mean_" + INDEX_KEY:
                    float(np.nanmean(vals)),
                "q25_" + INDEX_KEY:
                    float(
                        np.nanpercentile(vals, 25)
                    ),
                "q75_" + INDEX_KEY:
                    float(
                        np.nanpercentile(vals, 75)
                    ),
                "n_policies": int(vals.size),
            })

        rows.append(row)

    return pd.DataFrame(rows)


# =========================================================
# SENSITIVITY RESULT CACHE
# =========================================================

def sensitivity_result_metadata():
    sources = {}

    for path in (
        DRIVER_TABLE_CACHE,
        OBJECTIVE_TABLE_CACHE
    ):
        digest = hashlib.sha256()

        with open(path, "rb") as stream:
            for chunk in iter(
                lambda: stream.read(1024 * 1024),
                b""
            ):
                digest.update(chunk)

        sources[os.path.basename(path)] = (
            digest.hexdigest()
        )

    return {
        "result_version": 2,
        "index": INDEX_KEY,
        "estimator":
            "SALib.analyze.delta.analyze",
        "method": (
            "sobol_if_supported_otherwise_all"
            if INDEX_KEY == "S1"
            else "all"
        ),
        "salib_version": version("SALib"),
        "seed": (
            SENSITIVITY_SEED
            if INDEX_KEY == "S1"
            else None
        ),
        "num_resamples": (
            SENSITIVITY_RESAMPLES
            if INDEX_KEY == "S1"
            else 100
        ),
        "source_sha256": sources,
        "source_metadata": normalized_metadata(),
    }


def load_or_build_sensitivity_values(
    full_df,
    force_rebuild=False
):
    result_metadata = (
        sensitivity_result_metadata()
    )

    saved_metadata = None

    if os.path.exists(INDEX_METADATA_JSON):
        try:
            with open(
                INDEX_METADATA_JSON,
                "r",
                encoding="utf-8"
            ) as stream:
                saved_metadata = json.load(stream)
        except (ValueError, OSError):
            pass

    # Existing Delta CSVs remain usable. S1 requires
    # separate metadata and never loads Delta CSVs.
    result_matches = (
        saved_metadata == result_metadata
        or (
            INDEX_KEY == "delta"
            and saved_metadata is None
        )
    )

    if (
        os.path.exists(INDEX_POLICY_CSV)
        and os.path.exists(INDEX_SUMMARY_CSV)
        and result_matches
        and not FORCE_REBUILD_INDEX
        and not force_rebuild
    ):
        print(
            "Using cached {} sensitivity CSVs:"
            .format(INDEX_LABEL)
        )
        print(" ", INDEX_POLICY_CSV)
        print(" ", INDEX_SUMMARY_CSV)

        return (
            pd.read_csv(INDEX_POLICY_CSV),
            pd.read_csv(INDEX_SUMMARY_CSV),
        )

    index_df = build_sensitivity_policy_values(
        full_df
    )

    if (
        index_df.empty
        or not np.isfinite(
            index_df[INDEX_KEY]
        ).any()
    ):
        raise RuntimeError(
            "No valid {} indices were estimated."
            .format(INDEX_LABEL)
        )

    summary_df = summarize_sensitivity_values(
        index_df
    )

    for frame, path in (
        (index_df, INDEX_POLICY_CSV),
        (summary_df, INDEX_SUMMARY_CSV)
    ):
        frame.to_csv(
            path + ".tmp",
            index=False
        )

        os.replace(
            path + ".tmp",
            path
        )

    with open(
        INDEX_METADATA_JSON + ".tmp",
        "w",
        encoding="utf-8"
    ) as stream:
        json.dump(
            result_metadata,
            stream,
            indent=2,
            sort_keys=True
        )

    os.replace(
        INDEX_METADATA_JSON + ".tmp",
        INDEX_METADATA_JSON
    )

    print(
        "Saved {} sensitivity CSVs:"
        .format(INDEX_LABEL)
    )
    print(" ", INDEX_POLICY_CSV)
    print(" ", INDEX_SUMMARY_CSV)

    return index_df, summary_df


# =========================================================
# PLOTTING
# =========================================================

def value_from_summary(
    summary_df,
    policy_key,
    objective_col,
    feature_col,
    col
):
    mask = (
        (
            summary_df["policy_set"]
            == policy_key
        )
        & (
            summary_df["objective"]
            == objective_col
        )
        & (
            summary_df["feature"]
            == feature_col
        )
    )

    vals = summary_df.loc[
        mask,
        col
    ].to_numpy(dtype=float)

    if vals.size == 0:
        return np.nan

    return float(vals[0])


def plot_grouped_sensitivity_bars(summary_df):
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(15.5, 9.5),
        sharey=False
    )

    axes = axes.ravel()

    x = np.arange(
        len(FEATURES),
        dtype=float
    )

    bar_width = 0.36

    offsets = [
        -bar_width / 2.0,
        bar_width / 2.0
    ]

    for panel_index, (
        objective_col,
        objective_label
    ) in enumerate(OBJECTIVES):
        ax = axes[panel_index]

        for set_index, policy_set in enumerate(
            POLICY_SETS
        ):
            policy_key = policy_set["key"]
            xpos = x + offsets[set_index]

            bar_colors = [
                FEATURE_COLORS.get(
                    feature_col,
                    "#BDBDBD"
                )
                for feature_col in FEATURE_COLS
            ]

            medians = np.array([
                value_from_summary(
                    summary_df,
                    policy_key,
                    objective_col,
                    feature_col,
                    "median_" + INDEX_KEY
                )
                for feature_col in FEATURE_COLS
            ], dtype=float)

            ax.bar(
                xpos,
                medians,
                width=bar_width,
                color=bar_colors,
                edgecolor="black",
                linewidth=(
                    0.65
                    if policy_set["hatch"] == ""
                    else 1.0
                ),
                alpha=policy_set["alpha"],
                hatch=policy_set["hatch"],
                zorder=3,
            )

            if SHOW_IQR_ERRORBARS:
                q25 = np.array([
                    value_from_summary(
                        summary_df,
                        policy_key,
                        objective_col,
                        feature_col,
                        "q25_" + INDEX_KEY
                    )
                    for feature_col in FEATURE_COLS
                ], dtype=float)

                q75 = np.array([
                    value_from_summary(
                        summary_df,
                        policy_key,
                        objective_col,
                        feature_col,
                        "q75_" + INDEX_KEY
                    )
                    for feature_col in FEATURE_COLS
                ], dtype=float)

                yerr = np.vstack([
                    np.maximum(
                        0.0,
                        medians - q25
                    ),
                    np.maximum(
                        0.0,
                        q75 - medians
                    ),
                ])

                ax.errorbar(
                    xpos,
                    medians,
                    yerr=yerr,
                    fmt="none",
                    ecolor="black",
                    elinewidth=0.8,
                    capsize=2.5,
                    capthick=0.8,
                    alpha=0.75,
                    zorder=4,
                )

        ax.set_title(
            objective_label,
            fontsize=14,
            fontweight="bold"
        )

        ax.set_xticks(x)

        if panel_index < 2:
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.set_xticklabels(
                FEATURE_LABELS,
                rotation=35,
                ha="right",
                fontsize=TICK_LABEL_FONT_SIZE
            )

        ax.set_ylabel(
            "First-order sensitivity\nindex ($S_1$)"
            if INDEX_KEY == "S1"
            else "Delta sensitivity\nindex",
            fontsize=AXIS_LABEL_FONT_SIZE
        )

        ax.tick_params(
            axis="both",
            which="major",
            labelsize=TICK_LABEL_FONT_SIZE
        )
        ax.yaxis.get_offset_text().set_fontsize(
            TICK_LABEL_FONT_SIZE
        )

        ax.grid(
            axis="y",
            alpha=0.25,
            zorder=0
        )

        ax.text(
            -0.11,
            1.05,
            "({})".format(
                chr(97 + panel_index)
            ),
            transform=ax.transAxes,
            fontsize=PANEL_LABEL_FONT_SIZE,
            fontweight="bold",
            va="bottom",
            ha="left",
        )

        ymax = ax.get_ylim()[1]

        ymin = min(
            0.0,
            ax.dataLim.y0 * 1.08
        )

        ax.set_ylim(
            ymin,
            ymax * 1.08 if ymax > 0 else 1.0
        )

    handles = [
        mpatches.Patch(
            facecolor=policy_set[
                "legend_facecolor"
            ],
            edgecolor="black",
            hatch=policy_set["hatch"],
            label=policy_set["label"],
            alpha=policy_set["alpha"],
        )
        for policy_set in POLICY_SETS
    ]

    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=LEGEND_FONT_SIZE,
        bbox_to_anchor=(0.5, 0.01),
    )

    title = (
        "{} sensitivity of future-scenario "
        "objective performance across policy sets"
    ).format(
        "First-order (S1)"
        if INDEX_KEY == "S1"
        else "Delta"
    )

    fig.suptitle(
        title,
        fontsize=18,
        y=0.985
    )

    fig.tight_layout(
        rect=[0.02, 0.10, 1.0, 0.95],
        h_pad=2.0,
        w_pad=2.0
    )

    fig.savefig(
        OUT_PNG,
        dpi=300
    )

    if SAVE_PDF:
        fig.savefig(OUT_PDF)

    plt.close(fig)

    print("Saved figure:")
    print(" ", OUT_PNG)

    if SAVE_PDF:
        print(" ", OUT_PDF)


# =========================================================
# MAIN
# =========================================================

def main():
    print("Plot revision:", PLOT_REVISION)
    print(
        "Historical policies over future scenarios:",
        HISTORICAL_FUTURE_DIR
    )

    print(
        "Re-optimized policies over future scenarios:",
        REOPTIMIZED_FUTURE_DIR
    )

    print("Output directory:", OUT_DIR)
    print("Sensitivity index:", INDEX_KEY)

    print(
        "Input-cache-only mode:",
        INPUT_CACHE_ONLY
    )

    print(
        "Centroid convention:",
        CENTROID_DAY_CONVENTION
    )

    if INDEX_KEY == "S1":
        from SALib.analyze import delta

        parameters = inspect.signature(
            delta.analyze
        ).parameters

        if "method" in parameters:
            print(
                "Using SALib "
                "delta.analyze(method='sobol'), "
                "not delta values."
            )
        else:
            print(
                "Legacy SALib: computing both "
                "indices and retaining S1 only."
            )
            print(
                "This may take longer, but does "
                "not reread raw daily files."
            )

        print(
            "Correlated drivers: S1 values are "
            "not additive independent effects."
        )

    driver_df, objective_df, tables_rebuilt = (
        load_or_build_tables()
    )

    full_df = objective_df.merge(
        driver_df,
        on="scenario",
        how="left",
        validate="many_to_one"
    )

    _, summary_df = (
        load_or_build_sensitivity_values(
            full_df,
            force_rebuild=tables_rebuilt
        )
    )

    plot_grouped_sensitivity_bars(
        summary_df
    )


if __name__ == "__main__":
    main()
