#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
pareto_front_three_states.py

Single parallel-axis figure showing Julie's three policy/evaluation states:

  1. Historical Pareto policies over historical data, colored in PuBu blues.
  2. The same historical Pareto policies over climate projections, shown gray.
  3. Re-optimized/robust Pareto policies over climate projections, colored in
     OrRd reds.

The script saves two versions:

  - shared revenue scale: blue and red groups use the same revenue vmin/vmax.
  - separate revenue scales: each colored group is normalized over its own
    revenue range.

Objective rows:
  0: spill
  1: flood
  2: BPA revenue objective
  3: fossils

The BPA revenue objective is assumed to be stored as negative because it is
maximized, so plotted labels and color values use -BPA_R.

Figure formatting:
  The three policy-set legend entries form one column to the right.
  Both colorbars are stacked beneath the legend in that right-hand column.
  Larger tick labels and wrapped colorbar captions improve readability.
  Objective values and color scales are unchanged.

Cache-only plotting:
  Reads an existing Fig. 7 redistribution/objective summary, or the earlier
  centroid/objective summary, then keeps a small JSON cache of the three
  objective tables. No policy directories or objectives*.txt files are scanned.
  Missing, incomplete, or incompatible caches cause an immediate error.

  PARETO_OBJECTIVE_SUMMARY: explicit existing summary CSV or pickle path.
  PARETO_CACHE_PATH: optional location for the compact JSON plotting cache.
  FIG_CACHE_DIR: otherwise selects the JSON cache directory.
  FIG_OUT_DIR: location for the two PNG/PDF figure variants.

  FORCE_REBUILD_CACHE does not enable raw-file reading in this script.
"""

import os
import json
import pickle
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import matplotlib.lines as mlines
import seaborn as sns


# =========================================================
# CONFIG
# =========================================================

sns.set(style="darkgrid")

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT",
    "/project/quinnlab/ss9vz/CRB_Opt1"
)

HIST_OVER_HIST_DIR = os.environ.get(
    "HIST_OVER_HIST_DIR",
    os.path.join(PROJECT_ROOT, "over_historical_data")
)

HIST_OVER_PROJ_DIR = os.environ.get(
    "HIST_OVER_PROJ_DIR",
    os.path.join(PROJECT_ROOT, "resimulate_over_all")
)

ROBUST_OVER_PROJ_DIR = os.environ.get(
    "ROBUST_OVER_PROJ_DIR",
    os.path.join(PROJECT_ROOT, "previous_over_all")
)

OUT_DIR = os.environ.get("FIG_OUT_DIR", ".")
os.makedirs(OUT_DIR, exist_ok=True)

CACHE_DIR = os.environ.get(
    "FIG_CACHE_DIR", os.path.join(OUT_DIR, "cache")
)
PARETO_CACHE_PATH = os.environ.get(
    "PARETO_CACHE_PATH",
    os.path.join(CACHE_DIR, "pareto_parallel_three_policy_states_objectives.json")
)
PARETO_OBJECTIVE_SUMMARY = os.environ.get(
    "PARETO_OBJECTIVE_SUMMARY", ""
).strip()

# These are known processed-summary outputs, never raw-data search patterns.
SUMMARY_CACHE_PATHS = [
    os.path.join(
        ROBUST_OVER_PROJ_DIR, "Figures", "TDA_Redistribution_Objectives",
        "cache", "redistribution_area_objectives.pkl"
    ),
    os.path.join(
        ROBUST_OVER_PROJ_DIR, "Figures", "TDA_Redistribution_Objectives",
        "redistribution_policy_metrics_and_objectives.csv"
    ),
    os.path.join(
        ROBUST_OVER_PROJ_DIR, "Figures", "CentroidShift_ObjectiveComparison",
        "cache", "centroid_shift_objectives_four_evaluations_summary.csv"
    ),
]
CACHE_VERSION = 1

HIST_POLICY_IDS = list(range(52))
ROBUST_POLICY_IDS = list(range(41))

OBJECTIVE_COLUMNS = [
    "Env_Spills",
    "Flood_H",
    "BPA_R",
    "Fossils"
]

OBJECTIVE_ROWS = {
    "Env_Spills": 0,
    "Flood_H": 1,
    "BPA_R": 2,
    "Fossils": 3,
}

BPA_REVENUE_IS_NEGATED_OBJECTIVE = True

AXIS_LABELS = [
    r"$J_{Spills}$" + "\n " + r"$\mathregular{(kcfs^2)}$",
    r"$J_{Flood}$" + "\n(ft)",
    r"$J_{Revenue}$" + "\n " + r"$\mathregular{(10^6 dollars)}$",
    r"$J_{Fossils}$" + "\n(MWh/day)"
]

PRECISION = [0, 2, 2, 0]

HIST_HIST_CMAP = plt.cm.PuBu
ROBUST_PROJ_CMAP = plt.cm.OrRd

GRAY_COLOR = "0.58"
GRAY_ALPHA = 0.42
GRAY_LW = 1.15

COLOR_ALPHA = 0.88
COLOR_LW = 1.65

PLOT_REVISION = "fig4-right-column-legend-and-colorbars-cache-only-3"
LEGEND_FONT_SIZE = 14
COLORBAR_LABEL_FONT_SIZE = 15
COLORBAR_TICK_FONT_SIZE = 13

OUT_SHARED_PNG = os.path.join(
    OUT_DIR,
    "pareto_parallel_three_policy_states_shared_revenue_scale.png"
)

OUT_SHARED_PDF = os.path.join(
    OUT_DIR,
    "pareto_parallel_three_policy_states_shared_revenue_scale.pdf"
)

OUT_SEPARATE_PNG = os.path.join(
    OUT_DIR,
    "pareto_parallel_three_policy_states_separate_revenue_scales.png"
)

OUT_SEPARATE_PDF = os.path.join(
    OUT_DIR,
    "pareto_parallel_three_policy_states_separate_revenue_scales.pdf"
)


# =========================================================
# CACHED OBJECTIVE TABLES ONLY
# =========================================================

def objective_directories():
    return {
        "historical": HIST_OVER_HIST_DIR,
        "resimulated": HIST_OVER_PROJ_DIR,
        "reoptimized": ROBUST_OVER_PROJ_DIR,
    }


def cache_metadata():
    return {
        "cache_version": CACHE_VERSION,
        "objective_directories": objective_directories(),
        "historical_policy_ids": HIST_POLICY_IDS,
        "reoptimized_policy_ids": ROBUST_POLICY_IDS,
        "objective_columns": OBJECTIVE_COLUMNS,
        "bpa_revenue_is_negated_objective": BPA_REVENUE_IS_NEGATED_OBJECTIVE,
    }


def validate_policy_tables(tables):
    result = {}
    for group in ("historical", "resimulated", "reoptimized"):
        if group not in tables:
            raise ValueError("Cached objective tables are missing " + group)
        table = pd.DataFrame(tables[group]).copy()
        required = ["policy"] + OBJECTIVE_COLUMNS
        missing = [column for column in required if column not in table.columns]
        if missing:
            raise ValueError("{} cache is missing columns: {}".format(group, missing))
        table = table[required]
        for column in required:
            table[column] = pd.to_numeric(table[column], errors="coerce")
        if not np.all(np.isfinite(table.values.astype(float))):
            raise ValueError(group + " cache contains missing or nonfinite values")
        policy_values = table["policy"].values.astype(float)
        if np.any(policy_values != np.floor(policy_values)):
            raise ValueError(group + " cache contains noninteger policy IDs")
        table["policy"] = table["policy"].astype(int)
        if table["policy"].duplicated().any():
            raise ValueError(group + " cache contains duplicate policy IDs")
        expected = HIST_POLICY_IDS if group != "reoptimized" else ROBUST_POLICY_IDS
        if set(table["policy"]) != set(expected):
            raise ValueError(
                "{} cache must contain exactly policy IDs {} through {} ({} policies); "
                "found {}. No raw files will be read.".format(
                    group, min(expected), max(expected), len(expected), len(table)
                )
            )
        if BPA_REVENUE_IS_NEGATED_OBJECTIVE and np.any(table["BPA_R"] > 0):
            raise ValueError(group + " cache does not use the expected negative revenue objective")
        result[group] = table.sort_values("policy").reset_index(drop=True)
    return result


def tables_from_summary(summary, metadata=None):
    if not isinstance(summary, pd.DataFrame):
        raise ValueError("The saved objective summary must be a DataFrame")
    if metadata and "objective_directories" in metadata:
        for group, expected in objective_directories().items():
            actual = metadata["objective_directories"].get(group)
            if actual is None or os.path.normpath(actual) != os.path.normpath(expected):
                raise ValueError("Cached source directory differs for " + group)

    if "group" in summary.columns and "policy_id" in summary.columns:
        group_column, policy_column = "group", "policy_id"
        group_values = {
            "historical": "historical", "resimulated": "resimulated",
            "reoptimized": "reoptimized",
        }
    elif "evaluation_key" in summary.columns and "policy" in summary.columns:
        group_column, policy_column = "evaluation_key", "policy"
        summary = summary.rename(columns={
            "avg_spill": "spill", "avg_flood": "flood", "avg_fossils": "fossils",
        })
        group_values = {
            "historical": "historical_pareto_over_historical",
            "resimulated": "historical_pareto_over_future",
            "reoptimized": "robust_pareto_over_future",
        }
    else:
        raise ValueError("Unrecognized cached summary: need group/policy_id or evaluation_key/policy")

    revenue_column = "revenue" if "revenue" in summary.columns else "bpa_revenue"
    required = ["spill", "flood", revenue_column, "fossils"]
    missing = [column for column in required if column not in summary.columns]
    if missing:
        raise ValueError("Saved summary is missing objective columns: {}".format(missing))
    tables = {}
    for group, saved_group in group_values.items():
        sub = summary[summary[group_column] == saved_group].copy()
        if "source_directory" in sub.columns:
            expected = os.path.normpath(objective_directories()[group])
            if any(os.path.normpath(str(path)) != expected for path in sub["source_directory"]):
                raise ValueError("Cached source directory differs for " + group)
        revenue = pd.to_numeric(sub[revenue_column], errors="coerce")
        if np.any(revenue < 0):
            raise ValueError("Saved summary revenue must be positive million USD")
        tables[group] = pd.DataFrame({
            "policy": sub[policy_column],
            "Env_Spills": sub["spill"],
            "Flood_H": sub["flood"],
            "BPA_R": -revenue if BPA_REVENUE_IS_NEGATED_OBJECTIVE else revenue,
            "Fossils": sub["fossils"],
        })
    return validate_policy_tables(tables)


def read_cached_summary(path):
    suffix = os.path.splitext(path)[1].lower()
    if suffix == ".csv":
        return tables_from_summary(pd.read_csv(path))
    if suffix in (".pkl", ".pickle"):
        with open(path, "rb") as stream:
            payload = pickle.load(stream)
        if isinstance(payload, dict) and "summary" in payload:
            return tables_from_summary(payload["summary"], payload.get("metadata"))
        return tables_from_summary(payload)
    raise ValueError("PARETO_OBJECTIVE_SUMMARY must point to a saved CSV or pickle summary")


def save_plot_cache(tables, source):
    payload = {
        "metadata": cache_metadata(),
        "source_summary": os.path.abspath(source),
        "tables": {group: table.to_dict(orient="records") for group, table in tables.items()},
    }
    parent = os.path.dirname(os.path.abspath(PARETO_CACHE_PATH))
    os.makedirs(parent, exist_ok=True)
    with open(PARETO_CACHE_PATH + ".tmp", "w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
    os.replace(PARETO_CACHE_PATH + ".tmp", PARETO_CACHE_PATH)
    print("Saved compact plotting cache:", PARETO_CACHE_PATH, flush=True)


def load_cached_policy_tables():
    print("Cache-only plotting: no raw objective-file reads or rebuilds.", flush=True)
    errors = []
    if PARETO_OBJECTIVE_SUMMARY:
        # An explicit source takes precedence over the derived plotting cache.
        if not os.path.isfile(PARETO_OBJECTIVE_SUMMARY):
            raise RuntimeError(
                "Saved summary not found: {}. No raw files were read."
                .format(PARETO_OBJECTIVE_SUMMARY)
            )
        tables = read_cached_summary(PARETO_OBJECTIVE_SUMMARY)
        print("Using saved objective summary:", PARETO_OBJECTIVE_SUMMARY, flush=True)
        save_plot_cache(tables, PARETO_OBJECTIVE_SUMMARY)
        return tables

    if os.path.isfile(PARETO_CACHE_PATH):
        try:
            with open(PARETO_CACHE_PATH, "r", encoding="utf-8") as stream:
                payload = json.load(stream)
            if payload.get("metadata") != cache_metadata():
                raise ValueError("Plotting-cache metadata differs from the configured policy sets/directories")
            tables = validate_policy_tables(payload["tables"])
            print("Using compact plotting cache:", PARETO_CACHE_PATH, flush=True)
            return tables
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append("{}: {}".format(PARETO_CACHE_PATH, error))

    for path in SUMMARY_CACHE_PATHS:
        if not os.path.isfile(path):
            continue
        try:
            tables = read_cached_summary(path)
        except (OSError, ValueError, KeyError, TypeError, EOFError, pickle.UnpicklingError) as error:
            errors.append("{}: {}".format(path, error))
            continue
        print("Using saved objective summary:", path, flush=True)
        save_plot_cache(tables, path)
        return tables

    checked = [PARETO_CACHE_PATH] + SUMMARY_CACHE_PATHS
    raise RuntimeError(
        "No complete, compatible objective cache was found. No raw files were read.\n"
        "Set PARETO_OBJECTIVE_SUMMARY to the existing Fig. 7 "
        "redistribution_policy_metrics_and_objectives.csv or redistribution_area_objectives.pkl, "
        "or the centroid/objective summary CSV.\nChecked:\n  {}{}".format(
            "\n  ".join(checked),
            "\nRejected cached summaries:\n  " + "\n  ".join(errors) if errors else "",
        )
    )


def add_bpa_revenue(df):
    df = df.copy()

    bpa = pd.to_numeric(
        df["BPA_R"],
        errors="coerce"
    )

    if BPA_REVENUE_IS_NEGATED_OBJECTIVE:
        df["BPA_revenue_for_color"] = -bpa
    else:
        df["BPA_revenue_for_color"] = bpa

    return df


# =========================================================
# PLOTTING HELPERS
# =========================================================

def display_value(raw_value, column):
    if column == "BPA_R" and BPA_REVENUE_IS_NEGATED_OBJECTIVE:
        return -raw_value

    return raw_value


def format_objective_value(value, precision):
    if not np.isfinite(value):
        return "NA"

    if precision != 0:
        return str(np.round(value, precision))

    return str(int(np.round(value)))


def build_bottom_labels(mins):
    labels = []

    for i, axis_label in enumerate(AXIS_LABELS):
        value = display_value(mins[i], OBJECTIVE_COLUMNS[i])
        label = format_objective_value(value, PRECISION[i])
        labels.append(label + "\n" + axis_label)

    return labels


def build_top_labels(maxs):
    labels = []

    for i in range(len(AXIS_LABELS)):
        value = display_value(maxs[i], OBJECTIVE_COLUMNS[i])
        labels.append(format_objective_value(value, PRECISION[i]))

    return labels


def scale_table(table, mins, maxs):
    scaled = table.copy()

    for i, column in enumerate(table.columns):
        denom = maxs[i] - mins[i]

        if denom == 0:
            scaled[column] = 0.5
        else:
            scaled[column] = (table[column] - mins[i]) / denom

    return scaled


def panel_limits(*tables):
    combined = pd.concat(
        [table[OBJECTIVE_COLUMNS] for table in tables if table is not None],
        axis=0,
        ignore_index=True
    )

    mins = np.nanmin(combined.values.astype(float), axis=0)
    maxs = np.nanmax(combined.values.astype(float), axis=0)

    return mins, maxs


def style_parallel_axis(ax, mins, maxs):
    xs = np.arange(len(OBJECTIVE_COLUMNS))

    ax.set_xticks(xs)
    ax.set_xlim(0, len(OBJECTIVE_COLUMNS) - 1)
    ax.set_ylim(0, 1)

    ax.set_xticklabels(
        build_bottom_labels(mins),
        fontsize=13
    )

    ax.tick_params(
        axis="y",
        labelleft=False,
        left=False,
        right=False
    )

    ax.tick_params(
        axis="x",
        top=False,
        bottom=False,
        pad=2
    )

    for spine in ["top", "bottom", "left", "right"]:
        ax.spines[spine].set_visible(False)

    for x in xs:
        ax.plot(
            [x, x],
            [0, 1],
            color="black",
            linewidth=0.9,
            zorder=0
        )

    ax_top = ax.twiny()
    ax_top.set_xticks(xs)
    ax_top.set_xlim(0, len(OBJECTIVE_COLUMNS) - 1)
    ax_top.set_ylim(0, 1)
    ax_top.set_xticklabels(
        build_top_labels(maxs),
        fontsize=13
    )

    ax_top.tick_params(
        axis="y",
        labelleft=False,
        left=False,
        right=False
    )

    ax_top.tick_params(
        axis="x",
        top=False,
        bottom=False,
        pad=2
    )

    for spine in ["top", "bottom", "left", "right"]:
        ax_top.spines[spine].set_visible(False)

    return ax_top


def make_policy_revenue_map(table):
    return dict(
        zip(
            table["policy"].astype(int),
            pd.to_numeric(
                table["BPA_revenue_for_color"],
                errors="coerce"
            ).astype(float)
        )
    )


def sort_by_revenue(table, policy_to_revenue):
    sorted_table = table.copy()
    sorted_table["color_sort"] = sorted_table["policy"].map(policy_to_revenue)

    return sorted_table.sort_values(
        "color_sort"
    ).reset_index(drop=True)


def plot_parallel_lines(
    ax,
    table,
    mins,
    maxs,
    policy_to_revenue=None,
    cmap=None,
    norm=None,
    fixed_color=None,
    linewidth=1.0,
    alpha=0.8,
    zorder=1
):
    scaled = scale_table(
        table[OBJECTIVE_COLUMNS],
        mins,
        maxs
    )

    xs = np.arange(len(OBJECTIVE_COLUMNS))

    for idx, (_, row) in enumerate(scaled.iterrows()):
        policy_id = int(table.iloc[idx]["policy"])

        if fixed_color is not None:
            color = fixed_color
        else:
            value = policy_to_revenue.get(policy_id, np.nan)

            if not np.isfinite(value):
                color = "0.35"
            else:
                color = cmap(norm(value))

        ax.plot(
            xs,
            row.values.astype(float),
            color=color,
            linewidth=linewidth,
            alpha=alpha,
            zorder=zorder
        )


def draw_figure(
    hist_hist_df,
    hist_proj_df,
    robust_proj_df,
    hist_hist_revenue,
    robust_proj_revenue,
    hist_hist_norm,
    robust_proj_norm,
    out_png,
    out_pdf,
    title_suffix
):
    mins, maxs = panel_limits(
        hist_hist_df,
        hist_proj_df,
        robust_proj_df
    )

    fig, ax = plt.subplots(
        1,
        1,
        figsize=(11.4, 7.4)
    )

    fig.subplots_adjust(
        left=0.080,
        right=0.700,
        top=0.84,
        bottom=0.16
    )

    style_parallel_axis(ax, mins, maxs)

    plot_parallel_lines(
        ax,
        hist_proj_df.sort_values("policy").reset_index(drop=True),
        mins,
        maxs,
        fixed_color=GRAY_COLOR,
        linewidth=GRAY_LW,
        alpha=GRAY_ALPHA,
        zorder=1
    )

    plot_parallel_lines(
        ax,
        sort_by_revenue(hist_hist_df, hist_hist_revenue),
        mins,
        maxs,
        policy_to_revenue=hist_hist_revenue,
        cmap=HIST_HIST_CMAP,
        norm=hist_hist_norm,
        linewidth=COLOR_LW,
        alpha=COLOR_ALPHA,
        zorder=3
    )

    plot_parallel_lines(
        ax,
        sort_by_revenue(robust_proj_df, robust_proj_revenue),
        mins,
        maxs,
        policy_to_revenue=robust_proj_revenue,
        cmap=ROBUST_PROJ_CMAP,
        norm=robust_proj_norm,
        linewidth=COLOR_LW,
        alpha=COLOR_ALPHA,
        zorder=4
    )

    ax.set_title(
        "Historical degradation and robust re-optimization across objectives",
        fontsize=14,
        fontweight="bold",
        pad=18
    )

    legend_handles = [
        mlines.Line2D(
            [],
            [],
            color=HIST_HIST_CMAP(0.78),
            linewidth=2.3,
            alpha=COLOR_ALPHA,
            label="Historical policies over\nhistorical conditions"
        ),
        mlines.Line2D(
            [],
            [],
            color=GRAY_COLOR,
            linewidth=2.0,
            alpha=GRAY_ALPHA,
            label="Historical policies over\nfuture scenarios"
        ),
        mlines.Line2D(
            [],
            [],
            color=ROBUST_PROJ_CMAP(0.72),
            linewidth=2.3,
            alpha=COLOR_ALPHA,
            label="Re-optimized policies\nover future scenarios"
        )
    ]

    fig.legend(
        handles=legend_handles,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.745, 0.84),
        ncol=1,
        fontsize=LEGEND_FONT_SIZE,
        handlelength=2.3,
        handletextpad=0.8,
        labelspacing=1.5,
        borderaxespad=0.0
    )

    cax_blue = fig.add_axes([0.755, 0.47, 0.22, 0.036])
    cax_red = fig.add_axes([0.755, 0.23, 0.22, 0.036])

    sm_blue = ScalarMappable(
        norm=hist_hist_norm,
        cmap=HIST_HIST_CMAP
    )
    sm_blue.set_array([])
    cbar_blue = fig.colorbar(
        sm_blue,
        cax=cax_blue,
        orientation="horizontal"
    )
    cbar_blue.set_label(
        "Historical-policy\nBPA revenue (million USD)",
        fontsize=COLORBAR_LABEL_FONT_SIZE,
        labelpad=6
    )
    cbar_blue.ax.tick_params(
        labelsize=COLORBAR_TICK_FONT_SIZE,
        length=5,
        pad=4
    )

    sm_red = ScalarMappable(
        norm=robust_proj_norm,
        cmap=ROBUST_PROJ_CMAP
    )
    sm_red.set_array([])
    cbar_red = fig.colorbar(
        sm_red,
        cax=cax_red,
        orientation="horizontal"
    )
    cbar_red.set_label(
        "Re-optimized-policy\nBPA revenue (million USD)",
        fontsize=COLORBAR_LABEL_FONT_SIZE,
        labelpad=6
    )
    cbar_red.ax.tick_params(
        labelsize=COLORBAR_TICK_FONT_SIZE,
        length=5,
        pad=4
    )

    fig.savefig(
        out_png,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.04
    )

    fig.savefig(
        out_pdf,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.04
    )

    plt.close(fig)

    return [out_png, out_pdf]


# =========================================================
# MAIN
# =========================================================

def main():
    print("Plot revision:", PLOT_REVISION)
    tables = load_cached_policy_tables()
    hist_hist_df = tables["historical"]
    hist_proj_df = tables["resimulated"]
    robust_proj_df = tables["reoptimized"]

    hist_hist_df = add_bpa_revenue(hist_hist_df)
    hist_proj_df = add_bpa_revenue(hist_proj_df)
    robust_proj_df = add_bpa_revenue(robust_proj_df)

    hist_hist_revenue = make_policy_revenue_map(hist_hist_df)
    robust_proj_revenue = make_policy_revenue_map(robust_proj_df)

    hist_hist_values = np.asarray(
        list(hist_hist_revenue.values()),
        dtype=float
    )
    robust_proj_values = np.asarray(
        list(robust_proj_revenue.values()),
        dtype=float
    )

    hist_hist_values = hist_hist_values[np.isfinite(hist_hist_values)]
    robust_proj_values = robust_proj_values[np.isfinite(robust_proj_values)]

    if hist_hist_values.size == 0:
        raise RuntimeError("No valid historical-policy BPA revenue values found.")

    if robust_proj_values.size == 0:
        raise RuntimeError("No valid re-optimized-policy BPA revenue values found.")

    shared_values = np.concatenate([
        hist_hist_values,
        robust_proj_values
    ])

    shared_norm = Normalize(
        vmin=float(np.nanmin(shared_values)),
        vmax=float(np.nanmax(shared_values))
    )

    hist_hist_norm = Normalize(
        vmin=float(np.nanmin(hist_hist_values)),
        vmax=float(np.nanmax(hist_hist_values))
    )

    robust_proj_norm = Normalize(
        vmin=float(np.nanmin(robust_proj_values)),
        vmax=float(np.nanmax(robust_proj_values))
    )

    saved_paths = []

    saved_paths.extend(
        draw_figure(
            hist_hist_df,
            hist_proj_df,
            robust_proj_df,
            hist_hist_revenue,
            robust_proj_revenue,
            shared_norm,
            shared_norm,
            OUT_SHARED_PNG,
            OUT_SHARED_PDF,
            "shared BPA revenue color scale"
        )
    )

    saved_paths.extend(
        draw_figure(
            hist_hist_df,
            hist_proj_df,
            robust_proj_df,
            hist_hist_revenue,
            robust_proj_revenue,
            hist_hist_norm,
            robust_proj_norm,
            OUT_SEPARATE_PNG,
            OUT_SEPARATE_PDF,
            "separate BPA revenue color scales"
        )
    )

    print("\nSummary:")
    print("  Historical policies over history:", len(hist_hist_df))
    print("  Historical policies over projections:", len(hist_proj_df))
    print("  Re-optimized policies over projections:", len(robust_proj_df))
    print(
        "  Historical-policy revenue range:",
        float(np.nanmin(hist_hist_values)),
        "to",
        float(np.nanmax(hist_hist_values))
    )
    print(
        "  Re-optimized-policy revenue range:",
        float(np.nanmin(robust_proj_values)),
        "to",
        float(np.nanmax(robust_proj_values))
    )

    print("Saved:")
    for saved_path in saved_paths:
        print(" ", saved_path)


if __name__ == "__main__":
    main()
