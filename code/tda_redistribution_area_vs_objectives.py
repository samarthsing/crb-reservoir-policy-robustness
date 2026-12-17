#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Relate the integrated absolute RF-UF difference to four objectives.

For each cached 365-day policy curve g(d):
    A = sum_d abs(g(d))                         [cfs-days]
    F = A / mean_annual_unregulated_flow_sum    [dimensionless]

These are areas of the curves in the existing seasonality figure. The
future curves preserve that figure's median across scenarios. This is not
the mean of per-year/per-scenario absolute areas, which requires raw data.

Annual normalization uses the historical UF curve for historical conditions
and the mean annual UF sum across panel-A scenarios for future conditions.
UF is assumed identical across policies, as in the seasonality script.

A counts excess releases and withheld flow. When annual RF and UF volumes
balance, A/2 represents the volume moved between seasons. Signed imbalance
is exported so this assumption can be checked.

Reads the existing Sep-Aug curve cache, then only small objective files.
Saves a separate result cache; later runs do not reread objectives.
"""

import os
import pickle
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


PROJECT_ROOT = os.environ.get("PROJECT_ROOT", "/project/quinnlab/ss9vz/CRB_Opt1")
HISTORICAL_DIR = os.environ.get(
    "HISTORICAL_DIR", os.path.join(PROJECT_ROOT, "over_historical_data")
)
FUTURE_DIR = os.environ.get(
    "FUTURE_DIR", os.path.join(PROJECT_ROOT, "previous_over_all")
)
HISTORICAL_FUTURE_DIR = os.environ.get(
    "HISTORICAL_FUTURE_DIR",
    os.environ.get("HISTORICAL_PROJECTION_DIR", os.path.join(PROJECT_ROOT, "resimulate_over_all"))
)
SEASONAL_CACHE_PATH = os.environ.get(
    "SEASONAL_CACHE_PATH",
    os.path.join(
        FUTURE_DIR, "Figures", "TDASeasonality_Optimized", "cache",
        "tda_rf_minus_tda_uf_four_panels_optimized_water_year_sep1_full10.pkl"
    )
)
OUT_DIR = os.environ.get(
    "FIG_OUT_DIR", os.path.join(FUTURE_DIR, "Figures", "TDA_Redistribution_Objectives")
)
CACHE_PATH = os.path.join(OUT_DIR, "cache", "redistribution_area_objectives.pkl")
FORCE_REBUILD_CACHE = os.environ.get(
    "FORCE_REBUILD_CACHE", "0"
).strip().lower() in {"1", "true", "yes", "y"}
SAVE_PDF = True
CACHE_VERSION = 1
PLOT_REVISION = "fig7-inside-rho-larger-legend-bottom-x-labels-1"
AXIS_LABEL_FONT_SIZE = 13
TICK_LABEL_FONT_SIZE = 12
RHO_FONT_SIZE = 15
LEGEND_FONT_SIZE = 14
RHO_CORNERS = {
    "flood": "lower left",
    "spill": "lower left",
    "revenue": "upper left",
    "fossils": "upper left"
}
DAYS_PER_YEAR = 365
CFS_DAY_TO_ACRE_FT = 86400.0 / 43560.0

GROUPS = ["historical", "resimulated", "reoptimized"]
GROUP_LABELS = {
    "historical": "Historical policies over historical conditions",
    "resimulated": "Historical policies over future scenarios",
    "reoptimized": "Re-optimized policies over future scenarios"
}
CURVE_KEYS = {
    "historical": "historical_net",
    "resimulated": "historical_projection_net",
    "reoptimized": "climate_net"
}
OBJECTIVES = ["flood", "spill", "revenue", "fossils"]
TITLES = {
    "flood": "Flooding", "spill": "Spill violations",
    "revenue": "BPA Revenue", "fossils": "Fossil fuel generation"
}
YLABELS = {
    "flood": "Flooding\n(ft)",
    "spill": "Spill violations\n(kcfs$^2$)",
    "revenue": "BPA revenue\n($M)",
    "fossils": "Fossil fuel generation\n(MWh/day)"
}
METRICS = ["absolute_area_maf", "absolute_area_fraction"]
XLABELS = {
    "absolute_area_maf": "Integrated |TDA_RF - TDA_UF|\n(million acre-ft)",
    "absolute_area_fraction": "Integrated absolute difference /\nannual TDA_UF volume"
}


def objective_directories():
    return {
        "historical": HISTORICAL_DIR,
        "resimulated": HISTORICAL_FUTURE_DIR,
        "reoptimized": FUTURE_DIR
    }


def result_metadata():
    stat = os.stat(SEASONAL_CACHE_PATH)
    return {
        "cache_version": CACHE_VERSION,
        "seasonal_cache_path": os.path.abspath(SEASONAL_CACHE_PATH),
        "seasonal_cache_size": stat.st_size,
        "seasonal_cache_mtime_ns": stat.st_mtime_ns,
        "objective_directories": objective_directories(),
        "metric_definition": "sum_absolute_displayed_curve",
        "normalization": "mean_annual_UF_volume_in_respective_world",
        "cfs_day_to_acre_ft": CFS_DAY_TO_ACRE_FT
    }


def checked_curve(values, label, nonnegative=False):
    curve = np.asarray(values, dtype=float)
    if curve.shape != (DAYS_PER_YEAR,) or not np.all(np.isfinite(curve)):
        raise ValueError("{} must contain 365 finite daily values.".format(label))
    if nonnegative and np.any(curve < 0):
        raise ValueError("Negative unregulated flow in " + label)
    return curve


def load_seasonal_cache():
    if not os.path.isfile(SEASONAL_CACHE_PATH):
        raise FileNotFoundError(
            "Water-year curve cache not found: {}. Run the water-year seasonality "
            "script first, or set SEASONAL_CACHE_PATH.".format(SEASONAL_CACHE_PATH)
        )
    with open(SEASONAL_CACHE_PATH, "rb") as handle:
        cached = pickle.load(handle)
    meta = cached.get("metadata", {})
    for key, expected in (
        ("days_per_year", 365), ("years_to_use", 10),
        ("seasonal_year_start_month", "Sep"),
        ("processing", "drop_optional_initial_row_then_first_3650_no_rotation")
    ):
        if meta.get(key) != expected:
            raise ValueError("Need the recalculated ten-water-year cache; mismatch in " + key)
    for key in CURVE_KEYS.values():
        if not cached.get(key):
            raise ValueError("Curve cache is missing " + key)
    print("Using existing seasonal curves:", SEASONAL_CACHE_PATH, flush=True)
    return cached


def annual_flow_sums(cached):
    panel = cached["panel_a"]
    hist = checked_curve(panel["historical_curve"], "Historical UF", nonnegative=True)
    future = [
        checked_curve(curve, "Future UF", nonnegative=True)
        for curve in panel["projection_curves"]
    ]
    expected = int(cached["metadata"]["num_scenarios"])
    if len(future) != expected:
        raise ValueError(
            "Panel A has {} UF curves, but {} scenarios were requested. "
            "Complete the source cache before normalizing.".format(len(future), expected)
        )
    hist_sum = float(np.sum(hist))
    future_sum = float(np.mean([np.sum(curve) for curve in future]))
    if hist_sum <= 0 or future_sum <= 0:
        raise ValueError("Annual unregulated-flow sums must be positive.")
    return {"historical": hist_sum, "resimulated": future_sum, "reoptimized": future_sum}


def area_metrics(curve, annual_uf_sum):
    curve = checked_curve(curve, "RF-UF curve")
    if not np.isfinite(annual_uf_sum) or annual_uf_sum <= 0:
        raise ValueError("Annual UF sum must be finite and positive.")
    excess = float(np.maximum(curve, 0).sum())
    withheld = float(np.maximum(-curve, 0).sum())
    absolute = excess + withheld
    factor = CFS_DAY_TO_ACRE_FT / 1e6
    return {
        "absolute_area_cfs_days": absolute,
        "absolute_area_maf": absolute * factor,
        "absolute_area_fraction": absolute / annual_uf_sum,
        "excess_release_volume_maf": excess * factor,
        "withheld_flow_volume_maf": withheld * factor,
        "signed_volume_difference_maf": (excess - withheld) * factor,
        "net_imbalance_fraction": (excess - withheld) / annual_uf_sum,
        "annual_uf_volume_maf": annual_uf_sum * factor
    }


def parse_objectives(values):
    flat = pd.to_numeric(
        pd.Series(np.asarray(values).ravel()), errors="coerce"
    ).to_numpy(dtype=float)
    if len(flat) < 4 or not np.all(np.isfinite(flat[:4])):
        return None
    # Objective order follows the existing centroid/objective script.
    return {
        "spill": float(flat[0]), "flood": float(flat[1]),
        "revenue": abs(float(flat[2])), "fossils": float(flat[3])
    }


def read_objective_file(path):
    if not os.path.isfile(path):
        return None
    frame = pd.read_csv(path, header=None, sep=r"[\s,]+", engine="python")
    return parse_objectives(frame.to_numpy())


def read_pareto_lookup(path):
    if not os.path.isfile(path):
        return {}
    frame = pd.read_csv(path, header=None, sep=r"[\s,]+", engine="python")
    result = {}
    for pid in range(len(frame)):
        objective = parse_objectives(frame.iloc[pid].to_numpy())
        if objective is not None:
            result[pid] = objective
    return result


def policy_objectives(directory, pid, scenarios, fallback):
    rows = []
    for scenario in scenarios:
        path = os.path.join(directory, "policy{}".format(pid), "objectives{}.txt".format(scenario))
        objective = read_objective_file(path)
        if objective is not None:
            rows.append(objective)
    if len(rows) == len(scenarios):
        result = {key: float(np.mean([row[key] for row in rows])) for key in OBJECTIVES}
        result.update(objective_scenario_count=len(rows), objective_source="objectives_files")
        return result
    if not rows and pid in fallback:
        result = dict(fallback[pid])
        result.update(objective_scenario_count=np.nan, objective_source="pareto_table")
        return result
    raise RuntimeError(
        "Policy {} in {} has {}/{} valid objective files. "
        "Stopping rather than averaging a different scenario subset.".format(
            pid, directory, len(rows), len(scenarios)
        )
    )


def build_summary():
    cached = load_seasonal_cache()
    denominators = annual_flow_sums(cached)
    meta = cached["metadata"]
    future_scenarios = list(range(meta["scenario_start"], meta["scenario_start"] + meta["num_scenarios"]))
    rows = []
    for group, directory in objective_directories().items():
        curves = cached[CURVE_KEYS[group]]
        scenarios = [meta["hist_scenario_id"]] if group == "historical" else future_scenarios
        pareto_filename = "pareto_front_resimulated_historical.txt" if group == "historical" else "pareto_front.txt"
        fallback = read_pareto_lookup(os.path.join(directory, pareto_filename))
        print("Reading small objective files for {} cached {} policies...".format(len(curves), group), flush=True)
        for pid in sorted(curves):
            row = {"group": group, "policy_id": int(pid)}
            row.update(area_metrics(curves[pid], denominators[group]))
            row.update(policy_objectives(directory, pid, scenarios, fallback))
            row.update(
                curve_scenario_count_reference=len(scenarios),
                metric_definition="area_of_displayed_seasonal_curve",
                water_year_start="Sep 1"
            )
            rows.append(row)
    return pd.DataFrame(rows)


def load_or_build_summary():
    if not os.path.isfile(SEASONAL_CACHE_PATH):
        raise FileNotFoundError("Set SEASONAL_CACHE_PATH to the ten-water-year curve pickle.")
    expected = result_metadata()
    if not FORCE_REBUILD_CACHE and os.path.isfile(CACHE_PATH):
        with open(CACHE_PATH, "rb") as handle:
            cached = pickle.load(handle)
        if cached.get("metadata") == expected:
            print("Using redistribution/objective result cache:", CACHE_PATH, flush=True)
            return cached["summary"]
    summary = build_summary()
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    temporary_path = CACHE_PATH + ".tmp"
    with open(temporary_path, "wb") as handle:
        pickle.dump({"metadata": expected, "summary": summary}, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary_path, CACHE_PATH)
    return summary


def correlation_table(summary):
    rows = []
    for metric in METRICS:
        for objective in OBJECTIVES:
            for group in GROUPS:
                sub = summary[summary["group"] == group]
                x = sub[metric].to_numpy(dtype=float)
                y = sub[objective].to_numpy(dtype=float)
                good = np.isfinite(x) & np.isfinite(y)
                x, y = x[good], y[good]
                rho, p_value = np.nan, np.nan
                if len(x) >= 3 and np.unique(x).size > 1 and np.unique(y).size > 1:
                    rho, p_value = spearmanr(x, y)
                rows.append({
                    "metric": metric, "objective": objective, "group": group,
                    "n_policies": len(x), "spearman_rho": float(rho),
                    "spearman_p_value": float(p_value)
                })
    return pd.DataFrame(rows)


def make_figure(summary, correlations, metric):
    hist = summary[summary["group"] == "historical"]
    reoptimized = summary[summary["group"] == "reoptimized"]
    hist_norm = Normalize(float(hist["revenue"].min()), float(hist["revenue"].max()))
    red_norm = Normalize(float(reoptimized["revenue"].min()), float(reoptimized["revenue"].max()))
    cmaps = {"historical": plt.cm.PuBu, "reoptimized": plt.cm.OrRd}
    norms = {"historical": hist_norm, "reoptimized": red_norm}
    stat_colors = {"historical": plt.cm.PuBu(0.85), "resimulated": "0.40", "reoptimized": plt.cm.OrRd(0.75)}
    markers = {"historical": "o", "resimulated": "o", "reoptimized": "D"}
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10))
    fig.subplots_adjust(left=0.11, right=0.98, top=0.92, bottom=0.29, wspace=0.30, hspace=0.28)
    for index, (ax, objective) in enumerate(zip(axes.flat, OBJECTIVES)):
        for group in ("resimulated", "historical", "reoptimized"):
            sub = summary[summary["group"] == group].sort_values("revenue")
            color = "0.60" if group == "resimulated" else cmaps[group](norms[group](sub["revenue"].to_numpy()))
            ax.scatter(
                sub[metric], sub[objective], c=color, marker=markers[group],
                s=46, alpha=0.60 if group == "resimulated" else 0.90,
                edgecolors="0.25", linewidths=0.5,
                zorder=1 if group == "resimulated" else 3
            )
        ax.set_title("({}) {}".format(chr(97 + index), TITLES[objective]), fontsize=14)
        ax.set_xlabel(XLABELS[metric] if index >= 2 else "", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.set_ylabel(YLABELS[objective], fontsize=AXIS_LABEL_FONT_SIZE)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
        ax.yaxis.get_offset_text().set_fontsize(TICK_LABEL_FONT_SIZE)
        ax.grid(alpha=0.2)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        if metric == "absolute_area_fraction":
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
        upper_corner = RHO_CORNERS[objective] == "upper left"
        anchor = (0.04, 0.96) if upper_corner else (0.04, 0.04)
        # Point offsets keep the colored values separated when font size changes.
        for group_index, group in enumerate(GROUPS):
            stat = correlations[
                (correlations["metric"] == metric)
                & (correlations["objective"] == objective)
                & (correlations["group"] == group)
            ].iloc[0]
            rho = stat["spearman_rho"]
            label = r"$\rho = {:.2f}$".format(rho) if np.isfinite(rho) else r"$\rho =$ n/a"
            vertical_offset = (
                -group_index if upper_corner else len(GROUPS) - 1 - group_index
            ) * RHO_FONT_SIZE * 1.3
            ax.annotate(
                label,
                xy=anchor,
                xycoords="axes fraction",
                xytext=(0, vertical_offset),
                textcoords="offset points",
                color=stat_colors[group],
                fontsize=RHO_FONT_SIZE,
                ha="left",
                va="top" if upper_corner else "bottom",
                gid="rho-" + group,
                zorder=5
            )
    for position, group, norm, label in (
        ([0.15, 0.16, 0.30, 0.020], "historical", hist_norm, "Historical BPA revenue ($M)"),
        ([0.64, 0.16, 0.30, 0.020], "reoptimized", red_norm, "Re-optimized BPA revenue ($M)")
    ):
        mappable = ScalarMappable(norm=norm, cmap=cmaps[group])
        mappable.set_array([])
        colorbar = fig.colorbar(mappable, cax=fig.add_axes(position), orientation="horizontal")
        colorbar.set_label(label, fontsize=13)
        colorbar.ax.tick_params(labelsize=12)
    handles = [
        Line2D([], [], linestyle="None", marker=markers[group], color=stat_colors[group],
               markersize=9, label=GROUP_LABELS[group].replace(" over ", " over\n", 1)) for group in GROUPS
    ]
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.015),
        ncol=3, frameon=False, fontsize=LEGEND_FONT_SIZE,
        handletextpad=0.5, columnspacing=1.2
    )
    fig.suptitle("Seasonal redistribution and objective performance", fontsize=15, y=0.98)
    stem = os.path.join(OUT_DIR, "redistribution_{}_objectives_2x2".format(metric))
    fig.savefig(stem + ".png", dpi=300, bbox_inches="tight")
    if SAVE_PDF:
        fig.savefig(stem + ".pdf", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", stem + ".png", flush=True)


def main():
    print("Plot revision:", PLOT_REVISION, flush=True)
    summary = load_or_build_summary()
    correlations = correlation_table(summary)
    os.makedirs(OUT_DIR, exist_ok=True)
    summary.to_csv(os.path.join(OUT_DIR, "redistribution_policy_metrics_and_objectives.csv"), index=False)
    correlations.to_csv(os.path.join(OUT_DIR, "redistribution_spearman_correlations.csv"), index=False)
    for metric in METRICS:
        make_figure(summary, correlations, metric)
    print(summary.groupby("group").size().to_string())
    print(correlations[["metric", "objective", "group", "n_policies", "spearman_rho"]].to_string(index=False))
    print("Done. No raw inflow or discharge files were read.")
    print("If objective files change, set FORCE_REBUILD_CACHE=1 to refresh the result cache.")


if __name__ == "__main__":
    main()
