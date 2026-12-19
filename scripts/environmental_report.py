"""Environmental-impact analysis of all logged runs (guidance Sections 2-8).

Reads results/runs/runs.csv and writes:

* results/tables/env_by_stage.csv        Table 1: impact by workflow stage
* results/tables/env_by_model.csv        Table 2: performance and environmental cost per model
* results/tables/env_scaling.csv         1x / 10x / 100x dataset scenarios
* results/tables/env_summary.json        headline numbers (run counts, ratios, uncertainty range)
* results/figures/env_*.png              figures for the report

Usage:
    python scripts/environmental_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisismmd.paths import FIGURES_DIR, RUN_LOG, TABLES_DIR  # noqa: E402
from crisismmd.runlog import DEFAULT_CARBON_INTENSITY_G  # noqa: E402

# Carbon-intensity range for the uncertainty statement (gCO2e/kWh).
INTENSITY_LOW = DEFAULT_CARBON_INTENSITY_G  # GB 2024 annual average
INTENSITY_CENTRAL = 217.4                   # CodeCarbon GBR value used in the per-run log
INTENSITY_HIGH = 300.0                      # high-demand winter evening on the GB grid
STAGE_ORDER = ["Development", "Final training", "Part C extension", "Evaluation", "Artefact production", "Failed"]
# Hand-placed labels for points that would otherwise overlap: (dx, dy, alignment)
LABEL_OFFSETS = {
    ("A", "text_cnn"): (-6, -2, "right"),
    ("A", "text_bilstm"): (6, -2, "left"),
    ("B", "fusion_cnn_weighted"): (6, -9, "left"),
    ("B", "fusion_cnn"): (6, -7, "left"),
}
COLOURS = {"Development": "#ff7f0e", "Final training": "#1f77b4", "Part C extension": "#2ca02c",
           "Evaluation": "#8c564b",
           "Artefact production": "#9467bd", "Failed": "#d62728"}


MODEL_NAMES = {"majority": "Majority", "text_cnn": "Text (TextCNN)", "text_bilstm": "Text (BiLSTM)",
               "image_mlp": "Image", "fusion_cnn": "Fusion (TextCNN)", "fusion_bilstm": "Fusion (BiLSTM)",
               "fusion_cnn_weighted": "Fusion (weighted)"}


def stage(row: pd.Series) -> str:
    if row["run_type"] == "failed":
        return "Failed"
    if row["part"] == "setup":
        return "Artefact production"
    if row["model"] == "shortcut_test":
        return "Evaluation"   # robustness test on saved checkpoints, no training
    if row["run_type"] in ("debug", "exploratory"):
        return "Development"
    if row["part"] == "C":
        return "Part C extension"
    return "Final training"


def model_family(model: str) -> str:
    if model.startswith("resnet18"):
        return "ResNet18 feature cache"
    if "dropout" in model or "baseline" in model:
        return "Fusion (Part C)"
    for prefix, name in [("fusion", "Fusion"), ("text", "Text"), ("image", "Image"), ("majority", "Majority")]:
        if model.startswith(prefix):
            return name
    return "Other"


def unmeasured_overhead(runs: pd.DataFrame) -> float:
    """Seconds between consecutive runs that the per-run tracker did not cover.

    Process start-up, imports, data loading and tracker initialisation happen outside
    each run's measurement window. In the log these gaps are 2-5 s between seeds in one
    process and 11-17 s between processes; longer gaps (here 29 s to several minutes)
    were developer time between experiments, so only gaps under 30 s are counted.
    """
    t = pd.to_datetime(runs["started_at"], utc=True)
    order = t.sort_values().index
    starts = t.loc[order].reset_index(drop=True)
    runtime = runs.loc[order, "runtime_s"].reset_index(drop=True)
    gaps = (starts.shift(-1) - starts).dt.total_seconds() - runtime
    return float(gaps[(gaps > 0) & (gaps < 30)].sum())


def main() -> None:
    runs = pd.read_csv(RUN_LOG)
    runs["stage"] = runs.apply(stage, axis=1)
    runs["family"] = runs["model"].astype(str).map(model_family)
    # one intensity for every row: R003 was reconstructed by hand with another value
    runs["emissions_kg"] = runs["energy_kwh"] * INTENSITY_CENTRAL / 1000
    total_kwh = runs["energy_kwh"].sum()
    total_kg = runs["emissions_kg"].sum()

    # Table 1: by workflow stage
    t1 = (runs.groupby("stage")
              .agg(runs=("experiment_id", "count"), runtime_s=("runtime_s", "sum"),
                   epochs=("epochs_completed", "sum"), energy_kwh=("energy_kwh", "sum"),
                   emissions_kg=("emissions_kg", "sum"))
              .reindex([s for s in STAGE_ORDER if s in set(runs["stage"])]))
    t1["share"] = t1["energy_kwh"] / total_kwh
    t1.loc["Total"] = [t1["runs"].sum(), t1["runtime_s"].sum(), t1["epochs"].sum(), total_kwh, total_kg, 1.0]
    t1.to_csv(TABLES_DIR / "env_by_stage.csv", float_format="%.6g")

    # Table 2: performance and cost per final model configuration
    exp = pd.read_csv(TABLES_DIR / "experiments.csv", dtype={"variant": str}, keep_default_na=False)
    exp = exp[exp["run_type"] == "final"].copy()
    for col in ("test_macro_f1", "energy_kwh", "emissions_kg", "train_time_s"):
        exp[col] = pd.to_numeric(exp[col], errors="coerce")
    exp["config"] = np.where(exp["variant"] != "", exp["model"] + "_" + exp["variant"], exp["model"])
    t2 = (exp.groupby(["task", "config"], sort=False)
             .agg(seeds=("seed", "count"), test_macro_f1=("test_macro_f1", "mean"),
                  energy_kwh=("energy_kwh", "sum"), emissions_kg=("emissions_kg", "sum"),
                  train_time_s=("train_time_s", "sum"))
             .reset_index())
    part_c = TABLES_DIR / "part_c_runs.csv"
    if part_c.exists():
        c = pd.read_csv(part_c)
        c = c[c["run_type"] == "final"]
        c_rows = (c.groupby("variant", sort=False)
                   .agg(seeds=("seed", "count"), test_macro_f1=("test_mean", "mean"),
                        energy_kwh=("energy_kwh", "sum"), emissions_kg=("emissions_kg", "sum"),
                        train_time_s=("train_time_s", "sum"))
                   .reset_index().rename(columns={"variant": "config"}))
        c_rows.insert(0, "task", "C1")
        t2 = pd.concat([t2, c_rows], ignore_index=True)
    trained = t2["energy_kwh"] > 0
    t2["f1_per_kwh"] = np.where(trained, t2["test_macro_f1"] / t2["energy_kwh"].where(trained), np.nan)
    t2["f1_per_kg"] = np.where(trained, t2["test_macro_f1"] / t2["emissions_kg"].where(trained), np.nan)
    # Marginal carbon cost of fusion over the better unimodal model (kgCO2e per macro-F1 point)
    marginal = {}
    for task in ("A", "B"):
        sub = t2[t2["task"] == task].set_index("config")
        uni = sub.loc[[c for c in sub.index if c in ("text_cnn", "image_mlp")]]
        if uni.empty or "fusion_cnn" not in sub.index:
            continue
        best_uni = uni["test_macro_f1"].idxmax()
        d_c = sub.loc["fusion_cnn", "emissions_kg"] - sub.loc[best_uni, "emissions_kg"]
        d_f1 = (sub.loc["fusion_cnn", "test_macro_f1"] - sub.loc[best_uni, "test_macro_f1"]) * 100
        marginal[task] = {"baseline": best_uni, "delta_kg": d_c, "delta_f1_points": d_f1,
                          "kg_per_f1_point": d_c / d_f1 if d_f1 else None}
    t2.to_csv(TABLES_DIR / "env_by_model.csv", index=False, float_format="%.6g")

    # Scaling: fixed vs data-dependent vs experiment-dependent components
    features_kwh = runs.loc[runs["stage"] == "Artefact production", "energy_kwh"].sum()
    training_kwh = runs.loc[runs["stage"].isin(["Final training", "Part C extension"]), "energy_kwh"].sum()
    dev_kwh = runs.loc[runs["stage"].isin(["Development", "Evaluation", "Failed"]), "energy_kwh"].sum()
    overhead_s = unmeasured_overhead(runs)
    # Overhead energy at the mean measured power of all runs. This is an upper bound:
    # start-up is mostly single-threaded CPU work with the GPU idle.
    mean_power_kw = total_kwh / (runs["runtime_s"].sum() / 3600)
    overhead_kwh = overhead_s / 3600 * mean_power_kw
    scenarios = []
    for s in (1, 10, 100):
        data_dep = s * (features_kwh + training_kwh + dev_kwh)  # linear in N (epochs/runs held fixed)
        fixed = overhead_kwh                                    # start-up per run, independent of N
        e = data_dep + fixed
        scenarios.append({"scenario": f"{s}x", "dataset_examples": int(s * 9601), "runs": len(runs),
                          "data_dependent_kwh": data_dep, "fixed_kwh": fixed, "energy_kwh": e,
                          "emissions_kg_central": e * INTENSITY_CENTRAL / 1000,
                          "emissions_kg_low": e * INTENSITY_LOW / 1000,
                          "emissions_kg_high": e * INTENSITY_HIGH / 1000})
    scaling = pd.DataFrame(scenarios)
    scaling.to_csv(TABLES_DIR / "env_scaling.csv", index=False, float_format="%.6g")

    failed_kwh = runs.loc[runs["stage"] == "Failed", "energy_kwh"].sum()
    trainable_kwh = runs.loc[~runs["stage"].isin(["Artefact production"]), "energy_kwh"].sum()
    summary = {
        "runs_total": int(len(runs)),
        "runs_by_type": runs["run_type"].value_counts().to_dict(),
        "epochs_total": int(runs["epochs_completed"].fillna(0).sum()),
        "measured_runtime_s": float(runs["runtime_s"].sum()),
        "unmeasured_overhead_s_estimate": overhead_s,
        "unmeasured_overhead_kwh_estimate": overhead_kwh,
        "energy_kwh_total": float(total_kwh),
        "emissions_kg_total_central": float(total_kg),
        "emissions_kg_range": [float(total_kwh * INTENSITY_LOW / 1000), float(total_kwh * INTENSITY_HIGH / 1000)],
        "energy_methods": runs["energy_method"].value_counts().to_dict(),
        "wasted_compute_ratio": float(failed_kwh / trainable_kwh) if trainable_kwh else 0.0,
        "largest_stage": t1.drop(index="Total")["energy_kwh"].idxmax(),
        "marginal_carbon_cost": marginal,
        "carbon_intensity_g_per_kwh": {"low": INTENSITY_LOW, "central": INTENSITY_CENTRAL, "high": INTENSITY_HIGH},
    }
    (TABLES_DIR / "env_summary.json").write_text(json.dumps(summary, indent=2, default=float))

    plot(t1, t2, runs, scaling)
    print(t1.to_string(float_format=lambda x: f"{x:.6g}"))
    print(json.dumps({k: summary[k] for k in ("runs_total", "energy_kwh_total", "emissions_kg_total_central",
                                               "wasted_compute_ratio", "largest_stage")}, indent=2, default=float))


def plot(t1: pd.DataFrame, t2: pd.DataFrame, runs: pd.DataFrame, scaling: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 7.5})

    # 1. energy by workflow stage
    stages = t1.drop(index="Total")
    fig, ax = plt.subplots(figsize=(5.0, 2.2))
    wh = stages["energy_kwh"] * 1000
    bars = ax.barh(stages.index[::-1], wh[::-1], color=[COLOURS[s] for s in stages.index[::-1]])
    for b, (_, r) in zip(bars, stages[::-1].iterrows()):
        ax.text(b.get_width(), b.get_y() + b.get_height() / 2,
                f"  {r['energy_kwh'] * 1000:.2f} Wh  ({r['share']:.0%}, {int(r['runs'])} run{'s' if r['runs'] != 1 else ''})", va="center", fontsize=7)
    ax.set_xlabel("Energy (Wh)")
    ax.set_xlim(0, wh.max() * 1.6)
    ax.set_title("Energy by workflow stage", fontsize=8.5, loc="left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "env_by_stage.png", dpi=200)
    plt.close(fig)

    # 2. performance vs energy per configuration
    # Part C scores average several missing-input conditions, so they are not comparable
    # with the A/B points and are reported in the tables only.
    trained = t2[(t2["energy_kwh"] > 0) & t2["task"].isin(["A", "B"])]
    fig, ax = plt.subplots(figsize=(5.0, 2.5))
    markers = {"A": "o", "B": "s", "C1": "^"}
    for task, sub in trained.groupby("task"):
        ax.scatter(sub["energy_kwh"] * 1000, sub["test_macro_f1"], marker=markers.get(task, "o"), s=45,
                   label=f"Part {task}")
        for _, r in sub.iterrows():
            dx, dy, ha = LABEL_OFFSETS.get((task, r["config"]), (5, 2, "left"))
            ax.annotate(MODEL_NAMES.get(r["config"], r["config"]), (r["energy_kwh"] * 1000, r["test_macro_f1"]), fontsize=6.5,
                        xytext=(dx, dy), textcoords="offset points", ha=ha)
    ax.set_xlim(right=trained["energy_kwh"].max() * 1000 * 1.18)
    ax.set_xlabel("Energy for 3 seeds (Wh)")
    ax.set_ylabel("Test macro-F1 (mean)")
    ax.set_title("Performance against energy per model configuration", fontsize=8.5, loc="left")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "env_performance_vs_energy.png", dpi=200)
    plt.close(fig)

    # 3. cumulative energy over the project timeline
    t = runs.assign(start=pd.to_datetime(runs["started_at"], utc=True)).sort_values("start")
    fig, ax = plt.subplots(figsize=(5.0, 2.2))
    cumulative = t["energy_kwh"].cumsum() * 1000
    ax.step(range(1, len(t) + 1), cumulative, where="post", color="#1f77b4")
    for s in STAGE_ORDER:
        idx = np.flatnonzero(t["stage"].values == s) + 1
        if len(idx):
            ax.scatter(idx, cumulative.values[idx - 1], color=COLOURS[s], s=14, label=s, zorder=3)
    ax.set_xlabel("Run number (chronological)")
    ax.set_ylabel("Cumulative energy (Wh)")
    ax.set_title("Cumulative energy of model development", fontsize=8.5, loc="left")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "env_cumulative.png", dpi=200)
    plt.close(fig)

    # 4. scaling scenarios with uncertainty from carbon intensity
    fig, ax = plt.subplots(figsize=(5.0, 2.2))
    x = np.arange(len(scaling))
    central = scaling["emissions_kg_central"] * 1000
    err = [central - scaling["emissions_kg_low"] * 1000, scaling["emissions_kg_high"] * 1000 - central]
    ax.bar(x, central, color="#1f77b4", yerr=err, capsize=4)
    for i, v in enumerate(central):
        ax.text(i + 0.07, v * 1.05, f"{v:.1f} g", ha="left", va="bottom", fontsize=7)
    ax.set_xticks(x, [f"{r['scenario']} ({r['dataset_examples']:,} examples)" for _, r in scaling.iterrows()])
    ax.set_yscale("log")
    ax.set_ylabel("Emissions (gCO2e, log scale)")
    ax.set_title("Scaling scenarios (error bars: carbon-intensity range)", fontsize=8.5, loc="left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "env_scaling.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
