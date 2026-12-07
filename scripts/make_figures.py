"""Generate all README figures from saved results.

    python scripts/make_figures.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import load_fc
from h2opt.config import FIGURES, RESULTS, SITES, TABLES, default_assumptions
from h2opt.data import load_site
from h2opt.electrolyzer import cell_voltage, pwl_eval, pwl_segments, system_curve

# Validated categorical palette (fixed order) and text inks
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRIDC = "#191919", "#666666", "#e6e6e6"
SEQ = "Blues"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRIDC,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
    "axes.titleweight": "bold", "axes.titlesize": 11,
})
MODEL_LABEL = {"perfect": "Perfect foresight", "persistence": "Persistence", "smart_persistence": "Smart persistence",
               "lightgbm": "LightGBM", "lstm": "LSTM"}
MODEL_COLOR = {"persistence": C[1], "smart_persistence": C[3], "lightgbm": C[0], "lstm": C[6], "perfect": INK2}


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)
    print("saved", name)


def fig_resource():
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for i, key in enumerate(SITES):
        df = load_site(key)
        monthly = df["pv_pu"].groupby([df.index.year, df.index.month]).sum().groupby(level=1)
        mean, lo, hi = monthly.mean(), monthly.min(), monthly.max()
        ax.fill_between(mean.index, lo, hi, color=C[i], alpha=0.15, lw=0)
        ax.plot(mean.index, mean, color=C[i], marker="o", ms=4, label=f"{SITES[key].name}  ({df['pv_pu'].groupby(df.index.year).sum().mean():.0f} kWh/kWp-yr)")
    ax.set_xticks(range(1, 13), ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax.set_ylabel("PV yield (kWh/kWp per month)")
    ax.set_title("Single-axis-tracker PV yield, PVGIS-SARAH3 2016-2023 (band = min-max year)", loc="left")
    ax.legend(loc="lower center")
    save(fig, "01_solar_resource")


def fig_electrolyzer():
    el = default_assumptions().el
    load, h2, sec = system_curve(el)
    segs, bps, hp = pwl_segments(el)
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4))
    j = np.linspace(0.02, 2.2, 200)
    axs[0].plot(j, cell_voltage(j), color=C[0])
    axs[0].axhline(1.48, color=INK2, lw=1, ls="--")
    axs[0].text(0.05, 1.50, "thermoneutral 1.48 V", color=INK2, fontsize=8)
    axs[0].set_xlabel("Current density (A/cm²)"); axs[0].set_ylabel("Cell voltage (V)")
    axs[0].set_title("PEM polarization curve (70 °C)", loc="left")
    m = load >= el.min_load
    axs[1].plot(100 * load[m], sec[m], color=C[0], label="System (stack + BoP)")
    ll = np.linspace(el.min_load, 1, 100)
    axs[1].plot(100 * ll, 1000 * ll / pwl_eval(segs, ll), color=C[1], ls="--", lw=1.5, label="3-segment MILP approximation")
    axs[1].plot(100 * bps, 1000 * bps / hp, "o", color=C[1], ms=6)
    axs[1].set_xlabel("Load (% of rated power)"); axs[1].set_ylabel("Specific energy (kWh/kg H₂)")
    axs[1].set_title("Part-load efficiency used in the MILP", loc="left")
    axs[1].legend()
    fig.tight_layout()
    save(fig, "02_electrolyzer_curve")


def fig_forecast_examples():
    fig, axs = plt.subplots(2, 1, figsize=(10, 5.6), sharey=True)
    for ax, key in zip(axs, SITES):
        act = load_fc(key, "actual")
        fcs = {m: load_fc(key, m) for m in ["persistence", "lightgbm", "lstm"]}
        # Pick the 7-day window containing the largest daily persistence error (a dust event)
        err = (fcs["persistence"].sum(axis=1) - act.sum(axis=1)).abs()
        d0 = err.idxmax() - pd.Timedelta(days=3)
        win = slice(d0, d0 + pd.Timedelta(days=6))
        stack = lambda df: pd.Series(df.loc[win].values.ravel(),
                                     index=pd.date_range(df.loc[win].index[0], periods=df.loc[win].size, freq="h"))
        ax.fill_between(stack(act).index, stack(act).values, color=INK2, alpha=0.18, lw=0, label="Actual (PVGIS)")
        for m, df in fcs.items():
            ax.plot(stack(df).index, stack(df).values, color=MODEL_COLOR[m], lw=1.6, label=MODEL_LABEL[m])
        ax.set_title(f"{SITES[key].name}: week with the largest persistence error in 2023", loc="left")
        ax.set_ylabel("PV (kW/kWp)")
    axs[0].legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.32))
    fig.tight_layout()
    save(fig, "03_forecast_examples")


def fig_forecast_metrics():
    df = pd.read_csv(TABLES / "forecast_metrics.csv")
    models = ["persistence", "smart_persistence", "lstm", "lightgbm"]
    fig, ax = plt.subplots(figsize=(7, 3.3))
    w = 0.2
    sites = df.site.unique()
    for i, m in enumerate(models):
        v = [df[(df.site == s) & (df.model == m)]["RMSE (kW/kWp)"].item() for s in sites]
        bars = ax.bar(np.arange(len(sites)) + (i - 1.5) * w, v, w * 0.9, color=MODEL_COLOR[m], label=MODEL_LABEL[m])
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.002, f"{val:.3f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(sites)), sites)
    ax.set_ylabel("Daylight RMSE (kW/kWp)")
    ax.set_title("Day-ahead PV forecast error, test year 2023 (lower is better)", loc="left")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    save(fig, "04_forecast_rmse")


def fig_dispatch():
    real = pd.read_parquet(RESULTS / "dispatch" / "riyadh_grid_backed_optimized_lightgbm_realized.parquet")
    plan = pd.read_parquet(RESULTS / "dispatch" / "riyadh_grid_backed_optimized_lightgbm_plan.parquet")
    des = pd.read_csv(TABLES / "designs.csv").query("site=='riyadh' and regime=='grid_backed' and design=='optimized'").iloc[0]
    # A week that includes a large PV forecast miss
    daily_miss = (plan["pv_av"] - real["pv_av"]).abs().groupby(real.index.date).sum()
    d0 = pd.Timestamp(daily_miss.idxmax()) - pd.Timedelta(days=3)
    w = real.loc[d0: d0 + pd.Timedelta(days=7) - pd.Timedelta(hours=1)]
    p = plan.loc[w.index]
    fig, axs = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1, 1]))
    ax = axs[0]
    ax.stackplot(w.index, w["pv"], w["d"], w["g"], colors=[C[3], C[2], C[0]],
                 labels=["PV used", "Battery discharge", "Grid import"], alpha=0.85, lw=0)
    ax.plot(w.index, w["pv_av"], color=INK, lw=1, label="PV available (actual)")
    ax.plot(p.index, p["pv_av"], color=C[1], lw=1.2, ls="--", label="PV forecast (LightGBM)")
    ax.step(w.index, w["p"], where="mid", color=C[6], lw=1.6, label="Electrolyzer load")
    ax.set_ylabel("Power (MW)")
    ax.set_title(f"Riyadh, optimized plant ({des.pv_MWp:.0f} MWp / {des.el_MW:.0f} MW): one week of realized dispatch, "
                 "LightGBM forecast", loc="left")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.33))
    axs[1].plot(w.index, w["L"] / 1000, color=C[0], label="Realized")
    axs[1].plot(p.index, p["L"] / 1000, color=C[0], ls=":", lw=1.4, label="Day-ahead plan")
    axs[1].set_ylabel("H₂ tank (t)")
    axs[1].legend(ncol=2, loc="upper right")
    axs[2].bar(w.index, w["g_up"], width=1 / 24, color=C[7], label="Import above plan (1.5× price)")
    axs[2].bar(w.index, -w["g_dn"], width=1 / 24, color=C[2], label="Import below plan")
    axs[2].axhline(0, color=INK2, lw=0.8)
    axs[2].set_ylabel("Imbalance (MW)")
    axs[2].legend(ncol=2, loc="lower right")
    fig.tight_layout()
    save(fig, "05_dispatch_week")


def fig_forecast_value():
    df = pd.read_csv(TABLES / "scheduling_forecast_comparison.csv").query("design == 'optimized'")
    models = ["persistence", "smart_persistence", "lstm", "lightgbm"]
    groups = [(s, r) for s in SITES for r in ["grid_backed", "low_carbon"]]
    labels = [f"{SITES[s].name}\n{'grid-backed' if r == 'grid_backed' else 'low-carbon cap'}" for s, r in groups]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    w = 0.2
    for i, m in enumerate(models):
        v = [df[(df.site == s) & (df.regime == r) & (df.forecast == m)]["LCOH penalty vs perfect ($/kg)"].item()
             for s, r in groups]
        bars = ax.bar(np.arange(len(groups)) + (i - 1.5) * w, v, w * 0.9, color=MODEL_COLOR[m], label=MODEL_LABEL[m])
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.003, f"{val:.2f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(range(len(groups)), labels)
    ax.set_ylabel("LCOH increase vs perfect\nforesight ($/kg H₂)")
    ax.set_title("Cost of day-ahead forecast error (optimized design per site & regime)", loc="left")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    save(fig, "06_forecast_value")


def fig_lcoh_breakdown():
    df = pd.read_csv(TABLES / "scheduling_forecast_comparison.csv")
    df = df[(df.design == "optimized") & df.forecast.isin(["perfect", "lightgbm"])]
    comps = [c for c in df.columns if c.startswith("LCOH ") and c.endswith("($/kg)") and c not in
             ("LCOH ($/kg)", "LCOH penalty vs perfect ($/kg)")]
    df = df.assign(label=df.apply(lambda r: f"{SITES[r.site].name} | {'grid-backed' if r.regime == 'grid_backed' else 'low-carbon'} "
                                        f"| {r.pv_MWp:.0f} MWp/{r.el_MW:.0f} MW | {MODEL_LABEL[r.forecast]}", axis=1))
    df = df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    left = np.zeros(len(df))
    colors = C + ["#9c9c9c", "#444444"]
    for i, c in enumerate(comps):
        v = df[c].values
        ax.barh(df.label, v, left=left, color=colors[i % len(colors)], edgecolor="white", lw=1,
                label=c.replace("LCOH ", "").replace(" ($/kg)", ""))
        left += v
    for y, tot in enumerate(left):
        ax.text(tot + 0.05, y, f"{tot:.2f}", va="center", fontsize=8.5, color=INK, fontweight="bold")
    ax.set_xlabel("LCOH ($/kg H₂)")
    ax.set_title("LCOH breakdown, optimized designs (battery 40 MWh, tank 8 t)", loc="left")
    ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.15))
    ax.grid(axis="y", visible=False)
    save(fig, "07_lcoh_breakdown")


def _heat(ax, piv, title, fmt="{:.2f}", mark_min=True, mask=None):
    im = ax.imshow(piv.values, cmap=SEQ + "_r", aspect="auto", origin="lower")
    ax.set_xticks(range(piv.shape[1]), [f"{c:g}" for c in piv.columns])
    ax.set_yticks(range(piv.shape[0]), [f"{c:g}" for c in piv.index])
    vmin, vmax = np.nanmin(piv.values), np.nanmax(piv.values)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            dark = (v - vmin) / max(vmax - vmin, 1e-9) < 0.45
            txt = fmt.format(v) + ("*" if mask is not None and mask.values[i, j] else "")
            ax.text(j, i, txt, ha="center", va="center", fontsize=8, color="white" if dark else INK)
    if mark_min:
        vals = piv.values.astype(float).copy()
        if mask is not None:                       # cheapest *feasible* design only
            vals[mask.values.astype(bool)] = np.nan
        i, j = np.unravel_index(np.nanargmin(vals), piv.shape)
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=C[1], lw=2.5))
    ax.set_title(title, loc="left")
    ax.grid(False)
    return im


def fig_sensitivity():
    df = pd.read_csv(TABLES / "sensitivity.csv")
    # same feasibility rule as run_scheduling.optimized_designs()
    df["noncompliant"] = (df["Unmet demand (%)"] > 0.5) | (
        (df.regime == "low_carbon") & (df["Carbon intensity (kgCO2/kgH2)"] > 3.38 + 1e-3))
    # PV x electrolyzer
    combos = [(s, r) for s in ["riyadh", "neom"] for r in ["grid_backed", "low_carbon"]]
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.8))
    for ax, (s, r) in zip(axs, combos):
        d = df[(df.site == s) & (df.regime == r) & (df.study == "pv_el")]
        piv = d.pivot(index="pv_MWp", columns="el_MW", values="LCOH ($/kg)")
        mask = d.pivot(index="pv_MWp", columns="el_MW", values="noncompliant")
        _heat(ax, piv, f"{SITES[s].name}, {'grid-backed' if r == 'grid_backed' else 'CI ≤ 3.38'}", mask=mask)
        ax.set_xlabel("Electrolyzer (MW)")
        ax.set_ylabel("PV (MWp)")
    fig.suptitle("LCOH ($/kg) vs PV and electrolyzer size  (box = cheapest feasible design; * = >0.5 % demand unmet or CI cap missed)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "08_sensitivity_pv_el")
    # Storage
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, r in zip(axs, ["grid_backed", "low_carbon"]):
        d = df[(df.site == "riyadh") & (df.regime == r) & (df.study == "storage")]
        piv = d.pivot(index="bat_MWh", columns="tank_t", values="LCOH ($/kg)")
        mask = d.pivot(index="bat_MWh", columns="tank_t", values="noncompliant")
        _heat(ax, piv, f"Riyadh, {'grid-backed' if r == 'grid_backed' else 'CI ≤ 3.38'}", mask=mask)
        ax.set_xlabel("H₂ tank (t)")
        ax.set_ylabel("Battery (MWh, 4-h)")
    fig.suptitle("LCOH ($/kg) vs storage size, 120 MWp PV / 50 MW PEM  (box = cheapest feasible; * = infeasible)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "09_sensitivity_storage")


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["resource", "electrolyzer", "forecast_examples", "forecast_metrics",
                             "dispatch", "forecast_value", "lcoh_breakdown", "sensitivity"]
    for w in which:
        globals()[f"fig_{w}"]()
