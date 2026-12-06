"""Exploratory charts on the TRAINING period only.

Usage (from services/forecast, with the venv active):
    python src/eda.py

Reads data/processed/forecast/forecast_table.csv.gz, keeps only the training
period (validation and test are never loaded into the analysis), leaves out
outage hours and estimated hours, and writes charts to reports/figures/.
Key numbers are printed and saved to reports/figures/eda_numbers.txt.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from split_config import SPLITS, period_of

REPO = Path(__file__).resolve().parents[3]
TABLE = REPO / "data" / "processed" / "forecast" / "forecast_table.csv.gz"
FIG = Path(__file__).resolve().parents[1] / "reports" / "figures"

# Reference palette (validated: 4 slots pass; contrast WARN -> lines are direct-labelled).
ZONE_COLOR = {"Z1": "#257de0", "Z2": "#f47230", "Z3": "#00b894", "Z4": "#f2a600"}
ZONE_NAME = {"Z1": "Z1 Coastal", "Z2": "Z2 Hills", "Z3": "Z3 Urban Core", "Z4": "Z4 Industrial"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 150,
    "savefig.bbox": "tight",
})

numbers = []


def note(text):
    print(text)
    numbers.append(text)


def load_training():
    df = pd.read_csv(TABLE, parse_dates=["ts_start"])
    df = df[period_of(df["date_ist"]) == "train"].copy()   # training period only
    assert df["date_ist"].max() <= SPLITS["train"][1], "non-training data leaked into EDA"
    assert df["date_ist"].min() >= SPLITS["train"][0]
    n_all = len(df)
    df = df[~df["is_outage"] & ~df["load_is_estimated"] & df["load_kw"].notna()].copy()
    note(f"training feeder-hours: {n_all:,}; used after leaving out outage/estimated/empty: {len(df):,}")
    df["share"] = df["load_kw"] / df["rated_kw"]           # load as a share of rated_kw
    df["date"] = pd.to_datetime(df["date_ist"])
    return df


def label_line_ends(ax, x, items, min_gap_frac=0.055):
    """Direct-label line ends; items = [(y, text, color)]. Labels are nudged apart."""
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap_frac
    items = sorted(items)
    placed = []
    for y, text, color in items:
        ly = max(y, placed[-1] + gap) if placed else y
        placed.append(ly)
    shift = max(0, placed[-1] - (hi - gap / 2))  # keep inside the axes
    for (y, text, color), ly in zip(items, placed):
        ax.plot([x], [y], "o", ms=5, color=color, mec="white", mew=1.5, zorder=3)
        ax.annotate(text, (x, y), xytext=(x + 0.5, ly - shift), textcoords="data", va="center",
                    fontsize=9, color=INK)


def chart_load_over_time(df):
    feeders = ["F01", "F04", "F07", "F12"]  # one per zone
    fig, axes = plt.subplots(len(feeders), 1, figsize=(10, 8), sharex=True)
    for ax, f in zip(axes, feeders):
        d = df[df.feeder_id == f]
        daily = d.groupby("date").load_kw.agg(["mean", "max"])
        zone = d.zone.iloc[0]
        ax.plot(daily.index, daily["max"], color=ZONE_COLOR[zone], lw=1, alpha=0.45)
        ax.plot(daily.index, daily["mean"], color=ZONE_COLOR[zone], lw=1.6)
        ax.set_title(f"{f} ({ZONE_NAME[zone]}, rated {d.rated_kw.iloc[0]:.0f} kW)", loc="left")
        ax.set_ylabel("kW")
        ax.set_ylim(bottom=0)
    axes[0].text(1, 1.15, "dark line = daily average · light line = daily peak", transform=axes[0].transAxes,
                 ha="right", color=INK2, fontsize=9)
    fig.suptitle("Load over time, training period (one feeder per zone)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "01_load_over_time.png")
    plt.close(fig)
    m = df.assign(month=df.date.dt.to_period("M")).groupby("month").share.mean()
    note(f"monthly mean share of rated: min {m.min():.3f} ({m.idxmin()}), max {m.max():.3f} ({m.idxmax()})")


def chart_hourly_profile(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (weekend, title) in zip(axes, [(False, "Weekdays (non-holiday)"), (True, "Weekends")]):
        d = df[(df.is_weekend == weekend) & ~df.is_holiday]
        prof = d.groupby(["zone", "hour_ist"]).share.mean().unstack(0) * 100
        for z in prof.columns:
            ax.plot(prof.index, prof[z], color=ZONE_COLOR[z], label=ZONE_NAME[z])
        ax.set_ylim(10, 68)
        label_line_ends(ax, 23, [(prof[z].iloc[-1], z, ZONE_COLOR[z]) for z in prof.columns])
        ax.set_title(title, loc="left")
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlabel("Hour of day (Indian time)")
        ax.set_xlim(0, 25)
    axes[0].set_ylabel("Average load, % of rated_kw")
    axes[1].legend(loc="upper left")
    fig.suptitle("Daily load pattern by zone (Indian time)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "02_hourly_profile_by_zone.png")
    plt.close(fig)
    prof = df[~df.is_weekend & ~df.is_holiday].groupby(["zone", "hour_ist"]).share.mean().unstack(0)
    for z in prof.columns:
        note(f"{z} weekday profile: peak hour {prof[z].idxmax()} ({prof[z].max():.2f}), "
             f"low hour {prof[z].idxmin()} ({prof[z].min():.2f}), peak/low {prof[z].max() / prof[z].min():.1f}x")


def chart_weekday_holiday(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axes[0]
    nh = df[~df.is_holiday]
    dow = nh.groupby("dow_ist").share.mean() * 100
    ax.bar(DAYS, dow.values, color=SEQ[3], width=0.7, edgecolor="white", linewidth=2)
    for i, v in enumerate(dow.values):
        ax.text(i, v + 0.5, f"{v:.0f}", ha="center", fontsize=9, color=INK)
    ax.set_title("By weekday (holidays left out)", loc="left")
    ax.set_ylabel("Average load, % of rated_kw")
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    weekday = df[~df.is_weekend]
    ends = []
    for hol, color, name in [(False, SEQ[3], "Normal weekday"), (True, "#f47230", "Holiday on a weekday")]:
        p = weekday[weekday.is_holiday == hol].groupby("hour_ist").share.mean() * 100
        ax.plot(p.index, p.values, color=color, label=name)
        ends.append((p.iloc[-1], "holiday" if hol else "weekday", color))
    sun = nh[nh.dow_ist == 6].groupby("hour_ist").share.mean() * 100
    ax.plot(sun.index, sun.values, color=INK2, lw=1.2, ls="--", label="Normal Sunday")
    ends.append((sun.iloc[-1], "Sunday", INK2))
    ax.set_ylim(0, 65)
    label_line_ends(ax, 23, ends)
    ax.set_title("Holiday weekdays vs normal days, by hour", loc="left")
    ax.set_xlabel("Hour of day (Indian time)")
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlim(0, 26.5)
    ax.legend(loc="lower center", ncol=3, fontsize=9)
    fig.suptitle("Weekly rhythm and holidays", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "03_weekday_and_holiday.png")
    plt.close(fig)
    note("mean share by weekday (no holidays): " + ", ".join(f"{d} {v:.3f}" for d, v in zip(DAYS, dow.values / 100)))
    wd = weekday.groupby("is_holiday").share.mean()
    note(f"weekday holiday vs normal mean share: {wd[True]:.3f} vs {wd[False]:.3f} "
         f"({(wd[True] / wd[False] - 1) * 100:.0f}%); normal Sunday {sun.mean() / 100:.3f}")
    note(f"holiday days in training: {df[df.is_holiday].date_ist.nunique()} "
         f"({df[df.is_holiday & ~df.is_weekend].date_ist.nunique()} on weekdays)")


def chart_temperature(df):
    daily = (df.groupby(["zone", "date"])
               .agg(share=("share", "mean"), temp=("temp_c", "mean"), hum=("humidity_pct", "mean"),
                    weekend=("is_weekend", "first"), holiday=("is_holiday", "first"))
               .reset_index())
    daily = daily[~daily.weekend & ~daily.holiday]  # normal weekdays only, so calendar does not blur it
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.2), sharey=True)
    for ax, z in zip(axes, sorted(daily.zone.unique())):
        d = daily[daily.zone == z]
        ax.scatter(d.temp, d.share * 100, s=10, color=ZONE_COLOR[z], alpha=0.5, linewidths=0)
        bins = pd.cut(d.temp, np.arange(np.floor(d.temp.min()), np.ceil(d.temp.max()) + 1, 1.0))
        b = d.groupby(bins, observed=True).agg(t=("temp", "mean"), s=("share", "mean"), n=("share", "size"))
        b = b[b.n >= 5]
        ax.plot(b.t, b.s * 100, color=INK, lw=1.6)
        r = d.temp.corr(d.share)
        ax.set_title(f"{ZONE_NAME[z]}\ncorrelation r = {r:.2f}", loc="left", fontsize=10)
        ax.set_xlabel("Daily mean temperature, °C")
        note(f"{z} daily temp vs load share (normal weekdays): r = {r:.2f}; "
             f"humidity r = {d.hum.corr(d.share):.2f}; temp-humidity r = {d.temp.corr(d.hum):.2f}")
    axes[0].set_ylabel("Daily average load, % of rated_kw")
    fig.suptitle("Load against temperature (training period, normal weekdays)", x=0.01, y=0.99,
                 ha="left", fontweight="bold")
    fig.text(0.01, 0.91, "dots = one normal weekday · black line = average per 1 °C", color=INK2, fontsize=9)
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.14, top=0.76, wspace=0.12)
    fig.savefig(FIG / "04_load_vs_temperature.png")
    plt.close(fig)


def humidity_check(df):
    """Does humidity explain load beyond hour, weekday, holiday and temperature?
    Linear fit of share on these, with and without humidity (training data only)."""
    def design(d, with_hum):
        cols = [pd.get_dummies(d.feeder_id + "_" + d.hour_ist.astype(str), dtype=float),
                pd.get_dummies(d.dow_ist, prefix="d", dtype=float),
                d[["is_holiday"]].astype(float),
                pd.get_dummies(d.zone, dtype=float).mul(d.temp_c, axis=0).add_suffix("_t"),
                pd.get_dummies(d.zone, dtype=float).mul(d.temp_c ** 2, axis=0).add_suffix("_t2")]
        if with_hum:
            cols += [pd.get_dummies(d.zone, dtype=float).mul(d.humidity_pct, axis=0).add_suffix("_h")]
        return pd.concat(cols, axis=1).to_numpy()

    y = df.share.to_numpy()
    out = {}
    for with_hum in (False, True):
        X = design(df, with_hum)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        out[with_hum] = 1 - ((y - X @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    X0 = design(df, False)
    no_temp = np.delete(X0, np.s_[-8:], axis=1)
    beta, *_ = np.linalg.lstsq(no_temp, y, rcond=None)
    r2_no_temp = 1 - ((y - no_temp @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    note(f"linear R2 (hour x feeder + weekday + holiday): {r2_no_temp:.3f}; + temperature: {out[False]:.3f}; "
         f"+ humidity: {out[True]:.3f} (humidity adds {out[True] - out[False]:+.4f})")


def chart_feeder_similarity(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    prof = df[~df.is_weekend & ~df.is_holiday].groupby(["feeder_id", "hour_ist"]).share.mean().unstack(0) * 100
    zone_of = df.drop_duplicates("feeder_id").set_index("feeder_id").zone
    for f in prof.columns:
        ax.plot(prof.index, prof[f], color=ZONE_COLOR[zone_of[f]], lw=1.3, alpha=0.9)
    for z in ZONE_COLOR:
        ax.plot([], [], color=ZONE_COLOR[z], label=ZONE_NAME[z])
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("Weekday profile of all 12 feeders, % of rated_kw", loc="left")
    ax.set_xlabel("Hour of day (Indian time)")
    ax.set_xticks(range(0, 24, 3))

    ax = axes[1]
    wide = df.pivot_table(index="ts_start", columns="feeder_id", values="share")
    corr = wide.corr()
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ)
    im = ax.imshow(corr.values, cmap=cmap, vmin=round(corr.values.min() - 0.05, 1), vmax=1)
    ax.set_xticks(range(12), corr.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(12), corr.index, fontsize=8)
    ax.grid(False)
    for i in range(12):
        for j in range(12):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if v > (corr.values.min() + 1) / 2 + 0.1 else INK)
    ax.set_title("Correlation of hourly load between feeders", loc="left")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("How similar are the 12 feeders?", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "05_feeder_similarity.png")
    plt.close(fig)
    off = corr.values[~np.eye(12, dtype=bool)]
    note(f"feeder correlation: min {off.min():.2f}, median {np.median(off):.2f}, max {off.max():.2f}")
    s = df.groupby("feeder_id").share.agg(["mean", lambda x: x.quantile(0.99)])
    note("mean share of rated per feeder: " + ", ".join(f"{f} {v:.2f}" for f, v in s["mean"].items()))
    note("99th pct share per feeder: " + ", ".join(f"{f} {v:.2f}" for f, v in s.iloc[:, 1].items()))
    same, other = [], []
    for a in corr.index:
        for b in corr.columns:
            if a < b:
                (same if zone_of[a] == zone_of[b] else other).append(corr.loc[a, b])
    note(f"mean correlation same zone {np.mean(same):.2f} vs different zone {np.mean(other):.2f}")


def chart_weekly_repeat(df):
    full = pd.read_csv(TABLE, parse_dates=["ts_start"], usecols=["feeder_id", "ts_start", "date_ist",
                                                                  "load_kw", "rated_kw", "is_outage",
                                                                  "load_is_estimated"])
    full = full[period_of(full["date_ist"]) == "train"].copy()   # training only
    assert full["date_ist"].max() <= SPLITS["train"][1]
    ok = ~full.is_outage & ~full.load_is_estimated & full.load_kw.notna()
    full["share"] = (full.load_kw / full.rated_kw).where(ok)
    wide = full.pivot(index="ts_start", columns="feeder_id", values="share")  # full hourly grid
    lags = np.arange(1, 24 * 15 + 1)
    acf = [np.nanmean([wide[f].corr(wide[f].shift(L)) for f in wide.columns]) for L in lags]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    ax.plot(lags / 24, acf, color=SEQ[4], lw=1.6)
    for L, name in [(24, "1 day"), (168, "1 week"), (336, "2 weeks")]:
        ax.plot([L / 24], [acf[L - 1]], "o", ms=7, color="#f47230", mec="white", mew=1.5)
        ax.annotate(f"{name}: {acf[L - 1]:.2f}", (L / 24, acf[L - 1]), xytext=(4, 8),
                    textcoords="offset points", fontsize=9)
    ax.set_ylim(-0.75, 1.2)
    ax.set_xlabel("Lag (days)")
    ax.set_ylabel("Correlation with load L hours earlier")
    ax.set_title("How much the load repeats (average over feeders)", loc="left")
    ax.set_xticks(range(0, 16, 1))

    ax = axes[1]
    rows = []
    for L, name in [(24, "Same hour\nyesterday"), (168, "Same hour\nlast week")]:
        err = (wide - wide.shift(L)).abs().stack()
        tot = wide.where(wide.shift(L).notna()).stack()
        rows.append((name, err.sum() / tot.sum() * 100))
    ax.bar([r[0] for r in rows], [r[1] for r in rows], color=SEQ[3], width=0.55, edgecolor="white", linewidth=2)
    for i, (_, v) in enumerate(rows):
        ax.text(i, v + 0.3, f"{v:.1f}%", ha="center", fontsize=10)
    ax.set_ylim(0, max(r[1] for r in rows) * 1.2)
    ax.set_ylabel("Error if we just copy it (WAPE, %)")
    ax.set_title("Copying the past as a guess", loc="left")
    ax.grid(axis="x", visible=False)
    fig.suptitle("Repetition from day to day and week to week (training period)", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "06_weekly_repeat.png")
    plt.close(fig)
    note(f"autocorrelation lag 24h {acf[23]:.3f}, lag 168h {acf[167]:.3f}, lag 336h {acf[335]:.3f}; "
         f"WAPE copy yesterday {rows[0][1]:.1f}%, copy last week {rows[1][1]:.1f}%")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    df = load_training()
    chart_load_over_time(df)
    chart_hourly_profile(df)
    chart_weekday_holiday(df)
    chart_temperature(df)
    humidity_check(df)
    chart_feeder_similarity(df)
    chart_weekly_repeat(df)
    (FIG / "eda_numbers.txt").write_text("\n".join(numbers) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
