"""
visualization.py
----------------
Generates the 12 core Phase 2 EDA figures using Matplotlib and Seaborn
and saves them cleanly to reports/eda/figures/.
"""

from pathlib import Path
from typing import Dict, List
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import pandas as pd
import numpy as np


def _setup_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["savefig.bbox"] = "tight"


def generate_all_eda_figures(
    df: pd.DataFrame,
    aggregate_col: str,
    target_cols: List[str],
    time_tables: Dict[str, pd.DataFrame],
    activity_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    output_dir: Path,
) -> List[Path]:
    """
    Create and save all 12 required EDA visualizations.
    Uses 1-hour / 15-min resampled views for full-year time-series plots so
    525,600-point lines remain readable and fast to render.
    """
    _setup_style()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    df_idx = df.set_index("Date_Time")
    hourly_ts = df_idx[[aggregate_col] + target_cols].resample("1h").mean()
    daily_ts = df_idx[[aggregate_col] + target_cols].resample("1D").mean()

    # 1. Aggregate household consumption over time (Daily & Hourly)
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(hourly_ts.index, hourly_ts[aggregate_col], alpha=0.35, lw=0.7, label="Hourly Mean (kW)", color="#4C72B0")
    ax.plot(daily_ts.index, daily_ts[aggregate_col], lw=1.8, label="Daily Mean (kW)", color="#1F4E79")
    ax.set_title("1. Whole-House Aggregate Consumption Over Time (House31)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Power (kW)")
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    p = output_dir / "01_aggregate_consumption_over_time.png"
    fig.savefig(p); plt.close(fig); saved.append(p)

    # 2. Individual appliance consumption over time (Daily Mean)
    fig, axes = plt.subplots(len(target_cols), 1, figsize=(13, 12), sharex=True)
    palette = sns.color_palette("tab10", len(target_cols))
    for ax, col, color in zip(axes, target_cols, palette):
        ax.plot(daily_ts.index, daily_ts[col], lw=1.3, color=color)
        ax.set_ylabel("kW")
        ax.set_title(f"{col} (Daily Mean Power)", loc="left", fontsize=10)
    axes[-1].set_xlabel("Date")
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.suptitle("2. Individual Monitored Appliance Consumption Over Time (House31)", fontsize=13, y=1.01)
    p = output_dir / "02_appliance_consumption_over_time.png"
    fig.savefig(p); plt.close(fig); saved.append(p)

    # 3. Daily aggregate energy consumption (kWh/day)
    daily_energy = time_tables["daily_energy"]
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.bar(pd.to_datetime(daily_energy.index), daily_energy[aggregate_col], width=1.0, color="#2B7BBA", alpha=0.85)
    ax.set_title("3. Daily Total Household Energy Consumption (kWh/day)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily Energy (kWh)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    p = output_dir / "03_daily_aggregate_energy.png"
    fig.savefig(p); plt.close(fig); saved.append(p)

    # 4. Hourly average consumption profile
    hp = time_tables["hourly_profile"]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(hp.index, hp[aggregate_col], lw=2.5, color="black", linestyle="--", label=f"{aggregate_col} (Total)")
    for col, color in zip(target_cols, palette):
        ax.plot(hp.index, hp[col], lw=1.8, label=col, color=color)
    ax.set_title("4. Average 24-Hour Consumption Profile by Hour of Day")
    ax.set_xlabel("Hour of Day (0–23)")
    ax.set_ylabel("Average Power (kW)")
    ax.set_xticks(range(0, 24))
    ax.legend(ncol=2, fontsize=9)
    p = output_dir / "04_hourly_average_profile.png"
    fig.savefig(p); plt.close(fig); saved.append(p)

    # 5. Appliance activity distribution (% of time active > 0.01 kW)
    act_sub = activity_df[activity_df["load"].isin(target_cols)].sort_values("active_pct", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.barh(act_sub["load"], act_sub["active_pct"], color="#3B8EA5")
    ax.set_title("5. Appliance Activity Percentage (% of Minutes > 0.01 kW)")
    ax.set_xlabel("Active Time (%)")
    ax.set_xlim(0, 108)
    for bar, val in zip(bars, act_sub["active_pct"]):
        ax.text(val + 1.2, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9)
    p = output_dir / "05_appliance_activity_distribution.png"
    fig.savefig(p); plt.close(fig); saved.append(p)

    # 6. Appliance consumption distributions (Active-only histograms)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, col, color in zip(axes.flat, target_cols, palette):
        active_vals = df.loc[df[col] > 0.01, col]
        ax.hist(active_vals, bins=40, color=color, alpha=0.85, edgecolor="white")
        ax.set_title(f"{col} (Active > 0.01 kW)")
        ax.set_xlabel("Power (kW)")
        ax.set_ylabel("Minute Count")
    fig.suptitle("6. Active-State Power Distributions Across Monitored Appliances", fontsize=13, y=1.02)
    p = output_dir / "06_appliance_consumption_distributions.png"
    fig.savefig(p); plt.close(fig); saved.append(p)

    # 7. Boxplots for aggregate and appliance readings (5-min sample for speed & clarity)
    sample_df = df_idx[[aggregate_col] + target_cols].resample("5min").mean()
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.boxplot(data=sample_df, ax=ax, orient="h", showfliers=True, flierprops={"markersize": 2, "alpha": 0.3})
    ax.set_title("7. Power Distribution Boxplots (5-Minute Mean Readings)")
    ax.set_xlabel("Power (kW)")
    p = output_dir / "07_power_boxplots.png"
    fig.savefig(p); plt.close(fig); saved.append(p)

    # 8. Correlation heatmap
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="coolwarm", vmin=-0.3, vmax=1.0, square=True, ax=ax)
    ax.set_title("8. Pearson Correlation Heatmap (Aggregate vs. Monitored Loads)")
    p = output_dir / "08_correlation_heatmap.png"
    fig.savefig(p); plt.close(fig); saved.append(p)

    # 9. Aggregate consumption versus sum of monitored loads (Sample week + scatter)
    sub_sum_15 = df_idx[target_cols].sum(axis=1).resample("15min").mean()
    agg_15 = df_idx[aggregate_col].resample("15min").mean()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    # Left: 7-day summer zoom (July 1-7, 2018)
    zoom_mask = (agg_15.index >= "2018-07-01") & (agg_15.index < "2018-07-08")
    ax1.plot(agg_15.index[zoom_mask], agg_15[zoom_mask], label="Usage_kW (Aggregate)", lw=1.4, color="#1F4E79")
    ax1.plot(sub_sum_15.index[zoom_mask], sub_sum_15[zoom_mask], label="Sum of 6 Monitored Loads", lw=1.4, color="#E07A5F")
    ax1.set_title("9a. 7-Day Summer Comparison (Jul 1–7, 2018)")
    ax1.set_ylabel("Power (kW)")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax1.legend()
    # Right: Scatter
    ax2.scatter(agg_15, sub_sum_15, s=4, alpha=0.25, color="#3B8EA5")
    lim = max(agg_15.max(), sub_sum_15.max())
    ax2.plot([0, lim], [0, lim], "r--", lw=1.2, label="y = x (100% Explained)")
    ax2.set_title("9b. Aggregate vs. Sum of Monitored Loads (15-min)")
    ax2.set_xlabel("Aggregate Usage_kW")
    ax2.set_ylabel("Sum of Monitored Loads (kW)")
    ax2.legend()
    p = output_dir / "09_aggregate_vs_monitored_loads.png"
    fig.savefig(p); plt.close(fig); saved.append(p)

    # 10. Daily energy consumption comparison (Stacked Monitored vs Unmonitored)
    monthly_kwh = (df_idx[[aggregate_col] + target_cols].resample("ME").sum() * (1.0 / 60.0))
    monthly_kwh["Unmonitored_Residual"] = (monthly_kwh[aggregate_col] - monthly_kwh[target_cols].sum(axis=1)).clip(lower=0)
    plot_cols = target_cols + ["Unmonitored_Residual"]
    fig, ax = plt.subplots(figsize=(12, 5))
    monthly_kwh[plot_cols].plot(kind="bar", stacked=True, ax=ax, colormap="tab20")
    ax.set_title("10. Monthly Energy Breakdown: Monitored Appliances vs. Unmonitored Residual (kWh)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Energy (kWh)")
    ax.set_xticklabels([d.strftime("%b %Y") for d in monthly_kwh.index], rotation=45)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5)
    p = output_dir / "10_monthly_energy_comparison.png"
    fig.savefig(p); plt.close(fig); saved.append(p)

    # 11. Appliance contribution to monitored energy (%)
    share_df = activity_df[activity_df["load"].isin(target_cols)].sort_values("share_of_monitored_energy_pct", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.barh(share_df["load"], share_df["share_of_monitored_energy_pct"], color="#2A9D8F")
    ax.set_title("11. Appliance Share of Total Monitored Energy (%)")
    ax.set_xlabel("Share of Monitored Energy (%)")
    ax.set_xlim(0, max(share_df["share_of_monitored_energy_pct"]) * 1.18)
    for bar, val, kwh in zip(bars, share_df["share_of_monitored_energy_pct"], share_df["total_energy_kWh"]):
        ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}% ({kwh:,.0f} kWh)", va="center", fontsize=9)
    p = output_dir / "11_appliance_energy_contribution.png"
    fig.savefig(p); plt.close(fig); saved.append(p)

    # 12. Heatmap of average consumption by hour and day of week
    fig, ax = plt.subplots(figsize=(9, 6.5))
    sns.heatmap(time_tables["hour_dow_pivot"], cmap="YlOrRd", annot=False, cbar_kws={"label": "Mean Power (kW)"}, ax=ax)
    ax.set_title("12. Average Whole-House Power (kW) by Hour of Day & Day of Week")
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("Hour of Day (0–23)")
    p = output_dir / "12_hour_dayofweek_heatmap.png"
    fig.savefig(p); plt.close(fig); saved.append(p)

    return saved
