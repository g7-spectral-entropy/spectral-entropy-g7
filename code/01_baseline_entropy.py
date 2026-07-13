#!/usr/bin/env python3
"""Reproduce the baseline spectral-entropy panel, summaries, and figures."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/raw/WDI_EN_GHG_CO2_TR_MT_CE_AR5_G7_1970_2023.csv"
PROCESSED = ROOT / "data/processed/panel_H_xi_timeseries_G7.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

W = 10
MINIMUM_WINDOW = 6
COUNTRY_ORDER = ["CAN", "DEU", "FRA", "GBR", "ITA", "JPN", "USA"]

def moving_average_same(x, k=5):
    return np.convolve(x, np.ones(k) / k, mode="same")

def spectral_entropy(segment, eps=1e-12):
    tapered = segment * np.hanning(len(segment))
    nfft = 1 << (len(tapered) - 1).bit_length()
    power = np.abs(np.fft.rfft(tapered, n=nfft)) ** 2
    p = power / (power.sum() + eps)
    return float(-(p * np.log(p + eps)).sum() / np.log(len(p)))

def rolling_entropy(x, window=W):
    out = np.full(len(x), np.nan)
    minimum = max(MINIMUM_WINDOW, int(window * 0.6))
    for i in range(len(x)):
        segment = x[max(0, i-window+1):i+1]
        if len(segment) >= minimum:
            out[i] = spectral_entropy(segment)
    return out

def main():
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(INPUT).sort_values(["country", "year"])
    required = {"country", "year", "value_mt_co2e"}
    if not required.issubset(raw.columns):
        raise ValueError(f"Input must contain {sorted(required)}")

    rows = []
    for country, d in raw.groupby("country", sort=True):
        values = d["value_mt_co2e"].to_numpy(float)
        trend = moving_average_same(values, 5)
        residual = values - trend
        residual -= residual.mean()
        H = rolling_entropy(residual, W)
        xi = -pd.Series(H).diff().to_numpy()
        rows.append(pd.DataFrame({
            "country": country,
            "year": d["year"].to_numpy(int),
            "value_mt_co2e": values,
            "moving_average_trend": trend,
            "centered_residual": residual,
            "H_t": H,
            "xi_t": xi,
        }))

    panel = pd.concat(rows, ignore_index=True)
    panel.to_csv(PROCESSED, index=False)

    recent = (
        panel[panel["year"].between(2019, 2023)]
        .groupby("country", as_index=False)
        .agg(score_recent_xi_mean=("xi_t", "mean"), last_H=("H_t", "last"))
        .sort_values("score_recent_xi_mean", ascending=False)
    )
    recent.to_csv(RESULTS / "recent_collapse_summary.csv", index=False)

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["mathtext.fontset"] = "cm"
    plt.rcParams["savefig.dpi"] = 350

    fig, ax = plt.subplots(figsize=(8, 5))
    for country in COUNTRY_ORDER:
        d = panel[panel["country"] == country]
        ax.plot(d["year"], d["H_t"], marker="o", markersize=3, linewidth=1, label=country)
    ax.set(xlabel="Year", ylabel=r"$H_t$")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "plot_H_WDI_countries.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for country in COUNTRY_ORDER:
        d = panel[panel["country"] == country]
        ax.plot(d["year"], d["xi_t"], marker="o", markersize=3, linewidth=1, label=country)
    ax.axhline(0, linestyle="--", linewidth=0.7)
    ax.set(xlabel="Year", ylabel=r"$\xi_t$")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "plot_xi_WDI_countries.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ordered = recent.sort_values("score_recent_xi_mean")
    ax.barh(ordered["country"], ordered["score_recent_xi_mean"])
    ax.set_xlabel(r"Mean collapse rate $\bar{\xi}$ over 2019--2023")
    fig.tight_layout()
    fig.savefig(FIGURES / "bar_recent_xi_WDI_countries.png")
    plt.close(fig)

    for country in COUNTRY_ORDER:
        d = panel[panel["country"] == country]
        fig, axes = plt.subplots(3, 1, figsize=(7, 7), sharex=True)
        axes[0].plot(d["year"], d["value_mt_co2e"])
        axes[0].set_ylabel("Mt CO2e")
        axes[1].plot(d["year"], d["H_t"])
        axes[1].set_ylabel(r"$H_t$")
        axes[2].plot(d["year"], d["xi_t"])
        axes[2].axhline(0, linestyle="--", linewidth=0.7)
        axes[2].set(xlabel="Year", ylabel=r"$\xi_t$")
        fig.tight_layout()
        fig.savefig(FIGURES / f"ts_{country}_value_H_xi.png")
        plt.close(fig)

if __name__ == "__main__":
    main()
