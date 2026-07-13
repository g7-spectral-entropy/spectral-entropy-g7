#!/usr/bin/env python3
"""Generate Appendix A window-length and detrending sensitivity results."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/raw/WDI_EN_GHG_CO2_TR_MT_CE_AR5_G7_1970_2023.csv"
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"
COUNTRIES = ["CAN", "FRA", "DEU", "ITA", "JPN", "GBR", "USA"]

def moving_average_same(x, k=5):
    return np.convolve(x, np.ones(k) / k, mode="same")

def entropy_from_residual(residual, eps=1e-12):
    tapered = residual * np.hanning(len(residual))
    nfft = 1 << (len(tapered) - 1).bit_length()
    power = np.abs(np.fft.rfft(tapered, n=nfft)) ** 2
    p = power / (power.sum() + eps)
    return float(-(p * np.log(p + eps)).sum() / np.log(len(p)))

def baseline_rolling(residual, W):
    out = np.full(len(residual), np.nan)
    minimum = max(6, int(W * 0.6))
    for i in range(len(residual)):
        segment = residual[max(0, i-W+1):i+1]
        if len(segment) >= minimum:
            out[i] = entropy_from_residual(segment)
    return out

def alternative_window(values, method):
    t = np.arange(len(values), dtype=float)
    if method == "linear":
        residual = values - np.polyval(np.polyfit(t, values, 1), t)
    elif method == "quadratic":
        residual = values - np.polyval(np.polyfit(t, values, 2), t)
    elif method == "difference":
        residual = np.diff(values)
    else:
        raise ValueError(method)
    residual -= residual.mean()
    residual /= residual.std(ddof=1)
    return entropy_from_residual(residual)

def alternative_rolling(values, W, method):
    out = np.full(len(values), np.nan)
    for i in range(W-1, len(values)):
        out[i] = alternative_window(values[i-W+1:i+1], method)
    return out

def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(INPUT).sort_values(["country", "year"])
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["mathtext.fontset"] = "cm"
    plt.rcParams["savefig.dpi"] = 400
    window_rows, method_rows = [], []

    for country in COUNTRIES:
        d = raw[raw["country"] == country]
        years = d["year"].to_numpy(int)
        values = d["value_mt_co2e"].to_numpy(float)
        trend = moving_average_same(values, 5)
        residual = values - trend
        residual -= residual.mean()

        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        for W, marker in [(8, "o"), (10, "s"), (12, "^")]:
            H = baseline_rolling(residual, W)
            mask = np.isfinite(H)
            ax.plot(years[mask], H[mask], marker=marker, markersize=3.2,
                    linewidth=1.35, label=fr"$W={W}$")
            j = np.nanargmin(H)
            ax.scatter(years[j], H[j], s=22, zorder=5)
            window_rows.append({
                "country": country, "window": W,
                "minimum_year": int(years[j]),
                "minimum_entropy": float(H[j]),
            })
        ax.grid(True, linewidth=0.4, alpha=0.35)
        ax.set(xlim=(1970, 2023), xlabel="Year", ylabel=r"$H_t$")
        ax.legend(frameon=True, fontsize=8, ncol=3)
        fig.tight_layout()
        fig.savefig(FIGURES / f"sensitivity_window_{country}.png")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        H = baseline_rolling(residual, 10)
        mask = np.isfinite(H)
        ax.plot(years[mask], H[mask], marker="o", markersize=3.0,
                linewidth=1.35, label="Baseline moving average")
        j = np.nanargmin(H)
        ax.scatter(years[j], H[j], s=22, zorder=5)
        method_rows.append({
            "country": country, "method": "Baseline moving average",
            "minimum_year": int(years[j]),
            "minimum_entropy": float(H[j]),
        })

        for method, label, marker in [
            ("linear", "Local linear", "s"),
            ("quadratic", "Local polynomial", "^"),
            ("difference", "First difference", "D"),
        ]:
            H = alternative_rolling(values, 10, method)
            mask = np.isfinite(H)
            ax.plot(years[mask], H[mask], marker=marker, markersize=2.8,
                    linewidth=1.15, label=label)
            j = np.nanargmin(H)
            ax.scatter(years[j], H[j], s=20, zorder=5)
            method_rows.append({
                "country": country, "method": label,
                "minimum_year": int(years[j]),
                "minimum_entropy": float(H[j]),
            })
        ax.grid(True, linewidth=0.4, alpha=0.35)
        ax.set(xlim=(1970, 2023), xlabel="Year", ylabel=r"$H_t$")
        ax.legend(frameon=True, fontsize=7.5, ncol=2)
        fig.tight_layout()
        fig.savefig(FIGURES / f"sensitivity_detrending_{country}.png")
        plt.close(fig)

    pd.DataFrame(window_rows).to_csv(RESULTS / "window_sensitivity_summary.csv", index=False)
    pd.DataFrame(method_rows).to_csv(RESULTS / "detrending_sensitivity_summary.csv", index=False)

if __name__ == "__main__":
    main()
