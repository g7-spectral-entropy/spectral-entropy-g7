#!/usr/bin/env python3
"""Fit the independent country-specific Bayesian single-mean-shift models."""

from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pymc as pm

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data/processed/panel_H_xi_timeseries_G7.csv"
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"

DRAWS = 2000
TUNE = 2000
CHAINS = 2
TARGET_ACCEPT = 0.9
SEED = 123
COUNTRIES = ["CAN", "DEU", "FRA", "GBR", "ITA", "JPN", "USA"]

def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(PANEL)
    rows = []

    for country in COUNTRIES:
        d = panel.loc[panel["country"].eq(country), ["year", "H_t"]].dropna()
        years = d["year"].to_numpy(int)
        H = d["H_t"].to_numpy(float)
        idx = np.arange(len(H))
        lower, upper = 5, len(H) - 6

        with pm.Model():
            tau = pm.DiscreteUniform("tau", lower=lower, upper=upper)
            centre = float(H.mean())
            mu1 = pm.Normal("mu1", mu=centre, sigma=0.5)
            mu2 = pm.Normal("mu2", mu=centre, sigma=0.5)
            sigma = pm.Exponential("sigma", 10)
            mu = pm.math.switch(idx <= tau, mu1, mu2)
            pm.Normal("obs", mu=mu, sigma=sigma, observed=H)
            trace = pm.sample(
                draws=DRAWS, tune=TUNE, chains=CHAINS,
                target_accept=TARGET_ACCEPT, random_seed=SEED,
                progressbar=True,
            )

        tau_samples = trace.posterior["tau"].values.reshape(-1).astype(int)
        year_samples = years[tau_samples]
        mean_year = float(year_samples.mean())
        lo, hi = np.percentile(year_samples, [2.5, 97.5])
        mode_year = Counter(year_samples.tolist()).most_common(1)[0][0]
        mu1_mean = float(trace.posterior["mu1"].values.mean())
        mu2_mean = float(trace.posterior["mu2"].values.mean())

        rows.append({
            "country": country,
            "posterior_mean_year": mean_year,
            "posterior_mode_year": int(mode_year),
            "ci_2.5": float(lo),
            "ci_97.5": float(hi),
            "mu1_post": mu1_mean,
            "mu2_post": mu2_mean,
            "N_obs": len(H),
        })

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(years, H, marker="o", markersize=3, label=r"$H_t$")
        ax.axvline(mean_year, linestyle="--", label=fr"mean = {mean_year:.1f}")
        ax.hlines(mu1_mean, years[0], mean_year, linestyles="--", label=r"$\mu_1$")
        ax.hlines(mu2_mean, mean_year, years[-1], linestyles="--", label=r"$\mu_2$")
        ax.set(xlabel="Year", ylabel=r"$H_t$")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(FIGURES / f"bayes_cp_{country}.png")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 3))
        bins = np.arange(1979.5, 2018.6, 1)
        ax.hist(year_samples, bins=bins, edgecolor="black", linewidth=0.4)
        ax.axvline(mean_year, linestyle="--", label=fr"mean = {mean_year:.1f}")
        ax.set_xlim(1979.5, 2018.5)
        ax.set_xticks(np.arange(1980, 2019, 5))
        ax.set(xlabel="Change-point year", ylabel="Posterior frequency")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(FIGURES / f"bayes_cp_year_posterior_{country}.png")
        plt.close(fig)

    pd.DataFrame(rows).to_csv(
        RESULTS / "bayesian_changepoint_summary_regenerated.csv", index=False
    )

if __name__ == "__main__":
    main()
