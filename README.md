# G7 transport-emission spectral entropy and Bayesian change-point analysis

Reproducibility repository for the manuscript:

**Detecting Structural Transitions in Climate-Sensitive Environmental Signals Using Spectral Entropy and Bayesian Change-Point Inference**

## Repository contents

- `data/raw/`: minimal G7 input dataset for 1970–2023
- `data/processed/`: exact analytical panel used for the reported results
- `code/`: baseline, sensitivity, and Bayesian change-point scripts
- `results/`: compact numerical summaries reported in the manuscript
- `environment.yml`: software environment

Rendered figures, manuscript files, notebooks, compilation logs, and duplicate outputs are intentionally omitted. The scripts create the `figures/` directory automatically and regenerate the baseline, sensitivity, and Bayesian diagnostic figures.

## Reproduction

```bash
conda env create -f environment.yml
conda activate spectral-entropy-g7

python code/01_baseline_entropy.py
python code/02_sensitivity_analysis.py
python code/03_bayesian_changepoints.py
```

The Bayesian script writes a newly sampled summary to
`results/bayesian_changepoint_summary_regenerated.csv`. The archived
`results/bayesian_changepoint_summary.csv` contains the values reported in the manuscript.
Small Monte Carlo differences may occur across software or hardware environments.

## Data source

World Bank World Development Indicators:

- Indicator: `EN.GHG.CO2.TR.MT.CE.AR5`
- Measure: transport-energy CO2 emissions, Mt CO2e
- Countries: Canada, France, Germany, Italy, Japan, United Kingdom, United States
- Period: 1970–2023

## Interpretation

The spectral-entropy paths are descriptive measures of short-window spectral power allocation. They are not direct measures of physical resilience, causal policy effects, or tipping points.
