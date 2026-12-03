"""
SOGAA v1.0 — Layer 4: Reproducible 3-Year Access-Burden Forecasting & Residual Equity Audit
Forecasts county-level late-stage colorectal cancer presentation burden (public-health
capacity planning only; zero commercial/LOE overlap), excluding 2020 COVID-19 distortion.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("sogaa.layer4")

REPO_ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = REPO_ROOT / "data" / "processed"
OUT_DIR = REPO_ROOT / "outputs" / "validation_case_study"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_VALID_YEARS_PER_COUNTY = 4
FORECAST_HORIZON_YEARS = 3


def prepare_longitudinal_panel() -> tuple[pd.DataFrame, int]:
    seer = pd.read_csv(PROC_DIR / "seer_clean.csv", dtype={"county_fips_5": str})
    county_meta = pd.read_csv(
        PROC_DIR / "triangulated_county_panel.csv", dtype={"county_fips_5": str}
    )

    excluded_2020_rows = int(seer["excluded_from_trend"].sum())
    seer_valid = seer.loc[
        (~seer["excluded_from_trend"])
        & (seer["stage_group"].isin(["Localized", "Regional", "Distant"]))
    ].copy()

    piv = (
        seer_valid.groupby(["county_fips_5", "diagnosis_year", "stage_group"], as_index=False)["case_count"]
        .sum()
        .pivot(index=["county_fips_5", "diagnosis_year"], columns="stage_group", values="case_count")
        .fillna(0.0)
        .reset_index()
    )
    for col in ["Localized", "Regional", "Distant"]:
        if col not in piv.columns:
            piv[col] = 0.0

    piv["total_staged"] = piv["Localized"] + piv["Regional"] + piv["Distant"]
    piv["late_stage_cases"] = piv["Regional"] + piv["Distant"]
    piv["late_stage_share"] = np.where(
        piv["total_staged"] > 0, piv["late_stage_cases"] / piv["total_staged"], np.nan
    )
    piv = piv.dropna(subset=["late_stage_share"])

    yr_counts = piv.groupby("county_fips_5")["diagnosis_year"].nunique()
    eligible = yr_counts.loc[yr_counts >= MIN_VALID_YEARS_PER_COUNTY].index
    piv = piv.loc[piv["county_fips_5"].isin(eligible)].copy()

    meta_cols = [
        c for c in [
            "county_fips_5", "ST_ABBR", "COUNTY", "rural_urban_status", "svi_quartile",
            "COLON_SCREEN", "ACCESS2", "RPL_THEME1", "RPL_THEME4", "RPL_THEMES",
        ] if c in county_meta.columns
    ]
    panel = piv.merge(county_meta[meta_cols], on="county_fips_5", how="inner")
    panel = panel.sort_values(["county_fips_5", "diagnosis_year"]).reset_index(drop=True)
    return panel, excluded_2020_rows


def fit_and_backtest(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    max_year = int(panel["diagnosis_year"].max())
    holdout_start = max_year - 1

    train = panel.loc[panel["diagnosis_year"] < holdout_start].copy()
    test = panel.loc[panel["diagnosis_year"] >= holdout_start].copy()

    county_anchor = (
        train.groupby("county_fips_5", as_index=False)["late_stage_cases"]
        .mean()
        .rename(columns={"late_stage_cases": "county_baseline_late_cases"})
    )
    train = train.merge(county_anchor, on="county_fips_5", how="inner")
    test = test.merge(county_anchor, on="county_fips_5", how="inner")

    feature_cols = [
        c for c in [
            "diagnosis_year", "county_baseline_late_cases",
            "COLON_SCREEN", "ACCESS2", "RPL_THEME1", "RPL_THEME4",
        ] if c in train.columns
    ]
    train_clean = train.dropna(subset=feature_cols + ["late_stage_cases"])
    test_clean = test.dropna(subset=feature_cols + ["late_stage_cases"]).copy()

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=10.0)),
    ])
    model.fit(train_clean[feature_cols], train_clean["late_stage_cases"])
    test_clean["predicted_late_cases"] = np.clip(model.predict(test_clean[feature_cols]), 0.0, None)
    test_clean["residual"] = test_clean["late_stage_cases"] - test_clean["predicted_late_cases"]
    test_clean["abs_error"] = test_clean["residual"].abs()

    mae = mean_absolute_error(test_clean["late_stage_cases"], test_clean["predicted_late_cases"])
    rmse = root_mean_squared_error(test_clean["late_stage_cases"], test_clean["predicted_late_cases"])
    nonzero = test_clean["late_stage_cases"] > 0
    mape = float(
        (test_clean.loc[nonzero, "abs_error"] / test_clean.loc[nonzero, "late_stage_cases"]).mean() * 100.0
    )

    metrics_df = pd.DataFrame([{
        "train_years": f"{int(train_clean['diagnosis_year'].min())}-{int(train_clean['diagnosis_year'].max())} (excl. 2020)",
        "holdout_years": f"{holdout_start}-{max_year}",
        "counties_evaluated": int(test_clean["county_fips_5"].nunique()),
        "mae_cases_per_county_year": round(float(mae), 2),
        "rmse_cases_per_county_year": round(float(rmse), 2),
        "mape_pct": round(mape, 2),
    }])

    ru_res = (
        test_clean.groupby("rural_urban_status", as_index=False)
        .agg(
            observations=("residual", "count"),
            mean_bias_residual=("residual", "mean"),
            mae=("abs_error", "mean"),
        )
        .rename(columns={"rural_urban_status": "subgroup"})
    )
    ru_res.insert(0, "audit_dimension", "Rural vs. Urban")

    svi_res = (
        test_clean.groupby("svi_quartile", as_index=False, observed=False)
        .agg(
            observations=("residual", "count"),
            mean_bias_residual=("residual", "mean"),
            mae=("abs_error", "mean"),
        )
        .rename(columns={"svi_quartile": "subgroup"})
    )
    svi_res.insert(0, "audit_dimension", "SVI Quartile")
    residual_audit = pd.concat([ru_res, svi_res], ignore_index=True)

    full_anchor = (
        panel.groupby("county_fips_5", as_index=False)["late_stage_cases"]
        .mean()
        .rename(columns={"late_stage_cases": "county_baseline_late_cases"})
    )
    full_panel = panel.merge(full_anchor, on="county_fips_5", how="inner").dropna(
        subset=feature_cols + ["late_stage_cases"]
    )
    model.fit(full_panel[feature_cols], full_panel["late_stage_cases"])

    latest_meta = (
        full_panel.sort_values("diagnosis_year")
        .groupby("county_fips_5", as_index=False)
        .last()
    )
    future_frames = []
    for step in range(1, FORECAST_HORIZON_YEARS + 1):
        fut = latest_meta.copy()
        fut["diagnosis_year"] = max_year + step
        fut["projected_late_stage_cases"] = np.clip(model.predict(fut[feature_cols]), 0.0, None)
        future_frames.append(fut)

    forecast_df = pd.concat(future_frames, ignore_index=True)
    summary_cols = [
        c for c in [
            "county_fips_5", "ST_ABBR", "COUNTY", "rural_urban_status", "svi_quartile",
            "diagnosis_year", "county_baseline_late_cases", "projected_late_stage_cases",
            "COLON_SCREEN", "RPL_THEMES",
        ] if c in forecast_df.columns
    ]
    return metrics_df, residual_audit, forecast_df[summary_cols]


def plot_aggregate_trajectory(panel: pd.DataFrame, forecast_df: pd.DataFrame) -> None:
    hist_agg = panel.groupby("diagnosis_year", as_index=False)["late_stage_cases"].sum()
    fut_agg = forecast_df.groupby("diagnosis_year", as_index=False)["projected_late_stage_cases"].sum()

    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    ax.plot(
        hist_agg["diagnosis_year"],
        hist_agg["late_stage_cases"],
        marker="o",
        linewidth=2,
        color="#1f4e79",
        label="Observed Late-Stage CRC Cases (SEER 21, excl. 2020)",
    )
    ax.plot(
        fut_agg["diagnosis_year"],
        fut_agg["projected_late_stage_cases"],
        marker="s",
        linestyle="--",
        linewidth=2,
        color="#c0392b",
        label="SOGAA v1.0 3-Year Burden Projection",
    )
    ax.axvline(2020, linestyle=":", color="#7f8c8d", linewidth=1.2, label="2020 Excluded (NCI COVID-19 Guardrail)")
    ax.set_xlabel("Diagnosis / Projection Year")
    ax.set_ylabel("Aggregate Late-Stage Colorectal Cancer Cases (Eligible Counties)")
    ax.set_title("SOGAA v1.0: Historical Baseline & 3-Year Late-Stage Oncology Burden Projection")
    ax.legend(frameon=True)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_forecast_backtest_and_projection.png")
    plt.close(fig)


def main() -> None:
    panel, excluded_2020 = prepare_longitudinal_panel()
    logger.info(
        "Layer 4 prepared %d longitudinal county-year rows across %d counties (excluded %d COVID-2020 rows).",
        len(panel),
        panel["county_fips_5"].nunique(),
        excluded_2020,
    )

    metrics_df, residual_audit, forecast_df = fit_and_backtest(panel)
    metrics_df.to_csv(OUT_DIR / "forecast_backtest_metrics.csv", index=False)
    residual_audit.to_csv(OUT_DIR / "forecast_residual_equity_audit.csv", index=False)
    forecast_df.to_csv(OUT_DIR / "burden_forecast_3yr_summary.csv", index=False)
    plot_aggregate_trajectory(panel, forecast_df)

    logger.info(
        "Layer 4 complete. Back-test MAE: %.2f | MAPE: %.2f%%",
        metrics_df["mae_cases_per_county_year"].iloc[0],
        metrics_df["mape_pct"].iloc[0],
    )


if __name__ == "__main__":
    main()
