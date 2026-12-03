"""
SOGAA v1.0 — Layer 3: SDOH-Oncology Multi-Source Triangulation & OADI Equity Audit
Computes the Oncology Access Disparity Index (OADI), flags priority divergent-risk
counties, audits rural/urban and race/origin equity, and renders visual exhibits.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("sogaa.layer3")

REPO_ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = REPO_ROOT / "data" / "processed"
OUT_DIR = REPO_ROOT / "outputs" / "validation_case_study"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_county_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    seer = pd.read_csv(PROC_DIR / "seer_clean.csv", dtype={"county_fips_5": str})
    places = pd.read_csv(PROC_DIR / "places_clean.csv", dtype={"county_fips_5": str})
    svi = pd.read_csv(PROC_DIR / "svi_clean.csv", dtype={"county_fips_5": str})
    attrs_path = PROC_DIR / "county_attrs_clean.csv"
    attrs = pd.read_csv(attrs_path, dtype={"county_fips_5": str}) if attrs_path.exists() else None

    seer_non2020 = seer.loc[~seer["excluded_from_trend"]].copy()
    recent_years = sorted(seer_non2020["diagnosis_year"].dropna().unique())[-3:]
    logger.info("Computing pooled OADI stage shares across recent non-2020 years: %s", recent_years)
    seer_recent = seer_non2020.loc[seer_non2020["diagnosis_year"].isin(recent_years)].copy()

    staged = seer_recent.loc[seer_recent["stage_group"].isin(["Localized", "Regional", "Distant"])]
    stage_piv = (
        staged.groupby(["county_fips_5", "stage_group"], as_index=False)["case_count"]
        .sum()
        .pivot(index="county_fips_5", columns="stage_group", values="case_count")
        .fillna(0.0)
        .reset_index()
    )
    for col in ["Localized", "Regional", "Distant"]:
        if col not in stage_piv.columns:
            stage_piv[col] = 0.0

    stage_piv["total_staged_cases"] = stage_piv["Localized"] + stage_piv["Regional"] + stage_piv["Distant"]
    stage_piv["late_stage_cases"] = stage_piv["Regional"] + stage_piv["Distant"]
    stage_piv["late_stage_share"] = np.where(
        stage_piv["total_staged_cases"] > 0,
        stage_piv["late_stage_cases"] / stage_piv["total_staged_cases"],
        np.nan,
    )

    places_wide = (
        places.pivot(index="county_fips_5", columns="MeasureId", values="Data_Value")
        .reset_index()
    )

    panel = (
        stage_piv.merge(places_wide, on="county_fips_5", how="inner")
        .merge(svi, on="county_fips_5", how="inner")
    )
    if attrs is not None:
        panel = panel.merge(attrs, on="county_fips_5", how="left")
    if "rural_urban_status" not in panel.columns:
        panel["rural_urban_status"] = np.where(panel["E_TOTPOP"].fillna(0) < 50000, "Rural", "Urban")
    else:
        panel["rural_urban_status"] = panel["rural_urban_status"].fillna("Unknown")

    if "COLON_SCREEN" not in panel.columns:
        raise KeyError("COLON_SCREEN measure missing from CDC PLACES clean table.")

    panel["crc_screening_gap"] = 100.0 - panel["COLON_SCREEN"]
    panel["pct_late_stage"] = panel["late_stage_share"].rank(pct=True) * 100.0
    panel["pct_screening_gap"] = panel["crc_screening_gap"].rank(pct=True) * 100.0
    panel["pct_svi_ses"] = panel["RPL_THEME1"] * 100.0
    panel["pct_svi_housing_transp"] = panel["RPL_THEME4"] * 100.0

    oadi_cols = ["pct_late_stage", "pct_screening_gap", "pct_svi_ses", "pct_svi_housing_transp"]
    panel["oadi_score"] = panel[oadi_cols].mean(axis=1)

    q75_late = panel["late_stage_share"].quantile(0.75)
    q25_screen = panel["COLON_SCREEN"].quantile(0.25)
    q75_svi = panel["RPL_THEMES"].quantile(0.75)

    panel["divergent_risk_priority"] = (
        (panel["late_stage_share"] >= q75_late)
        & (panel["COLON_SCREEN"] <= q25_screen)
        & (panel["RPL_THEMES"] >= q75_svi)
    )
    panel["svi_quartile"] = pd.qcut(
        panel["RPL_THEMES"], q=4, labels=["Q1 (Lowest SVI)", "Q2", "Q3", "Q4 (Highest SVI)"]
    )

    panel.to_csv(PROC_DIR / "triangulated_county_panel.csv", index=False)
    return panel, seer_recent


def run_subgroup_equity_audit(panel: pd.DataFrame, seer_recent: pd.DataFrame) -> pd.DataFrame:
    ru_audit = (
        panel.groupby("rural_urban_status", as_index=False)
        .agg(
            counties=("county_fips_5", "nunique"),
            mean_late_stage_share=("late_stage_share", "mean"),
            mean_colon_screen_pct=("COLON_SCREEN", "mean"),
            mean_oadi_score=("oadi_score", "mean"),
            priority_counties=("divergent_risk_priority", "sum"),
        )
    )
    ru_audit.insert(0, "audit_dimension", "Rural vs. Urban")
    ru_audit = ru_audit.rename(columns={"rural_urban_status": "subgroup"})

    staged_r = seer_recent.loc[seer_recent["stage_group"].isin(["Localized", "Regional", "Distant"])]
    r_piv = (
        staged_r.groupby(["race_origin", "stage_group"], as_index=False)["case_count"]
        .sum()
        .pivot(index="race_origin", columns="stage_group", values="case_count")
        .fillna(0.0)
        .reset_index()
    )
    for col in ["Localized", "Regional", "Distant"]:
        if col not in r_piv.columns:
            r_piv[col] = 0.0
    r_piv["total_staged"] = r_piv["Localized"] + r_piv["Regional"] + r_piv["Distant"]
    r_piv["mean_late_stage_share"] = np.where(
        r_piv["total_staged"] > 0, (r_piv["Regional"] + r_piv["Distant"]) / r_piv["total_staged"], np.nan
    )
    supp_by_race = (
        seer_recent.groupby("race_origin", as_index=False)["is_suppressed"]
        .mean()
        .rename(columns={"is_suppressed": "suppression_rate"})
    )
    race_audit = r_piv[["race_origin", "mean_late_stage_share"]].merge(supp_by_race, on="race_origin")
    race_audit.insert(0, "audit_dimension", "SEER Race/Origin Recode")
    race_audit = race_audit.rename(columns={"race_origin": "subgroup"})

    combined = pd.concat([ru_audit, race_audit], ignore_index=True)
    combined.to_csv(OUT_DIR / "subgroup_equity_audit.csv", index=False)
    return combined


def generate_visuals(panel: pd.DataFrame, audit_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
    colors = {
        "Q1 (Lowest SVI)": "#2b83ba",
        "Q2": "#abdda4",
        "Q3": "#fdae61",
        "Q4 (Highest SVI)": "#d7191c",
    }
    for q, grp in panel.dropna(subset=["svi_quartile", "COLON_SCREEN", "late_stage_share"]).groupby(
        "svi_quartile", observed=False
    ):
        ax.scatter(
            grp["COLON_SCREEN"],
            grp["late_stage_share"] * 100.0,
            alpha=0.65,
            s=28,
            label=str(q),
            color=colors.get(str(q), "#555555"),
        )
    ax.axvline(panel["COLON_SCREEN"].quantile(0.25), linestyle="--", color="#333333", linewidth=1)
    ax.axhline(panel["late_stage_share"].quantile(0.75) * 100.0, linestyle="--", color="#333333", linewidth=1)
    ax.set_xlabel("Age-Adjusted Colorectal Cancer Screening Rate (% — CDC PLACES 2025)")
    ax.set_ylabel("Late-Stage (Regional + Distant) Presentation Share (% — SEER 21)")
    ax.set_title("SOGAA v1.0: U.S. County Oncology Access Disparity Quadrant")
    ax.legend(title="CDC/ATSDR SVI 2022", frameon=True)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_oadi_disparity_quadrant.png")
    plt.close(fig)

    race_rows = audit_df.loc[audit_df["audit_dimension"] == "SEER Race/Origin Recode"].dropna(
        subset=["mean_late_stage_share"]
    )
    if not race_rows.empty:
        fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
        bars = ax.barh(race_rows["subgroup"], race_rows["mean_late_stage_share"] * 100.0, color="#2c5aa0")
        ax.set_xlabel("Pooled Late-Stage Colorectal Cancer Share (%)")
        ax.set_title("SOGAA v1.0: Subgroup Equity Audit by SEER Race/Origin Recode")
        ax.bar_label(bars, fmt="%.1f%%", padding=4)
        ax.set_xlim(0, min(100, (race_rows["mean_late_stage_share"].max() * 100.0) + 12))
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUT_DIR / "fig2_subgroup_equity_audit.png")
        plt.close(fig)

    try:
        geojson_url = "https://raw.githubusercontent.com/plotly/datasets/master/geojson-counties-fips.json"
        with urlopen(geojson_url, timeout=10) as resp:
            counties_geojson = json.load(resp)
        choropleth = px.choropleth(
            panel.dropna(subset=["oadi_score"]),
            geojson=counties_geojson,
            locations="county_fips_5",
            color="oadi_score",
            color_continuous_scale="YlOrRd",
            range_color=(0, 100),
            scope="usa",
            hover_data=["COUNTY", "ST_ABBR", "late_stage_share", "COLON_SCREEN", "RPL_THEMES"],
            labels={"oadi_score": "OADI Score (0-100)"},
            title="SOGAA v1.0: Oncology Access Disparity Index (OADI) Across SEER 21 Counties",
        )
        choropleth.update_layout(margin={"r": 0, "t": 45, "l": 0, "b": 0})
        choropleth.write_html(OUT_DIR / "fig3_oadi_county_choropleth.html")
        logger.info("Saved interactive county choropleth map: fig3_oadi_county_choropleth.html")
    except Exception as exc:
        logger.warning("Skipped online Plotly GeoJSON choropleth (offline or network blocked): %s", exc)


def main() -> None:
    panel, seer_recent = build_county_panel()
    priority = (
        panel.loc[panel["divergent_risk_priority"]]
        .sort_values("oadi_score", ascending=False)
        [
            [
                c for c in [
                    "county_fips_5", "ST_ABBR", "COUNTY", "rural_urban_status",
                    "total_staged_cases", "late_stage_share", "COLON_SCREEN",
                    "ACCESS2", "RPL_THEME1", "RPL_THEME4", "RPL_THEMES", "oadi_score",
                ] if c in panel.columns
            ]
        ]
    )
    priority.to_csv(OUT_DIR / "oadi_priority_counties_summary.csv", index=False)
    audit_df = run_subgroup_equity_audit(panel, seer_recent)
    generate_visuals(panel, audit_df)

    logger.info(
        "Layer 3 complete. Triangulated %d SEER 21 counties; flagged %d divergent-risk priority counties.",
        len(panel),
        len(priority),
    )


if __name__ == "__main__":
    main()
