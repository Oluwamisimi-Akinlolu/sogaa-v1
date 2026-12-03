"""
SOGAA v1.0 — Layer 1: Provenance-Tracked Ingestion & FIPS Crosswalk
Target sources:
  - NCI SEER 21 County Rate/Stage Export (April 2026 release)
  - NCI SEER County Attributes (optional RUCC & Median Household Income)
  - CDC PLACES County Data (2025 release, swc5-untb)
  - CDC/ATSDR SVI County Data (2022 ACS database)
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("sogaa.layer1")

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROC_DIR = REPO_ROOT / "data" / "processed"
OUT_DIR = REPO_ROOT / "outputs" / "validation_case_study"

PROC_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Verified CDC PLACES 2025 MeasureId codes
TARGET_PLACES_MEASURES = [
    "COLON_SCREEN",  # Colorectal cancer screening (adults 45-75, 2022 BRFSS)
    "MAMMOUSE",      # Mammography use (women 50-74, 2022 BRFSS)
    "ACCESS2",       # Current lack of health insurance (adults 18-64)
    "FOODINSECU",    # Food insecurity (HRSN)
    "HOUSINSECU",    # Housing insecurity (HRSN)
    "LACKTRPT",      # Lack of reliable transportation (HRSN)
]

SUPPRESSED_MARKERS = {"^", "~", "*", "<16", "suppressed", "blank(s)"}

# Legacy CT counties (09001-09015) transitioned to 9 Planning Regions (09110-09190) in 2022 Census/SVI
CT_LEGACY_FIPS = {
    "09001", "09003", "09005", "09007", "09009", "09011", "09013", "09015"
}
AK_LEGACY_VALDEZ_CORDOVA = "02261"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_fips(series: pd.Series) -> pd.Series:
    """Extract and zero-pad 5-digit county FIPS from numeric, string, or SEER 'Name (01001)' formats."""
    def _extract(val: Any) -> str | None:
        if pd.isna(val):
            return None
        s = str(val).strip()
        paren = re.search(r"\((\d{4,5})\)", s)
        if paren:
            return paren.group(1).zfill(5)
        digits = re.sub(r"\.0$", "", s)
        digits = re.sub(r"\D", "", digits)
        if len(digits) in (4, 5):
            return digits.zfill(5)
        return None

    return series.map(_extract)


def resolve_column(df: pd.DataFrame, candidates: list[str], required: bool = True) -> str | None:
    lower_map = {c.strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    for cand in candidates:
        for col_l, orig in lower_map.items():
            if cand.lower() in col_l:
                return orig
    if required:
        raise KeyError(f"Could not locate any of {candidates} in columns: {list(df.columns)}")
    return None


def read_seer_export(path: Path) -> pd.DataFrame:
    """Auto-detect delimiter (tab or comma) for SEER*Stat Rate Session exports."""
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        sample = f.readline()
    sep = "\t" if "\t" in sample else ","
    df = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=True)
    df.columns = [c.strip() for c in df.columns]
    return df


def ingest_seer(path: Path, log: dict[str, Any]) -> pd.DataFrame:
    logger.info("Ingesting NCI SEER 21 export: %s", path.name)
    raw = read_seer_export(path)
    raw_rows = len(raw)

    col_fips = resolve_column(raw, ["county_fips_5", "County FIPS", "State-county", "FIPS"])
    col_year = resolve_column(raw, ["diagnosis_year", "Year of diagnosis", "Year"])
    col_stage = resolve_column(raw, ["stage", "Combined Summary Stage", "Summary stage"])
    col_race = resolve_column(
        raw,
        ["race_origin", "Race and origin recode", "Race and origin"],
        required=False,
    )
    col_count = resolve_column(raw, ["Count", "Cases", "case_count"])
    col_pop = resolve_column(raw, ["Population", "Pop"], required=False)
    col_rate = resolve_column(raw, ["Age-Adjusted Rate", "Crude Rate", "Rate"], required=False)

    df = pd.DataFrame()
    df["county_fips_5"] = normalize_fips(raw[col_fips])
    df["diagnosis_year"] = pd.to_numeric(raw[col_year].str.extract(r"(\d{4})")[0], errors="coerce")
    df["stage"] = raw[col_stage].astype(str).str.strip()
    df["race_origin"] = (
        raw[col_race].astype(str).str.strip() if col_race else "All Races/Origins"
    )

    raw_count_str = raw[col_count].fillna("").astype(str).str.strip()
    df["is_suppressed"] = raw_count_str.str.lower().isin(SUPPRESSED_MARKERS) | (
        raw_count_str.str.contains(r"[\^\~\*]", regex=True)
    )
    cleaned_count = raw_count_str.str.replace(",", "", regex=False)
    df["case_count"] = pd.to_numeric(
        cleaned_count.where(~df["is_suppressed"], np.nan), errors="coerce"
    )
    df["is_structural_null"] = (~df["is_suppressed"]) & df["case_count"].isna()

    if col_pop:
        df["population"] = pd.to_numeric(
            raw[col_pop].astype(str).str.replace(",", "", regex=False), errors="coerce"
        )
    else:
        df["population"] = np.nan

    if col_rate:
        rate_str = raw[col_rate].fillna("").astype(str).str.strip()
        df["age_adjusted_rate"] = pd.to_numeric(
            rate_str.where(~rate_str.str.contains(r"[\^\~\*]", regex=True), np.nan),
            errors="coerce",
        )
    else:
        df["age_adjusted_rate"] = np.nan

    df["excluded_from_trend"] = df["diagnosis_year"] == 2020
    df["legacy_fips_flag"] = df["county_fips_5"].isin(CT_LEGACY_FIPS) | (
        df["county_fips_5"] == AK_LEGACY_VALDEZ_CORDOVA
    )

    invalid_fips_mask = df["county_fips_5"].isna() | df["county_fips_5"].str.endswith("999")
    dropped_summary = int(invalid_fips_mask.sum())
    df = df.loc[~invalid_fips_mask].copy()
    df["diagnosis_year"] = df["diagnosis_year"].astype("Int64")

    stage_lower = df["stage"].str.lower()
    df["stage_group"] = np.select(
        [
            stage_lower.str.contains("localized"),
            stage_lower.str.contains("regional"),
            stage_lower.str.contains("distant"),
            stage_lower.str.contains("in situ"),
        ],
        ["Localized", "Regional", "Distant", "In Situ"],
        default="Unstaged/Unknown",
    )

    out_path = PROC_DIR / "seer_clean.csv"
    df.to_csv(out_path, index=False)

    log["datasets"]["nci_seer21_crc_county"] = {
        "file": path.name,
        "sha256": sha256_file(path),
        "raw_rows": raw_rows,
        "dropped_non_county_or_unknown_fips": dropped_summary,
        "clean_rows": len(df),
        "unique_counties": int(df["county_fips_5"].nunique()),
        "suppressed_rows_lt16": int(df["is_suppressed"].sum()),
        "structural_null_rows": int(df["is_structural_null"].sum()),
        "covid_2020_flagged_rows": int(df["excluded_from_trend"].sum()),
        "legacy_ct_ak_fips_rows": int(df["legacy_fips_flag"].sum()),
        "massachusetts_present_check": bool(df["county_fips_5"].str.startswith("25").any()),
    }
    return df


def ingest_places(path: Path, log: dict[str, Any]) -> pd.DataFrame:
    logger.info("Ingesting 2025 CDC PLACES County CSV: %s", path.name)
    raw = pd.read_csv(path, dtype={"LocationID": str, "Year": str}, low_memory=False)
    raw.columns = [c.strip() for c in raw.columns]
    raw_rows = len(raw)

    df = raw.loc[raw["StateAbbr"].astype(str).str.upper() != "US"].copy()
    df["county_fips_5"] = normalize_fips(df["LocationID"])

    if "DataValueTypeID" in df.columns:
        df = df.loc[df["DataValueTypeID"].astype(str).str.strip() == "AgeAdjPrv"].copy()
    elif "Data_Value_Type" in df.columns:
        df = df.loc[
            df["Data_Value_Type"].astype(str).str.lower().str.contains("age-adjusted")
        ].copy()

    df = df.loc[df["MeasureId"].isin(TARGET_PLACES_MEASURES)].copy()

    for num_col in ["Data_Value", "Low_Confidence_Limit", "High_Confidence_Limit", "TotalPopulation"]:
        if num_col in df.columns:
            df[num_col] = pd.to_numeric(
                df[num_col].astype(str).str.replace(",", "", regex=False), errors="coerce"
            )

    if "TotalPopulation" in df.columns:
        df["below_places_pop_threshold"] = df["TotalPopulation"] < 50
    else:
        df["below_places_pop_threshold"] = False

    keep_cols = [
        c for c in [
            "county_fips_5", "StateAbbr", "LocationName", "Year",
            "MeasureId", "Measure", "Data_Value_Type",
            "Data_Value", "Low_Confidence_Limit", "High_Confidence_Limit",
            "TotalPopulation", "below_places_pop_threshold",
        ] if c in df.columns
    ]
    df = df[keep_cols].dropna(subset=["county_fips_5"]).drop_duplicates(
        subset=["county_fips_5", "MeasureId"]
    )

    out_path = PROC_DIR / "places_clean.csv"
    df.to_csv(out_path, index=False)

    log["datasets"]["cdc_places_county"] = {
        "file": path.name,
        "sha256": sha256_file(path),
        "raw_rows": raw_rows,
        "clean_age_adjusted_rows": len(df),
        "unique_counties": int(df["county_fips_5"].nunique()),
        "measures_found": sorted(df["MeasureId"].unique().tolist()),
        "below_pop_50_rows": int(df["below_places_pop_threshold"].sum()),
    }
    return df


def ingest_svi(path: Path, log: dict[str, Any]) -> pd.DataFrame:
    logger.info("Ingesting 2022 CDC/ATSDR SVI County CSV: %s", path.name)
    raw = pd.read_csv(path, dtype={"FIPS": str, "STCNTY": str}, low_memory=False)
    raw.columns = [c.strip() for c in raw.columns]
    raw_rows = len(raw)

    fips_col = "FIPS" if "FIPS" in raw.columns else "STCNTY"
    df = pd.DataFrame()
    df["county_fips_5"] = normalize_fips(raw[fips_col])
    for col in ["STATE", "ST_ABBR", "COUNTY", "E_TOTPOP",
                "RPL_THEME1", "RPL_THEME2", "RPL_THEME3", "RPL_THEME4", "RPL_THEMES"]:
        if col in raw.columns:
            df[col] = raw[col]

    svi_num_cols = [
        c for c in ["E_TOTPOP", "RPL_THEME1", "RPL_THEME2", "RPL_THEME3", "RPL_THEME4", "RPL_THEMES"]
        if c in df.columns
    ]
    sentinel_count = 0
    for col in svi_num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        sentinels = (df[col] == -999) | (df[col] == -999.0)
        sentinel_count += int(sentinels.sum())
        df.loc[sentinels, col] = np.nan

    df = df.dropna(subset=["county_fips_5"]).drop_duplicates(subset=["county_fips_5"])
    out_path = PROC_DIR / "svi_clean.csv"
    df.to_csv(out_path, index=False)

    log["datasets"]["cdc_atsdr_svi_county"] = {
        "file": path.name,
        "sha256": sha256_file(path),
        "raw_rows": raw_rows,
        "clean_counties": len(df),
        "sentinel_minus999_recoded_to_nan": sentinel_count,
        "ct_planning_regions_present": bool(
            df["county_fips_5"].str.match(r"^091[1-9]0$").any()
        ),
    }
    return df


def ingest_county_attributes(path: Path, log: dict[str, Any]) -> pd.DataFrame | None:
    if not path.exists():
        logger.warning(
            "Optional file %s not found. Rural/Urban stratification will fall back to population threshold.",
            path.name,
        )
        return None

    logger.info("Ingesting NCI SEER County Attributes: %s", path.name)
    raw = read_seer_export(path)
    col_fips = resolve_column(raw, ["county_fips_5", "County FIPS", "State-county", "FIPS"])
    col_rucc = resolve_column(raw, ["rucc", "Rural-Urban", "RUCC"], required=False)
    col_inc = resolve_column(raw, ["median_household_income", "Median household income", "Income"], required=False)

    df = pd.DataFrame()
    df["county_fips_5"] = normalize_fips(raw[col_fips])
    if col_rucc:
        df["rucc_code"] = pd.to_numeric(raw[col_rucc].str.extract(r"(\d)")[0], errors="coerce")
        df["rural_urban_status"] = np.where(df["rucc_code"] >= 4, "Rural", "Urban")
    if col_inc:
        df["median_household_income"] = pd.to_numeric(
            raw[col_inc].astype(str).str.replace(r"[\$,]", "", regex=True), errors="coerce"
        )

    df = df.dropna(subset=["county_fips_5"]).drop_duplicates(subset=["county_fips_5"])
    out_path = PROC_DIR / "county_attrs_clean.csv"
    df.to_csv(out_path, index=False)

    log["datasets"]["nci_seer_county_attributes"] = {
        "file": path.name,
        "sha256": sha256_file(path),
        "clean_counties": len(df),
    }
    return df


def main() -> None:
    provenance_log: dict[str, Any] = {
        "architecture_id": "SOGAA-v1.0",
        "layer": "Layer 1 - Provenance-Tracked Ingestion & FIPS Crosswalk",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": {},
    }

    seer_path = RAW_DIR / "seer21_crc_county_stage.csv"
    places_path = RAW_DIR / "cdc_places_county.csv"
    svi_path = RAW_DIR / "cdc_svi_county.csv"
    attrs_path = RAW_DIR / "seer_county_attributes.csv"

    for req in (seer_path, places_path, svi_path):
        if not req.exists():
            raise FileNotFoundError(
                f"Required raw dataset missing: {req}. Download into data/raw/ per Phase 2 SOP."
            )

    seer = ingest_seer(seer_path, provenance_log)
    places = ingest_places(places_path, provenance_log)
    svi = ingest_svi(svi_path, provenance_log)
    ingest_county_attributes(attrs_path, provenance_log)

    seer_fips = set(seer["county_fips_5"])
    places_fips = set(places["county_fips_5"])
    svi_fips = set(svi["county_fips_5"])
    matched_all = seer_fips & places_fips & svi_fips

    provenance_log["crosswalk_diagnostics"] = {
        "seer_unique_counties": len(seer_fips),
        "matched_all_three_sources": len(matched_all),
        "seer_unmatched_in_svi_count": len(seer_fips - svi_fips),
        "seer_unmatched_in_svi_sample": sorted(list(seer_fips - svi_fips))[:15],
        "seer_unmatched_in_places_count": len(seer_fips - places_fips),
    }

    log_path = OUT_DIR / "ingestion_provenance_log.json"
    log_path.write_text(json.dumps(provenance_log, indent=2), encoding="utf-8")
    logger.info("Layer 1 complete. Provenance log saved to %s", log_path)


if __name__ == "__main__":
    main()
