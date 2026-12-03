"""
SOGAA v1.0 — Layer 2: Automated Kahn DQ & FDA Oncology QCARD-IPC Engine
Evaluates all Conformance, Completeness, and Plausibility gates defined in
schemas/sogaa_v1_governance_contract.yaml and populates the QCARD-IPC scorecard.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("sogaa.layer2")

REPO_ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = REPO_ROOT / "data" / "processed"
SCHEMA_DIR = REPO_ROOT / "schemas"
OUT_DIR = REPO_ROOT / "outputs" / "validation_case_study"
OUT_DIR.mkdir(parents=True, exist_ok=True)

VALID_STATE_FIPS = {
    f"{i:02d}" for i in range(1, 57) if i not in {3, 7, 14, 43, 52}
}


def load_processed() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    seer = pd.read_csv(PROC_DIR / "seer_clean.csv", dtype={"county_fips_5": str})
    places = pd.read_csv(PROC_DIR / "places_clean.csv", dtype={"county_fips_5": str})
    svi = pd.read_csv(PROC_DIR / "svi_clean.csv", dtype={"county_fips_5": str})
    attrs_path = PROC_DIR / "county_attrs_clean.csv"
    attrs = pd.read_csv(attrs_path, dtype={"county_fips_5": str}) if attrs_path.exists() else None
    return seer, places, svi, attrs


def evaluate_gates(
    seer: pd.DataFrame,
    places: pd.DataFrame,
    svi: pd.DataFrame,
    attrs: pd.DataFrame | None,
) -> tuple[list[dict[str, Any]], float]:
    results: list[dict[str, Any]] = []

    all_fips = pd.concat(
        [seer["county_fips_5"], places["county_fips_5"], svi["county_fips_5"]],
        ignore_index=True,
    )
    valid_fmt = all_fips.str.match(r"^\d{5}$", na=False) & all_fips.str[:2].isin(VALID_STATE_FIPS)
    invalid_n = int((~valid_fmt).sum())
    results.append({
        "id": "DQ-CONF-01",
        "kahn_category": "Conformance",
        "qcard_domain": "Provenance & Structural Integrity",
        "severity": "BLOCKING",
        "passed": invalid_n == 0,
        "metric": f"{invalid_n} invalid FIPS records across {len(all_fips):,} total rows",
    })

    svi_cols = [c for c in ["RPL_THEME1", "RPL_THEME2", "RPL_THEME3", "RPL_THEME4", "RPL_THEMES"] if c in svi.columns]
    residual_sentinels = int((svi[svi_cols] == -999).sum().sum())
    results.append({
        "id": "DQ-CONF-02",
        "kahn_category": "Conformance",
        "qcard_domain": "Data Standardization",
        "severity": "BLOCKING",
        "passed": residual_sentinels == 0,
        "metric": f"{residual_sentinels} residual -999 sentinels in SVI theme percentiles",
    })

    dup_keys = int(
        seer.duplicated(subset=["county_fips_5", "diagnosis_year", "stage", "race_origin"]).sum()
    )
    results.append({
        "id": "DQ-CONF-03",
        "kahn_category": "Conformance",
        "qcard_domain": "Covariate Harmonization",
        "severity": "BLOCKING",
        "passed": dup_keys == 0,
        "metric": f"{dup_keys} duplicate (county, year, stage, race_origin) keys in SEER 21",
    })

    suppressed_n = int(seer["is_suppressed"].sum())
    struct_null_n = int(seer["is_structural_null"].sum())
    suppressed_pct = (suppressed_n / max(len(seer), 1)) * 100.0
    results.append({
        "id": "DQ-COMP-01",
        "kahn_category": "Completeness",
        "qcard_domain": "Covariate Completeness",
        "severity": "WARNING_LOGGED",
        "passed": True,
        "metric": (
            f"{suppressed_n:,} privacy-suppressed cells ({suppressed_pct:.1f}%) "
            f"isolated from {struct_null_n:,} structural nulls"
        ),
    })

    seer_counties = pd.DataFrame({"county_fips_5": sorted(seer["county_fips_5"].unique())})
    seer_counties["in_places"] = seer_counties["county_fips_5"].isin(set(places["county_fips_5"]))
    seer_counties["in_svi"] = seer_counties["county_fips_5"].isin(set(svi["county_fips_5"]))
    seer_counties["retained_all"] = seer_counties["in_places"] & seer_counties["in_svi"]

    if attrs is not None and "rural_urban_status" in attrs.columns:
        seer_counties = seer_counties.merge(
            attrs[["county_fips_5", "rural_urban_status"]], on="county_fips_5", how="left"
        )
        seer_counties["rural_urban_status"] = seer_counties["rural_urban_status"].fillna("Unknown")
    else:
        svi_pop = svi[["county_fips_5", "E_TOTPOP"]].copy()
        seer_counties = seer_counties.merge(svi_pop, on="county_fips_5", how="left")
        seer_counties["rural_urban_status"] = np.where(
            seer_counties["E_TOTPOP"].fillna(0) < 50000, "Rural", "Urban"
        )

    rural_df = seer_counties.loc[seer_counties["rural_urban_status"] == "Rural"]
    rural_attrition_pct = (
        (1.0 - rural_df["retained_all"].mean()) * 100.0 if len(rural_df) > 0 else 0.0
    )
    overall_retention_pct = seer_counties["retained_all"].mean() * 100.0
    results.append({
        "id": "DQ-COMP-02",
        "kahn_category": "Completeness",
        "qcard_domain": "External Validity & Representativeness",
        "severity": "WARNING_LOGGED",
        "passed": rural_attrition_pct <= 15.0,
        "metric": (
            f"Overall 3-source county retention: {overall_retention_pct:.1f}% | "
            f"Rural attrition: {rural_attrition_pct:.1f}% (alert threshold >15.0%)"
        ),
    })

    staged = seer.loc[seer["stage_group"].isin(["Localized", "Regional", "Distant"])].copy()
    piv = (
        staged.groupby(["county_fips_5", "diagnosis_year", "stage_group"], as_index=False)["case_count"]
        .sum()
        .pivot(index=["county_fips_5", "diagnosis_year"], columns="stage_group", values="case_count")
        .fillna(0.0)
    )
    for col in ["Localized", "Regional", "Distant"]:
        if col not in piv.columns:
            piv[col] = 0.0
    denom = piv["Localized"] + piv["Regional"] + piv["Distant"]
    late_share = np.where(denom > 0, (piv["Regional"] + piv["Distant"]) / denom, np.nan)
    valid_share = pd.Series(late_share).dropna()
    out_of_bounds = int(((valid_share < 0.0) | (valid_share > 1.0)).sum())
    unflagged_2020 = int(((seer["diagnosis_year"] == 2020) & (~seer["excluded_from_trend"])).sum())
    results.append({
        "id": "DQ-PLAU-01",
        "kahn_category": "Plausibility",
        "qcard_domain": "Data Temporality",
        "severity": "BLOCKING",
        "passed": (out_of_bounds == 0) and (unflagged_2020 == 0),
        "metric": (
            f"{out_of_bounds} out-of-bounds late_stage_share values; "
            f"{unflagged_2020} unflagged 2020 COVID diagnosis-year rows"
        ),
    })

    valid_places = places.dropna(subset=["Data_Value", "Low_Confidence_Limit", "High_Confidence_Limit"])
    bad_bounds = int(
        (
            (valid_places["Data_Value"] < 0.0)
            | (valid_places["Data_Value"] > 100.0)
            | (valid_places["Low_Confidence_Limit"] > valid_places["Data_Value"])
            | (valid_places["Data_Value"] > valid_places["High_Confidence_Limit"])
        ).sum()
    )
    results.append({
        "id": "DQ-PLAU-02",
        "kahn_category": "Plausibility",
        "qcard_domain": "Epidemiological Validity",
        "severity": "BLOCKING",
        "passed": bad_bounds == 0,
        "metric": f"{bad_bounds} CDC PLACES estimates violating [0, 100] or CI ordering",
    })

    return results, round(rural_attrition_pct, 2)


def write_markdown_report(scorecard: dict[str, Any], gate_results: list[dict[str, Any]]) -> None:
    lines = [
        "# SOGAA v1.0 — Automated Kahn DQ & FDA Oncology QCARD-IPC Audit Scorecard",
        "",
        f"**Assessment Date (UTC):** {scorecard['metadata']['assessment_date_utc']}  ",
        f"**Overall Data Fitness Verdict:** `{scorecard['qcard_ipc_domains']['5_auditing_plan_and_fitness_verdict']['overall_fitness_determination']}`",
        "",
        "## Quality Gate Execution Summary",
        "",
        "| Gate ID | Kahn Category | FDA QCARD-IPC Domain | Severity | Status | Observed Metric |",
        "|---|---|---|---|---|---|",
    ]
    for g in gate_results:
        status = "PASS" if g["passed"] else ("FAIL (BLOCKING)" if g["severity"] == "BLOCKING" else "WARNING")
        lines.append(
            f"| `{g['id']}` | {g['kahn_category']} | {g['qcard_domain']} | "
            f"{g['severity']} | **{status}** | {g['metric']} |"
        )
    md_path = OUT_DIR / "qcard_ipc_audit_scorecard.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Saved Markdown QCARD-IPC scorecard: %s", md_path)


def main() -> None:
    contract_path = SCHEMA_DIR / "sogaa_v1_governance_contract.yaml"
    template_path = SCHEMA_DIR / "qcard_ipc_checklist_template.json"

    if contract_path.exists():
        _ = yaml.safe_load(contract_path.read_text(encoding="utf-8"))
        logger.info("Loaded governance contract: %s", contract_path.name)

    scorecard = json.loads(template_path.read_text(encoding="utf-8"))
    seer, places, svi, attrs = load_processed()
    gate_results, rural_attrition_pct = evaluate_gates(seer, places, svi, attrs)

    blocking = [g for g in gate_results if g["severity"] == "BLOCKING"]
    blocking_passed = sum(1 for g in blocking if g["passed"])
    warnings_logged = sum(1 for g in gate_results if g["severity"] == "WARNING_LOGGED")
    verdict = "FIT_FOR_ANALYTIC_USE" if blocking_passed == len(blocking) else "BLOCKED_REMEDIATION_REQUIRED"

    scorecard["metadata"]["assessment_date_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    audit_section = scorecard["qcard_ipc_domains"]["5_auditing_plan_and_fitness_verdict"]
    audit_section["blocking_gates_total"] = len(blocking)
    audit_section["blocking_gates_passed"] = blocking_passed
    audit_section["warning_gates_logged"] = warnings_logged
    audit_section["rural_attrition_pct"] = rural_attrition_pct
    audit_section["overall_fitness_determination"] = verdict
    scorecard["gate_execution_details"] = gate_results

    json_path = OUT_DIR / "qcard_ipc_audit_scorecard.json"
    json_path.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    write_markdown_report(scorecard, gate_results)
    logger.info("Layer 2 complete. Verdict: %s (%d/%d blocking gates passed)", verdict, blocking_passed, len(blocking))


if __name__ == "__main__":
    main()
