# SOGAA v1.0 — SDOH-Oncology RWD Governance & Access Architecture

[![License: Apache-2.0](https://img.shields.io/badge/Code%20License-Apache%202.0-blue.svg)](LICENSE)
[![Docs License: CC BY 4.0](https://img.shields.io/badge/Specification%20License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![DOI](https://img.shields.io/badge/Zenodo%20DOI-Pending%20v1.0.0%20Release-orange.svg)](#citation)

**SOGAA v1.0** is an open, non-proprietary reference specification and automated data-governance framework for integrating public U.S. oncology surveillance data (**NCI SEER 21**) with local Social Determinants of Health (**CDC PLACES**) and community vulnerability indices (**CDC/ATSDR SVI**).

Designed for U.S. cancer centers, academic health systems, public-health analytics teams, and oncology health-equity researchers, SOGAA v1.0 operationalizes **FDA Oncology Center of Excellence (OCE) QCARD-IPC** data-characterization dimensions, **NCI Cancer Research Data Commons (CRDC) FAIR** principles, and the **Kahn et al. Harmonized Data Quality Taxonomy** (Conformance, Completeness, Plausibility).

---

## Architectural Overview

1. **Layer 1 — Provenance-Tracked Ingestion & Metadata Registry (`schemas/source_manifest.yaml`):** Versioned source manifests, geographic boundary vintage tracking (2020 Census FIPS), and explicit logging of federal registry discontinuities (including the SEER 21 grouping shift and 2026 coding updates).
2. **Layer 2 — Automated Data Quality & Governance Engine (`schemas/sogaa_v1_governance_contract.yaml`):** Machine-readable conformance, suppression-aware completeness, and temporal plausibility gates (including NCI's 2020 COVID-19 diagnosis-year guardrail) generating an automated **QCARD-IPC Data Fitness Scorecard**.
3. **Layer 3 — SDOH-Oncology Triangulation & Access-Equity Model (`pipelines/`):** Standardized 5-digit County FIPS linkage computing the **Oncology Access Disparity Index (OADI)** and automated rural/urban and subgroup residual equity audits.
4. **Layer 4 — Reproducible Burden & Access-Capacity Forecasting:** Open-source Python back-tested 3-year county-level forecasting for late-stage cancer presentation burden and preventive screening gaps.

---

## Repository Structure

```text
sogaa-v1/
├── README.md
├── LICENSE
├── CITATION.cff
├── .gitignore
├── docs/
│   └── SOGAA_v1.0_Reference_Blueprint.pdf
├── schemas/
│   ├── source_manifest.yaml
│   ├── sogaa_v1_governance_contract.yaml
│   └── qcard_ipc_checklist_template.json
├── pipelines/
│   ├── 01_fips_crosswalk_and_ingest.py
│   ├── 02_kahn_qcard_dq_engine.py
│   ├── 03_oadi_triangulation_and_audit.py
│   └── 04_burden_forecasting.py
└── outputs/
    └── validation_case_study/
