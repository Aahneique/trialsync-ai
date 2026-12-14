"""TrialSync AI — Clinical Trial Eligibility Extraction & Verification Demo App."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import streamlit as st

from pipeline import (
    ExtractedCriterion,
    P4PipelineResult,
    get_extractor_llm,
    get_verifier_llm,
    run_p1,
    run_p4,
)

RESULTS_CSV_PATH = Path("results_table.csv")
CHART_PNG_PATH = Path("fig3_performance.png")

# ---------------------------------------------------------------------------
# Page Config & Medical Theme Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="TrialSync AI | Clinical Eligibility Verification",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main-header {
        background: linear-gradient(135deg, #0B3954 0%, #0E7490 100%);
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        color: #FFFFFF;
        margin-bottom: 1.25rem;
        box-shadow: 0 4px 14px rgba(11, 57, 84, 0.14);
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.01em;
    }
    .main-header p {
        margin: 0.35rem 0 0 0;
        font-size: 0.95rem;
        color: #E0F2FE;
    }
    .badge-verified {
        display: inline-block;
        background-color: #DCFCE7;
        color: #166534;
        border: 1px solid #86EFAC;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.78rem;
    }
    .badge-rejected {
        display: inline-block;
        background-color: #FEE2E2;
        color: #991B1B;
        border: 1px solid #FCA5A5;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.78rem;
    }
    .badge-warn {
        display: inline-block;
        background-color: #FEF3C7;
        color: #92400E;
        border: 1px solid #FCD34D;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.78rem;
    }
    .clinical-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #0E7490;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.75rem;
    }
    .quote-box {
        background-color: #EFF6FF;
        border: 1px dashed #93C5FD;
        border-radius: 6px;
        padding: 0.45rem 0.65rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.83rem;
        color: #1E3A8A;
        margin-top: 0.35rem;
    }
    .scorecard-eligible {
        background-color: #ECFDF5;
        border: 2px solid #10B981;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        color: #065F46;
    }
    .scorecard-ineligible {
        background-color: #FEF2F2;
        border: 2px solid #EF4444;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        color: #991B1B;
    }
    .scorecard-neutral {
        background-color: #FFFBEB;
        border: 2px solid #F59E0B;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        color: #92400E;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Preset Protocols & Anonymized Patient EHR Profiles
# ---------------------------------------------------------------------------
PRESET_PROTOCOLS: dict[str, str] = {
    "1. Standard Lab Criteria": (
        "Inclusion Criteria: Adults aged >= 18 years with ECOG performance status <= 1, "
        "absolute neutrophil count (ANC) >= 1500 /uL, platelet count >= 100000 /uL, "
        "and serum creatinine <= 1.5 mg/dL."
    ),
    "2. Complex Negation Trap": (
        "Patients must have had no prior anti-PD-1 or PD-L1 immunotherapy, no systemic "
        "chemotherapy within 60 days prior to enrollment, and must not have active CNS metastases."
    ),
    "3. Adversarial / Hallucination Test": (
        "All laboratory parameters should be generally acceptable per investigator discretion, "
        "and parking passes are validated at the hospital main lobby desk Monday through Friday."
    ),
}

PATIENT_PROFILES: dict[str, dict[str, Any]] = {
    "Patient A — Oncology Candidate (Lab-Ready, Treatment-Naive)": {
        "patient_id": "ANON-EHR-1042",
        "age": {"value": 54, "unit": "years"},
        "ecog_performance_status": 1,
        "labs": {
            "anc": {"value": 2400, "unit": "/uL"},
            "platelet_count": {"value": 165000, "unit": "/uL"},
            "serum_creatinine": {"value": 1.1, "unit": "mg/dL"},
            "hemoglobin": {"value": 11.4, "unit": "g/dL"},
        },
        "history": {
            "prior_anti_pd1_immunotherapy": False,
            "prior_pdl1_immunotherapy": False,
            "days_since_last_systemic_chemotherapy": None,
            "active_cns_metastases": False,
        },
    },
    "Patient B — Excluded (Prior PD-1 + Recent Chemo + Elevated Creatinine)": {
        "patient_id": "ANON-EHR-2089",
        "age": {"value": 62, "unit": "years"},
        "ecog_performance_status": 1,
        "labs": {
            "anc": {"value": 1800, "unit": "/uL"},
            "platelet_count": {"value": 130000, "unit": "/uL"},
            "serum_creatinine": {"value": 2.1, "unit": "mg/dL"},
            "hemoglobin": {"value": 9.8, "unit": "g/dL"},
        },
        "history": {
            "prior_anti_pd1_immunotherapy": True,
            "prior_pdl1_immunotherapy": False,
            "days_since_last_systemic_chemotherapy": 30,
            "active_cns_metastases": False,
        },
    },
    "Patient C — Ineligible (Age 17 + Active CNS Metastases)": {
        "patient_id": "ANON-EHR-3117",
        "age": {"value": 17, "unit": "years"},
        "ecog_performance_status": 0,
        "labs": {
            "anc": {"value": 3200, "unit": "/uL"},
            "platelet_count": {"value": 210000, "unit": "/uL"},
            "serum_creatinine": {"value": 0.9, "unit": "mg/dL"},
            "hemoglobin": {"value": 12.6, "unit": "g/dL"},
        },
        "history": {
            "prior_anti_pd1_immunotherapy": False,
            "prior_pdl1_immunotherapy": False,
            "days_since_last_systemic_chemotherapy": None,
            "active_cns_metastases": True,
        },
    },
}


# ---------------------------------------------------------------------------
# Deterministic Patient EHR Matcher
# ---------------------------------------------------------------------------
def _extract_patient_field(
    patient: dict[str, Any], parameter: str
) -> tuple[Optional[Any], str]:
    """Map a clinical rule parameter to the anonymized patient EHR summary."""
    p = parameter.lower()
    labs = patient.get("labs", {})
    hist = patient.get("history", {})

    if "age" in p:
        age_obj = patient.get("age", {})
        return age_obj.get("value"), f"{age_obj.get('value')} {age_obj.get('unit', 'years')}"
    if "ecog" in p:
        val = patient.get("ecog_performance_status")
        return val, str(val)
    if "anc" in p or "neutrophil" in p:
        obj = labs.get("anc", {})
        return obj.get("value"), f"{obj.get('value')} {obj.get('unit', '')}".strip()
    if "platelet" in p:
        obj = labs.get("platelet_count", {})
        return obj.get("value"), f"{obj.get('value')} {obj.get('unit', '')}".strip()
    if "creatinine" in p and "clearance" not in p:
        obj = labs.get("serum_creatinine", {})
        return obj.get("value"), f"{obj.get('value')} {obj.get('unit', '')}".strip()
    if "hemoglobin" in p and "glycated" not in p and "a1c" not in p:
        obj = labs.get("hemoglobin", {})
        return obj.get("value"), f"{obj.get('value')} {obj.get('unit', '')}".strip()
    if "pd-1" in p or "pd1" in p:
        val = hist.get("prior_anti_pd1_immunotherapy")
        return val, "Present" if val else "Absent"
    if "pd-l1" in p or "pdl1" in p:
        val = hist.get("prior_pdl1_immunotherapy")
        return val, "Present" if val else "Absent"
    if "chemotherapy" in p:
        days = hist.get("days_since_last_systemic_chemotherapy")
        if days is None:
            return None, "No prior chemotherapy"
        return days, f"{days} days ago"
    if "cns" in p or "brain" in p:
        val = hist.get("active_cns_metastases")
        return val, "Present" if val else "Absent"
    return None, "Not in EHR summary"


def _compare_numeric(actual: float, operator: str, target_raw: str) -> Optional[bool]:
    cleaned = target_raw.replace(",", "").strip()
    range_match = re.match(r"^(\d+(?:\.\d+)?)\s*[-–to]+\s*(\d+(?:\.\d+)?)$", cleaned)
    if operator == "range" and range_match:
        lo, hi = float(range_match.group(1)), float(range_match.group(2))
        return lo <= actual <= hi
    num_match = re.search(r"-?\d+(?:\.\d+)?", cleaned)
    if not num_match:
        return None
    target = float(num_match.group(0))
    if operator in {">=", "gte"}:
        return actual >= target
    if operator in {"<=", "lte", "within"}:
        return actual <= target
    if operator in {">", "gt"}:
        return actual > target
    if operator in {"<", "lt"}:
        return actual < target
    if operator in {"==", "="}:
        return actual == target
    if operator == "!=":
        return actual != target
    return None


def evaluate_patient_against_rules(
    patient: dict[str, Any], verified_criteria: list[ExtractedCriterion]
) -> dict[str, Any]:
    """Evaluate a patient EHR profile against verified eligibility criteria."""
    if not verified_criteria:
        return {
            "status": "NO VERIFIED CRITERIA",
            "checks": [],
        }

    checks: list[dict[str, Any]] = []
    any_failed = False

    for rule in verified_criteria:
        actual_val, display_val = _extract_patient_field(patient, rule.parameter)
        passed: Optional[bool] = None

        # Special washout rule when patient has no prior chemotherapy
        if "chemotherapy" in rule.parameter.lower() and actual_val is None:
            passed = True if rule.negation_flag else False
        elif isinstance(actual_val, bool):
            condition_met = actual_val if rule.value.lower() in {"present", "true", "yes"} else (not actual_val)
            passed = (not condition_met) if rule.negation_flag else condition_met
        elif isinstance(actual_val, (int, float)):
            cond = _compare_numeric(float(actual_val), rule.operator.lower(), rule.value)
            if cond is not None:
                passed = (not cond) if rule.negation_flag else cond

        if passed is False:
            any_failed = True

        checks.append(
            {
                "parameter": rule.parameter,
                "rule_text": (
                    f"{'NOT ' if rule.negation_flag else ''}"
                    f"{rule.operator} {rule.value} {rule.unit or ''}".strip()
                ),
                "patient_value": display_val,
                "passed": passed,
            }
        )

    return {
        "status": "INELIGIBLE" if any_failed else "ELIGIBLE",
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
if "protocol_text" not in st.session_state:
    st.session_state["protocol_text"] = PRESET_PROTOCOLS["1. Standard Lab Criteria"]
if "p4_result" not in st.session_state:
    st.session_state["p4_result"] = None
if "comparison_result" not in st.session_state:
    st.session_state["comparison_result"] = None

with st.sidebar:
    st.markdown("### 🩺 TrialSync AI Controls")
    st.caption("Clinical Trial Eligibility Verification & Patient Matching")

    st.markdown("#### Preset Sample Protocols")
    for label, text in PRESET_PROTOCOLS.items():
        if st.button(label, width="stretch"):
            st.session_state["protocol_text"] = text
            st.session_state["p4_result"] = None

    st.divider()
    st.markdown("#### Anonymized Patient EHR Profile")
    selected_patient_name = st.selectbox(
        "Select Patient Profile",
        options=list(PATIENT_PROFILES.keys()),
        index=0,
    )
    selected_patient = PATIENT_PROFILES[selected_patient_name]
    with st.expander("View Patient EHR (JSON)", expanded=True):
        st.json(selected_patient)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="main-header">
        <h1>🩺 TrialSync AI — Clinical Eligibility Extraction & Verification</h1>
        <p>Dual-System Neuro-Symbolic Pipeline: Chain-of-Thought Extractor (System 1) + Deterministic & Entailment Auditor (System 2)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(
    [
        "Tab 1: Live System 1 → System 2 Pipeline",
        "Tab 2: Prompt Evolution (P1 Zero-Shot vs. P4 Dual-System)",
        "Tab 3: Benchmark Results & Report Metrics",
    ]
)

# ---------------------------------------------------------------------------
# Tab 1: Live System 1 -> System 2 Pipeline
# ---------------------------------------------------------------------------
with tab1:
    st.markdown("#### Clinical Trial Eligibility Text")
    clinical_input = st.text_area(
        "Enter or select a preset protocol clause:",
        key="protocol_text",
        height=115,
        label_visibility="collapsed",
    )

    run_btn = st.button("Run Verification Pipeline", type="primary")

    if run_btn:
        if not clinical_input.strip():
            st.warning("Please enter clinical trial text before running the pipeline.")
        else:
            with st.spinner("Running System 1 Extraction & System 2 Entailment Audit..."):
                try:
                    ext_llm = get_extractor_llm()
                    ver_llm = get_verifier_llm()
                    st.session_state["p4_result"] = run_p4(
                        clinical_input.strip(),
                        extractor_llm=ext_llm,
                        verifier_llm=ver_llm,
                    )
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Pipeline execution error: {exc}")

    p4_res: Optional[P4PipelineResult] = st.session_state.get("p4_result")
    if p4_res is not None:
        col_left, col_right = st.columns(2, gap="large")

        with col_left:
            st.markdown("### System 1: Information Extraction")
            st.caption("Chain-of-Thought reasoning, structured rules, and verbatim quotes")
            with st.expander("Chain-of-Thought Reasoning", expanded=True):
                st.write(p4_res.chain_of_thought)

            if not p4_res.extracted_criteria:
                st.info("System 1 extracted 0 candidate criteria (out-of-scope or incomplete text).")
            else:
                for idx, crit in enumerate(p4_res.extracted_criteria, start=1):
                    neg_label = "EXCLUSION (negation_flag=True)" if crit.negation_flag else "INCLUSION (negation_flag=False)"
                    st.markdown(
                        f"""
                        <div class="clinical-card">
                            <strong>Candidate #{idx}: {html.escape(crit.parameter)}</strong><br/>
                            <code>{html.escape(crit.operator)} {html.escape(crit.value)} {html.escape(crit.unit or '')}</code>
                            &nbsp;|&nbsp; <small>{neg_label}</small>
                            <div class="quote-box">"{html.escape(crit.verbatim_quote)}"</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        with col_right:
            st.markdown("### System 2: Deterministic & Entailment Audit")
            st.caption("Exact substring grounding check + Critic LLM logic entailment check")
            if not p4_res.audit_results:
                st.info("No candidate rules to audit — zero hallucinations emitted.")
            else:
                for idx, audit in enumerate(p4_res.audit_results, start=1):
                    overall_badge = (
                        '<span class="badge-verified">VERIFIED</span>'
                        if audit.verified
                        else '<span class="badge-rejected">REJECTED (Hallucination Caught)</span>'
                    )
                    sub_badge = (
                        '<span class="badge-verified">Substring Match: PASS</span>'
                        if audit.exact_quote_match
                        else '<span class="badge-rejected">Substring Match: FAIL</span>'
                    )
                    ent_ok = audit.entailment_audit.is_entailed and not audit.entailment_audit.logic_flipped
                    ent_badge = (
                        '<span class="badge-verified">Logic Entailment: PASS</span>'
                        if ent_ok
                        else '<span class="badge-rejected">Logic Entailment: FAIL</span>'
                    )
                    st.markdown(
                        f"""
                        <div class="clinical-card">
                            <strong>Audit #{idx}: {html.escape(audit.criterion.parameter)}</strong> &nbsp; {overall_badge}<br/>
                            <div style="margin: 0.4rem 0;">{sub_badge} &nbsp; {ent_badge}</div>
                            <small><strong>Critic Reason:</strong> {html.escape(audit.entailment_audit.reason)}</small>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        st.divider()
        bot_left, bot_right = st.columns([1.15, 1], gap="large")

        with bot_left:
            st.markdown("### 6th-Grade Plain-Language Patient Translation")
            st.caption("Generated strictly from System 2 verified criteria only")
            if p4_res.verified_criteria:
                st.markdown(p4_res.patient_checklist)
            else:
                st.warning("No verified criteria passed System 2 audit — patient checklist withheld to prevent hallucinations.")

        with bot_right:
            st.markdown("### Patient Eligibility Scorecard")
            st.caption(f"Matching against `{selected_patient['patient_id']}`")
            scorecard = evaluate_patient_against_rules(selected_patient, p4_res.verified_criteria)
            status = scorecard["status"]
            if status == "ELIGIBLE":
                st.markdown(
                    f'<div class="scorecard-eligible"><h3>✅ {status}</h3>'
                    f'<p>Patient meets all {len(scorecard["checks"])} verified eligibility criteria.</p></div>',
                    unsafe_allow_html=True,
                )
            elif status == "INELIGIBLE":
                st.markdown(
                    f'<div class="scorecard-ineligible"><h3>❌ {status}</h3>'
                    f'<p>Patient failed one or more verified eligibility criteria.</p></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="scorecard-neutral"><h3>⚠️ NO VERIFIED CRITERIA</h3>'
                    '<p>No verified rules available to evaluate patient eligibility.</p></div>',
                    unsafe_allow_html=True,
                )

            if scorecard["checks"]:
                rows = []
                for chk in scorecard["checks"]:
                    icon = "✅ Pass" if chk["passed"] is True else ("❌ Fail" if chk["passed"] is False else "⚪ Unknown")
                    rows.append(
                        {
                            "Parameter": chk["parameter"],
                            "Verified Rule": chk["rule_text"],
                            "Patient EHR": chk["patient_value"],
                            "Status": icon,
                        }
                    )
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Tab 2: Prompt Evolution (P1 Zero-Shot vs. P4 Dual-System)
# ---------------------------------------------------------------------------
with tab2:
    st.markdown("#### Side-by-Side Comparison: P1 Zero-Shot Baseline vs. P4 Dual-System")
    default_tricky = (
        "Patients must have had no prior anti-PD-1 immunotherapy, no systemic chemotherapy "
        "within 60 days, and serum creatinine <= 1.5 mg/dL."
    )
    evo_text = st.text_area(
        "Clinical text to compare P1 vs. P4:",
        value=default_tricky,
        height=100,
    )
    compare_btn = st.button("Compare P1 vs. P4", type="primary")

    if compare_btn:
        if not evo_text.strip():
            st.warning("Please enter clinical text to compare.")
        else:
            with st.spinner("Running P1 Zero-Shot and P4 Dual-System side-by-side..."):
                try:
                    ext_llm = get_extractor_llm()
                    ver_llm = get_verifier_llm()
                    p1_out = run_p1(evo_text.strip(), extractor_llm=ext_llm)
                    p4_out = run_p4(
                        evo_text.strip(),
                        extractor_llm=ext_llm,
                        verifier_llm=ver_llm,
                    )
                    st.session_state["comparison_result"] = (p1_out, p4_out)
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Comparison error: {exc}")

    comp = st.session_state.get("comparison_result")
    if comp is not None:
        p1_out, p4_out = comp
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown("### P1: Zero-Shot Baseline")
            st.markdown('<span class="badge-warn">Unstructured Prose — No Quote Grounding or Audit</span>', unsafe_allow_html=True)
            st.markdown(p1_out["raw_output"])
        with c2:
            st.markdown("### P4: Dual-System (CoT + System 2 Verifier)")
            st.markdown(
                f'<span class="badge-verified">Verified: {len(p4_out.verified_criteria)}</span> &nbsp; '
                f'<span class="badge-rejected">Rejected: {len(p4_out.rejected_criteria)}</span>',
                unsafe_allow_html=True,
            )
            st.json([c.model_dump() for c in p4_out.verified_criteria])
            if p4_out.rejected_criteria:
                st.markdown("**Rejected by System 2:**")
                for rej in p4_out.rejected_criteria:
                    st.error(f"{rej.criterion.parameter}: {rej.entailment_audit.reason}")


# ---------------------------------------------------------------------------
# Tab 3: Benchmark Results & Report Metrics
# ---------------------------------------------------------------------------
with tab3:
    st.markdown("#### 30-Case IEEE Evaluation Benchmark Results (P1–P4)")
    if RESULTS_CSV_PATH.exists():
        df = pd.read_csv(RESULTS_CSV_PATH)
        p4_row = df[df["Version"] == "P4"].iloc[0] if "P4" in df["Version"].values else None
        if p4_row is not None:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("P4 Accuracy", f"{p4_row['Accuracy (%)']:.2f}%")
            m2.metric("P4 Hallucination Rate", f"{p4_row['Hallucination Rate (%)']:.2f}%")
            m3.metric("P4 Format Compliance", f"{p4_row['Format Compliance (%)']:.1f}%")
            m4.metric("P4 Avg Latency", f"{p4_row['Average Latency (s)']:.2f}s")

        st.dataframe(df, width="stretch", hide_index=True)
    else:
        st.warning("`results_table.csv` not found. Run `evaluate.py` first.")

    st.markdown("#### Performance Comparison Chart (`fig3_performance.png`)")
    if CHART_PNG_PATH.exists():
        st.image(str(CHART_PNG_PATH), width="stretch")
    else:
        st.warning("`fig3_performance.png` not found. Run `evaluate.py` first.")
