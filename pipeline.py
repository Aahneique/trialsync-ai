"""TrialSync AI extraction, verification, and patient translation pipeline."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Optional

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from prompts import (
    P1_PROMPT,
    P2_PROMPT,
    P3_PROMPT,
    P4_EXTRACTOR_PROMPT,
    P4_VERIFIER_PROMPT,
    PATIENT_TRANSLATOR_PROMPT,
)

load_dotenv()

EXTRACTOR_MODEL = "qwen/qwen3.8-27b"
VERIFIER_MODEL = "openai/gpt-oss-120b"


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------
class ExtractedCriterion(BaseModel):
    """Atomic clinical trial eligibility criterion extracted from source text."""

    parameter: str = Field(
        description="Clinical attribute, lab test, diagnosis, or prior treatment."
    )
    operator: str = Field(
        description="Comparison or logical operator (e.g., '>=', '<=', '>', '<', '==', '!=', 'range', 'present', 'absent')."
    )
    value: str = Field(description="Exact threshold, range, or state from the text.")
    unit: Optional[str] = Field(
        default=None,
        description="Measurement unit if stated in the text; otherwise null.",
    )
    negation_flag: bool = Field(
        description="True if the rule requires the absence/exclusion/prohibition of the parameter."
    )
    verbatim_quote: str = Field(
        description="Exact, word-for-word contiguous substring from the input text supporting this rule."
    )


class ExtractionResult(BaseModel):
    """System 1 Chain-of-Thought extraction output."""

    chain_of_thought: str = Field(
        description="Step-by-step reasoning analyzing clauses, negations, exceptions, and numeric thresholds."
    )
    criteria: list[ExtractedCriterion] = Field(default_factory=list)


class EntailmentAuditResult(BaseModel):
    """System 2 Critic LLM entailment audit output."""

    is_entailed: bool = Field(
        description="True only if the verbatim quote and context strictly entail the extracted rule."
    )
    logic_flipped: bool = Field(
        description="True if negation, exception handling, or comparison direction was inverted."
    )
    reason: str = Field(
        description="Concise justification explaining why the rule passed or failed entailment."
    )


class VerifiedCriterion(BaseModel):
    """Combined System 2 verification outcome for a single extracted criterion."""

    criterion: ExtractedCriterion
    exact_quote_match: bool
    entailment_audit: EntailmentAuditResult
    verified: bool


class P4PipelineResult(BaseModel):
    """End-to-end output for P4 (Dual-System CoT + System 2 Verifier + Patient Translator)."""

    clinical_text: str
    chain_of_thought: str
    extracted_criteria: list[ExtractedCriterion]
    audit_results: list[VerifiedCriterion]
    verified_criteria: list[ExtractedCriterion]
    rejected_criteria: list[VerifiedCriterion]
    patient_checklist: str


# ---------------------------------------------------------------------------
# LLM Initialization & Helpers
# ---------------------------------------------------------------------------
def get_groq_api_key() -> str:
    """Load and validate GROQ_API_KEY from environment / .env."""
    load_dotenv()
    api_key = (os.getenv("GROQ_API_KEY") or os.getenv("GROK_API_KEY") or "").strip()
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Please add GROQ_API_KEY to your .env file."
        )
    return api_key


def get_extractor_llm(api_key: Optional[str] = None) -> ChatGroq:
    """Return fast extraction model (qwen/qwen3.8-27b, temperature=0)."""
    resolved_key = api_key or get_groq_api_key()
    return ChatGroq(
        model=EXTRACTOR_MODEL,
        temperature=0,
        groq_api_key=resolved_key,
        request_timeout=45.0,
        max_retries=1,
    )


def get_verifier_llm(api_key: Optional[str] = None) -> ChatGroq:
    """Return strict verification model (openai/gpt-oss-120b, temperature=0)."""
    resolved_key = api_key or get_groq_api_key()
    return ChatGroq(
        model=VERIFIER_MODEL,
        temperature=0,
        groq_api_key=resolved_key,
        request_timeout=45.0,
        max_retries=1,
    )


def _message_to_text(content: Any) -> str:
    """Normalize LangChain AIMessage content into a plain string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts)
    return str(content)


def _parse_json_response(raw_text: str) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Strip optional <think> blocks / markdown code fences and parse JSON cleanly."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw_text, flags=re.IGNORECASE).strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, list):
            parsed = {"criteria": parsed}
        elif not isinstance(parsed, dict):
            return None, f"Expected JSON object or list, got {type(parsed).__name__}"
        return parsed, None
    except json.JSONDecodeError as exc:
        return None, str(exc)


# ---------------------------------------------------------------------------
# Benchmark Prompt Pipelines (P1 - P4)
# ---------------------------------------------------------------------------
def run_p1(
    clinical_text: str,
    extractor_llm: Optional[ChatGroq] = None,
) -> dict[str, Any]:
    """P1: Zero-Shot Baseline extraction."""
    llm = extractor_llm or get_extractor_llm()
    chain = P1_PROMPT | llm
    response = chain.invoke({"clinical_text": clinical_text})
    raw_output = _message_to_text(response.content)
    return {
        "version": "P1",
        "model": EXTRACTOR_MODEL,
        "raw_output": raw_output,
    }


def run_p2(
    clinical_text: str,
    extractor_llm: Optional[ChatGroq] = None,
) -> dict[str, Any]:
    """P2: Role + Constraints JSON extraction."""
    llm = extractor_llm or get_extractor_llm()
    chain = P2_PROMPT | llm
    response = chain.invoke({"clinical_text": clinical_text})
    raw_output = _message_to_text(response.content)
    parsed, parse_error = _parse_json_response(raw_output)
    return {
        "version": "P2",
        "model": EXTRACTOR_MODEL,
        "raw_output": raw_output,
        "parsed": parsed,
        "parse_error": parse_error,
    }


def run_p3(
    clinical_text: str,
    extractor_llm: Optional[ChatGroq] = None,
) -> dict[str, Any]:
    """P3: Few-Shot (k=3) JSON extraction requiring verbatim_quote."""
    llm = extractor_llm or get_extractor_llm()
    chain = P3_PROMPT | llm
    response = chain.invoke({"clinical_text": clinical_text})
    raw_output = _message_to_text(response.content)
    parsed, parse_error = _parse_json_response(raw_output)
    return {
        "version": "P3",
        "model": EXTRACTOR_MODEL,
        "raw_output": raw_output,
        "parsed": parsed,
        "parse_error": parse_error,
    }


# ---------------------------------------------------------------------------
# P4 System 2 Verifier + Patient Translator
# ---------------------------------------------------------------------------
def verify_verbatim_quote(verbatim_quote: str, clinical_text: str) -> bool:
    """Check (a): Deterministic Python check for exact word-for-word substring match."""
    if not verbatim_quote or not verbatim_quote.strip():
        return False
    return verbatim_quote in clinical_text


def audit_criterion_entailment(
    clinical_text: str,
    criterion: ExtractedCriterion,
    verifier_llm: Optional[ChatGroq] = None,
) -> EntailmentAuditResult:
    """Check (b): Critic LLM entailment audit checking operator, value, and negation."""
    llm = verifier_llm or get_verifier_llm()
    structured_verifier = llm.with_structured_output(
        EntailmentAuditResult, method="json_schema", strict=True
    )
    chain = P4_VERIFIER_PROMPT | structured_verifier

    criterion_payload = criterion.model_dump(
        include={"parameter", "operator", "value", "unit", "negation_flag"}
    )
    return chain.invoke(
        {
            "clinical_text": clinical_text,
            "verbatim_quote": criterion.verbatim_quote,
            "criterion_json": json.dumps(criterion_payload, indent=2),
        }
    )


def verify_criteria(
    clinical_text: str,
    criteria: list[ExtractedCriterion],
    verifier_llm: Optional[ChatGroq] = None,
) -> list[VerifiedCriterion]:
    """Run both System 2 checks (exact quote + Critic LLM entailment) on every rule."""
    llm = verifier_llm or get_verifier_llm()
    results: list[VerifiedCriterion] = []
    for criterion in criteria:
        exact_match = verify_verbatim_quote(criterion.verbatim_quote, clinical_text)
        audit = audit_criterion_entailment(clinical_text, criterion, verifier_llm=llm)
        is_verified = exact_match and audit.is_entailed and not audit.logic_flipped
        results.append(
            VerifiedCriterion(
                criterion=criterion,
                exact_quote_match=exact_match,
                entailment_audit=audit,
                verified=is_verified,
            )
        )
    return results


def translate_to_patient_checklist(
    verified_criteria: list[ExtractedCriterion],
    llm: Optional[ChatGroq] = None,
) -> str:
    """Translate ONLY verified criteria into a 6th-grade reading level checklist."""
    if not verified_criteria:
        return "- [ ] No verified eligibility criteria are available to display."

    translator_llm = llm or get_extractor_llm()
    chain = PATIENT_TRANSLATOR_PROMPT | translator_llm
    payload = [
        c.model_dump(include={"parameter", "operator", "value", "unit", "negation_flag"})
        for c in verified_criteria
    ]
    response = chain.invoke({"verified_criteria_json": json.dumps(payload, indent=2)})
    return _message_to_text(response.content).strip()


def run_p4(
    clinical_text: str,
    extractor_llm: Optional[ChatGroq] = None,
    verifier_llm: Optional[ChatGroq] = None,
    include_patient_translation: bool = True,
) -> P4PipelineResult:
    """P4: Dual-System CoT Extractor (System 1) + Dual-Check Verifier (System 2) + Patient Translator."""
    fast_llm = extractor_llm or get_extractor_llm()
    strict_llm = verifier_llm or get_verifier_llm()

    # System 1: Chain-of-Thought + Structured Pydantic Extraction
    strict_models = {"openai/gpt-oss-20b", "openai/gpt-oss-120b"}
    if getattr(fast_llm, "model_name", "") in strict_models:
        structured_extractor = fast_llm.with_structured_output(
            ExtractionResult, method="json_schema", strict=True
        )
        extraction: ExtractionResult = structured_extractor.invoke(
            P4_EXTRACTOR_PROMPT.format_messages(clinical_text=clinical_text)
        )
    else:
        try:
            structured_extractor = fast_llm.with_structured_output(
                ExtractionResult, method="json_schema"
            )
            extraction_chain = P4_EXTRACTOR_PROMPT | structured_extractor
            extraction = extraction_chain.invoke({"clinical_text": clinical_text})
        except Exception as exc:  # noqa: BLE001
            # Fallback to JSON mode for models without native json_schema support
            err_low = str(exc).lower()
            if "rate limit" in err_low or "429" in err_low or "timeout" in err_low:
                raise
            json_llm = fast_llm.bind(response_format={"type": "json_object"})
            messages = P4_EXTRACTOR_PROMPT.format_messages(clinical_text=clinical_text)
            messages[-1].content += (
                "\n\nReturn ONLY a JSON object with keys `chain_of_thought` (string) "
                "and `criteria` (list of objects with `parameter`, `operator`, `value`, "
                "`unit`, `negation_flag`, `verbatim_quote`)."
            )
            resp = json_llm.invoke(messages)
            parsed, parse_err = _parse_json_response(_message_to_text(resp.content))
            if parsed is None:
                raise ValueError(f"JSON mode fallback failed: {parse_err}") from exc
            extraction = ExtractionResult.model_validate(parsed)

    # System 2: Dual Verification Audit
    audit_results = verify_criteria(
        clinical_text=clinical_text,
        criteria=extraction.criteria,
        verifier_llm=strict_llm,
    )
    verified = [item.criterion for item in audit_results if item.verified]
    rejected = [item for item in audit_results if not item.verified]

    # Patient Translator: Uses ONLY verified criteria
    patient_checklist = (
        translate_to_patient_checklist(verified, llm=fast_llm)
        if include_patient_translation
        else ""
    )

    return P4PipelineResult(
        clinical_text=clinical_text,
        chain_of_thought=extraction.chain_of_thought,
        extracted_criteria=extraction.criteria,
        audit_results=audit_results,
        verified_criteria=verified,
        rejected_criteria=rejected,
        patient_checklist=patient_checklist,
    )


def run_benchmark_version(
    version: str,
    clinical_text: str,
    extractor_llm: Optional[ChatGroq] = None,
    verifier_llm: Optional[ChatGroq] = None,
) -> Any:
    """Dispatch extraction by benchmark prompt version ('P1', 'P2', 'P3', 'P4')."""
    normalized = version.strip().upper()
    if normalized == "P1":
        return run_p1(clinical_text, extractor_llm=extractor_llm)
    if normalized == "P2":
        return run_p2(clinical_text, extractor_llm=extractor_llm)
    if normalized == "P3":
        return run_p3(clinical_text, extractor_llm=extractor_llm)
    if normalized == "P4":
        return run_p4(
            clinical_text,
            extractor_llm=extractor_llm,
            verifier_llm=verifier_llm,
        )
    raise ValueError(f"Unsupported prompt version '{version}'. Expected P1, P2, P3, or P4.")


# ---------------------------------------------------------------------------
# Quick Smoke Test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sample_sentence = (
        "Adults aged >= 18 years with no prior anti-PD-1 immunotherapy and serum "
        "creatinine <= 1.5 mg/dL (unless calculated creatinine clearance >= 60 mL/min) "
        "are eligible, provided they do not have active CNS metastases."
    )

    print("=== TrialSync AI Smoke Test ===")
    print(f"Input:\n{sample_sentence}\n")

    ext_llm = get_extractor_llm()
    ver_llm = get_verifier_llm()

    for ver in ("P1", "P2", "P3"):
        print(f"--- {ver} ---")
        out = run_benchmark_version(ver, sample_sentence, extractor_llm=ext_llm)
        if ver == "P1":
            print(out["raw_output"])
        else:
            print(json.dumps(out.get("parsed") or out["raw_output"], indent=2))
        print()

    print("--- P4 (System 1 CoT + System 2 Verifier + Patient Translator) ---")
    p4_result = run_p4(sample_sentence, extractor_llm=ext_llm, verifier_llm=ver_llm)
    print("Chain of Thought:\n", p4_result.chain_of_thought, "\n")
    print("Audit Results:")
    for idx, item in enumerate(p4_result.audit_results, start=1):
        status = "VERIFIED" if item.verified else "REJECTED"
        print(
            f"  [{idx}] {status} | exact_quote={item.exact_quote_match} | "
            f"entailed={item.entailment_audit.is_entailed} | "
            f"logic_flipped={item.entailment_audit.logic_flipped}"
        )
        print(f"      Rule: {item.criterion.model_dump()}")
        print(f"      Audit Reason: {item.entailment_audit.reason}")
    print("\nVerified Patient Checklist (6th-grade level):")
    print(p4_result.patient_checklist)
