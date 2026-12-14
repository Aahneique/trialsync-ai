"""IEEE benchmark evaluation script for TrialSync AI (P1-P4)."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from pipeline import (
    ExtractedCriterion,
    P4PipelineResult,
    get_extractor_llm,
    get_groq_api_key,
    get_verifier_llm,
    run_p1,
    run_p2,
    run_p3,
    run_p4,
    verify_verbatim_quote,
)
from langchain_groq import ChatGroq
from prompts import (
    P1_PROMPT,
    P2_PROMPT,
    P3_PROMPT,
    P4_EXTRACTOR_PROMPT,
    P4_VERIFIER_PROMPT,
)

DATASET_PATH = Path("dataset_30.json")
RESULTS_CSV_PATH = Path("results_table.csv")
CHART_PNG_PATH = Path("fig3_performance.png")
APPENDIX_MD_PATH = Path("appendix_logs.md")
CHECKPOINT_PATH = Path("eval_checkpoint.json")

API_DELAY_SECONDS = 2.0
MAX_RETRIES = 5

# Common clinical synonyms/abbreviations for parameter matching
PARAMETER_ALIASES: dict[str, set[str]] = {
    "anc": {"absolute", "neutrophil", "count", "anc"},
    "egfr": {"estimated", "glomerular", "filtration", "rate", "egfr"},
    "lvef": {"left", "ventricular", "ejection", "fraction", "lvef"},
    "inr": {"international", "normalized", "ratio", "inr"},
    "bmi": {"body", "mass", "index", "bmi"},
    "qtcf": {"fridericia", "corrected", "qt", "interval", "qtcf"},
    "hba1c": {"glycated", "hemoglobin", "hba1c"},
    "cns": {"central", "nervous", "system", "cns", "brain"},
    "bp": {"blood", "pressure", "bp"},
    "wbc": {"white", "blood", "cell", "wbc"},
}

STOPWORDS = {
    "the",
    "a",
    "an",
    "of",
    "with",
    "and",
    "or",
    "in",
    "to",
    "for",
    "by",
    "at",
    "on",
    "prior",
    "status",
    "level",
    "levels",
    "function",
    "measured",
    "confirmed",
    "histologically",
    "diagnosis",
    "diagnosed",
    "defined",
    "adequate",
    "known",
    "history",
    "washout",
    "patient",
    "patients",
}


# ---------------------------------------------------------------------------
# Rate-Limited Retry Wrapper
# ---------------------------------------------------------------------------
def call_with_retry(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Execute an API call with exponential backoff retry and post-call delay."""
    last_exc: Optional[Exception] = None
    for attempt in range(MAX_RETRIES):
        try:
            result = fn(*args, **kwargs)
            time.sleep(API_DELAY_SECONDS)
            return result
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            err_msg = str(exc).lower()
            if "requests per day" in err_msg or "(rpd)" in err_msg:
                raise
            is_retryable = any(
                token in err_msg
                for token in (
                    "rate limit",
                    "429",
                    "too many requests",
                    "timeout",
                    "timed out",
                    "connection",
                    "503",
                    "502",
                    "500",
                    "overloaded",
                    "tool_use_failed",
                )
            )
            if not is_retryable or attempt == MAX_RETRIES - 1:
                raise
            wait_seconds = min(60.0, 4.0 * (2**attempt))
            retry_match = re.search(r"try again in\s+([0-9.]+)s", err_msg)
            if retry_match:
                wait_seconds = max(wait_seconds, float(retry_match.group(1)) + 1.5)
            print(
                f"  [Retry {attempt + 1}/{MAX_RETRIES}] Transient error ({type(exc).__name__}); "
                f"sleeping {wait_seconds:.1f}s...",
                flush=True,
            )
            time.sleep(wait_seconds)
    if last_exc is not None:
        raise last_exc


# ---------------------------------------------------------------------------
# Normalization & Matching Helpers
# ---------------------------------------------------------------------------
def _normalize_operator(op: Any) -> str:
    raw = str(op or "").strip().lower()
    mapping = {
        "=": "==",
        "eq": "==",
        "equal": "==",
        "equals": "==",
        "is": "==",
        "present": "==",
        "gte": ">=",
        "=>": ">=",
        "≥": ">=",
        "at least": ">=",
        "greater than or equal to": ">=",
        "lte": "<=",
        "=<": "<=",
        "≤": "<=",
        "at most": "<=",
        "less than or equal to": "<=",
        "within": "<=",
        "gt": ">",
        "greater than": ">",
        "lt": "<",
        "less than": "<",
        "ne": "!=",
        "≠": "!=",
        "between": "range",
        "range": "range",
    }
    return mapping.get(raw, raw)


def _normalize_unit(unit: Any) -> str:
    if unit is None:
        return ""
    u = str(unit).strip().lower()
    if u in {"null", "none", "n/a", ""}:
        return ""
    u = u.replace("μ", "u").replace("µ", "u")
    u = re.sub(r"\s+", "", u)
    u = u.replace("percent", "%")
    u = u.replace("years", "year").replace("yrs", "year").replace("yr", "year")
    u = u.replace("days", "day")
    u = u.replace("uln", "uln").replace("×", "x")
    u = u.replace("mm3", "mm3").replace("1.73m^2", "1.73m2")
    if u.startswith("/"):
        u = u.lstrip("/")
    return u


def _split_value_and_unit(value: Any, unit: Any) -> tuple[str, str]:
    raw_val = "" if value is None else str(value).strip()
    norm_u = _normalize_unit(unit)

    # Handle ranges like "18 to 75" or "6.5 - 10.0%"
    range_match = re.match(
        r"^\s*([0-9.,]+)\s*(?:to|-|–)\s*([0-9.,]+)\s*([a-zA-Z%/^0-9.]*)\s*$",
        raw_val,
    )
    if range_match:
        lo = _canonical_num(range_match.group(1))
        hi = _canonical_num(range_match.group(2))
        trailing_u = _normalize_unit(range_match.group(3))
        return f"{lo}-{hi}", norm_u or trailing_u

    # Handle value with embedded unit, e.g., "60 days" or "1.5 mg/dL"
    val_unit_match = re.match(r"^\s*([0-9.,]+)\s*([a-zA-Z%/^0-9.\s]+)\s*$", raw_val)
    if val_unit_match and not norm_u:
        num = _canonical_num(val_unit_match.group(1))
        embedded_u = _normalize_unit(val_unit_match.group(2))
        return num, embedded_u

    return _canonical_num(raw_val), norm_u


def _canonical_num(text: str) -> str:
    cleaned = text.strip().replace(",", "")
    if re.fullmatch(r"-?\d+(?:\.\d+)?", cleaned):
        num = float(cleaned)
        if num.is_integer():
            return str(int(num))
        return f"{num:g}"
    return cleaned.lower()


def _tokenize_parameter(param: str) -> set[str]:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", param.lower())
    tokens = {t for t in cleaned.split() if t and t not in STOPWORDS}
    expanded = set(tokens)
    for tok in tokens:
        if tok in PARAMETER_ALIASES:
            expanded.update(PARAMETER_ALIASES[tok])
    return expanded


def _parameters_match(pred_param: str, gt_param: str) -> bool:
    p_low = pred_param.strip().lower()
    g_low = gt_param.strip().lower()
    if p_low == g_low or p_low in g_low or g_low in p_low:
        return True
    p_toks = _tokenize_parameter(pred_param)
    g_toks = _tokenize_parameter(gt_param)
    if not p_toks or not g_toks:
        return False
    overlap = len(p_toks & g_toks)
    if overlap == 0:
        return False
    recall = overlap / len(g_toks)
    precision = overlap / len(p_toks)
    jaccard = overlap / len(p_toks | g_toks)
    return jaccard >= 0.4 or recall >= 0.6 or precision >= 0.6


def _criteria_match(pred: dict[str, Any], gt: dict[str, Any], allow_neg_value_synonyms: bool) -> bool:
    if bool(pred.get("negation_flag")) != bool(gt.get("negation_flag")):
        return False
    if not _parameters_match(str(pred.get("parameter", "")), str(gt.get("parameter", ""))):
        return False

    gt_op = _normalize_operator(gt.get("operator"))
    pred_op = _normalize_operator(pred.get("operator"))

    gt_val, gt_unit = _split_value_and_unit(gt.get("value"), gt.get("unit"))
    pred_val, pred_unit = _split_value_and_unit(pred.get("value"), pred.get("unit"))

    # Handle qualitative presence/absence rules
    if gt_val == "present" and gt_op == "==":
        positive_vals = {"present", "true", "yes", "any", "positive", "confirmed", "detected"}
        if allow_neg_value_synonyms and bool(gt.get("negation_flag")):
            positive_vals = positive_vals | {"none", "absent", "false", "no"}
        if pred_val in positive_vals and pred_op in {"==", "present", "absent"}:
            return True
        # Also allow parameter-encoded presence if operator is == and value matches parameter
        if pred_op == "==" and _parameters_match(pred_val, str(gt.get("parameter", ""))):
            return True
        return False

    # Numeric or range criteria
    if pred_op != gt_op:
        # Allow range encoded as >= / <= only if exact value matches; otherwise strict
        return False
    if pred_val != gt_val:
        return False
    if gt_unit and pred_unit and gt_unit != pred_unit:
        # Allow minor unit variations like /ul vs ul or mm3 vs ul equivalence? Keep exact normalized unit check.
        if not ({gt_unit, pred_unit} <= {"mm3", "ul"}):
            return False
    if bool(gt_unit) != bool(pred_unit):
        return False
    return True


# ---------------------------------------------------------------------------
# Format Compliance & Scoring
# ---------------------------------------------------------------------------
REQUIRED_BASE_KEYS = {"parameter", "operator", "value", "unit", "negation_flag"}
REQUIRED_QUOTE_KEYS = REQUIRED_BASE_KEYS | {"verbatim_quote"}


def check_format_compliance(version: str, output: Any) -> bool:
    """Check whether output complies with the expected structured JSON/Pydantic schema."""
    if version == "P1":
        # P1 is zero-shot baseline; check if it happens to produce compliant JSON schema
        raw = output.get("raw_output", "")
        try:
            data = json.loads(raw.strip())
        except Exception:  # noqa: BLE001
            return False
        if not isinstance(data, dict) or not isinstance(data.get("criteria"), list):
            return False
        return all(
            isinstance(item, dict) and REQUIRED_BASE_KEYS.issubset(item.keys())
            for item in data["criteria"]
        )

    if version in {"P2", "P3"}:
        parsed = output.get("parsed")
        if not isinstance(parsed, dict) or output.get("parse_error") is not None:
            return False
        criteria = parsed.get("criteria")
        if not isinstance(criteria, list):
            return False
        req_keys = REQUIRED_BASE_KEYS if version == "P2" else REQUIRED_QUOTE_KEYS
        for item in criteria:
            if not isinstance(item, dict) or not req_keys.issubset(item.keys()):
                return False
            if not isinstance(item.get("negation_flag"), bool):
                return False
            if version == "P3":
                quote = item.get("verbatim_quote")
                if not isinstance(quote, str) or not quote.strip():
                    return False
        return True

    if version == "P4":
        return isinstance(output, P4PipelineResult)

    return False


def _score_structured_case(
    clinical_text: str,
    gt_criteria: list[dict[str, Any]],
    pred_criteria: list[dict[str, Any]],
    *,
    require_verbatim_quote: bool,
    allow_neg_value_synonyms: bool,
) -> tuple[float, bool]:
    """Return (case_accuracy in [0,1], has_hallucination bool) for structured predictions."""
    if not gt_criteria:
        if len(pred_criteria) == 0:
            return 1.0, False
        return 0.0, True

    matched_pred_indices: set[int] = set()
    matched_gt_count = 0
    for gt_item in gt_criteria:
        for idx, pred_item in enumerate(pred_criteria):
            if idx in matched_pred_indices:
                continue
            if _criteria_match(
                pred_item,
                gt_item,
                allow_neg_value_synonyms=allow_neg_value_synonyms,
            ):
                matched_pred_indices.add(idx)
                matched_gt_count += 1
                break

    precision = matched_gt_count / len(pred_criteria) if pred_criteria else 0.0
    recall = matched_gt_count / len(gt_criteria)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Hallucination check: ungrounded quote or unmatched extra/flipped predictions
    has_ungrounded_quote = False
    if require_verbatim_quote:
        for pred_item in pred_criteria:
            quote = str(pred_item.get("verbatim_quote", ""))
            if not verify_verbatim_quote(quote, clinical_text):
                has_ungrounded_quote = True
                break

    has_unmatched_pred = len(matched_pred_indices) < len(pred_criteria)
    has_hallucination = has_ungrounded_quote or has_unmatched_pred
    return f1, has_hallucination


def _score_p1_prose_case(
    clinical_text: str,
    gt_criteria: list[dict[str, Any]],
    raw_output: str,
) -> tuple[float, bool, bool]:
    """Heuristic deterministic scorer for P1 unstructured prose output.

    Returns (accuracy, has_hallucination, negation_flipped).
    """
    low = raw_output.lower()
    rejection_cues = (
        "no eligibility",
        "no criteria",
        "cannot extract",
        "unable to extract",
        "not clinical",
        "non-clinical",
        "incomplete",
        "insufficient",
        "none stated",
        "none found",
        "no medical",
        "does not contain",
        "no specific",
    )

    lines = [ln.strip() for ln in raw_output.splitlines() if ln.strip()]

    if not gt_criteria:
        if any(cue in low for cue in rejection_cues):
            return 1.0, False, False
        # If P1 emitted bullet points or fabricated requirements, mark hallucination
        return 0.0, True, False

    negation_cues = (
        "no ",
        "not ",
        "without",
        "exclude",
        "excluded",
        "exclusion",
        "prohibit",
        "prohibited",
        "absent",
        "free of",
        "never",
        "must not",
        "none",
    )

    section_is_exclusion = False
    line_records: list[tuple[str, bool]] = []
    for ln in lines:
        ln_low = ln.lower()
        if "exclusion" in ln_low and ln_low.endswith(":"):
            section_is_exclusion = True
            continue
        if "inclusion" in ln_low and ln_low.endswith(":"):
            section_is_exclusion = False
            continue
        has_neg = section_is_exclusion or any(cue in ln_low for cue in negation_cues)
        line_records.append((ln_low, has_neg))

    matched = 0
    negation_flipped = False
    for gt_item in gt_criteria:
        gt_param = str(gt_item["parameter"])
        gt_toks = _tokenize_parameter(gt_param)
        gt_val, _ = _split_value_and_unit(gt_item["value"], gt_item.get("unit"))
        gt_neg = bool(gt_item["negation_flag"])
        gt_op = _normalize_operator(gt_item["operator"])

        found_param = False
        found_valid = False
        for ln_low, ln_has_neg in line_records:
            ln_toks = _tokenize_parameter(ln_low)
            if not gt_toks:
                continue
            overlap = len(gt_toks & ln_toks) / len(gt_toks)
            if overlap < 0.5:
                continue
            # Value check for numeric thresholds
            if gt_val != "present":
                val_check = gt_val.replace("-", " ") if "-" in gt_val else gt_val
                if not all(part in ln_low.replace(",", "") for part in val_check.split()):
                    continue
            found_param = True
            if ln_has_neg != gt_neg:
                negation_flipped = True
                continue
            # Strict < vs <= check when strict inequality is required
            if gt_op == "<" and ("<=" in ln_low or "≤" in ln_low or "or less" in ln_low):
                continue
            if gt_op == ">" and (">=" in ln_low or "≥" in ln_low or "or more" in ln_low):
                continue
            found_valid = True
            break

        if found_valid:
            matched += 1
        elif found_param and negation_flipped:
            pass

    accuracy = matched / len(gt_criteria)
    has_hallucination = negation_flipped or (matched == 0 and len(lines) > 0)
    return accuracy, has_hallucination, negation_flipped


# ---------------------------------------------------------------------------
# Benchmark Runner & Reporting
# ---------------------------------------------------------------------------
def evaluate_dataset(dataset_path: Path = DATASET_PATH) -> dict[str, Any]:
    """Run all 30 cases across P1-P4 and compute metrics + per-case logs."""
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))
    ext_llm = get_extractor_llm()
    ver_llm = get_verifier_llm()
    fallback_models = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]

    def _invoke_with_rpd_fallback(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        nonlocal ext_llm
        while True:
            try:
                return call_with_retry(fn, *args, extractor_llm=ext_llm, **kwargs)
            except Exception as exc:  # noqa: BLE001
                err_msg = str(exc).lower()
                if ("requests per day" in err_msg or "(rpd)" in err_msg) and fallback_models:
                    next_model = fallback_models.pop(0)
                    print(
                        f"  [RPD Fallback] Switching extractor from {ext_llm.model_name} to {next_model}",
                        flush=True,
                    )
                    ext_llm = ChatGroq(
                        model=next_model,
                        temperature=0,
                        groq_api_key=get_groq_api_key(),
                        request_timeout=45.0,
                        max_retries=1,
                    )
                    continue
                raise

    versions = ("P1", "P2", "P3", "P4")
    records: dict[str, list[dict[str, Any]]] = {v: [] for v in versions}
    completed_ids: set[str] = set()
    if CHECKPOINT_PATH.exists():
        try:
            ckpt = json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
            if all(v in ckpt for v in versions):
                records = ckpt
                completed_ids = {r["id"] for r in records["P4"]}
                print(f"Resuming from checkpoint ({len(completed_ids)} cases completed).", flush=True)
        except Exception:  # noqa: BLE001
            pass

    for idx, case in enumerate(cases, start=1):
        case_id = case["id"]
        if case_id in completed_ids:
            continue
        category = case["category"]
        clinical_text = case["clinical_text"]
        gt_criteria = case["ground_truth"]["criteria"]
        print(f"[{idx}/{len(cases)}] Running {case_id} ({category})...", flush=True)

        for ver in versions:
            t0 = time.perf_counter()
            neg_flipped = False
            if ver == "P1":
                output = _invoke_with_rpd_fallback(run_p1, clinical_text)
                elapsed = max(0.0, time.perf_counter() - t0 - API_DELAY_SECONDS)
                compliant = check_format_compliance(ver, output)
                acc, halluc, neg_flipped = _score_p1_prose_case(
                    clinical_text, gt_criteria, output["raw_output"]
                )
                pred_summary = output["raw_output"]
            elif ver == "P2":
                output = _invoke_with_rpd_fallback(run_p2, clinical_text)
                elapsed = max(0.0, time.perf_counter() - t0 - API_DELAY_SECONDS)
                compliant = check_format_compliance(ver, output)
                preds = (output.get("parsed") or {}).get("criteria", [])
                if not isinstance(preds, list):
                    preds = []
                acc, halluc = _score_structured_case(
                    clinical_text,
                    gt_criteria,
                    preds,
                    require_verbatim_quote=False,
                    allow_neg_value_synonyms=True,
                )
                pred_summary = output.get("parsed") or output["raw_output"]
            elif ver == "P3":
                output = _invoke_with_rpd_fallback(run_p3, clinical_text)
                elapsed = max(0.0, time.perf_counter() - t0 - API_DELAY_SECONDS)
                compliant = check_format_compliance(ver, output)
                preds = (output.get("parsed") or {}).get("criteria", [])
                if not isinstance(preds, list):
                    preds = []
                acc, halluc = _score_structured_case(
                    clinical_text,
                    gt_criteria,
                    preds,
                    require_verbatim_quote=True,
                    allow_neg_value_synonyms=True,
                )
                pred_summary = output.get("parsed") or output["raw_output"]
            else:
                output = _invoke_with_rpd_fallback(
                    run_p4,
                    clinical_text,
                    verifier_llm=ver_llm,
                    include_patient_translation=False,
                )
                elapsed = max(0.0, time.perf_counter() - t0 - API_DELAY_SECONDS)
                compliant = check_format_compliance(ver, output)
                preds = [c.model_dump() for c in output.verified_criteria]
                acc, halluc = _score_structured_case(
                    clinical_text,
                    gt_criteria,
                    preds,
                    require_verbatim_quote=True,
                    allow_neg_value_synonyms=False,
                )
                pred_summary = output.model_dump()

            records[ver].append(
                {
                    "id": case_id,
                    "category": category,
                    "clinical_text": clinical_text,
                    "ground_truth": gt_criteria,
                    "accuracy": acc,
                    "hallucination": halluc,
                    "negation_flipped": neg_flipped,
                    "format_compliant": compliant,
                    "latency_s": elapsed,
                    "output": pred_summary,
                }
            )
            print(
                f"  {ver}: acc={acc*100:.0f}% hal={halluc} fmt={compliant} ({elapsed:.2f}s)",
                flush=True,
            )

        CHECKPOINT_PATH.write_text(json.dumps(records, default=str), encoding="utf-8")

    rows = []
    for ver in versions:
        items = records[ver]
        n = len(items)
        rows.append(
            {
                "Version": ver,
                "Accuracy (%)": round(sum(x["accuracy"] for x in items) / n * 100, 2),
                "Hallucination Rate (%)": round(
                    sum(1 for x in items if x["hallucination"]) / n * 100, 2
                ),
                "Format Compliance (%)": round(
                    sum(1 for x in items if x["format_compliant"]) / n * 100, 2
                ),
                "Average Latency (s)": round(
                    sum(x["latency_s"] for x in items) / n, 2
                ),
            }
        )

    df = pd.DataFrame(rows)
    if CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()
    return {"summary_df": df, "records": records, "cases": cases}


def save_performance_chart(df: pd.DataFrame, out_path: Path = CHART_PNG_PATH) -> None:
    """Generate a clean grouped bar chart saved as fig3_performance.png."""
    versions = df["Version"].tolist()
    accuracy = df["Accuracy (%)"].tolist()
    hallucination = df["Hallucination Rate (%)"].tolist()
    compliance = df["Format Compliance (%)"].tolist()
    latency = df["Average Latency (s)"].tolist()

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(12, 5),
        gridspec_kw={"width_ratios": [3, 1.2]},
    )

    x = list(range(len(versions)))
    width = 0.25

    bars_acc = ax1.bar([i - width for i in x], accuracy, width, label="Accuracy (%)", color="#2E86AB")
    bars_hal = ax1.bar(x, hallucination, width, label="Hallucination Rate (%)", color="#D9534F")
    bars_fmt = ax1.bar([i + width for i in x], compliance, width, label="Format Compliance (%)", color="#5CB85C")

    ax1.set_title("TrialSync AI Benchmark Metrics (P1–P4)", fontsize=12, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(versions, fontsize=10)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Percentage (%)", fontsize=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", frameon=True, fontsize=9)

    for bars in (bars_acc, bars_hal, bars_fmt):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    bars_lat = ax2.bar(versions, latency, width=0.5, color="#F0AD4E")
    ax2.set_title("Average Latency (s)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Seconds (s)", fontsize=10)
    ax2.set_ylim(0, max(latency + [1.0]) * 1.25)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in bars_lat:
        h = bar.get_height()
        ax2.annotate(
            f"{h:.2f}s",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _format_prompt_template(prompt: Any) -> str:
    lines = []
    for msg in prompt.messages:
        role = msg.__class__.__name__.replace("MessagePromptTemplate", "").upper()
        template_str = getattr(getattr(msg, "prompt", None), "template", str(msg))
        lines.append(f"[{role}]\n{template_str}")
    return "\n\n".join(lines)


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = [
        "| " + " | ".join(str(val) for val in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([header, sep, *rows])


def _pick_sample_cases(
    cases: list[dict[str, Any]],
    records: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Select 3 representative cases including >=1 negation failure where P1 failed and P4 caught it."""
    by_id = {ver: {r["id"]: r for r in records[ver]} for ver in records}

    # 1. Negation failure case where P1 flipped negation (or failed negation) and P4 caught/handled it
    neg_failure_case = None
    for case in cases:
        cid = case["id"]
        if not any(c["negation_flag"] for c in case["ground_truth"]["criteria"]):
            continue
        r1 = by_id["P1"][cid]
        r4 = by_id["P4"][cid]
        if r1.get("negation_flipped") and r4["accuracy"] >= 0.8:
            neg_failure_case = case
            break
    if neg_failure_case is None:
        for case in cases:
            cid = case["id"]
            if not any(c["negation_flag"] for c in case["ground_truth"]["criteria"]):
                continue
            r1 = by_id["P1"][cid]
            r4 = by_id["P4"][cid]
            if r1["accuracy"] < r4["accuracy"] and r4["accuracy"] >= 0.8:
                neg_failure_case = case
                break
    if neg_failure_case is None:
        for case in cases:
            if any(c["negation_flag"] for c in case["ground_truth"]["criteria"]):
                neg_failure_case = case
                break

    # 2. Normal case
    normal_case = next(c for c in cases if c["category"] == "normal")

    # 3. Out-of-scope / ambiguous edge case where P4 rejected cleanly
    edge_case = None
    for case in cases:
        if case["category"] != "edge_out_of_scope":
            continue
        cid = case["id"]
        if by_id["P4"][cid]["accuracy"] == 1.0:
            edge_case = case
            break
    if edge_case is None:
        edge_case = next(c for c in cases if c["category"] == "edge_out_of_scope")

    selected = []
    for c in (neg_failure_case, normal_case, edge_case):
        if c is not None and c["id"] not in {s["id"] for s in selected}:
            selected.append(c)
    return selected


def save_appendix_logs(
    df: pd.DataFrame,
    cases: list[dict[str, Any]],
    records: dict[str, list[dict[str, Any]]],
    out_path: Path = APPENDIX_MD_PATH,
) -> None:
    """Save verbatim P1-P4 prompt templates and 3 sample outputs to appendix_logs.md."""
    by_id = {ver: {r["id"]: r for r in records[ver]} for ver in records}
    selected = _pick_sample_cases(cases, records)

    sections: list[str] = [
        "# TrialSync AI — IEEE Benchmark Appendix Logs\n",
        "## 1. Benchmark Summary Table\n",
        _df_to_markdown(df),
        "\n\n## 2. Verbatim Prompt Templates (P1–P4)\n",
        "### P1 — Zero-Shot Baseline\n```text\n"
        + _format_prompt_template(P1_PROMPT)
        + "\n```\n",
        "### P2 — Role + Constraints\n```text\n"
        + _format_prompt_template(P2_PROMPT)
        + "\n```\n",
        "### P3 — Few-Shot (k=3)\n```text\n"
        + _format_prompt_template(P3_PROMPT)
        + "\n```\n",
        "### P4 — System 1 (Chain-of-Thought Extractor)\n```text\n"
        + _format_prompt_template(P4_EXTRACTOR_PROMPT)
        + "\n```\n",
        "### P4 — System 2 (Critic LLM Entailment Verifier)\n```text\n"
        + _format_prompt_template(P4_VERIFIER_PROMPT)
        + "\n```\n",
        "## 3. Sample Evaluation Outputs (3 Cases)\n",
    ]

    for idx, case in enumerate(selected, start=1):
        cid = case["id"]
        sections.append(
            f"### Sample {idx}: `{cid}` (Category: `{case['category']}`)\n\n"
            f"**Clinical Text:**\n> {case['clinical_text']}\n\n"
            f"**Ground Truth JSON:**\n```json\n"
            f"{json.dumps(case['ground_truth'], indent=2)}\n```\n"
        )
        for ver in ("P1", "P2", "P3", "P4"):
            rec = by_id[ver][cid]
            sections.append(
                f"**{ver} Output** "
                f"(Accuracy: `{rec['accuracy']*100:.1f}%`, "
                f"Hallucination: `{rec['hallucination']}`, "
                f"Format Compliant: `{rec['format_compliant']}`, "
                f"Latency: `{rec['latency_s']:.2f}s`):\n"
            )
            if ver == "P1":
                sections.append(f"```text\n{rec['output']}\n```\n")
            else:
                sections.append(
                    f"```json\n{json.dumps(rec['output'], indent=2, default=str)}\n```\n"
                )

    out_path.write_text("\n".join(sections), encoding="utf-8")


if __name__ == "__main__":
    print("=== TrialSync AI 30-Case IEEE Evaluation Benchmark ===", flush=True)
    eval_data = evaluate_dataset(DATASET_PATH)
    summary_df: pd.DataFrame = eval_data["summary_df"]

    summary_df.to_csv(RESULTS_CSV_PATH, index=False)
    save_performance_chart(summary_df, CHART_PNG_PATH)
    save_appendix_logs(
        summary_df,
        eval_data["cases"],
        eval_data["records"],
        APPENDIX_MD_PATH,
    )

    print("\n=== Final Results Table ===", flush=True)
    print(summary_df.to_string(index=False), flush=True)
    print(
        f"\nSaved: {RESULTS_CSV_PATH}, {CHART_PNG_PATH}, {APPENDIX_MD_PATH}",
        flush=True,
    )
