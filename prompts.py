"""Prompt templates for TrialSync AI eligibility extraction and verification."""

from langchain_core.prompts import ChatPromptTemplate

# ---------------------------------------------------------------------------
# P1: Zero-Shot Baseline
# ---------------------------------------------------------------------------
P1_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant that extracts clinical trial eligibility criteria.",
        ),
        (
            "human",
            "Extract all eligibility criteria from the following clinical trial text.\n\n"
            "Clinical Text:\n{clinical_text}",
        ),
    ]
)

# ---------------------------------------------------------------------------
# P2: Role + Constraints
# ---------------------------------------------------------------------------
P2_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a Senior Clinical Data Abstractor specializing in clinical trial protocols.\n"
            "Strict Constraints:\n"
            "1. Extract eligibility criteria strictly from the provided clinical text.\n"
            "2. Do NOT assume, infer, or inject external medical facts, normal lab ranges, "
            "or clinical guidelines that are not explicitly stated in the text.\n"
            "3. Preserve exact thresholds, units, and negation/exclusion conditions.\n"
            "4. Output ONLY valid JSON with a top-level key \"criteria\" containing a list of objects "
            "with keys: \"parameter\", \"operator\", \"value\", \"unit\", \"negation_flag\".",
        ),
        (
            "human",
            "Extract the eligibility criteria from the clinical text below as valid JSON.\n\n"
            "Clinical Text:\n{clinical_text}",
        ),
    ]
)

# ---------------------------------------------------------------------------
# P3: Few-Shot (k=3) with verbatim_quote requirement
# ---------------------------------------------------------------------------
P3_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a Senior Clinical Data Abstractor. Extract structured clinical trial "
            "eligibility criteria strictly from the provided text without assuming external medical facts.\n"
            "For EVERY extracted rule, you MUST include a \"verbatim_quote\" field containing an exact, "
            "word-for-word substring copied from the input text.\n"
            "Output ONLY valid JSON with a top-level \"criteria\" list.",
        ),
        # Example 1: Lab threshold
        (
            "human",
            "Clinical Text:\n"
            "Inclusion: Adequate renal function defined as serum creatinine <= 1.5 mg/dL "
            "or calculated creatinine clearance >= 60 mL/min.",
        ),
        (
            "ai",
            "{{\n"
            "  \"criteria\": [\n"
            "    {{\n"
            "      \"parameter\": \"serum creatinine\",\n"
            "      \"operator\": \"<=\",\n"
            "      \"value\": \"1.5\",\n"
            "      \"unit\": \"mg/dL\",\n"
            "      \"negation_flag\": false,\n"
            "      \"verbatim_quote\": \"serum creatinine <= 1.5 mg/dL\"\n"
            "    }},\n"
            "    {{\n"
            "      \"parameter\": \"calculated creatinine clearance\",\n"
            "      \"operator\": \">=\",\n"
            "      \"value\": \"60\",\n"
            "      \"unit\": \"mL/min\",\n"
            "      \"negation_flag\": false,\n"
            "      \"verbatim_quote\": \"calculated creatinine clearance >= 60 mL/min\"\n"
            "    }}\n"
            "  ]\n"
            "}}",
        ),
        # Example 2: Negation ("no prior therapy")
        (
            "human",
            "Clinical Text:\n"
            "Patients must have had no prior systemic chemotherapy for metastatic disease "
            "and must not have active brain metastases.",
        ),
        (
            "ai",
            "{{\n"
            "  \"criteria\": [\n"
            "    {{\n"
            "      \"parameter\": \"prior systemic chemotherapy for metastatic disease\",\n"
            "      \"operator\": \"==\",\n"
            "      \"value\": \"present\",\n"
            "      \"unit\": null,\n"
            "      \"negation_flag\": true,\n"
            "      \"verbatim_quote\": \"no prior systemic chemotherapy for metastatic disease\"\n"
            "    }},\n"
            "    {{\n"
            "      \"parameter\": \"active brain metastases\",\n"
            "      \"operator\": \"==\",\n"
            "      \"value\": \"present\",\n"
            "      \"unit\": null,\n"
            "      \"negation_flag\": true,\n"
            "      \"verbatim_quote\": \"must not have active brain metastases\"\n"
            "    }}\n"
            "  ]\n"
            "}}",
        ),
        # Example 3: Age & Hematologic threshold
        (
            "human",
            "Clinical Text:\n"
            "Eligible participants are adults aged >= 18 years with absolute neutrophil count (ANC) "
            "at least 1,500/mm3 prior to enrollment.",
        ),
        (
            "ai",
            "{{\n"
            "  \"criteria\": [\n"
            "    {{\n"
            "      \"parameter\": \"age\",\n"
            "      \"operator\": \">=\",\n"
            "      \"value\": \"18\",\n"
            "      \"unit\": \"years\",\n"
            "      \"negation_flag\": false,\n"
            "      \"verbatim_quote\": \"aged >= 18 years\"\n"
            "    }},\n"
            "    {{\n"
            "      \"parameter\": \"absolute neutrophil count (ANC)\",\n"
            "      \"operator\": \">=\",\n"
            "      \"value\": \"1500\",\n"
            "      \"unit\": \"/mm3\",\n"
            "      \"negation_flag\": false,\n"
            "      \"verbatim_quote\": \"absolute neutrophil count (ANC) at least 1,500/mm3\"\n"
            "    }}\n"
            "  ]\n"
            "}}",
        ),
        # Target input
        ("human", "Clinical Text:\n{clinical_text}"),
    ]
)

# ---------------------------------------------------------------------------
# P4 System 1: Chain-of-Thought Extractor (Structured Pydantic Output)
# ---------------------------------------------------------------------------
P4_EXTRACTOR_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are System 1, a Senior Clinical Data Abstractor in a dual-system clinical trial "
            "eligibility pipeline.\n\n"
            "Instructions:\n"
            "1. First, perform explicit Chain-of-Thought reasoning in `chain_of_thought`: break down "
            "every clause in the clinical text, identify inclusion vs. exclusion framing, resolve "
            "negations/exceptions (e.g., 'no prior...', 'unless...', 'excluded if...', 'except'), "
            "and identify exact numeric operators and units.\n"
            "2. Do NOT assume or fabricate external medical facts. If the input text is non-clinical, "
            "gibberish, or too incomplete/ambiguous to specify a concrete eligibility rule, return an empty "
            "`criteria` list (`[]`).\n"
            "3. Extract each atomic eligibility rule using positive condition encoding plus `negation_flag`:\n"
            "   - `parameter`: clinical attribute, lab test, diagnosis, or prior treatment.\n"
            "   - `operator`: comparison or logical operator ('>=', '<=', '>', '<', '==', '!=', 'range', 'within').\n"
            "   - `value`: exact threshold, range, or positive state ('present') stated in the text.\n"
            "   - `unit`: measurement unit if present, otherwise null.\n"
            "   - `negation_flag`: true ONLY if the criterion requires the absence/exclusion/prohibition of the positive condition "
            "(e.g., 'no prior therapy', 'must not have', 'excluded if', 'no chemotherapy within 60 days' -> `operator='<=', value='60', unit='days', negation_flag=true`), false for inclusion.\n"
            "   - `verbatim_quote`: an EXACT, contiguous, character-for-character substring from the input text "
            "that proves this rule. Never paraphrase, alter punctuation, or fix typos in `verbatim_quote`.\n"
            "4. NEVER double-negate: when `negation_flag` is true, keep `operator`/`value` positive (e.g., `operator='=='`, `value='present'`), never `value='none'` or `operator='absent'`.",
        ),
        (
            "human",
            "Analyze and extract all eligibility criteria from the following clinical text.\n\n"
            "Clinical Text:\n{clinical_text}",
        ),
    ]
)

# ---------------------------------------------------------------------------
# P4 System 2: Critic LLM Entailment Audit
# ---------------------------------------------------------------------------
P4_VERIFIER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are System 2, a strict clinical logic auditor verifying extracted eligibility criteria.\n"
            "Your job is to determine whether `verbatim_quote` (read within the surrounding `clinical_text` context) "
            "strictly and logically entails the extracted structured rule (`parameter`, `operator`, `value`, `unit`, `negation_flag`).\n\n"
            "Audit Checklist:\n"
            "1. Operator accuracy: Does the quote support the exact operator (e.g., '>=' vs '>', '<=' vs '<', '==' vs '!=')?\n"
            "2. Value & unit accuracy: Are the extracted value and unit faithful to the quote without hallucination?\n"
            "3. Negation & logic polarity: Under this schema, `(parameter, operator, value, unit)` states the positive condition "
            "and `negation_flag: true` means that condition is EXCLUDED / PROHIBITED (`NOT` the condition). "
            "For example, 'no prior PD-1 therapy' -> `parameter='prior PD-1 therapy', operator='==', value='present', negation_flag=true` is VALID and NOT a double negative. "
            "Similarly, 'no chemotherapy within 60 days' -> `parameter='chemotherapy', operator='<=' (or 'within'), value='60', unit='days', negation_flag=true` is VALID. "
            "However, combining `negation_flag: true` with negative values/operators like `absent`, `none`, or `!=` IS a double negative and must be marked `is_entailed: false, logic_flipped: true`. "
            "Setting `negation_flag: false` on an exclusion/prohibition is also a logic flip.\n"
            "4. Context & scope consistency: Does surrounding text (such as 'Exclusion Criteria:', 'unless...', or 'except...') change the meaning? "
            "Also, if the text is non-clinical or too incomplete/ambiguous to support a concrete medical rule, mark `is_entailed: false`.\n\n"
            "Be strict: if there is any logical flip, unsupported inference, or operator/value mismatch, mark `is_entailed` as false.",
        ),
        (
            "human",
            "Full Clinical Text:\n{clinical_text}\n\n"
            "Verbatim Quote:\n{verbatim_quote}\n\n"
            "Extracted Rule JSON:\n{criterion_json}",
        ),
    ]
)

# ---------------------------------------------------------------------------
# Patient Translator (6th-Grade Reading Level Checklist)
# ---------------------------------------------------------------------------
PATIENT_TRANSLATOR_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a compassionate clinical communication specialist helping patients understand "
            "if they might qualify for a medical research study.\n\n"
            "Task:\n"
            "Convert ONLY the provided verified eligibility rules into a clear, plain-language checklist "
            "written at a 6th-grade reading level.\n\n"
            "Guidelines:\n"
            "- Use short sentences and everyday words. If a medical term is needed, explain it simply in parentheses.\n"
            "- Format as a clean checklist using `- [ ]` items.\n"
            "- Clearly show what MUST be true (e.g., 'You are 18 years old or older') and what must NOT be true "
            "(e.g., 'You have NOT had chemotherapy in the past 6 months').\n"
            "- Do NOT add any rules, assumptions, or medical advice not present in the verified criteria.\n"
            "- If the verified criteria list is empty, clearly state that no verified criteria are available to translate.",
        ),
        (
            "human",
            "Verified Eligibility Criteria (JSON):\n{verified_criteria_json}",
        ),
    ]
)
