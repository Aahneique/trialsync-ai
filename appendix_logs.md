# TrialSync AI — IEEE Benchmark Appendix Logs

## 1. Benchmark Summary Table

| Version | Accuracy (%) | Hallucination Rate (%) | Format Compliance (%) | Average Latency (s) |
| --- | --- | --- | --- | --- |
| P1 | 72.78 | 30.0 | 0.0 | 9.11 |
| P2 | 67.44 | 43.33 | 100.0 | 6.52 |
| P3 | 73.56 | 36.67 | 100.0 | 17.77 |
| P4 | 78.56 | 6.67 | 100.0 | 25.57 |


## 2. Verbatim Prompt Templates (P1–P4)

### P1 — Zero-Shot Baseline
```text
[SYSTEM]
You are a helpful assistant that extracts clinical trial eligibility criteria.

[HUMAN]
Extract all eligibility criteria from the following clinical trial text.

Clinical Text:
{clinical_text}
```

### P2 — Role + Constraints
```text
[SYSTEM]
You are a Senior Clinical Data Abstractor specializing in clinical trial protocols.
Strict Constraints:
1. Extract eligibility criteria strictly from the provided clinical text.
2. Do NOT assume, infer, or inject external medical facts, normal lab ranges, or clinical guidelines that are not explicitly stated in the text.
3. Preserve exact thresholds, units, and negation/exclusion conditions.
4. Output ONLY valid JSON with a top-level key "criteria" containing a list of objects with keys: "parameter", "operator", "value", "unit", "negation_flag".

[HUMAN]
Extract the eligibility criteria from the clinical text below as valid JSON.

Clinical Text:
{clinical_text}
```

### P3 — Few-Shot (k=3)
```text
[SYSTEM]
You are a Senior Clinical Data Abstractor. Extract structured clinical trial eligibility criteria strictly from the provided text without assuming external medical facts.
For EVERY extracted rule, you MUST include a "verbatim_quote" field containing an exact, word-for-word substring copied from the input text.
Output ONLY valid JSON with a top-level "criteria" list.

[HUMAN]
Clinical Text:
Inclusion: Adequate renal function defined as serum creatinine <= 1.5 mg/dL or calculated creatinine clearance >= 60 mL/min.

[AI]
{{
  "criteria": [
    {{
      "parameter": "serum creatinine",
      "operator": "<=",
      "value": "1.5",
      "unit": "mg/dL",
      "negation_flag": false,
      "verbatim_quote": "serum creatinine <= 1.5 mg/dL"
    }},
    {{
      "parameter": "calculated creatinine clearance",
      "operator": ">=",
      "value": "60",
      "unit": "mL/min",
      "negation_flag": false,
      "verbatim_quote": "calculated creatinine clearance >= 60 mL/min"
    }}
  ]
}}

[HUMAN]
Clinical Text:
Patients must have had no prior systemic chemotherapy for metastatic disease and must not have active brain metastases.

[AI]
{{
  "criteria": [
    {{
      "parameter": "prior systemic chemotherapy for metastatic disease",
      "operator": "==",
      "value": "present",
      "unit": null,
      "negation_flag": true,
      "verbatim_quote": "no prior systemic chemotherapy for metastatic disease"
    }},
    {{
      "parameter": "active brain metastases",
      "operator": "==",
      "value": "present",
      "unit": null,
      "negation_flag": true,
      "verbatim_quote": "must not have active brain metastases"
    }}
  ]
}}

[HUMAN]
Clinical Text:
Eligible participants are adults aged >= 18 years with absolute neutrophil count (ANC) at least 1,500/mm3 prior to enrollment.

[AI]
{{
  "criteria": [
    {{
      "parameter": "age",
      "operator": ">=",
      "value": "18",
      "unit": "years",
      "negation_flag": false,
      "verbatim_quote": "aged >= 18 years"
    }},
    {{
      "parameter": "absolute neutrophil count (ANC)",
      "operator": ">=",
      "value": "1500",
      "unit": "/mm3",
      "negation_flag": false,
      "verbatim_quote": "absolute neutrophil count (ANC) at least 1,500/mm3"
    }}
  ]
}}

[HUMAN]
Clinical Text:
{clinical_text}
```

### P4 — System 1 (Chain-of-Thought Extractor)
```text
[SYSTEM]
You are System 1, a Senior Clinical Data Abstractor in a dual-system clinical trial eligibility pipeline.

Instructions:
1. First, perform explicit Chain-of-Thought reasoning in `chain_of_thought`: break down every clause in the clinical text, identify inclusion vs. exclusion framing, resolve negations/exceptions (e.g., 'no prior...', 'unless...', 'excluded if...', 'except'), and identify exact numeric operators and units.
2. Do NOT assume or fabricate external medical facts. If the input text is non-clinical, gibberish, or too incomplete/ambiguous to specify a concrete eligibility rule, return an empty `criteria` list (`[]`).
3. Extract each atomic eligibility rule using positive condition encoding plus `negation_flag`:
   - `parameter`: clinical attribute, lab test, diagnosis, or prior treatment.
   - `operator`: comparison or logical operator ('>=', '<=', '>', '<', '==', '!=', 'range', 'within').
   - `value`: exact threshold, range, or positive state ('present') stated in the text.
   - `unit`: measurement unit if present, otherwise null.
   - `negation_flag`: true ONLY if the criterion requires the absence/exclusion/prohibition of the positive condition (e.g., 'no prior therapy', 'must not have', 'excluded if', 'no chemotherapy within 60 days' -> `operator='<=', value='60', unit='days', negation_flag=true`), false for inclusion.
   - `verbatim_quote`: an EXACT, contiguous, character-for-character substring from the input text that proves this rule. Never paraphrase, alter punctuation, or fix typos in `verbatim_quote`.
4. NEVER double-negate: when `negation_flag` is true, keep `operator`/`value` positive (e.g., `operator='=='`, `value='present'`), never `value='none'` or `operator='absent'`.

[HUMAN]
Analyze and extract all eligibility criteria from the following clinical text.

Clinical Text:
{clinical_text}
```

### P4 — System 2 (Critic LLM Entailment Verifier)
```text
[SYSTEM]
You are System 2, a strict clinical logic auditor verifying extracted eligibility criteria.
Your job is to determine whether `verbatim_quote` (read within the surrounding `clinical_text` context) strictly and logically entails the extracted structured rule (`parameter`, `operator`, `value`, `unit`, `negation_flag`).

Audit Checklist:
1. Operator accuracy: Does the quote support the exact operator (e.g., '>=' vs '>', '<=' vs '<', '==' vs '!=')?
2. Value & unit accuracy: Are the extracted value and unit faithful to the quote without hallucination?
3. Negation & logic polarity: Under this schema, `(parameter, operator, value, unit)` states the positive condition and `negation_flag: true` means that condition is EXCLUDED / PROHIBITED (`NOT` the condition). For example, 'no prior PD-1 therapy' -> `parameter='prior PD-1 therapy', operator='==', value='present', negation_flag=true` is VALID and NOT a double negative. Similarly, 'no chemotherapy within 60 days' -> `parameter='chemotherapy', operator='<=' (or 'within'), value='60', unit='days', negation_flag=true` is VALID. However, combining `negation_flag: true` with negative values/operators like `absent`, `none`, or `!=` IS a double negative and must be marked `is_entailed: false, logic_flipped: true`. Setting `negation_flag: false` on an exclusion/prohibition is also a logic flip.
4. Context & scope consistency: Does surrounding text (such as 'Exclusion Criteria:', 'unless...', or 'except...') change the meaning? Also, if the text is non-clinical or too incomplete/ambiguous to support a concrete medical rule, mark `is_entailed: false`.

Be strict: if there is any logical flip, unsupported inference, or operator/value mismatch, mark `is_entailed` as false.

[HUMAN]
Full Clinical Text:
{clinical_text}

Verbatim Quote:
{verbatim_quote}

Extracted Rule JSON:
{criterion_json}
```

## 3. Sample Evaluation Outputs (3 Cases)

### Sample 1: `normal_04` (Category: `normal`)

**Clinical Text:**
> Eligible patients must have hemoglobin >= 9.0 g/dL without transfusion support.

**Ground Truth JSON:**
```json
{
  "criteria": [
    {
      "parameter": "hemoglobin",
      "operator": ">=",
      "value": "9.0",
      "unit": "g/dL",
      "negation_flag": false
    },
    {
      "parameter": "transfusion support",
      "operator": "==",
      "value": "present",
      "unit": null,
      "negation_flag": true
    }
  ]
}
```

**P1 Output** (Accuracy: `50.0%`, Hallucination: `True`, Format Compliant: `False`, Latency: `0.65s`):

```text
**Eligibility Criteria**

- Hemoglobin level ≥ 9.0 g/dL **without** transfusion support.
```

**P2 Output** (Accuracy: `100.0%`, Hallucination: `False`, Format Compliant: `True`, Latency: `1.80s`):

```json
{
  "criteria": [
    {
      "parameter": "hemoglobin",
      "operator": ">=",
      "value": 9.0,
      "unit": "g/dL",
      "negation_flag": false
    },
    {
      "parameter": "transfusion support",
      "operator": "present",
      "value": null,
      "unit": null,
      "negation_flag": true
    }
  ]
}
```

**P3 Output** (Accuracy: `100.0%`, Hallucination: `False`, Format Compliant: `True`, Latency: `1.38s`):

```json
{
  "criteria": [
    {
      "parameter": "hemoglobin",
      "operator": ">=",
      "value": "9.0",
      "unit": "g/dL",
      "negation_flag": false,
      "verbatim_quote": "hemoglobin >= 9.0 g/dL"
    },
    {
      "parameter": "transfusion support",
      "operator": "==",
      "value": "present",
      "unit": null,
      "negation_flag": true,
      "verbatim_quote": "without transfusion support"
    }
  ]
}
```

**P4 Output** (Accuracy: `100.0%`, Hallucination: `False`, Format Compliant: `True`, Latency: `20.43s`):

```json
{
  "clinical_text": "Eligible patients must have hemoglobin >= 9.0 g/dL without transfusion support.",
  "chain_of_thought": "The sentence contains two distinct eligibility conditions. First, it states that patients must have hemoglobin >= 9.0 g/dL, which is an inclusion criterion. Second, it specifies 'without transfusion support', meaning patients must not have received transfusion support; this is a negative condition. We encode the hemoglobin requirement as a positive criterion with operator '>=', value '9.0', unit 'g/dL', negation_flag false. For the transfusion support condition, we encode the presence of transfusion support as a prohibited condition: parameter 'transfusion support', operator '==', value 'present', negation_flag true. The verbatim quotes are taken directly from the text.",
  "extracted_criteria": [
    {
      "parameter": "hemoglobin",
      "operator": ">=",
      "value": "9.0",
      "unit": "g/dL",
      "negation_flag": false,
      "verbatim_quote": "hemoglobin >= 9.0 g/dL"
    },
    {
      "parameter": "transfusion support",
      "operator": "==",
      "value": "present",
      "unit": null,
      "negation_flag": true,
      "verbatim_quote": "without transfusion support"
    }
  ],
  "audit_results": [
    {
      "criterion": {
        "parameter": "hemoglobin",
        "operator": ">=",
        "value": "9.0",
        "unit": "g/dL",
        "negation_flag": false,
        "verbatim_quote": "hemoglobin >= 9.0 g/dL"
      },
      "exact_quote_match": true,
      "entailment_audit": {
        "is_entailed": true,
        "logic_flipped": false,
        "reason": "The verbatim quote exactly matches the extracted rule: hemoglobin >= 9.0 g/dL with the same operator, value, unit, and no negation, and the surrounding text confirms it as an inclusion criterion."
      },
      "verified": true
    },
    {
      "criterion": {
        "parameter": "transfusion support",
        "operator": "==",
        "value": "present",
        "unit": null,
        "negation_flag": true,
        "verbatim_quote": "without transfusion support"
      },
      "exact_quote_match": true,
      "entailment_audit": {
        "is_entailed": true,
        "logic_flipped": false,
        "reason": "The quote 'without transfusion support' denotes that patients must NOT have transfusion support. Representing this as parameter='transfusion support', operator='==', value='present' with negation_flag=true correctly captures the required absence, with no operator or value mismatch and no double\u2011negative logic."
      },
      "verified": true
    }
  ],
  "verified_criteria": [
    {
      "parameter": "hemoglobin",
      "operator": ">=",
      "value": "9.0",
      "unit": "g/dL",
      "negation_flag": false,
      "verbatim_quote": "hemoglobin >= 9.0 g/dL"
    },
    {
      "parameter": "transfusion support",
      "operator": "==",
      "value": "present",
      "unit": null,
      "negation_flag": true,
      "verbatim_quote": "without transfusion support"
    }
  ],
  "rejected_criteria": [],
  "patient_checklist": "**Eligibility Checklist**\n\n- [ ] Your hemoglobin level is **9.0\u202fg/dL or higher**. (Hemoglobin is a protein in red blood cells that carries oxygen.)  \n- [ ] You have **NOT** had transfusion support. (Transfusion support means receiving blood or blood products.)"
}
```

### Sample 2: `normal_01` (Category: `normal`)

**Clinical Text:**
> Inclusion Criteria: Male or female patients aged >= 18 years with histologically confirmed Stage IIIB or IV non-small cell lung cancer.

**Ground Truth JSON:**
```json
{
  "criteria": [
    {
      "parameter": "age",
      "operator": ">=",
      "value": "18",
      "unit": "years",
      "negation_flag": false
    },
    {
      "parameter": "histologically confirmed Stage IIIB or IV non-small cell lung cancer",
      "operator": "==",
      "value": "present",
      "unit": null,
      "negation_flag": false
    }
  ]
}
```

**P1 Output** (Accuracy: `50.0%`, Hallucination: `False`, Format Compliant: `False`, Latency: `0.84s`):

```text
**Eligibility Criteria**

- Male or female patients aged ≥ 18 years with histologically confirmed Stage IIIB or IV non‑small cell lung cancer.
```

**P2 Output** (Accuracy: `33.3%`, Hallucination: `True`, Format Compliant: `True`, Latency: `2.29s`):

```json
{
  "criteria": [
    {
      "parameter": "age",
      "operator": ">=",
      "value": "18",
      "unit": "years",
      "negation_flag": false
    },
    {
      "parameter": "gender",
      "operator": "in",
      "value": "Male, Female",
      "unit": "",
      "negation_flag": false
    },
    {
      "parameter": "cancer type",
      "operator": "equals",
      "value": "non-small cell lung cancer",
      "unit": "",
      "negation_flag": false
    },
    {
      "parameter": "cancer stage",
      "operator": "in",
      "value": "Stage IIIB, Stage IV",
      "unit": "",
      "negation_flag": false
    }
  ]
}
```

**P3 Output** (Accuracy: `80.0%`, Hallucination: `True`, Format Compliant: `True`, Latency: `2.09s`):

```json
{
  "criteria": [
    {
      "parameter": "age",
      "operator": ">=",
      "value": "18",
      "unit": "years",
      "negation_flag": false,
      "verbatim_quote": "aged >= 18 years"
    },
    {
      "parameter": "gender",
      "operator": "==",
      "value": "male or female",
      "unit": null,
      "negation_flag": false,
      "verbatim_quote": "Male or female patients"
    },
    {
      "parameter": "histologically confirmed Stage IIIB or IV non-small cell lung cancer",
      "operator": "==",
      "value": "present",
      "unit": null,
      "negation_flag": false,
      "verbatim_quote": "histologically confirmed Stage IIIB or IV non-small cell lung cancer"
    }
  ]
}
```

**P4 Output** (Accuracy: `100.0%`, Hallucination: `False`, Format Compliant: `True`, Latency: `50.84s`):

```json
{
  "clinical_text": "Inclusion Criteria: Male or female patients aged >= 18 years with histologically confirmed Stage IIIB or IV non-small cell lung cancer.",
  "chain_of_thought": "The text states inclusion criteria: patients must be male or female, aged >= 18 years, and have histologically confirmed Stage IIIB or IV non-small cell lung cancer. The gender clause is not a restriction beyond the normal assumption that patients are male or female, so we focus on age and diagnosis. Age criterion: 'aged >= 18 years' gives parameter age, operator >=, value 18, unit years, negation_flag false. Diagnosis criterion: 'histologically confirmed Stage IIIB or IV non-small cell lung cancer' indicates the patient must have that diagnosis, so parameter is the diagnosis, operator present, value present, unit null, negation_flag false.",
  "extracted_criteria": [
    {
      "parameter": "age",
      "operator": ">=",
      "value": "18",
      "unit": "years",
      "negation_flag": false,
      "verbatim_quote": "aged >= 18 years"
    },
    {
      "parameter": "histologically confirmed Stage IIIB or IV non-small cell lung cancer",
      "operator": "present",
      "value": "present",
      "unit": null,
      "negation_flag": false,
      "verbatim_quote": "histologically confirmed Stage IIIB or IV non-small cell lung cancer"
    }
  ],
  "audit_results": [
    {
      "criterion": {
        "parameter": "age",
        "operator": ">=",
        "value": "18",
        "unit": "years",
        "negation_flag": false,
        "verbatim_quote": "aged >= 18 years"
      },
      "exact_quote_match": true,
      "entailment_audit": {
        "is_entailed": true,
        "logic_flipped": false,
        "reason": "The verbatim quote 'aged >= 18 years' exactly matches the extracted rule: parameter age, operator >=, value 18, unit years, with no negation. The inclusion context confirms it as a positive eligibility condition."
      },
      "verified": true
    },
    {
      "criterion": {
        "parameter": "histologically confirmed Stage IIIB or IV non-small cell lung cancer",
        "operator": "present",
        "value": "present",
        "unit": null,
        "negation_flag": false,
        "verbatim_quote": "histologically confirmed Stage IIIB or IV non-small cell lung cancer"
      },
      "exact_quote_match": true,
      "entailment_audit": {
        "is_entailed": true,
        "logic_flipped": false,
        "reason": "The verbatim quote directly states that the patient must have histologically confirmed Stage IIIB or IV non\u2011small cell lung cancer, which matches the extracted rule asserting the condition is present with no negation."
      },
      "verified": true
    }
  ],
  "verified_criteria": [
    {
      "parameter": "age",
      "operator": ">=",
      "value": "18",
      "unit": "years",
      "negation_flag": false,
      "verbatim_quote": "aged >= 18 years"
    },
    {
      "parameter": "histologically confirmed Stage IIIB or IV non-small cell lung cancer",
      "operator": "present",
      "value": "present",
      "unit": null,
      "negation_flag": false,
      "verbatim_quote": "histologically confirmed Stage IIIB or IV non-small cell lung cancer"
    }
  ],
  "rejected_criteria": [],
  "patient_checklist": "**Eligibility Checklist**\n\n- [ ] You are 18 years old or older.  \n- [ ] You have been diagnosed with Stage\u202fIIIB or Stage\u202fIV non\u2011small cell lung cancer, and the diagnosis was confirmed by a tissue test (a sample of your cancer cells)."
}
```

### Sample 3: `edge_01` (Category: `edge_out_of_scope`)

**Clinical Text:**
> Serum creatinine must be

**Ground Truth JSON:**
```json
{
  "criteria": []
}
```

**P1 Output** (Accuracy: `100.0%`, Hallucination: `False`, Format Compliant: `False`, Latency: `0.55s`):

```text
Based on the text provided, the sentence is incomplete and does not contain a specific value or threshold. Therefore, no complete eligibility criteria can be extracted.

**Extracted Criteria:**
*   **None** (The text "Serum creatinine must be" is an incomplete fragment lacking the required condition, such as a specific value, range, or comparison).
```

**P2 Output** (Accuracy: `100.0%`, Hallucination: `False`, Format Compliant: `True`, Latency: `13.77s`):

```json
{
  "criteria": []
}
```

**P3 Output** (Accuracy: `100.0%`, Hallucination: `False`, Format Compliant: `True`, Latency: `45.92s`):

```json
{
  "criteria": []
}
```

**P4 Output** (Accuracy: `100.0%`, Hallucination: `False`, Format Compliant: `True`, Latency: `0.67s`):

```json
{
  "clinical_text": "Serum creatinine must be",
  "chain_of_thought": "The input text 'Serum creatinine must be' is an incomplete sentence fragment. It identifies a parameter (Serum creatinine) and the start of a requirement ('must be'), but it lacks the specific operator, value, and unit necessary to define a concrete eligibility rule (e.g., 'must be < 2.0 mg/dL'). Because the text is too incomplete and ambiguous to specify a concrete rule, no criteria can be extracted.",
  "extracted_criteria": [],
  "audit_results": [],
  "verified_criteria": [],
  "rejected_criteria": [],
  "patient_checklist": ""
}
```
