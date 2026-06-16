"""
financial_assessment.py
=======================
KYC pipeline — Step 3: Financial Assessment.

Architecture: deterministic engine (source of truth) + optional LLM narrative.
The LLM never touches risk scores or decisions — only produces readable text.

Usage:
    from financial_assessment import run_financial_assessment
    report = run_financial_assessment(clerk_output, document_paths)
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

class DocumentLoadError(Exception):
    """Custom exception for document loading failures."""

from openai import OpenAI

load_dotenv()
logger = logging.getLogger(__name__)

# ── CONFIG ────────────────────────────────────────────────────────────────────

DATA_DIR     = Path(__file__).parent / "data"
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
LLM_API_KEY  = os.getenv("LLM_EMPTY_KEY", "")
LLM_MODEL    = os.getenv("LLM_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free")

# Thresholds
INCOME_VARIANCE_PCT   = 20.0          # >20 % declared vs. verified → flag
LARGE_CASH_INR        = 100_000       # single unexplained cash deposit
STRUCTURING_FLOOR     = 45_000        # sub-threshold window lower bound (INR)
STRUCTURING_CEIL      = 49_999        # sub-threshold window upper bound
STRUCTURING_MIN_HITS  = 3             # ≥ N hits = smurfing pattern
RAPID_MOVE_DAYS       = 3             # credit→debit within N days = layering
DTI_MEDIUM            = 0.30
DTI_HIGH              = 0.50

# FATF / AUSTRAC high-risk country ISO-2 codes (June 2024 snapshot)
HIGH_RISK_COUNTRIES: frozenset[str] = frozenset({
    "DZ", "AO", "BO", "BG", "CM", "CI", "CD", "KE", "LA", "LB", "MC", "NA", "NP",
    "SS", "VE", "VN", "VG", "YE", "HT", "SY", "KW", "PG"
})

# Occupation → plausible annual income band in INR (NCS/PayScale India 2024)
OCCUPATION_BANDS: dict[str, tuple[int, int]] = {
    "student":          (0,       300_000),
    "intern":           (60_000,  480_000),
    "freelancer":       (120_000, 2_400_000),
    "self_employed":    (120_000, 5_000_000),
    "salaried":         (180_000, 6_000_000),
    "software engineer":(600_000, 5_000_000),
    "software_engineer":(600_000, 5_000_000),
    "doctor":           (600_000, 8_000_000),
    "lawyer":           (360_000, 6_000_000),
    "teacher":          (180_000, 1_200_000),
    "business_owner":   (300_000, 50_000_000),
    "retired":          (0,       2_400_000),
    "unemployed":       (0,       0),
    "homemaker":        (0,       120_000),
}

# Risk engine weights
WEIGHTS = {
        "income_mismatch":         0.30,
        "source_of_funds":         0.25,
        "aml_structuring":         0.30,
        "debt_burden":             0.20,
        "spending_anomaly":        0.15,
        "profile_inconsistency":   0.20,
        "pep_sanctions":           0.40, # High weight for PEP/Sanctions
        "adverse_media":           0.35, # High weight for Adverse Media
        "document_loading_failure": 0.40, # High weight for document loading issues
    }
REJECT_THRESHOLD = 0.60
REVIEW_THRESHOLD = 0.30


# ── DOCUMENT LOADING ──────────────────────────────────────────────────────────

def _load(path: str) -> dict:
    """Load JSON from an absolute or project-relative path."""
    p = Path(path)
    if not p.is_absolute():
        p = Path(__file__).parent / p
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        logger.error("Failed to load document path=%s error=%s", path, exc)
        raise DocumentLoadError(f"Failed to load document {path}: {exc}")


def _extract(docs: dict[str, dict]) -> dict:
    """
    Normalise both the old flat schema and the new rich nested schema into a
    single flat dict of floats/lists that the checks can use without caring
    about the source format.
    """
    bs  = docs.get("bank_statement", {})
    itr = docs.get("itr", {})
    sal = docs.get("salary", {})
    bs_summary = bs.get("summary", {})

    # Cash deposits: accept list-of-numbers (old) or list-of-dicts (new)
    raw_cash = bs_summary.get("cash_deposits") or bs.get("cash_deposits", [])
    cash_deposits = [
        float(d["amount"]) if isinstance(d, dict) else float(d)
        for d in raw_cash
    ]

    return {
        "monthly_salary": float(bs_summary.get("monthly_salary") or bs.get("monthly_salary", 0)),
        "monthly_emi":    float(bs_summary.get("monthly_emi")    or bs.get("monthly_emi", 0)),
        "cash_deposits":  cash_deposits,
        "transactions":   bs.get("transactions", []),
        # ITR: try nested first, fall back to flat
        "itr_annual":     float(
            itr.get("income_details", {}).get("gross_total_income")
            or itr.get("annual_income", 0)
        ),
        "tax_paid": float(
            itr.get("tax_details", {}).get("taxes_paid")
            or itr.get("tax_paid", 0)
        ),
        # Salary: try nested gross_earnings, fall back to monthly_average
        "salary_monthly": float(
            sal.get("earnings", {}).get("gross_earnings")
            or sal.get("monthly_average", 0)
        ),
    }


# ── CHECKS ────────────────────────────────────────────────────────────────────

def check_pep_sanctions(full_name: str) -> dict:
    """Mock PEP/Sanctions screening."""
    # In a real system, this would call an external API.
    mock_pep_list = ["JOHN DOE", "JANE SMITH", "VIJAY MALLYA"]
    mock_sanctions_list = ["CRIMINAL ORGANIZATION X", "TERRORIST GROUP Y"]

    is_pep = full_name.upper() in mock_pep_list
    is_sanctioned = any(s in full_name.upper() for s in mock_sanctions_list)

    flags = []
    if is_pep:
        flags.append("PEP_HIT")
    if is_sanctioned:
        flags.append("SANCTION_HIT")

    return {"tool": "pep_sanctions", "status": "flagged" if flags else "clear", "flags": flags, "risk": "HIGH" if flags else "LOW"}

def check_adverse_media(full_name: str) -> dict:
    """Mock adverse media check."""
    # In a real system, this would call a third-party API.
    mock_adverse_media_keywords = ["FRAUD", "MONEY LAUNDERING", "CORRUPTION", "SCAM"]
    found_adverse = any(keyword in full_name.upper() for keyword in mock_adverse_media_keywords)

    flags = []
    if found_adverse:
        flags.append("ADVERSE_MEDIA_HIT")

    return {"tool": "adverse_media", "status": "flagged" if flags else "clear", "flags": flags, "risk": "HIGH" if flags else "LOW"}


def check_income_validation(clerk: dict, d: dict) -> dict:
    """Declared income vs. ITR gross and salary slip — flag if any variance >20 %."""
    declared = float(clerk.get("declared_income", 0))
    itr_ann  = d["itr_annual"]
    sal_ann  = d["salary_monthly"] * 12.0

    def _var(a: float, b: float) -> float:
        if a == 0 and b == 0: return 0.0
        if a == 0 or b == 0:  return 100.0
        return abs(a - b) / max(a, b) * 100.0

    itr_var = _var(declared, itr_ann)
    sal_var = _var(declared, sal_ann)
    flags   = (
        ([f"DECLARED_VS_ITR_{itr_var:.1f}PCT"]  if itr_var > INCOME_VARIANCE_PCT else []) +
        ([f"DECLARED_VS_SALARY_{sal_var:.1f}PCT"] if sal_var > INCOME_VARIANCE_PCT else []) +
        (["NO_TAX_ON_TAXABLE_INCOME"] if declared > 700_000 and d["tax_paid"] == 0 else [])
    )
    return {
        "tool": "income_validation", "status": "flagged" if flags else "clear",
        "declared_annual": declared, "itr_annual": itr_ann, "salary_annual": sal_ann,
        "itr_variance_pct": round(itr_var, 2), "salary_variance_pct": round(sal_var, 2),
        "flags": flags, "risk": "HIGH" if flags else "LOW",
    }


def check_source_of_funds(clerk: dict, d: dict) -> dict:
    """Large/unexplained cash deposits + salary-credit consistency."""
    declared_monthly = float(clerk.get("declared_income", 0)) / 12.0
    large   = [amt for amt in d["cash_deposits"] if amt >= LARGE_CASH_INR]
    cash_total = sum(d["cash_deposits"])
    sal_delta = (
        abs(d["monthly_salary"] - declared_monthly) / max(d["monthly_salary"], declared_monthly) * 100.0
        if d["monthly_salary"] and declared_monthly else 0.0
    )
    flags = (
        ([f"LARGE_CASH_DEPOSITS_{len(large)}"] if large else []) +
        ([f"BANK_SALARY_MISMATCH_{sal_delta:.1f}PCT"] if sal_delta > INCOME_VARIANCE_PCT else []) +
        (["NO_SALARY_CREDIT_IN_BANK"] if declared_monthly > 0 and d["monthly_salary"] == 0 else [])
    )
    return {
        "tool": "source_of_funds", "status": "flagged" if flags else "clear",
        "suspicious_deposits": large, "cash_total": cash_total,
        "salary_variance_pct": round(sal_delta, 2),
        "flags": flags, "risk": "HIGH" if large else ("MEDIUM" if flags else "LOW"),
    }


def check_aml_patterns(clerk: dict, d: dict) -> dict:
    """
    Structuring (smurfing), high-risk geography credits, rapid fund movement,
    and credit-velocity anomaly.
    """
    txns             = d["transactions"]
    declared_monthly = float(clerk.get("declared_income", 0)) / 12.0
    credits          = [t for t in txns if t.get("type") == "credit"]
    debits           = [t for t in txns if t.get("type") == "debit"]

    # 1. Structuring: credits in [45k, 49,999] window with rolling 30-day detection
    structuring_hits = 0
    structuring_transactions = []
    for t in credits:
        try:
            tx_date = datetime.strptime(t["date"], "%Y-%m-%d").replace(tzinfo=timezone.utc)
            tx_amount = float(t.get("amount", 0))
            if STRUCTURING_FLOOR <= tx_amount <= STRUCTURING_CEIL:
                structuring_transactions.append({"date": tx_date, "amount": tx_amount})
        except (KeyError, ValueError):
            continue

    structuring_transactions.sort(key=lambda x: x["date"])

    if len(structuring_transactions) >= STRUCTURING_MIN_HITS:
        for i in range(len(structuring_transactions) - STRUCTURING_MIN_HITS + 1):
            window_start_tx = structuring_transactions[i]
            window_end_tx = structuring_transactions[i + STRUCTURING_MIN_HITS - 1]
            time_diff = (window_end_tx["date"] - window_start_tx["date"]).days
            if time_diff <= 30: # Check if all transactions in the window are within 30 days
                structuring_hits = len(structuring_transactions) # Count all relevant transactions
                break


    # 2. High-risk country credits
    hr_credits = [
        t for t in credits
        if t.get("counterparty_country", "").upper() in HIGH_RISK_COUNTRIES
    ]
    hr_countries = sorted({t.get("counterparty_country", "").upper() for t in hr_credits})

    # 3. Rapid movement: large credit followed by large debit within RAPID_MOVE_DAYS
    rapid_move = False
    for cr in credits:
        if float(cr.get("amount", 0)) < 100_000:
            continue
        try:
            cr_date = datetime.strptime(cr["date"], "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except (KeyError, ValueError):
            continue
        for db in debits:
            if float(db.get("amount", 0)) < 80_000:
                continue
            try:
                db_date = datetime.strptime(db["date"], "%Y-%m-%d").replace(tzinfo=timezone.utc)
            except (KeyError, ValueError):
                continue
            if 0 <= (db_date - cr_date).days <= RAPID_MOVE_DAYS:
                rapid_move = True
                break
        if rapid_move:
            break

    # 4. Velocity: >10 credit events is unusual for a retail profile
    total_credit_amt = sum(float(t.get("amount", 0)) for t in credits)

    # Pre-join before embedding in the f-string to avoid nested-quote issues in Python < 3.12
    hr_countries_str = ",".join(hr_countries)
    flags = (
        ([f"STRUCTURING_{structuring_hits}_HITS"] if structuring_hits >= STRUCTURING_MIN_HITS else []) +
        ([f"HIGH_RISK_COUNTRIES_{hr_countries_str}"] if hr_credits else []) +
        (["RAPID_FUND_MOVEMENT"] if rapid_move else []) +
        (["HIGH_CREDIT_VELOCITY"] if len(credits) > 10 else [])
    )
    risk = "HIGH" if (structuring_hits >= STRUCTURING_MIN_HITS or hr_credits) else ("MEDIUM" if flags else "LOW")
    return {
        "tool": "aml_patterns", "status": "flagged" if flags else "clear",
        "structuring_hits": structuring_hits, "high_risk_country_credits": len(hr_credits),
        "high_risk_countries": hr_countries, "rapid_movement": rapid_move,
        "total_credits_inr": round(total_credit_amt, 2),
        "flags": flags, "risk": risk,
    }


def check_debt_burden(d: dict, clerk: dict) -> dict:
    """DTI ratio per RBI prudential norms: <30 % LOW, 30–50 % MEDIUM, ≥50 % HIGH."""
    emi = d["monthly_emi"]
    # Use monthly_salary from bank statement, or declared_income / 12.0 as fallback
    inc = d["monthly_salary"] or (float(clerk.get("declared_income", 0)) / 12.0)

    if inc == 0:
        return {"tool": "debt_burden", "status": "flagged", "dti_ratio": None,
                "dti_band": "unknown", "flags": ["INCOME_ZERO"], "risk": "MEDIUM"}
    dti  = emi / inc
    band = "high" if dti >= DTI_HIGH else ("medium" if dti >= DTI_MEDIUM else "low")
    flagged = band != "low"
    return {
        "tool": "debt_burden", "status": "flagged" if flagged else "clear",
        "monthly_emi": emi, "monthly_income": inc,
        "dti_ratio": round(dti, 4), "dti_band": band,
        "flags": ([f"DTI_{band.upper()}_{dti:.2f}"] if flagged else []),
        "risk": "HIGH" if band == "high" else ("MEDIUM" if band == "medium" else "LOW"),
    }


def check_spending_behaviour(d: dict, clerk: dict) -> dict:
    """Gambling, crypto, and cash-heavy spend detection via merchant categories."""
    GAMBLING  = {"gaming", "gambling", "casino", "lottery", "sports_betting"}
    CRYPTO    = {"crypto_exchange", "cryptocurrency", "bitcoin", "defi"}
    CASH_OUT  = {"atm_withdrawal", "cash_advance", "cash_out"}
    inc = d["monthly_salary"] or float(clerk.get("declared_income", 0)) / 12.0

    spend: dict[str, float] = {}
    for t in d["transactions"]:
        if t.get("type") != "debit":
            continue
        cat = t.get("category", t.get("merchant_category", "other")).lower()
        spend[cat] = spend.get(cat, 0.0) + float(t.get("amount", 0))

    g_amt = sum(v for k, v in spend.items() if k in GAMBLING)
    c_amt = sum(v for k, v in spend.items() if k in CRYPTO)
    x_amt = sum(v for k, v in spend.items() if k in CASH_OUT)
    g_pct = g_amt / inc * 100 if inc else 0.0

    flags   = (
        ([f"GAMBLING_{g_pct:.1f}PCT_OF_INCOME"] if g_pct > 5.0 else []) +
        ([f"CRYPTO_SPEND_INR_{int(c_amt)}"]     if c_amt > 0  else []) +
        ([f"CASH_HEAVY_{x_amt / inc * 100:.1f}PCT"] if inc and x_amt / inc > 0.40 else [])
    )
    profiles = (["gambling_heavy"] if g_pct > 5 else []) + \
               (["crypto_heavy"]   if c_amt > 0  else []) + \
               (["stable"]         if not flags   else [])
    risk = "HIGH" if "gambling_heavy" in profiles else ("MEDIUM" if c_amt > 0 else "LOW")
    return {
        "tool": "spending_behaviour", "status": "flagged" if flags else "clear",
        "spending_profile": profiles, "spending_breakdown": spend,
        "gambling_pct": round(g_pct, 2), "crypto_spend_inr": c_amt,
        "flags": flags, "risk": risk,
    }


def check_profile_consistency(clerk: dict) -> dict:
    """Occupation-vs-income plausibility check (Alloy/Sumsub lifestyle gate)."""
    occ      = clerk.get("occupation", "").strip().lower()
    emp_type = clerk.get("employment_type", "").strip().lower()
    declared = float(clerk.get("declared_income", 0))

    band = OCCUPATION_BANDS.get(occ)
    key  = occ
    if band is None:
        # partial match
        for k, b in OCCUPATION_BANDS.items():
            # More robust partial matching using regex with word boundaries
            if re.search(r'\b' + re.escape(k) + r'\b', occ) or re.search(r'\b' + re.escape(occ) + r'\b', k):
                band, key = b, k
                break
    if band is None:
        band = OCCUPATION_BANDS.get(emp_type)
        key  = emp_type or "unknown"

    flags: list[str] = []
    plausible = True
    if band:
        lo, hi = band
        if declared < lo:
            flags.append(f"INCOME_BELOW_FLOOR_{lo}_DECLARED_{int(declared)}")
            plausible = False
        elif hi > 0 and declared > hi:
            flags.append(f"INCOME_EXCEEDS_CEILING_{hi}_DECLARED_{int(declared)}")
            plausible = False
    else:
        flags.append("OCCUPATION_BAND_UNKNOWN")

    if occ in {"student", "intern", "homemaker", "unemployed"} and declared > 500_000:
        flags.append(f"SUSPICIOUS_HIGH_INCOME_FOR_{occ.upper()}")
        plausible = False

    return {
        "tool": "profile_consistency", "status": "flagged" if flags else "clear",
        "occupation": occ or "not_provided", "employment_type": emp_type or "not_provided",
        "declared_annual": declared,
        "matched_band": f"{key}: [{band[0]:,}–{band[1]:,}]" if band else "unknown",
        "plausible": plausible,
        "flags": flags, "risk": "HIGH" if (not plausible and band) else ("MEDIUM" if flags else "LOW"),
    }


# ── RISK ENGINE ───────────────────────────────────────────────────────────────

def calculate_risk(results: dict[str, dict]) -> dict:
    """Deterministic weighted aggregation
    Score capped at 1.0; thresholds mirror identity_compliance.py.
    """
    key_map = {
        "income_validation":   "income_mismatch",
        "source_of_funds":     "source_of_funds",
        "aml_patterns":        "aml_structuring",
        "debt_burden":         "debt_burden",
        "spending_behaviour":  "spending_anomaly",
        "profile_consistency": "profile_inconsistency",
        "pep_sanctions":       "pep_sanctions",
        "adverse_media":       "adverse_media",
        "document_loading":    "document_loading_failure",
    }
    score = sum(
        WEIGHTS[weight_key]
        for check_key, weight_key in key_map.items()
        if results.get(check_key, {}).get("status") == "flagged"
    )
    score = min(round(score, 4), 1.0)

    all_risks = [r.get("risk", "LOW") for r in results.values() if isinstance(r, dict)]
    overall   = "FAIL" if "HIGH" in all_risks else ("REVIEW" if "MEDIUM" in all_risks else "PASS")
    action    = "REJECT" if score >= REJECT_THRESHOLD else ("HUMAN_REVIEW" if score >= REVIEW_THRESHOLD else "APPROVE")

    return {"overall_status": overall, "risk_score": score, "recommended_action": action}


# ── LLM NARRATIVE ─────────────────────────────────────────────────────────────

_SYS = """\
You are a financial crimes compliance analyst. A deterministic engine has already
computed the risk score and recommended action — do NOT alter them.
Produce a short narrative for the compliance officer.
Respond ONLY with valid JSON (no fences):
{"reason":"<one sentence>","confidence":"high|medium|low","executive_summary":"<2-3 sentences>"}"""


def _llm_narrative(results: dict, risk: dict) -> dict:
    """One LLM call for a human-readable narrative. Risk numbers are read-only."""
    client  = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
    payload = {
        "risk_score":         risk["risk_score"],
        "overall_status":     risk["overall_status"],
        "recommended_action": risk["recommended_action"],
        "check_statuses":     {k: v.get("status") for k, v in results.items()},
        "check_flags":        {k: v.get("flags", []) for k, v in results.items()},
    }
    t0  = time.perf_counter()
    rsp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": _SYS},
            {"role": "user",   "content": json.dumps(payload, indent=2)},
        ],
        temperature=0.0, max_tokens=400,
    )
    latency = round(time.perf_counter() - t0, 3)
    raw     = rsp.choices[0].message.content or ""
    if "```" in raw:
        raw = raw.split("```")[1].lstrip("json").strip()
    try:
        n = json.loads(raw)
    except json.JSONDecodeError:
        logger.error("LLM narrative parse failed preview=%s", raw[:200])
        n = {"reason": "Parse error.", "confidence": "low", "executive_summary": raw[:300]}
    usage = rsp.usage
    return {
        "reason": n.get("reason", ""), "confidence": n.get("confidence", "low"),
        "executive_summary": n.get("executive_summary", ""),
        "input_tokens":  usage.prompt_tokens     if usage else None,
        "output_tokens": usage.completion_tokens if usage else None,
        "total_tokens":  usage.total_tokens      if usage else None,
        "llm_latency_sec": latency,
    }


# ── PUBLIC API (LangGraph node entry point) ────────────────────────────────────

def run_financial_assessment(
    clerk_output: dict[str, Any],
    document_paths: dict[str, str],
    *,
    enable_llm_narrative: bool = True,
) -> dict:
    """
    Run the full financial assessment and return a KYC-pipeline-compatible report.

    Parameters
    ----------
    clerk_output    : Customer data from upstream node (full_name, declared_income,
                      employment_type, occupation, declared_monthly_expenses).
    document_paths  : {"bank_statement": "...", "itr": "...", "salary": "..."}.
    enable_llm_narrative : Set False to skip LLM call (testing / no API key).
    """
    name = clerk_output.get("full_name", "Unknown")
    logger.info("Financial assessment started customer=%s", name)

    docs = {}
    load_errors = []
    for k, v in document_paths.items():
        try:
            docs[k] = _load(v)
        except DocumentLoadError as exc:
            logger.warning("Document loading failed for %s: %s", k, exc)
            docs[k] = {}
            load_errors.append(k)

    d    = _extract(docs)

    # Run PEP/Sanctions and Adverse Media checks first
    pep_sanctions_result = check_pep_sanctions(name)
    adverse_media_result = check_adverse_media(name)

    results = {
        "pep_sanctions":       pep_sanctions_result,
        "adverse_media":       adverse_media_result,
        "income_validation":   check_income_validation(clerk_output, d),
        "source_of_funds":     check_source_of_funds(clerk_output, d),
        "aml_patterns":        check_aml_patterns(clerk_output, d),
        "debt_burden":         check_debt_burden(d, clerk_output),
        "spending_behaviour":  check_spending_behaviour(d, clerk_output),
        "profile_consistency": check_profile_consistency(clerk_output),
    }

    if load_errors:
        results["document_loading"] = {
            "tool": "document_loading",
            "status": "flagged",
            "flags": [f"FAILED_TO_LOAD_{k.upper()}" for k in load_errors],
            "risk": "HIGH",
            "msg": f"Failed to load documents: {', '.join(load_errors)}"
        }

    risk = calculate_risk(results)
    logger.info("Assessment complete customer=%s score=%.4f action=%s",
                name, risk["risk_score"], risk["recommended_action"])

    if enable_llm_narrative and LLM_API_KEY:
        try:
            narrative = _llm_narrative(results, risk)
        except Exception as exc:
            logger.error("LLM narrative failed error=%s", exc)
            narrative = {"reason": "LLM unavailable.", "confidence": "low",
                         "executive_summary": "", "input_tokens": None,
                         "output_tokens": None, "total_tokens": None, "llm_latency_sec": 0.0}
    else:
        narrative = {"reason": "", "confidence": "n/a", "executive_summary": "",
                     "input_tokens": None, "output_tokens": None, "total_tokens": None,
                     "llm_latency_sec": 0.0}

    return {
        **risk,
        "agent":             "financial_assessment",
        "timestamp":         datetime.now(timezone.utc).isoformat(),
        "customer":          name,
        "tool_results":      results,
        "reason":            narrative["reason"],
        "confidence":        narrative["confidence"],
        "executive_summary": narrative["executive_summary"],
        "_llm_tokens":  {"input": narrative["input_tokens"],
                         "output": narrative["output_tokens"],
                         "total": narrative["total_tokens"]},
        "_timings":     {"llm_latency_sec": narrative["llm_latency_sec"]},
    }

# --- Main Execution Block for Demonstration ---
if __name__ == "__main__":
    import sys
    sys.path.append(str(Path(__file__).parent / "data"))
    from generate_dummy_data import generate_dummy_data
    print("--- Running KYC/AML Risk Scoring with Dummy Data ---")

    scenarios = [
        "clean",
        "structuring_risk",
        "pep_sanction_risk",
        "adverse_media_risk",
        "missing_itr",
        "high_dti_risk",
        "high_risk_spending",
        "high_risk_country"
    ]

    all_results = []
    for s in scenarios:
        scenario_title = s.replace("_", " ").title()
        print(f"\n--- Scenario: {scenario_title} ---")
        clerk_output, document_paths = generate_dummy_data(s)
        try:
            scoring_result = run_financial_assessment(clerk_output, document_paths, enable_llm_narrative=False)
            all_results.append({"scenario": s, "result": scoring_result})
            print(json.dumps(scoring_result, indent=4))
        except DocumentLoadError as e:
            print(f"Error processing scenario {s}: {e}")
            all_results.append({"scenario": s, "error": str(e)})
        except Exception as e:
            print(f"An unexpected error occurred for scenario {s}: {e}")
            all_results.append({"scenario": s, "error": str(e)})

    print("\n--- Summary of All Scenarios ---")
    for res in all_results:
        if "error" in res:
            res_title = res["scenario"].replace("_", " ").title()
            print(f"Scenario: {res_title}, Status: Error - {res['error']}")
        else:
            res_title = res["scenario"].replace("_", " ").title()
            print(f"Scenario: {res_title}, Customer: {res['result']['customer']}, Risk Score: {res['result']['risk_score']:.2f}, Action: {res['result']['recommended_action']}")

