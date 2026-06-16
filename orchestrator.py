# orchestrator.py
# LangGraph Orchestrator — KYC Global State + 6 Sequential Nodes
# ─────────────────────────────────────────────────────────────────────────────
# Node order (dependency-driven, sequential):
#   document_processing → identity_compliance → financial_assessment
#   → enrichment → risk_fusion → decision
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import builtins
_original_print = builtins.print
def print(*args, **kwargs):
    pass

def _print_state_update(node_name: str, state_before: dict, output_changes: dict):
    def clean(val):
        return str(val).encode('ascii', errors='replace').decode('ascii')
    
    _original_print("\n" + "="*80)
    _original_print(f" CENTRAL STATE BEFORE NODE: {node_name.upper()}")
    _original_print("="*80)
    for k in sorted(state_before.keys()):
        val = state_before[k]
        if k in ("agent_messages", "ocr_results", "raw_text") or (k == "extracted_fields" and len(str(val)) > 300):
            _original_print(f"  {k}: <large data omitted>")
        else:
            _original_print(f"  {k}: {clean(val)}")
            
    _original_print("\n" + "-"*80)
    _original_print(f" CHANGES ADDED BY NODE: {node_name.upper()}")
    _original_print("-"*80)
    for k in sorted(output_changes.keys()):
        val = output_changes[k]
        if k in ("agent_messages", "ocr_results", "raw_text") or (k == "extracted_fields" and len(str(val)) > 300):
            _original_print(f"  + {k}: <large data omitted>")
        else:
            _original_print(f"  + {k}: {clean(val)}")
    _original_print("="*80 + "\n")

import os
os.environ["DEEPFACE_HOME"] = r"E:\Agentic KYC"
import time
import tempfile
import logging
from typing import Any, Dict, List, TypedDict, Optional

import cv2
import numpy as np
from langgraph.graph import StateGraph, START, END

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# GLOBAL STATE
# ══════════════════════════════════════════════════════════════════════════════

class KYCOrchestratorState(TypedDict, total=False):
    # ── Inputs ──────────────────────────────────────────────────────────────
    domain: str                          # e.g. "personal_loan"
    purpose_title: str                   # e.g. "🏦 Bank Loan Verification"
    uploaded_doc_paths: Dict[str, str]   # {doc_type_key: temp_file_path}
    selfie_path: str                     # temp path of center selfie image
    selfie_left_path: str                # temp path of left-pose selfie
    selfie_right_path: str               # temp path of right-pose selfie
    user_ip: str

    # ── Document Processing ──────────────────────────────────────────────────
    ocr_results: List[Dict]              # one entry per uploaded doc
    extracted_fields: Dict[str, Any]     # merged OCR fields from all docs
    detected_faces: List[Dict]           # face crops from docs
    doc_integrity_flags: List[str]       # integrity warning strings

    # ── Identity & Compliance ────────────────────────────────────────────────
    face_match: Dict[str, Any]
    liveness: Dict[str, Any]
    pep: Dict[str, Any]
    sanctions: Dict[str, Any]
    ip_check: Dict[str, Any]
    location: Dict[str, Any]
    compliance_risk: Dict[str, Any]      # {overall_status, risk_score, recommended_action}
    compliance_narrative: Dict[str, Any] # {reason, confidence, executive_summary}

    # ── Financial Assessment ─────────────────────────────────────────────────
    financial_results: Dict[str, Any]
    financial_risk: Dict[str, Any]

    # ── Enrichment ───────────────────────────────────────────────────────────
    current_data: Dict[str, Any]         # merged OCR + user-supplied data
    missing_attributes: List[str]
    can_be_enriched: List[str]
    need_user_input: List[str]
    enriched_data: Dict[str, Any]
    enrichment_tasks: List[Dict]
    graph_mismatches: List[str]          # field mismatches vs existing Neo4j record

    # ── Risk Fusion ──────────────────────────────────────────────────────────
    fusion_score: float
    fusion_confidence: str               # "high" | "medium" | "low"
    evidence_summary: Dict[str, Any]

    # ── Decision ─────────────────────────────────────────────────────────────
    final_verdict: str                   # "APPROVE" | "REJECT" | "HUMAN_REVIEW"
    verdict_reasons: List[str]

    # ── Agent Communication ───────────────────────────────────────────────────
    agent_messages: List[str]            # append-only narration for UI

    # ── Errors ───────────────────────────────────────────────────────────────
    errors: List[str]


def _append_msg(state: KYCOrchestratorState, msg: str) -> List[str]:
    """Returns a new list with the message appended (immutable update for LangGraph)."""
    existing = list(state.get("agent_messages") or [])
    existing.append(msg)
    return existing


def _append_error(state: KYCOrchestratorState, err: str) -> List[str]:
    existing = list(state.get("errors") or [])
    existing.append(err)
    return existing


# ══════════════════════════════════════════════════════════════════════════════
# NODE 1 — DOCUMENT PROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def document_processing_node(state: KYCOrchestratorState) -> Dict[str, Any]:
    """
    OCR + integrity checks on every uploaded document.
    Merges extracted fields from all docs into a single flat dict.
    """
    # Check if document processing was already executed in background
    if state.get("ocr_results"):
        return {
            "ocr_results": state["ocr_results"],
            "extracted_fields": state["extracted_fields"],
            "detected_faces": state["detected_faces"],
            "doc_integrity_flags": state["doc_integrity_flags"],
            "agent_messages": state.get("agent_messages", []),
            "errors": state.get("errors", []),
        }

    from document_processing import process_single_document

    doc_paths: Dict[str, str] = state.get("uploaded_doc_paths") or {}
    msgs = list(state.get("agent_messages") or [])
    errors = list(state.get("errors") or [])

    msgs.append("📄 Reading your documents — running OCR and integrity checks...")

    ocr_results: List[Dict] = []
    extracted_fields: Dict[str, Any] = {}
    detected_faces: List[Dict] = []
    integrity_flags: List[str] = []

    for doc_key, doc_path in doc_paths.items():
        if not doc_path or not os.path.exists(doc_path):
            errors.append(f"Document file missing: {doc_key}")
            continue

        doc_label = doc_key.replace("_", " ").title()
        msgs.append(f"🔍 Analysing {doc_label} — extracting fields and checking authenticity...")

        try:
            result = process_single_document(doc_path)

            if result.get("error"):
                errors.append(f"{doc_key}: {result['error']}")
                msgs.append(f"⚠️ Could not fully read {doc_label} — continuing with available data.")
            else:
                ocr_results.append(result)
                # Merge extracted fields (last doc wins for conflicts)
                for k, v in result.get("extracted_fields", {}).items():
                    if v:
                        extracted_fields[k] = v
                # Collect face crops
                detected_faces.extend(result.get("detected_faces", []))
                # Collect integrity warnings
                integrity = result.get("integrity_checks", {})
                integrity_flags.extend(integrity.get("flags", []))

                doc_type = result.get("document_type", "document")
                conf = result.get("confidence_score", 0.0)
                msgs.append(
                    f"✅ {doc_label} processed — identified as **{doc_type.upper()}** "
                    f"(confidence: {int(conf * 100)}%)"
                )

        except Exception as exc:
            logger.error("document_processing_node error doc=%s: %s", doc_key, exc)
            errors.append(f"{doc_key} processing failed: {exc}")
            msgs.append(f"⚠️ {doc_label} encountered an issue — continuing.")

    if integrity_flags:
        msgs.append(
            f"🔎 Integrity analysis complete — {len(integrity_flags)} flag(s) noted "
            f"for review: {'; '.join(integrity_flags[:2])}{'...' if len(integrity_flags) > 2 else ''}."
        )
    else:
        msgs.append("✅ Document integrity checks passed — no tampering or AI-generation signals detected.")

    res = {
        "ocr_results": ocr_results,
        "extracted_fields": extracted_fields,
        "detected_faces": detected_faces,
        "doc_integrity_flags": integrity_flags,
        "agent_messages": msgs,
        "errors": errors,
    }
    _print_state_update("document_processing", state, res)
    return res


# ══════════════════════════════════════════════════════════════════════════════
# NODE 2 — IDENTITY & COMPLIANCE
# ══════════════════════════════════════════════════════════════════════════════

def identity_compliance_node(state: KYCOrchestratorState) -> Dict[str, Any]:
    """
    Face match (doc face vs selfie), liveness, PEP/sanctions, IP, geolocation.
    Generates compliance risk score + LLM narrative.
    """
    from identity_compliance import (
        check_face_match, check_liveness,
        check_pep, check_sanctions, check_ip, check_location,
        calculate_risk, _llm_narrative,
    )

    msgs = list(state.get("agent_messages") or [])
    errors = list(state.get("errors") or [])

    selfie_path = state.get("selfie_path") or ""
    selfie_left_path = state.get("selfie_left_path") or ""
    selfie_right_path = state.get("selfie_right_path") or ""
    detected_faces = state.get("detected_faces") or []
    extracted_fields = state.get("extracted_fields") or {}
    user_ip = state.get("user_ip") or "127.0.0.1"

    print("--- [Identity & Compliance Node Start] ---")
    print(f"   [Selfie Path]: {str(selfie_path).encode('ascii', errors='replace').decode('ascii')}")
    print(f"   [User IP]: {str(user_ip).encode('ascii', errors='replace').decode('ascii')}")
    print(f"   [Detected Faces Count]: {len(detected_faces)}")
    print(f"   [Extracted Fields]: {str(extracted_fields).encode('ascii', errors='replace').decode('ascii')}")

    msgs.append("🧬 Performing biometric verification — matching your selfie against document photo...")

    # ── Load reference face from doc ────────────────────────────────────────
    ref_photo = None
    for face_info in detected_faces:
        face_path = face_info.get("face_image_path", "")
        if face_path and os.path.exists(face_path):
            ref_photo = cv2.imread(face_path)
            if ref_photo is not None:
                break

    if ref_photo is None:
        # Fallback: use the doc image itself
        doc_paths = state.get("uploaded_doc_paths") or {}
        for _, doc_path in doc_paths.items():
            if doc_path and os.path.exists(doc_path):
                ref_photo = cv2.imread(doc_path)
                if ref_photo is not None:
                    break

    if ref_photo is None:
        ref_photo = np.zeros((480, 640, 3), dtype=np.uint8)

    # ── Load selfie ──────────────────────────────────────────────────────────
    live_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    if selfie_path and os.path.exists(selfie_path):
        loaded = cv2.imread(selfie_path)
        if loaded is not None:
            live_frame = loaded

    selfie_left_img = None
    if selfie_left_path and os.path.exists(selfie_left_path):
        selfie_left_img = cv2.imread(selfie_left_path)

    selfie_right_img = None
    if selfie_right_path and os.path.exists(selfie_right_path):
        selfie_right_img = cv2.imread(selfie_right_path)

    # ── Biometric checks ─────────────────────────────────────────────────────
    face_res = check_face_match(ref_photo, live_frame)
    face_status = face_res.get("status", "error")
    print(f"   [Face Match Result]: {str(face_res).encode('ascii', errors='replace').decode('ascii')}")
    msgs.append(
        f"{'✅' if face_status == 'pass' else '⚠️'} Facial biometric match: "
        f"{'Identity confirmed' if face_status == 'pass' else 'Mismatch flagged'}"
    )

    # ── Multi-pose liveness using the three captured selfie frames ────────────
    # Load each pose image; motion variance across center→left→right proves
    # a real person moved, unlike a static photo replay attack.
    liveness_frames = []
    for lpath in (selfie_path, selfie_left_path, selfie_right_path):
        if lpath and os.path.exists(lpath):
            img = cv2.imread(lpath)
            if img is not None:
                liveness_frames.append(img)

    if not liveness_frames:
        liveness_frames = [live_frame]   # graceful fallback

    liveness_res = check_liveness(liveness_frames)
    liv_status = liveness_res.get("status", "error")
    msgs.append(
        f"{'✅' if liv_status == 'pass' else '⚠️'} Liveness detection (3-pose): "
        f"{'Live person confirmed across center, left & right poses' if liv_status == 'pass' else 'Could not confirm liveness — review required'}."
    )

    # ── Compliance screening ─────────────────────────────────────────────────
    msgs.append("🛡️ Scanning PEP and global sanctions registries...")

    name = (
        extracted_fields.get("Name")
        or extracted_fields.get("Full Name")
        or (str(extracted_fields.get("Given name", "")) + " " + str(extracted_fields.get("Surname", ""))).strip()
        or "Applicant"
    )
    nationality = extracted_fields.get("Nationality", "IN")

    print(f"   [Name used for screening]: {name.encode('ascii', errors='replace').decode('ascii')}")
    print(f"   [Nationality]: {str(nationality).encode('ascii', errors='replace').decode('ascii')}")

    pep_res = check_pep(name)
    san_res = check_sanctions(name)

    print(f"   [PEP Result]: {str(pep_res).encode('ascii', errors='replace').decode('ascii')}")
    print(f"   [Sanctions Result]: {str(san_res).encode('ascii', errors='replace').decode('ascii')}")

    pep_ok = pep_res.get("status") == "clear"
    san_ok = san_res.get("status") == "clear"
    msgs.append(
        f"{'✅' if pep_ok else '🚨'} PEP screening: {'No matches found' if pep_ok else 'Political exposure flagged'}. "
        f"{'✅' if san_ok else '🚨'} Sanctions (OFAC/UN): {'Clear' if san_ok else 'Sanctions match detected'}."
    )

    # ── Network / geo audit ──────────────────────────────────────────────────
    msgs.append("🌐 Auditing network geo-location and IP reputation...")

    ip_res = check_ip(user_ip)
    loc_res = check_location(user_ip, nationality)

    print(f"   [IP Result]: {str(ip_res).encode('ascii', errors='replace').decode('ascii')}")
    print(f"   [Location Result]: {str(loc_res).encode('ascii', errors='replace').decode('ascii')}")

    ip_ok = ip_res.get("status") == "clear"
    loc_ok = not loc_res.get("vpn_detected") and not loc_res.get("country_mismatch")
    msgs.append(
        f"{'✅' if ip_ok else '⚠️'} IP reputation: {'Clean' if ip_ok else 'Flagged IP detected'}. "
        f"{'✅' if loc_ok else '⚠️'} Geolocation: {'Consistent' if loc_ok else 'VPN or country mismatch detected'}."
    )

    # ── Risk scoring ─────────────────────────────────────────────────────────
    tool_results = {
        "liveness": liveness_res,
        "face_match": face_res,
        "pep": pep_res,
        "sanctions": san_res,
        "ip": ip_res,
        "location": loc_res,
    }
    compliance_risk = calculate_risk(tool_results)
    print(f"   [Compliance Risk Output]: {str(compliance_risk).encode('ascii', errors='replace').decode('ascii')}")

    msgs.append(
        f"📊 Identity & compliance risk score calculated: "
        f"**{compliance_risk['risk_score']:.2f}** → {compliance_risk['recommended_action']}."
    )

    # ── LLM narrative (non-blocking) ─────────────────────────────────────────
    compliance_narrative: Dict[str, Any] = {}
    try:
        compliance_narrative = _llm_narrative(tool_results, compliance_risk)
        msgs.append("📝 Compliance narrative generated for the compliance officer.")
    except Exception as exc:
        logger.warning("LLM narrative skipped: %s", exc)
        compliance_narrative = {
            "reason": "Deterministic checks completed.",
            "confidence": "medium",
            "executive_summary": f"Risk score: {compliance_risk['risk_score']}. Action: {compliance_risk['recommended_action']}.",
        }

    print(f"   [Compliance Narrative Output]: {str(compliance_narrative).encode('ascii', errors='replace').decode('ascii')}")
    print("--- [Identity & Compliance Node End] ---")

    res = {
        "face_match": face_res,
        "liveness": liveness_res,
        "pep": pep_res,
        "sanctions": san_res,
        "ip_check": ip_res,
        "location": loc_res,
        "compliance_risk": compliance_risk,
        "compliance_narrative": compliance_narrative,
        "agent_messages": msgs,
        "errors": errors,
    }
    _print_state_update("identity_compliance", state, res)
    return res


# ══════════════════════════════════════════════════════════════════════════════
# NODE 3 — FINANCIAL ASSESSMENT
# ══════════════════════════════════════════════════════════════════════════════

def financial_assessment_node(state: KYCOrchestratorState) -> Dict[str, Any]:
    """
    Runs financial assessment using declared data (no document uploads needed).
    Uses extracted_fields + enriched declared income/employment if available.
    """
    from financial_assessment import (
        check_pep_sanctions,
        check_adverse_media,
        check_profile_consistency,
        check_debt_burden,
        check_aml_patterns,
        check_source_of_funds,
        check_income_validation,
        calculate_risk as fin_calculate_risk,
    )

    msgs = list(state.get("agent_messages") or [])
    errors = list(state.get("errors") or [])
    domain = state.get("domain", "")

    msgs.append("💰 Running financial profile assessment and AML pattern analysis...")

    extracted = state.get("extracted_fields") or {}
    enriched = state.get("enriched_data") or {}
    current = {**extracted, **enriched}

    # Build clerk_output from available data
    name = (
        current.get("name")
        or current.get("Name")
        or current.get("Full Name")
        or (str(current.get("Given name", "")) + " " + str(current.get("Surname", ""))).strip()
        or "Applicant"
    )

    # Try to get declared income — may come from user-supplied enrichment data later,
    # but use what's available now (often 0, which is fine for profile_consistency + pep checks)
    declared_income = float(current.get("monthly_income", 0) or 0) * 12  # annualize monthly
    employment_type = str(current.get("employment_type", "") or "").lower().strip()
    occupation = str(current.get("occupation", "") or "").lower().strip()

    clerk_output = {
        "full_name": name,
        "declared_income": declared_income,
        "employment_type": employment_type,
        "occupation": occupation,
        "declared_monthly_expenses": 0,
    }

    # Mock extracted data (zeros since no bank statement)
    d_mock = {
        "monthly_salary": 0.0,
        "monthly_emi": float(current.get("existing_liabilities", 0) or 0),
        "cash_deposits": [],
        "transactions": [],
        "itr_annual": 0.0,
        "tax_paid": 0.0,
        "salary_monthly": 0.0,
    }

    # Print execution trace inside financial assessment node
    _original_print("\n" + "="*80)
    _original_print(" EXECUTION TRACE: FINANCIAL ASSESSMENT NODE")
    _original_print("="*80)
    _original_print(f"Inputs Received:")
    _original_print(f"  Name: {name}")
    _original_print(f"  Declared Income: {declared_income}")
    _original_print(f"  Employment Type: {employment_type}")
    _original_print(f"  Occupation: {occupation}")
    _original_print(f"  Existing Liabilities (EMI): {d_mock['monthly_emi']}")

    # Run available checks
    _original_print("Step 1: Running PEP & Sanctions check...")
    pep_san_res = check_pep_sanctions(name)
    _original_print(f"  -> Result: Status={pep_san_res.get('status')}, Flags={pep_san_res.get('flags')}, Risk={pep_san_res.get('risk')}")

    _original_print("Step 2: Running Adverse Media check...")
    adverse_res = check_adverse_media(name)
    _original_print(f"  -> Result: Status={adverse_res.get('status')}, Flags={adverse_res.get('flags')}, Risk={adverse_res.get('risk')}")

    _original_print("Step 3: Running Profile Consistency check...")
    profile_res = check_profile_consistency(clerk_output)
    _original_print(f"  -> Result: Status={profile_res.get('status')}, Plausible={profile_res.get('plausible')}, Risk={profile_res.get('risk')}")

    msgs.append(
        f"{'✅' if pep_san_res.get('status') == 'clear' else '🚨'} Financial PEP/Sanctions cross-check: "
        f"{'Clear' if pep_san_res.get('status') == 'clear' else 'Match found'}. "
        f"{'✅' if adverse_res.get('status') == 'clear' else '⚠️'} Adverse media search: "
        f"{'No records found' if adverse_res.get('status') == 'clear' else 'Records found'}."
    )

    profile_ok = profile_res.get("status") == "clear"
    msgs.append(
        f"{'✅' if profile_ok else '⚠️'} Income profile consistency: "
        f"{'Income aligns with declared occupation' if profile_ok else 'Income inconsistency flagged for review'}."
    )

    # Only run transaction-based checks if we have data (currently mock)
    fin_results = {
        "pep_sanctions": pep_san_res,
        "adverse_media": adverse_res,
        "profile_consistency": profile_res,
    }

    # Add debt burden if we have EMI data
    _original_print("Step 4: Running Debt Burden check...")
    if d_mock["monthly_emi"] > 0 or declared_income > 0:
        debt_res = check_debt_burden(d_mock, clerk_output)
        fin_results["debt_burden"] = debt_res
        dti = debt_res.get("dti_ratio")
        if dti is not None:
            msgs.append(f"📊 Debt-to-income ratio: {dti:.1%} — {debt_res.get('dti_band', 'unknown')} risk.")
        _original_print(f"  -> Result: Status={debt_res.get('status')}, DTI Ratio={dti}, Risk={debt_res.get('risk')}")
    else:
        _original_print("  -> Skipped: No liabilities or income declared.")

    financial_risk = fin_calculate_risk(fin_results)
    _original_print(f"Final Step: Calculating overall financial risk...")
    _original_print(f"  -> Result: Score={financial_risk.get('risk_score')}, Action={financial_risk.get('recommended_action')}")
    _original_print("="*80 + "\n")

    msgs.append(
        f"📊 Financial risk score: **{financial_risk['risk_score']:.2f}** → {financial_risk['recommended_action']}."
    )

    res = {
        "financial_results": fin_results,
        "financial_risk": financial_risk,
        "agent_messages": msgs,
        "errors": errors,
    }
    _print_state_update("financial_assessment", state, res)
    return res


# ══════════════════════════════════════════════════════════════════════════════
# NODE 4 — ENRICHMENT
# ══════════════════════════════════════════════════════════════════════════════

def enrichment_node(state: KYCOrchestratorState) -> Dict[str, Any]:
    """
    Analyzes missing fields per domain and auto-enriches what it can.
    Flags what still needs user input.
    """
    from enrichment_agent.config import DOMAIN_REQUIREMENTS, ENRICHMENT_CAPABLE_FIELDS
    from enrichment_agent.tools import ENRICHMENT_RESOLVERS

    msgs = list(state.get("agent_messages") or [])
    errors = list(state.get("errors") or [])
    domain = state.get("domain", "")

    msgs.append("🔗 Cross-referencing your data with external registries and enrichment sources...")

    # Build current_data from all available sources
    extracted = state.get("extracted_fields") or {}
    current_data: Dict[str, Any] = dict(state.get("current_data") or {})

    # Normalize OCR fields into canonical keys
    for key, val in extracted.items():
        if not val:
            continue
        k_lower = key.lower().strip()
        if "name" in k_lower:
            if "father" in k_lower:
                current_data["father_name"] = val
            elif "mother" in k_lower:
                current_data["mother_name"] = val
            elif "spouse" in k_lower:
                current_data["spouse_name"] = val
            elif "company" in k_lower or "business" in k_lower:
                current_data["company_name"] = val
                current_data["business_name"] = val
            else:
                current_data["name"] = val
                current_data["owner_name"] = val
        elif "dob" in k_lower or "birth" in k_lower:
            current_data["dob"] = val
        elif "pan" in k_lower:
            current_data["pan"] = val
        elif "aadhar" in k_lower or "aadhaar" in k_lower or "uid" in k_lower:
            current_data["aadhaar"] = val
        elif "address" in k_lower:
            current_data["address"] = val
        elif "dl" in k_lower or "license" in k_lower:
            current_data["dl_no"] = val
        elif "phone" in k_lower or "mobile" in k_lower:
            current_data["phone"] = val
        elif "email" in k_lower:
            current_data["email"] = val
        elif "gst" in k_lower:
            current_data["gst"] = val
        elif "cin" in k_lower:
            current_data["cin"] = val
        # Always store normalized key too
        norm_key = key.replace(" ", "_").lower()
        current_data[norm_key] = val

    # Add compliance data
    pep_res = state.get("pep") or {}
    san_res = state.get("sanctions") or {}
    face_res = state.get("face_match") or {}
    current_data["pep_status"] = "flagged" if pep_res.get("status") == "flagged" else "clear"
    current_data["sanctions_status"] = "flagged" if san_res.get("status") == "flagged" else "clear"
    if face_res.get("distance") is not None:
        current_data["face_match_score"] = round(1.0 - face_res["distance"], 4)

    if not domain or domain not in DOMAIN_REQUIREMENTS:
        errors.append(f"Unknown domain: {domain}")
        return {
            "current_data": current_data,
            "missing_attributes": [],
            "can_be_enriched": [],
            "need_user_input": [],
            "enriched_data": {},
            "enrichment_tasks": [],
            "agent_messages": msgs,
            "errors": errors,
        }

    required_fields = DOMAIN_REQUIREMENTS[domain]
    missing_attributes = []
    can_be_enriched = []
    need_user_input = []

    for field in required_fields:
        val = current_data.get(field)
        if val is None or val == "":
            missing_attributes.append(field)
            if field in ENRICHMENT_CAPABLE_FIELDS:
                can_be_enriched.append(field)
            else:
                need_user_input.append(field)

    # Run enrichment for auto-enrichable fields
    enriched_data: Dict[str, Any] = {}
    enrichment_tasks: List[Dict] = []

    for field in can_be_enriched:
        resolver = ENRICHMENT_RESOLVERS.get(field)
        if resolver:
            try:
                context = {**current_data, **enriched_data}
                resolved = resolver(context)
                enriched_data[field] = resolved
                enrichment_tasks.append({"field": field, "status": "SUCCESS", "value": resolved})
                msgs.append(f"🔍 Fetching {field.replace('_', ' ')} — retrieved from external registry.")
            except Exception as exc:
                enrichment_tasks.append({"field": field, "status": "FAILED", "error": str(exc)})
                errors.append(f"Enrichment failed for {field}: {exc}")

    successfully_enriched = [t["field"] for t in enrichment_tasks if t["status"] == "SUCCESS"]
    need_user_input_final = [f for f in need_user_input if f not in enriched_data]

    if successfully_enriched:
        enriched_labels = ", ".join(f.replace("_", " ") for f in successfully_enriched[:4])
        msgs.append(f"✅ Auto-enriched: {enriched_labels}{'...' if len(successfully_enriched) > 4 else ''}.")

    if need_user_input_final:
        field_labels = ", ".join(f.replace("_", " ") for f in need_user_input_final[:3])
        msgs.append(
            f"📋 A few details still needed to complete your profile: **{field_labels}**"
            f"{'...' if len(need_user_input_final) > 3 else ''}. I'll ask you for these shortly."
        )
    else:
        msgs.append("✅ Your profile is fully complete — all required attributes have been resolved.")

    # ── Graph-based identity cross-check ─────────────────────────────────────
    # Query Neo4j for any previous record with the same PAN / Aadhaar.
    # If found, compare key fields — mismatches flag the session as doubtful.
    graph_mismatches: List[str] = []
    try:
        from neo4j_integration import lookup_customer_from_graph, check_identity_consistency
        pan     = str(current_data.get("pan") or current_data.get("pan_number") or "")
        aadhaar = str(current_data.get("aadhaar") or current_data.get("aadhar_number") or "")
        if pan or aadhaar:
            existing = lookup_customer_from_graph(pan, aadhaar)
            if existing:
                msgs.append("🔎 Found an existing record for this identity in the knowledge graph — cross-checking details...")
                graph_mismatches = check_identity_consistency(existing, current_data)
                if graph_mismatches:
                    for m in graph_mismatches:
                        msgs.append(f"⚠️ Graph inconsistency detected: {m}")
                    msgs.append(
                        "🚨 Some submitted details do not match the stored profile. "
                        "This session has been flagged for additional review."
                    )
                    errors.append(f"Graph identity mismatch ({len(graph_mismatches)} field(s))")
                else:
                    msgs.append("✅ Identity cross-check passed — submitted details match the knowledge graph record.")
    except Exception as _ge:
        pass  # graph lookup failure must never block the KYC flow

    res = {
        "current_data": current_data,
        "missing_attributes": missing_attributes,
        "can_be_enriched": can_be_enriched,
        "need_user_input": need_user_input_final,
        "enriched_data": enriched_data,
        "enrichment_tasks": enrichment_tasks,
        "graph_mismatches": graph_mismatches,
        "agent_messages": msgs,
        "errors": errors,
    }
    _print_state_update("enrichment", state, res)
    return res


# ══════════════════════════════════════════════════════════════════════════════
# NODE 5 — RISK FUSION
# ══════════════════════════════════════════════════════════════════════════════

def risk_fusion_node(state: KYCOrchestratorState) -> Dict[str, Any]:
    """
    Weighted fusion of compliance + financial risk scores.
    Applies completeness penalty for missing attributes.
    """
    msgs = list(state.get("agent_messages") or [])
    errors = list(state.get("errors") or [])

    msgs.append("⚖️ Fusing risk signals — combining identity, compliance, and financial assessments...")

    compliance_risk = state.get("compliance_risk") or {}
    financial_risk = state.get("financial_risk") or {}
    missing = state.get("need_user_input") or []
    doc_flags = state.get("doc_integrity_flags") or []

    c_score = float(compliance_risk.get("risk_score", 0.0))
    f_score = float(financial_risk.get("risk_score", 0.0))

    # Weighted fusion: compliance is primary (70%), financial secondary (30%)
    base_score = (c_score * 0.70) + (f_score * 0.30)

    # Completeness penalty: each missing required field adds 0.03 (capped at 0.15)
    completeness_penalty = min(len(missing) * 0.03, 0.15)

    # Document integrity penalty
    integrity_penalty = min(len(doc_flags) * 0.05, 0.20)

    # Graph identity mismatch penalty: +0.10 per mismatch, capped at 0.20
    graph_mismatches = state.get("graph_mismatches") or []
    graph_mismatch_penalty = min(len(graph_mismatches) * 0.10, 0.20)
    if graph_mismatches:
        msgs.append(
            f"🚨 Graph cross-check penalty applied: {len(graph_mismatches)} field mismatch(es) "
            f"add +{graph_mismatch_penalty:.2f} to risk score."
        )

    fusion_score = min(
        round(base_score + completeness_penalty + integrity_penalty + graph_mismatch_penalty, 4),
        1.0
    )

    # Confidence: high if both scores are decisive, low if data is sparse
    data_points = len(state.get("ocr_results") or [])
    if data_points >= 1 and c_score < 0.6:
        confidence = "high"
    elif data_points >= 1:
        confidence = "medium"
    else:
        confidence = "low"

    evidence_summary = {
        "compliance_score": c_score,
        "financial_score": f_score,
        "completeness_penalty": completeness_penalty,
        "integrity_penalty": integrity_penalty,
        "graph_mismatch_penalty": graph_mismatch_penalty,
        "fusion_score": fusion_score,
        "missing_fields_count": len(missing),
        "doc_integrity_flags_count": len(doc_flags),
        "graph_mismatches_count": len(graph_mismatches),
    }

    msgs.append(
        f"📊 Risk Fusion complete — Compliance: {c_score:.2f} | Financial: {f_score:.2f} | "
        f"Fusion Score: **{fusion_score:.2f}** (Confidence: {confidence})"
    )

    res = {
        "fusion_score": fusion_score,
        "fusion_confidence": confidence,
        "evidence_summary": evidence_summary,
        "agent_messages": msgs,
        "errors": errors,
    }
    _print_state_update("risk_fusion", state, res)
    return res


# ══════════════════════════════════════════════════════════════════════════════
# NODE 6 — DECISION
# ══════════════════════════════════════════════════════════════════════════════

def decision_node(state: KYCOrchestratorState) -> Dict[str, Any]:
    """
    Applies business rules to produce final verdict: APPROVE | REJECT | HUMAN_REVIEW.
    """
    msgs = list(state.get("agent_messages") or [])
    errors = list(state.get("errors") or [])

    msgs.append("🏛️ Running business rules engine to determine final KYC decision...")

    fusion_score = float(state.get("fusion_score") or 0.0)
    compliance_risk = state.get("compliance_risk") or {}
    financial_risk = state.get("financial_risk") or {}
    face_res = state.get("face_match") or {}
    san_res = state.get("sanctions") or {}
    doc_flags = state.get("doc_integrity_flags") or []

    verdict_reasons: List[str] = []

    # ── Hard reject rules ────────────────────────────────────────────────────
    hard_reject = False

    if san_res.get("status") == "flagged":
        hard_reject = True
        verdict_reasons.append("Sanctions registry match detected (OFAC/UN)")

    if face_res.get("status") == "fail":
        hard_reject = True
        verdict_reasons.append("Facial biometric verification failed")

    if any("AI" in f or "Suspicious" in f for f in doc_flags):
        hard_reject = True
        verdict_reasons.append("Document integrity check failed — potential forgery detected")

    # ── Score-based decision ─────────────────────────────────────────────────
    if hard_reject or fusion_score >= 0.60:
        final_verdict = "REJECT"
        if not verdict_reasons:
            verdict_reasons.append(f"Overall risk score {fusion_score:.2f} exceeds rejection threshold (0.60)")
    elif fusion_score >= 0.30:
        final_verdict = "HUMAN_REVIEW"
        verdict_reasons.append(f"Risk score {fusion_score:.2f} requires manual review (threshold: 0.30–0.60)")
    else:
        final_verdict = "APPROVE"
        verdict_reasons.append(f"All checks passed with low risk score {fusion_score:.2f}")

    # ── Final message ─────────────────────────────────────────────────────────
    if final_verdict == "APPROVE":
        msgs.append(
            f"✅ **KYC Decision: APPROVED** — Your identity has been successfully verified. "
            f"All compliance, biometric, and financial checks passed. "
            f"Risk score: {fusion_score:.2f}."
        )
    elif final_verdict == "REJECT":
        reason_str = "; ".join(verdict_reasons[:2])
        msgs.append(
            f"🚨 **KYC Decision: REJECTED** — Your application could not be approved at this time. "
            f"Reason: {reason_str}. Please contact support for assistance."
        )
    else:
        msgs.append(
            f"⚠️ **KYC Decision: MANUAL REVIEW REQUIRED** — Your application has been forwarded "
            f"to our compliance team for additional review. Risk score: {fusion_score:.2f}. "
            f"You'll be contacted within 2-3 business days."
        )

    res = {
        "final_verdict": final_verdict,
        "verdict_reasons": verdict_reasons,
        "agent_messages": msgs,
        "errors": errors,
    }
    _print_state_update("decision", state, res)
    return res


# ══════════════════════════════════════════════════════════════════════════════
# BUILD THE LANGGRAPH
# ══════════════════════════════════════════════════════════════════════════════

_workflow = StateGraph(KYCOrchestratorState)

_workflow.add_node("document_processing", document_processing_node)
_workflow.add_node("identity_compliance", identity_compliance_node)
_workflow.add_node("financial_assessment", financial_assessment_node)
_workflow.add_node("enrichment", enrichment_node)
_workflow.add_node("risk_fusion", risk_fusion_node)
_workflow.add_node("decision", decision_node)

_workflow.add_edge(START, "document_processing")
_workflow.add_edge("document_processing", "identity_compliance")
_workflow.add_edge("identity_compliance", "financial_assessment")
_workflow.add_edge("financial_assessment", "enrichment")
_workflow.add_edge("enrichment", "risk_fusion")
_workflow.add_edge("risk_fusion", "decision")
_workflow.add_edge("decision", END)

kyc_orchestrator = _workflow.compile()
