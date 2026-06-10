"""
identity_compliance.py
======================
KYC Identity & Compliance — Deterministic + LLM narrative strategy.

This is the only file needed for the production KYC agent.

Architecture
------------
1. Webcam opens ONCE → KYCSession snapshot captured.
2. All six checks run deterministically (no LLM involvement in decisions).
3. Risk engine scores the results and produces the final approve/reject.
4. ONE LLM call adds a human-readable narrative for the compliance officer.

The LLM never touches risk scores or decisions — only words.

Usage
-----
    # Convenience: session handled internally
    from identity_compliance import run_kyc
    report = run_kyc(clerk_output={"full_name": "John Doe", "nationality": "IN"}, user_ip="8.8.8.8")

    # Explicit: pass your own pre-captured session
    from identity_compliance import create_kyc_session, run_kyc
    session = create_kyc_session()
    report  = run_kyc(clerk_output=..., user_ip=..., session=session)
"""

import hashlib
import ipaddress
import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import requests
from deepface import DeepFace
from dotenv import load_dotenv
from openai import OpenAI
from rapidfuzz import fuzz, process

load_dotenv()
logger = logging.getLogger(__name__)

# ── CONFIG ──────────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent / "data"

NAME_THRESHOLD  = 85    # RapidFuzz 0–100; below this = no match
LIVENESS_FRAMES = 100    # webcam frames to capture for blink analysis

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
LLM_API_KEY  = os.getenv("OPENROUTER_API_KEY", "")
LLM_MODEL    = os.getenv("LLM_MODEL", "meta-llama/llama-3.3-70b-instruct")

# ── DATA — loaded once at import ────────────────────────────────────────────────

def _load_json(name: str) -> dict:
    return json.loads((DATA_DIR / name).read_text())

def _load_bad_ips() -> set:
    return {
        line.strip()
        for line in (DATA_DIR / "bad_ips.txt").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }

_SCREENING = _load_json("screening_data.json")
_BAD_IPS   = _load_bad_ips()

# ── SESSION ──────────────────────────────────────────────────────────────────────

@dataclass
class KYCSession:
    """Single webcam capture snapshot. Passed into all checks so the camera opens once."""
    reference_photo: np.ndarray   # passport / ID photo (BGR)
    live_frame:      np.ndarray   # last captured frame (for face match)
    frames:          list          # all 30 frames (for liveness blink analysis)


def create_kyc_session() -> KYCSession:
    """
    Open the webcam once, capture frames, close it, and return a KYCSession.
    This is the ONLY place in the codebase that opens the webcam.
    """
    # Load reference photo from data/
    ref = None
    for ext in ("jpg", "jpeg", "png"):
        p = DATA_DIR / f"reference_photo.{ext}"
        if p.exists():
            ref = cv2.imread(str(p))
            break
    if ref is None:
        raise FileNotFoundError(f"No reference_photo.jpg/png in {DATA_DIR}")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam — check camera permissions.")

    for _ in range(5):          # discard first frames (auto-exposure settling)
        cap.read()

    print("[KYC] Blink naturally and keep your face in frame...")
    frames: list = []
    while len(frames) < LIVENESS_FRAMES:
        ret, frame = cap.read()
        if ret:
            frames.append(frame)
            cv2.imshow("KYC Capture — blink naturally", frame)
            cv2.waitKey(80)

    cap.release()
    cv2.destroyAllWindows()

    if not frames:
        raise RuntimeError("No frames captured from webcam.")

    return KYCSession(reference_photo=ref, live_frame=frames[-1], frames=frames)


# ── CHECKS ───────────────────────────────────────────────────────────────────────

def _fuzzy_match(query: str, records: list) -> list:
    """Return records whose 'name' field fuzzy-matches query above NAME_THRESHOLD."""
    names = [r["name"].upper() for r in records]
    hits  = process.extract(query.upper(), names, scorer=fuzz.token_sort_ratio, limit=3)
    return [records[i] | {"score": s} for _, s, i in hits if s >= NAME_THRESHOLD]


def check_liveness(frames: list) -> dict:
    """
    Blink detection via dlib EAR (Eye Aspect Ratio).
    Falls back to motion-variance when dlib is not installed.
    Returns: {tool, status, blinks, method, risk}
    """
    try:
        blinks, method = 0, "motion_variance"
        try:
            import dlib
            from scipy.spatial.distance import euclidean

            pred_path = DATA_DIR / "shape_predictor_68_face_landmarks.dat"
            if not pred_path.exists():
                raise FileNotFoundError(str(pred_path))

            detector  = dlib.get_frontal_face_detector()
            predictor = dlib.shape_predictor(str(pred_path))
            EAR_THRESH, EAR_CONSEC = 0.25, 2

            def _ear(pts):
                return (euclidean(pts[1], pts[5]) + euclidean(pts[2], pts[4])) / (2.0 * euclidean(pts[0], pts[3]))

            below = 0
            for frame in frames:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                for face in detector(gray, 0):
                    shape = predictor(gray, face)
                    pts   = np.array([[shape.part(i).x, shape.part(i).y] for i in range(68)])
                    avg   = (_ear(pts[36:42]) + _ear(pts[42:48])) / 2.0
                    if avg < EAR_THRESH:
                        below += 1
                    elif below >= EAR_CONSEC:
                        blinks += 1
                        below = 0
            method = "dlib_EAR"

        except ImportError:
            # Motion variance fallback — a live face produces micro-movement; a photo does not.
            grays    = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(float) for f in frames]
            diffs    = [np.abs(grays[i+1] - grays[i]).mean() for i in range(len(grays)-1)]
            variance = float(np.var(diffs))
            blinks   = 1 if variance > 0.5 else 0

        passed = blinks >= 1
        return {"tool": "liveness", "status": "pass" if passed else "fail",
                "blinks": blinks, "method": method, "risk": "LOW" if passed else "HIGH"}

    except Exception as exc:
        logger.error("check_liveness failed: %s", exc)
        return {"tool": "liveness", "status": "error", "msg": str(exc)}


def check_face_match(reference: np.ndarray, live: np.ndarray) -> dict:
    """
    ArcFace cosine distance via DeepFace. distance < threshold = PASS.
    Returns: {tool, status, distance, threshold, risk}
    """
    try:
        result    = DeepFace.verify(img1_path=live, img2_path=reference,
                                    model_name="ArcFace", detector_backend="retinaface",
                                    enforce_detection=True, distance_metric="cosine")
        distance  = round(result["distance"],  4)
        threshold = round(result["threshold"], 4)   # DeepFace's actual cutoff (~0.6717)
        passed    = result["verified"]               # True when distance < threshold
        return {"tool": "face_match", "status": "pass" if passed else "fail",
                "distance": distance, "threshold": threshold, "risk": "LOW" if passed else "HIGH"}

    except Exception as exc:
        logger.error("check_face_match failed: %s", exc)
        return {"tool": "face_match", "status": "error", "msg": str(exc)}


def check_pep(name: str) -> dict:
    """Fuzzy PEP list screen. Returns: {tool, status, query, matches, risk}"""
    try:
        hits = _fuzzy_match(name, _SCREENING["pep"])
        return {"tool": "pep_screening", "status": "flagged" if hits else "clear",
                "query": name, "matches": hits, "risk": "HIGH" if hits else "LOW"}
    except Exception as exc:
        logger.error("check_pep failed: %s", exc)
        return {"tool": "pep_screening", "status": "error", "msg": str(exc)}


def check_sanctions(name: str) -> dict:
    """OFAC + UN sanctions fuzzy screen. Returns: {tool, status, query, ofac_matches, un_matches, risk}"""
    try:
        ofac = _fuzzy_match(name, _SCREENING["ofac"])
        un   = _fuzzy_match(name, _SCREENING["un_sanctions"])
        return {"tool": "sanctions_screening", "status": "flagged" if ofac or un else "clear",
                "query": name, "ofac_matches": ofac, "un_matches": un,
                "risk": "CRITICAL" if (ofac or un) else "LOW"}
    except Exception as exc:
        logger.error("check_sanctions failed: %s", exc)
        return {"tool": "sanctions_screening", "status": "error", "msg": str(exc)}


def check_ip(ip: str) -> dict:
    """
    Known-bad IP check + private/loopback detection.
    IP is never logged — only a 12-char SHA-256 prefix is stored.
    Returns: {tool, status, ip_hash, flags, risk}
    """
    try:
        ip     = ip.strip()
        obj    = ipaddress.ip_address(ip)
        flags  = []
        if obj.is_private or obj.is_loopback:
            flags.append("PRIVATE_OR_LOOPBACK")
        if ip in _BAD_IPS:
            flags.append("ON_BLACKLIST")
        risk = "HIGH" if "ON_BLACKLIST" in flags else ("MEDIUM" if flags else "LOW")
        return {"tool": "ip_blacklist", "status": "flagged" if flags else "clear",
                "ip_hash": hashlib.sha256(ip.encode()).hexdigest()[:12], "flags": flags, "risk": risk}
    except Exception as exc:
        logger.error("check_ip failed: %s", exc)
        return {"tool": "ip_blacklist", "status": "error", "msg": str(exc)}


def check_location(ip: str, declared_country: str) -> dict:
    """
    ip-api.com geolocation + VPN/proxy detection + country mismatch.
    Returns: {tool, status, resolved, declared_country, vpn_detected, country_mismatch, flags, risk}
    """
    try:
        ip       = ip.strip()
        declared = declared_country.strip().upper()
        geo      = requests.get(
            f"http://ip-api.com/json/{ip}",
            params={"fields": "status,country,countryCode,isp,proxy,hosting"},
            timeout=5,
        ).json()

        if geo.get("status") != "success":
            return {"tool": "location", "status": "error",
                    "msg": f"ip-api.com: {geo.get('message', 'unknown')}"}

        resolved = geo.get("countryCode", "").upper()
        is_vpn   = geo.get("proxy", False) or geo.get("hosting", False)
        mismatch = bool(declared and resolved and declared != resolved)
        flags    = (["VPN_OR_PROXY"] if is_vpn else []) + (["COUNTRY_MISMATCH"] if mismatch else [])
        risk     = "HIGH" if (is_vpn and mismatch) else ("MEDIUM" if flags else "LOW")

        return {"tool": "location", "status": "flagged" if flags else "clear",
                "resolved": {"country": geo.get("country"), "code": resolved, "isp": geo.get("isp")},
                "declared_country": declared, "vpn_detected": is_vpn, "country_mismatch": mismatch,
                "flags": flags, "risk": risk}

    except Exception as exc:
        logger.error("check_location failed: %s", exc)
        return {"tool": "location", "status": "error", "msg": str(exc)}


# ── RISK ENGINE ──────────────────────────────────────────────────────────────────

def calculate_risk(results: dict) -> dict:
    """
    Deterministic risk scoring from check results. Source of truth — the LLM never alters this.

    Scoring:  liveness fail +0.40 | face_match fail +0.40 | sanctions flagged +0.50
              pep flagged +0.30   | ip blacklisted +0.20  | vpn +0.10 | mismatch +0.15
    Thresholds: >= 0.60 → REJECT | >= 0.30 → HUMAN_REVIEW | < 0.30 → APPROVE
    """
    lv  = results.get("liveness",   {})
    fm  = results.get("face_match", {})
    pep = results.get("pep",        {})
    san = results.get("sanctions",  {})
    ip  = results.get("ip",         {})
    loc = results.get("location",   {})

    score = 0.0
    if lv.get("status")  == "fail":    score += 0.40
    if fm.get("status")  == "fail":    score += 0.40
    if san.get("status") == "flagged": score += 0.50
    if pep.get("status") == "flagged": score += 0.30
    if "ON_BLACKLIST" in ip.get("flags", []): score += 0.20
    if loc.get("vpn_detected"):        score += 0.10
    if loc.get("country_mismatch"):    score += 0.15
    score = min(round(score, 4), 1.0)

    if lv.get("status") == "fail" or fm.get("status") == "fail" or san.get("status") == "flagged":
        overall = "FAIL"
    elif pep.get("status") == "flagged":
        overall = "ESCALATE"
    else:
        overall = "PASS"

    action = "REJECT" if score >= 0.60 else ("HUMAN_REVIEW" if score >= 0.30 else "APPROVE")
    return {"overall_status": overall, "risk_score": score, "recommended_action": action}


# ── LLM NARRATIVE ─────────────────────────────────────────────────────────────────

_NARRATIVE_SYSTEM = """\
You are a compliance analyst assistant. You receive structured KYC check results
and a deterministic risk assessment that has already been computed.

Produce a brief, human-readable narrative for the compliance officer — nothing more.
Do NOT alter the risk score or the decision.

Respond ONLY with a valid JSON object (no markdown, no code fences):
{
  "reason": "<one concise sentence — primary risk factor or why applicant passes>",
  "confidence": "high|medium|low",
  "executive_summary": "<two to three sentences for a compliance officer>"
}"""


def _llm_narrative(results: dict, risk: dict) -> dict:
    """
    Single LLM call for a compliance narrative. Risk numbers come from calculate_risk().
    Returns {reason, confidence, executive_summary, input_tokens, output_tokens, total_tokens, llm_latency_sec}.
    """
    client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)

    # Send only what the LLM needs — statuses and flags, not full raw results.
    payload = {
        "risk_score":         risk["risk_score"],
        "overall_status":     risk["overall_status"],
        "recommended_action": risk["recommended_action"],
        "check_statuses":     {k: v.get("status") for k, v in results.items()},
        "flags": {
            "vpn_detected":      results.get("location", {}).get("vpn_detected"),
            "country_mismatch":  results.get("location", {}).get("country_mismatch"),
            "ip_flags":          results.get("ip", {}).get("flags", []),
            "pep_matches":       len(results.get("pep", {}).get("matches", [])),
            "sanctions_matches": (
                len(results.get("sanctions", {}).get("ofac_matches", []))
                + len(results.get("sanctions", {}).get("un_matches", []))
            ),
        },
    }

    t0       = time.perf_counter()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": _NARRATIVE_SYSTEM},
            {"role": "user",   "content": "KYC results:\n" + json.dumps(payload, indent=2)},
        ],
        temperature=0.0,
        max_tokens=400,
    )
    latency = round(time.perf_counter() - t0, 3)

    raw = response.choices[0].message.content or ""
    if "```" in raw:
        raw = raw.split("```")[1].lstrip("json").strip()

    usage = response.usage
    try:
        narrative = json.loads(raw)
    except json.JSONDecodeError:
        logger.error("LLM narrative parse failed: %s", raw[:200])
        narrative = {"reason": "Parse error.", "confidence": "low", "executive_summary": raw[:500]}

    return {
        "reason":            narrative.get("reason", ""),
        "confidence":        narrative.get("confidence", "low"),
        "executive_summary": narrative.get("executive_summary", ""),
        "input_tokens":      usage.prompt_tokens     if usage else None,
        "output_tokens":     usage.completion_tokens if usage else None,
        "total_tokens":      usage.total_tokens      if usage else None,
        "llm_latency_sec":   latency,
    }


# ── MAIN API ─────────────────────────────────────────────────────────────────────

def run_kyc(
    clerk_output: dict,
    user_ip: str,
    session: KYCSession | None = None,
) -> dict:
    """
    Run the full KYC pipeline and return a complete compliance report.

    Parameters
    ----------
    clerk_output : {"full_name": str, "nationality": str (ISO-3166 alpha-2)}
    user_ip      : User's IP address string.
    session      : Pre-captured KYCSession. If None, the webcam is opened here.
                   Pass an explicit session when you want to reuse a single capture
                   (e.g. testing or integration scenarios where the webcam opened earlier).

    Returns
    -------
    dict with:
        overall_status       : PASS | FAIL | ESCALATE
        risk_score           : float 0.0–1.0  (deterministic)
        recommended_action   : APPROVE | REJECT | HUMAN_REVIEW  (deterministic)
        reason               : str  (LLM narrative)
        confidence           : high | medium | low  (LLM)
        executive_summary    : str  (LLM narrative)
        tool_results         : dict  {liveness, face_match, pep, sanctions, ip, location}
        customer, agent, timestamp : metadata
        _llm_tokens          : {input, output, total}
        _timings             : {llm_latency_sec}
    """
    if session is None:
        session = create_kyc_session()

    name    = clerk_output.get("full_name", "")
    country = clerk_output.get("nationality", "IN").upper()

    logger.info("KYC run started — customer=%s", name)

    # All six checks run deterministically — LLM has no involvement here
    results = {
        "liveness":   check_liveness(session.frames),
        "face_match": check_face_match(session.reference_photo, session.live_frame),
        "pep":        check_pep(name),
        "sanctions":  check_sanctions(name),
        "ip":         check_ip(user_ip),
        "location":   check_location(user_ip, country),
    }

    risk      = calculate_risk(results)
    narrative = _llm_narrative(results, risk)

    logger.info("KYC complete — risk=%.4f decision=%s", risk["risk_score"], risk["recommended_action"])

    return {
        **risk,
        "agent":             "deterministic_llm",
        "timestamp":         datetime.now(timezone.utc).isoformat(),
        "customer":          name,
        "tool_results":      results,
        "reason":            narrative["reason"],
        "confidence":        narrative["confidence"],
        "executive_summary": narrative["executive_summary"],
        "_llm_tokens": {
            "input":  narrative["input_tokens"],
            "output": narrative["output_tokens"],
            "total":  narrative["total_tokens"],
        },
        "_timings": {"llm_latency_sec": narrative["llm_latency_sec"]},
    }
