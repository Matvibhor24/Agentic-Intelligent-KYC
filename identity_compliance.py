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

# Prevent TensorFlow/Keras from trying to access ~/.keras/keras.json outside workspace sandbox
os.environ["KERAS_HOME"] = str(Path(__file__).parent / ".keras")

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
LLM_API_KEY  = os.getenv("LLM_EMPTY_KEY", "")
LLM_MODEL    = os.getenv("LLM_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free")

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
    selfie_center:   np.ndarray | None = None
    selfie_left:     np.ndarray | None = None
    selfie_right:    np.ndarray | None = None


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


# ── DOCUMENT CONSISTENCY HELPERS ─────────────────────────────────────────────────

ADDRESS_MATCH_THRESHOLD = 80   # fuzzy threshold for free-text address fields

_DATE_FORMATS = ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%m/%d/%Y")

# Canonical field → list of aliases seen across all document types from the Dolphin agent.
# First alias that is present in extracted_fields wins. Order matters: prefer the more
# specific / unambiguous alias first.
_FIELD_ALIASES: dict[str, list[str]] = {
    "name": [
        "Given name", "Surname",     # passport (combined below)
        "Name", "Full Name",         # drivers_license, aadhaar, utility_bill, pan
    ],
    "date_of_birth": [
        "Date of Birth", "DOB",      # passport / pan vs aadhaar
    ],
    "sex": [
        "Sex", "Gender",             # passport vs aadhaar
    ],
    "address": [
        "Address",                   # shared by most document types
    ],
}


def _find_doc_image(name_stem: str) -> str | None:
    """Return the first matching image path for a given filename stem, or None."""
    for ext in ("jpg", "jpeg", "png"):
        p = DATA_DIR / f"{name_stem}.{ext}"
        if p.exists():
            return str(p)
    return None


def _extract_canonical_field(fields: dict, canonical: str) -> str | None:
    """
    Resolve one canonical field name from a document's extracted_fields dict.

    Passport names are stored as two fields ("Given name", "Surname") so they
    are joined here. All other fields use a simple alias lookup.
    """
    if canonical == "name":
        # Passport: combine Given name + Surname into one comparable string
        given   = fields.get("Given name", "").strip()
        surname = fields.get("Surname", "").strip()
        if given or surname:
            return f"{given} {surname}".strip()
        # All other docs: fall through to generic aliases
    for alias in _FIELD_ALIASES.get(canonical, []):
        val = fields.get(alias)
        if val and str(val).strip():
            return str(val).strip()
    return None


def _normalize_date(raw: str | None) -> str | None:
    """Parse common date formats into ISO YYYY-MM-DD string, or None if unparseable."""
    if not raw:
        return None
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(raw.strip(), fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None  # unrecognised format — treated as missing for comparison


def _normalize_sex(raw: str | None) -> str | None:
    """Normalise sex/gender field to M / F / OTHER, or None if missing."""
    if not raw:
        return None
    val = raw.strip().upper()
    if val in ("M", "MALE"):
        return "M"
    if val in ("F", "FEMALE"):
        return "F"
    return "OTHER"


def _compare_fuzzy_field(
    field_name: str,
    values: dict,
    threshold: int,
    mismatches: list,
    flags: list,
    flag_code: str,
) -> None:
    """
    Compare every (doc_a, doc_b) pair for a fuzzy-matched text field (name, address).
    Appends a structured entry to mismatches and flag_code to flags on failure.
    """
    docs = list(values.keys())
    flagged = False
    for i in range(len(docs)):
        for j in range(i + 1, len(docs)):
            a_doc, b_doc = docs[i], docs[j]
            a_val, b_val = values[a_doc], values[b_doc]
            score = fuzz.token_sort_ratio(a_val.upper(), b_val.upper())
            if score < threshold:
                mismatches.append(
                    f"{field_name}_mismatch: {a_doc}='{a_val}' vs {b_doc}='{b_val}' (similarity={score})"
                )
                flagged = True
    if flagged and flag_code not in flags:
        flags.append(flag_code)


def _compare_exact_field(
    field_name: str,
    values: dict,
    mismatches: list,
    flags: list,
    flag_code: str,
) -> None:
    """
    Compare every (doc_a, doc_b) pair for an exact-match field (date_of_birth, sex).
    Appends a structured entry to mismatches and flag_code to flags on failure.
    """
    docs = list(values.keys())
    flagged = False
    for i in range(len(docs)):
        for j in range(i + 1, len(docs)):
            a_doc, b_doc = docs[i], docs[j]
            a_val, b_val = values[a_doc], values[b_doc]
            if a_val != b_val:
                mismatches.append(
                    f"{field_name}_mismatch: {a_doc}='{a_val}' vs {b_doc}='{b_val}'"
                )
                flagged = True
    if flagged and flag_code not in flags:
        flags.append(flag_code)


def _calculate_pose_ratio(img: np.ndarray) -> float | None:
    """
    Detect the face and calculate the pose ratio using eye-nose landmarks.
    Ratio = (nose_x - left_eye_x) / (right_eye_x - left_eye_x).
    Returns ratio if successful, or None on failure.
    """
    if img is None or img.size == 0:
        return None
    try:
        import dlib
        pred_path = DATA_DIR / "shape_predictor_68_face_landmarks.dat"
        if not pred_path.exists():
            return None

        detector = dlib.get_frontal_face_detector()
        predictor = dlib.shape_predictor(str(pred_path))

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = detector(gray, 0)
        if not faces:
            return None

        # Analyze the largest detected face
        face = max(faces, key=lambda f: (f.right() - f.left()) * (f.bottom() - f.top()))
        shape = predictor(gray, face)

        # Left eye center (avg of landmarks 36 to 41)
        left_eye_x = float(np.mean([shape.part(j).x for j in range(36, 42)]))
        # Right eye center (avg of landmarks 42 to 47)
        right_eye_x = float(np.mean([shape.part(j).x for j in range(42, 48)]))
        # Nose tip landmark (30)
        nose_x = float(shape.part(30).x)

        d_total = right_eye_x - left_eye_x
        if d_total == 0:
            return None

        return (nose_x - left_eye_x) / d_total
    except Exception as e:
        logger.warning("Pose ratio calculation failed: %s", e)
        return None


def check_liveness(
    frames: list,
    selfie_center: np.ndarray | None = None,
    selfie_left: np.ndarray | None = None,
    selfie_right: np.ndarray | None = None
) -> dict:
    """
    Blink detection via dlib EAR (Eye Aspect Ratio) or multi-pose face alignment verification.
    Falls back to motion-variance when dlib is not installed.
    Returns: {tool, status, method, risk, msg, ...}
    """
    # ── Multi-pose movement verification ──
    if selfie_center is not None and selfie_left is not None and selfie_right is not None:
        try:
            r_center = _calculate_pose_ratio(selfie_center)
            r_left = _calculate_pose_ratio(selfie_left)
            r_right = _calculate_pose_ratio(selfie_right)

            if r_center is None or r_left is None or r_right is None:
                return {
                    "tool": "liveness",
                    "status": "fail",
                    "method": "dlib_multiview_pose",
                    "risk": "HIGH",
                    "msg": f"Face or landmarks not detected in all three poses: Center={r_center}, Left={r_left}, Right={r_right}"
                }

            # Verify head pose ratios:
            # 1. Center face should be balanced
            center_ok = (0.40 <= r_center <= 0.60)
            # 2. Left and Right should deviate in opposite directions from center
            opposite_dev = (r_left - r_center) * (r_right - r_center) < 0
            # 3. Total rotation difference between Left and Right should be significant
            pose_diff = abs(r_left - r_right)
            movement_ok = (pose_diff >= 0.08)

            passed = center_ok and opposite_dev and movement_ok
            msg = f"Multi-angle check complete. Ratios: Center={r_center:.3f}, Left={r_left:.3f}, Right={r_right:.3f}. Pose difference: {pose_diff:.3f}."

            if passed:
                return {
                    "tool": "liveness",
                    "status": "pass",
                    "method": "dlib_multiview_pose",
                    "center_ratio": round(r_center, 4),
                    "left_ratio": round(r_left, 4),
                    "right_ratio": round(r_right, 4),
                    "pose_diff": round(pose_diff, 4),
                    "risk": "LOW",
                    "msg": msg
                }
            else:
                detailed_fail = []
                if not center_ok:
                    detailed_fail.append("Center face not aligned directly to camera")
                if not opposite_dev:
                    detailed_fail.append("Did not detect opposite head turns (left vs right)")
                if not movement_ok:
                    detailed_fail.append("Insufficient head movement rotation")
                return {
                    "tool": "liveness",
                    "status": "fail",
                    "method": "dlib_multiview_pose",
                    "center_ratio": round(r_center, 4),
                    "left_ratio": round(r_left, 4),
                    "right_ratio": round(r_right, 4),
                    "pose_diff": round(pose_diff, 4),
                    "risk": "HIGH",
                    "msg": f"Liveness check failed: {'; '.join(detailed_fail)}. Details: {msg}"
                }
        except Exception as exc:
            logger.error("Pose-based check_liveness failed: %s", exc)

    # ── Fallback to Blink EAR or Motion Variance ──
    if not frames or len(frames) < 2:
        return {
            "tool": "liveness",
            "status": "fail",
            "blinks": 0,
            "method": "none",
            "risk": "HIGH",
            "msg": "Single frame or empty input provided. Blink/motion detection requires a video sequence."
        }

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

        except (ImportError, FileNotFoundError) as e:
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


def check_document_photo_match(reference: np.ndarray) -> dict:
    """
    Cross-check the passport reference photo against the Aadhaar card photo on disk.

    Uses the identical ArcFace/retinaface pipeline as check_face_match so both
    biometric checks share the same accuracy characteristics and threshold.
    The Aadhaar image is auto-discovered from the data directory (adhar.jpg/png).

    Returns: {tool, status, distance, threshold, risk, [msg on error]}
    """
    doc_path = _find_doc_image("adhar")
    if doc_path is None:
        return {
            "tool": "doc_photo_match",
            "status": "error",
            "msg": f"Aadhaar image not found in {DATA_DIR} — expected adhar.jpg/jpeg/png",
            "risk": "HIGH",
        }

    doc_img = cv2.imread(doc_path)
    if doc_img is None:
        return {
            "tool": "doc_photo_match",
            "status": "error",
            "msg": f"cv2 could not read image at {doc_path}",
            "risk": "HIGH",
        }

    try:
        result    = DeepFace.verify(
            img1_path=reference,
            img2_path=doc_img,
            model_name="ArcFace",
            detector_backend="retinaface",
            enforce_detection=True,
            distance_metric="cosine",
        )
        distance  = round(result["distance"],  4)
        threshold = round(result["threshold"], 4)
        passed    = result["verified"]
        return {
            "tool":      "doc_photo_match",
            "status":    "pass" if passed else "fail",
            "distance":  distance,
            "threshold": threshold,
            "risk":      "LOW" if passed else "HIGH",
        }
    except Exception as exc:
        logger.error("check_document_photo_match failed error=%s", exc)
        return {"tool": "doc_photo_match", "status": "error", "msg": str(exc), "risk": "HIGH"}


def check_document_consistency(dolphin_output: list[dict]) -> dict:
    """
    Cross-validate name, date_of_birth, sex, and address across every document
    returned by the Dolphin processing agent.

    The Dolphin output is a JSON list where each element has:
        document_type   : str   ("passport", "Aadhar", "drivers_license", …)
        extracted_fields: dict  (heterogeneous key names per doc type)

    Field names differ across document types (e.g. "Sex" on passport vs "Gender"
    on Aadhaar). _FIELD_ALIASES and _extract_canonical_field normalise them into
    four canonical fields before comparison, so the comparison logic stays clean.

    Comparison rules:
        name           — fuzzy (token_sort_ratio >= NAME_THRESHOLD=85); OCR and
                          spelling variants are expected.
        date_of_birth  — exact after ISO normalisation; format differences only.
        sex            — exact after normalisation to M / F / OTHER.
        address        — fuzzy (token_sort_ratio >= ADDRESS_MATCH_THRESHOLD=80);
                          abbreviations and line-break differences are expected.

    Returns:
        {tool, status, fields_checked, documents_compared, mismatches, flags, risk}
    """
    mismatches: list[str] = []
    flags:      list[str] = []

    # Build a {doc_label: {canonical_field: normalised_value}} mapping.
    # doc_label is "<document_type> (<file_name>)" so mismatches are readable.
    canonical_docs: dict[str, dict[str, str]] = {}
    for doc in dolphin_output:
        doc_type  = doc.get("document_type", "unknown")
        file_name = doc.get("file_name", "")
        label     = f"{doc_type} ({file_name})"
        fields    = doc.get("extracted_fields", {})

        canonical_docs[label] = {
            "name":          _extract_canonical_field(fields, "name"),
            "date_of_birth": _normalize_date(_extract_canonical_field(fields, "date_of_birth")),
            "sex":           _normalize_sex(_extract_canonical_field(fields, "sex")),
            "address":       _extract_canonical_field(fields, "address"),
        }

    doc_labels = list(canonical_docs.keys())

    # -- name (fuzzy) --
    name_values = {lbl: d["name"] for lbl, d in canonical_docs.items() if d["name"]}
    _compare_fuzzy_field("name", name_values, NAME_THRESHOLD, mismatches, flags, "NAME_MISMATCH")

    # -- date_of_birth (exact after ISO normalisation) --
    dob_values = {lbl: d["date_of_birth"] for lbl, d in canonical_docs.items() if d["date_of_birth"]}
    _compare_exact_field("date_of_birth", dob_values, mismatches, flags, "DOB_MISMATCH")

    # -- sex (exact after M/F/OTHER normalisation) --
    sex_values = {lbl: d["sex"] for lbl, d in canonical_docs.items() if d["sex"]}
    _compare_exact_field("sex", sex_values, mismatches, flags, "SEX_MISMATCH")

    # -- address (fuzzy) --
    addr_values = {lbl: d["address"] for lbl, d in canonical_docs.items() if d["address"]}
    _compare_fuzzy_field(
        "address", addr_values, ADDRESS_MATCH_THRESHOLD, mismatches, flags, "ADDRESS_MISMATCH"
    )

    is_flagged = bool(mismatches)
    return {
        "tool":               "document_consistency",
        "status":             "flagged" if is_flagged else "clear",
        "fields_checked":     ["name", "date_of_birth", "sex", "address"],
        "documents_compared": doc_labels,
        "mismatches":         mismatches,
        "flags":              flags,
        "risk":               "HIGH" if is_flagged else "LOW",
    }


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

    Scoring:  liveness fail +0.40       | face_match fail +0.40      | sanctions flagged +0.50
              pep flagged +0.30         | ip blacklisted +0.20       | vpn +0.10
              country_mismatch +0.15    | doc_photo_match fail +0.40 | doc_consistency flagged +0.35
    Thresholds: >= 0.60 → REJECT | >= 0.30 → HUMAN_REVIEW | < 0.30 → APPROVE
    """
    lv  = results.get("liveness",             {})
    fm  = results.get("face_match",           {})
    pep = results.get("pep",                  {})
    san = results.get("sanctions",            {})
    ip  = results.get("ip",                   {})
    loc = results.get("location",             {})
    dpm = results.get("doc_photo_match",      {})   # passport ref vs Aadhaar card photo
    dc  = results.get("document_consistency", {})   # Dolphin cross-document field check

    # Check for any exceptions/errors in compliance tool runs to prevent security bypasses
    has_errors = any(v.get("status") == "error" for v in results.values() if isinstance(v, dict))
    error_count = sum(1 for v in results.values() if isinstance(v, dict) and v.get("status") == "error")

    score = 0.0
    if lv.get("status")  == "fail":            score += 0.40
    if fm.get("status")  == "fail":            score += 0.40
    if san.get("status") == "flagged":         score += 0.50
    if pep.get("status") == "flagged":         score += 0.30
    if "ON_BLACKLIST" in ip.get("flags", []): score += 0.20
    if loc.get("vpn_detected"):                score += 0.10
    if loc.get("country_mismatch"):            score += 0.15
    if dpm.get("status") == "fail":            score += 0.40
    if dc.get("status")  == "flagged":         score += 0.35

    # Penalize for execution errors to force review
    score += error_count * 0.30
    score = min(round(score, 4), 1.0)

    # Any hard biometric failure or document-field tampering indicator → FAIL
    hard_fail = (
        lv.get("status")  == "fail"
        or fm.get("status")  == "fail"
        or san.get("status") == "flagged"
        or dpm.get("status") == "fail"
        or dc.get("status")  == "flagged"
    )
    if hard_fail:
        overall = "FAIL"
    elif pep.get("status") == "flagged" or has_errors:
        overall = "ESCALATE"
    else:
        overall = "PASS"

    action = "REJECT" if score >= 0.60 else ("HUMAN_REVIEW" if (score >= 0.30 or has_errors) else "APPROVE")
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
            "vpn_detected":               results.get("location", {}).get("vpn_detected"),
            "country_mismatch":           results.get("location", {}).get("country_mismatch"),
            "ip_flags":                   results.get("ip", {}).get("flags", []),
            "pep_matches":                len(results.get("pep", {}).get("matches", [])),
            "sanctions_matches":          (
                len(results.get("sanctions", {}).get("ofac_matches", []))
                + len(results.get("sanctions", {}).get("un_matches", []))
            ),
            "doc_photo_match_status":     results.get("doc_photo_match", {}).get("status"),
            "doc_consistency_mismatches": results.get("document_consistency", {}).get("mismatches", []),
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
    dolphin_output: list[dict] | None = None,
) -> dict:
    """
    Run the full KYC pipeline and return a complete compliance report.

    Parameters
    ----------
    clerk_output   : {"full_name": str, "nationality": str (ISO-3166 alpha-2)}
    user_ip        : User's IP address string.
    session        : Pre-captured KYCSession. If None, the webcam is opened here.
    dolphin_output : JSON list from the Dolphin processing agent — one dict per
                     document, each with keys:
                       file_name, document_type, extracted_fields, detected_faces, …
                     When supplied, two additional checks are executed:
                       doc_photo_match      — passport reference vs Aadhaar photo on disk
                       document_consistency — cross-field validation (name, DOB, sex, address)
                     Omit (or pass None) to skip both; existing callers are unaffected.

    Returns
    -------
    dict with:
        overall_status       : PASS | FAIL | ESCALATE
        risk_score           : float 0.0–1.0  (deterministic)
        recommended_action   : APPROVE | REJECT | HUMAN_REVIEW  (deterministic)
        reason               : str  (LLM narrative)
        confidence           : high | medium | low  (LLM)
        executive_summary    : str  (LLM narrative)
        tool_results         : dict  {liveness, face_match, pep, sanctions, ip, location,
                                      doc_photo_match*, document_consistency*}  (* when enabled)
        customer, agent, timestamp : metadata
        _llm_tokens          : {input, output, total}
        _timings             : {llm_latency_sec}
    """
    if session is None:
        session = create_kyc_session()

    name    = clerk_output.get("full_name", "")
    country = clerk_output.get("nationality", "IN").upper()

    logger.info("KYC run started customer=%s", name)

    # Core deterministic checks — LLM has no involvement here
    results = {
        "liveness":   check_liveness(session.frames),
        "face_match": check_face_match(session.reference_photo, session.live_frame),
        "pep":        check_pep(name),
        "sanctions":  check_sanctions(name),
        "ip":         check_ip(user_ip),
        "location":   check_location(user_ip, country),
    }

    # Document checks — only when the Dolphin agent's output is available
    if dolphin_output is not None:
        # Biometric anchor: compare passport photo against the Aadhaar card image on disk
        results["doc_photo_match"] = check_document_photo_match(session.reference_photo)

        # Field consistency: cross-validate name, DOB, sex, address across all documents
        results["document_consistency"] = check_document_consistency(dolphin_output)

    risk      = calculate_risk(results)
    narrative = _llm_narrative(results, risk)

    logger.info(
        "KYC complete customer=%s score=%.4f decision=%s",
        name, risk["risk_score"], risk["recommended_action"],
    )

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
