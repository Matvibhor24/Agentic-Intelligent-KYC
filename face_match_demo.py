"""
face_match_demo.py
==================
Live demo: face match (ArcFace) + liveness (dlib EAR blink detection) simultaneously.

Layout — 3 panels
-----------------
  [ Live Cam + Face Match ]  [ Liveness Dashboard ]  [ Reference Photo ]

Smoothness fix
--------------
DeepFace runs in a background daemon thread. The main loop reads frames from
the webcam at full speed and displays results from the most recent completed
verification. The UI never blocks waiting for DeepFace.

Liveness check
--------------
dlib EAR runs on every frame in the main loop (<1ms). It counts blinks.
At least 1 blink is required for LIVE status.

Important: a phone photo held up to the camera will have:
  - No blinks (the EAR will be constant since it's a flat image)
  - The liveness panel will show NOT LIVE

enforce_detection=True is used for face match so momentary face-loss shows
"No face" properly, handled by catching the ValueError that DeepFace raises.

Controls
--------
    Q / ESC — quit
    S       — save current live frame to data/debug_live_frame.jpg
    R       — reset blink counter

Run:
    python face_match_demo.py
"""

import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from deepface import DeepFace

# ── CONFIG ────────────────────────────────────────────────────────────────────

DATA_DIR       = Path(__file__).parent / "data"
SCORE_EVERY_N  = 15      # trigger a new DeepFace job every N frames
PANEL_W        = 400
PANEL_H        = 450
EAR_THRESH     = 0.25
EAR_CONSEC     = 2
FONT           = cv2.FONT_HERSHEY_SIMPLEX
BAR_MAX_EAR    = 0.5     # EAR value that fills the bar to 100%


# ── REFERENCE PHOTO ───────────────────────────────────────────────────────────

def _load_reference() -> np.ndarray:
    for ext in ("jpg", "jpeg", "png"):
        p = DATA_DIR / f"reference_photo.{ext}"
        if p.exists():
            img = cv2.imread(str(p))
            if img is not None:
                return img
    print(f"[ERROR] No reference_photo.jpg/png found in {DATA_DIR}")
    sys.exit(1)


# ── DRAWING HELPERS ───────────────────────────────────────────────────────────

def _text(frame, text, pos, color, scale=0.65, thickness=2):
    x, y = pos
    cv2.putText(frame, text, (x+1, y+1), FONT, scale, (0,0,0), thickness+1, cv2.LINE_AA)
    cv2.putText(frame, text, (x,   y),   FONT, scale, color,   thickness,   cv2.LINE_AA)


def _border(frame, color, thickness=8):
    out = frame.copy()
    cv2.rectangle(out, (0,0), (out.shape[1]-1, out.shape[0]-1), color, thickness)
    return out


def _to_panel(frame):
    """Resize and pad/crop frame to exactly PANEL_W × PANEL_H."""
    h, w = frame.shape[:2]
    resized = cv2.resize(frame, (PANEL_W, int(h * PANEL_W / w)))
    rh = resized.shape[0]
    if rh >= PANEL_H:
        return resized[:PANEL_H]
    pad = np.zeros((PANEL_H - rh, PANEL_W, 3), dtype=np.uint8)
    return np.vstack([resized, pad])


def _bar(frame, value, max_val, x, y, w, h, color):
    """Horizontal progress bar."""
    frac   = min(max(value / max_val, 0.0), 1.0)
    filled = int(w * frac)
    cv2.rectangle(frame, (x, y), (x+w, y+h), (50,50,50), -1)
    if filled > 0:
        cv2.rectangle(frame, (x, y), (x+filled, y+h), color, -1)
    cv2.rectangle(frame, (x, y), (x+w, y+h), (120,120,120), 1)


# ── LIVENESS SETUP ────────────────────────────────────────────────────────────

def _setup_liveness():
    """
    Return (compute_fn, method_label).
    compute_fn(frame) → (ear: float|None, face_found: bool)

    dlib EAR is preferred — fast CPU math, no GPU, no neural net.
    Falls back to inter-frame motion variance if dlib is not installed.
    """
    try:
        import dlib
        from scipy.spatial.distance import euclidean

        pred_path = DATA_DIR / "shape_predictor_68_face_landmarks.dat"
        if not pred_path.exists():
            raise FileNotFoundError(str(pred_path))

        detector  = dlib.get_frontal_face_detector()
        predictor = dlib.shape_predictor(str(pred_path))

        def _ear(pts):
            return (euclidean(pts[1], pts[5]) + euclidean(pts[2], pts[4])) / (2.0 * euclidean(pts[0], pts[3]))

        def compute(frame):
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector(gray, 0)
            if not faces:
                return None, False
            shape = predictor(gray, faces[0])
            pts   = np.array([[shape.part(i).x, shape.part(i).y] for i in range(68)])
            avg   = (_ear(pts[36:42]) + _ear(pts[42:48])) / 2.0
            return round(avg, 4), True

        return compute, "dlib EAR"

    except (ImportError, FileNotFoundError):
        prev = [None]

        def compute(frame):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(float)
            if prev[0] is None:
                prev[0] = gray
                return None, True
            diff = float(np.abs(gray - prev[0]).mean())
            prev[0] = gray
            # Scale diff to ~EAR range for bar display
            return round(diff / 10.0, 4), True

        return compute, "motion variance"


# ── BACKGROUND FACE-MATCH WORKER ─────────────────────────────────────────────
# DeepFace takes 2-3s per call. Running it on the main thread stalls the UI.
# Instead, we fire a thread per scoring cycle and read shared state non-blocking.

class FaceMatchWorker:
    """
    Runs DeepFace.verify() in a background thread.
    The main loop reads .result at any time — always gets the latest completed score.
    """

    def __init__(self, reference: np.ndarray):
        self.reference = reference
        self.result    = None        # latest completed result dict
        self.running   = False       # True while a scoring job is in flight
        self._lock     = threading.Lock()

    def trigger(self, live_frame: np.ndarray) -> None:
        """Start a new scoring job if no job is already running."""
        with self._lock:
            if self.running:
                return
            self.running = True

        # Take a copy of the frame so the main thread can continue writing to live
        frame_copy = live_frame.copy()
        thread     = threading.Thread(target=self._run, args=(frame_copy,), daemon=True)
        thread.start()

    def _run(self, frame: np.ndarray) -> None:
        t0 = time.perf_counter()
        try:
            r      = DeepFace.verify(
                img1_path=frame,
                img2_path=self.reference,
                model_name="ArcFace",
                detector_backend="retinaface",
                enforce_detection=True,    # raises ValueError when no face found
                distance_metric="cosine",
            )
            result = {
                "verified":  r["verified"],
                "distance":  round(r["distance"],  4),
                "threshold": round(r["threshold"], 4),
                "no_face":   False,
                "error":     None,
                "latency":   round(time.perf_counter() - t0, 2),
            }
        except Exception as exc:
            msg = str(exc)
            # DeepFace raises "Exception while processing img1_path" when no face is found
            no_face = "img1_path" in msg or "face could not be detected" in msg.lower()
            result  = {
                "verified":  False,
                "distance":  None,
                "threshold": None,
                "no_face":   no_face,
                "error":     None if no_face else msg[:60],
                "latency":   round(time.perf_counter() - t0, 2),
            }

        with self._lock:
            self.result  = result
            self.running = False


# ── PANEL BUILDERS ────────────────────────────────────────────────────────────

def _face_panel(live: np.ndarray, fm: dict | None, worker_running: bool) -> np.ndarray:
    panel = _to_panel(live)
    _text(panel, "Live Feed", (10, 28), (200, 200, 80))

    # Show a subtle "scoring..." indicator while worker is running
    if worker_running:
        _text(panel, "scoring...", (PANEL_W - 120, 28), (150, 150, 80), scale=0.45)

    if fm is None:
        bc = (180, 180, 180)
        lines = []
    elif fm["no_face"]:
        bc    = (0, 140, 255)
        lines = [("No face detected", (50, 180, 255))]
    elif fm["error"]:
        bc    = (0, 100, 255)
        lines = [("Error", (0, 120, 255)), (fm["error"][:38], (180, 180, 180))]
    elif fm["verified"]:
        bc    = (0, 200, 80)
        lines = [
            ("FACE: PASS", (80, 255, 80)),
            (f"dist={fm['distance']:.4f} (< {fm['threshold']:.4f})", (180, 255, 180)),
            (f"latency={fm['latency']}s", (120, 120, 120)),
        ]
    else:
        bc    = (0, 60, 220)
        lines = [
            ("FACE: FAIL", (80, 100, 255)),
            (f"dist={fm['distance']:.4f} (>= {fm['threshold']:.4f})", (200, 180, 180)),
            (f"latency={fm['latency']}s", (120, 120, 120)),
        ]

    panel = _border(panel, bc)
    y = PANEL_H - len(lines) * 36 - 10
    for text, color in lines:
        _text(panel, text, (10, y), color)
        y += 36
    return panel


def _liveness_panel(ear, blinks, is_live, face_found, method) -> np.ndarray:
    p = np.zeros((PANEL_H, PANEL_W, 3), dtype=np.uint8)
    p[:] = (22, 22, 35)

    _text(p, "LIVENESS CHECK", (10, 35), (200, 200, 80), scale=0.75, thickness=2)
    _text(p, f"method: {method}", (10, 58), (110, 110, 110), scale=0.42)
    cv2.line(p, (10, 70), (PANEL_W-10, 70), (70, 70, 70), 1)

    # EAR value
    ear_str   = f"{ear:.4f}" if ear is not None else "  ——  "
    ear_color = (80, 220, 80) if ear and ear >= EAR_THRESH else (80, 120, 255)
    _text(p, "EAR:", (10, 100), (170, 170, 170), scale=0.55)
    _text(p, ear_str, (10, 130), ear_color, scale=0.9, thickness=2)

    # EAR bar
    _bar(p, ear if ear else 0.0, BAR_MAX_EAR, 10, 145, PANEL_W-20, 18, ear_color)
    mx = 10 + int((PANEL_W-20) * EAR_THRESH / BAR_MAX_EAR)
    cv2.line(p, (mx, 141), (mx, 167), (255, 200, 50), 2)
    _text(p, f"thr={EAR_THRESH}", (mx-20, 183), (180, 140, 40), scale=0.38)

    cv2.line(p, (10, 195), (PANEL_W-10, 195), (60, 60, 60), 1)

    # Blink count
    _text(p, "Blinks:", (10, 222), (170, 170, 170), scale=0.55)
    _text(p, str(blinks), (10, 265), (80, 220, 255), scale=1.6, thickness=3)

    # Eye state
    if not face_found:
        _text(p, "No face", (10, 300), (100, 100, 220), scale=0.52)
    elif ear is not None:
        state  = "CLOSED" if ear < EAR_THRESH else "OPEN"
        scolor = (80, 120, 255) if state == "CLOSED" else (80, 220, 80)
        _text(p, f"Eyes: {state}", (10, 300), scolor, scale=0.52)

    cv2.line(p, (10, 315), (PANEL_W-10, 315), (60, 60, 60), 1)

    # LIVE / NOT LIVE verdict
    if is_live:
        bg, label, tc = (25, 140, 25), "LIVE", (80, 255, 80)
    else:
        bg, label, tc = (25, 25, 140), "NOT LIVE", (80, 100, 255)

    cv2.rectangle(p, (10, 330), (PANEL_W-10, 420), bg, -1)
    cv2.rectangle(p, (10, 330), (PANEL_W-10, 420), (120, 120, 120), 2)
    tsz = cv2.getTextSize(label, FONT, 1.1, 3)[0]
    tx  = (PANEL_W - tsz[0]) // 2
    ty  = 330 + (90 + tsz[1]) // 2
    cv2.putText(p, label, (tx+1, ty+1), FONT, 1.1, (0,0,0), 3, cv2.LINE_AA)
    cv2.putText(p, label, (tx,   ty),   FONT, 1.1, tc,      3, cv2.LINE_AA)

    _text(p, "R = reset blink counter", (10, 442), (90, 90, 90), scale=0.38)
    return p


# ── MAIN ─────────────────────────────────────────────────────────────────────

def run_demo() -> None:
    reference = _load_reference()
    ref_panel = _to_panel(reference)
    _text(ref_panel, "Reference Photo", (10, 28), (220, 220, 80))

    compute_ear, liveness_method = _setup_liveness()
    worker = FaceMatchWorker(reference)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        sys.exit(1)
    for _ in range(5):
        cap.read()

    print("=" * 68)
    print("  FACE MATCH + LIVENESS DEMO  |  Q/ESC=quit  S=save  R=reset blinks")
    print("=" * 68)
    print(f"  Liveness : {liveness_method}  (EAR threshold={EAR_THRESH}, consec={EAR_CONSEC})")
    print(f"  FaceMatch: ArcFace cosine  (DeepFace, every {SCORE_EVERY_N} frames, background thread)")
    print()

    frame_count = 0
    blink_count = 0
    ear_consec  = 0
    current_ear = None
    face_found  = False

    while True:
        ret, live = cap.read()
        if not ret:
            print("[ERROR] Webcam read failed.")
            break
        frame_count += 1

        # ── Liveness: every frame ──────────────────────────────────────────────
        current_ear, face_found = compute_ear(live)

        if current_ear is not None:
            if current_ear < EAR_THRESH:
                ear_consec += 1
            else:
                if ear_consec >= EAR_CONSEC:
                    blink_count += 1
                    is_live = blink_count >= 1
                    print(
                        f"  [Blink #{blink_count}]  EAR={current_ear:.4f}  "
                        f"live={'YES' if is_live else 'NO'}"
                    )
                ear_consec = 0

        is_live = blink_count >= 1

        # ── Face match: trigger every N frames, non-blocking ──────────────────
        if frame_count % SCORE_EVERY_N == 0:
            worker.trigger(live)

        fm = worker.result  # None until first result, then latest completed

        # Log terminal when a new result appears (compare by identity check)
        # We just print from the worker thread itself in _run(), so nothing extra needed here.

        # ── Assemble window ────────────────────────────────────────────────────
        left   = _face_panel(live, fm, worker.running)
        middle = _liveness_panel(current_ear, blink_count, is_live, face_found, liveness_method)
        right  = ref_panel.copy()

        window = np.hstack([left, middle, right])
        cv2.imshow("KYC Demo  |  Face Match (L)  ·  Liveness (C)  ·  Reference (R)", window)

        # ── Keys ──────────────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            path = DATA_DIR / "debug_live_frame.jpg"
            cv2.imwrite(str(path), live)
            print(f"  [Saved] {path}")
        if key == ord("r"):
            blink_count = 0
            ear_consec  = 0
            print("  [Reset] Blink counter cleared.")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[Demo closed]  Blinks={blink_count}  Live={'YES' if blink_count >= 1 else 'NO'}")


if __name__ == "__main__":
    run_demo()
