# model_preloader.py
import os
import threading
import sys
import numpy as np

# Global variables to track state
_preloading_thread = None
_preloading_started = False
_preloading_completed = False
_preloading_error = None
_status_message = "Not started"

# Set DeepFace home to match other modules
os.environ["DEEPFACE_HOME"] = r"E:\Agentic KYC"

def _preload_worker():
    global _preloading_completed, _preloading_error, _status_message
    try:
        # Step 1: Preload document_processing
        _status_message = "Initializing PaddleOCR & AI Document detectors..."
        print("[Preloader] Preloading document_processing (OCR, HF classification)...")
        import document_processing
        
        # Step 2: Preload identity_compliance & DeepFace
        _status_message = "Initializing DeepFace biometric models..."
        print("[Preloader] Preloading identity_compliance and DeepFace...")
        import identity_compliance
        from deepface import DeepFace
        
        # Step 3: Run a dummy verification to compile and load weights
        _status_message = "Pre-warming DeepFace ArcFace & RetinaFace..."
        print("[Preloader] Pre-warming DeepFace models...")
        dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
        try:
            DeepFace.verify(
                img1_path=dummy_img,
                img2_path=dummy_img,
                model_name="ArcFace",
                detector_backend="retinaface",
                enforce_detection=False
            )
        except Exception as e:
            print(f"[Preloader] Pre-warming verification check raised (expected if dummy): {e}")

        print("[Preloader] Preloading completed successfully.")
        _status_message = "Ready"
        _preloading_completed = True
    except Exception as e:
        print(f"[Preloader] Error during preloading: {e}")
        import traceback
        traceback.print_exc()
        _preloading_error = str(e)
        _status_message = f"Error: {e}"

def start_preloading():
    global _preloading_thread, _preloading_started, _status_message
    if not _preloading_started:
        _preloading_started = True
        _status_message = "Starting preloader..."
        _preloading_thread = threading.Thread(target=_preload_worker, name="KYCModelPreloader", daemon=True)
        _preloading_thread.start()
        print("[Preloader] Background preloading thread launched.")

def get_status():
    global _preloading_started, _preloading_completed, _preloading_error, _status_message
    return {
        "started": _preloading_started,
        "completed": _preloading_completed,
        "error": _preloading_error,
        "message": _status_message
    }
