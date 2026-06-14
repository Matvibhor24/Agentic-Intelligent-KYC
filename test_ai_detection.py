import os
import fitz
import io
from PIL import Image
from transformers import pipeline

def convert_first_page_to_image(pdf_path: str):
    """Converts the first page of a PDF file into a PIL Image."""
    try:
        doc = fitz.open(pdf_path)
        if len(doc) > 0:
            page = doc[0]
            pix = page.get_pixmap(dpi=150)
            img_data = pix.tobytes("png")
            return Image.open(io.BytesIO(img_data))
    except Exception as e:
        print(f"Error rendering PDF {pdf_path}: {e}")
    return None

if __name__ == "__main__":
    print("Loading AI Document Detection Model (capcheck/ai-image-detection)...")
    try:
        # Load the general AI image/document detector
        doc_detector = pipeline("image-classification", model="capcheck/ai-image-detection")
    except Exception as e:
        print(f"Failed to load document detector: {e}")
        doc_detector = None

    print("\nLoading Deepfake Face Detection Model (prithivMLmods/deepfake-detector-model-v1)...")
    try:
        # Load the face deepfake detector
        face_detector = pipeline("image-classification", model="prithivMLmods/deepfake-detector-model-v1")
    except Exception as e:
        print(f"Failed to load face detector: {e}")
        face_detector = None

    # 1. Test AI Document Detection on VIT IdCard (1st page)
    vit_pdf = "test_files/Aadhar Card.pdf"
    if os.path.exists(vit_pdf) and doc_detector:
        print(f"\n--- Testing Document AI Detection on {vit_pdf} ---")
        img = convert_first_page_to_image(vit_pdf)
        if img:
            res = doc_detector(img)
            print(f"Result: {res}")
        else:
            print("Failed to render PDF page.")
    else:
        print(f"Document file not found: {vit_pdf}")

    # 2. Test Face Deepfake Detection on Extracted Faces
    face_dir = "extracted_faces"
    if os.path.exists(face_dir) and face_detector:
        print(f"\n--- Testing Face Deepfake Detection on files in '{face_dir}/' ---")
        files = [os.path.join(face_dir, f) for f in os.listdir(face_dir) if f.endswith(".jpg")]
        for f in files:
            print(f"\nProcessing face: {f}")
            res = face_detector(f)
            print(f"Result: {res}")
    else:
        print(f"Face directory not found or empty: {face_dir}")
