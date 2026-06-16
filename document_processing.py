# document_processing.py
import builtins
if __name__ != "__main__":
    def print(*args, **kwargs):
        pass

import os
from transformers import pipeline
import json
import requests
import cv2
import numpy as np
from PIL import Image
from PIL.ExifTags import TAGS
import fitz
from paddleocr import PaddleOCR
from pypdf import PdfReader
from io import BytesIO
import config

# Initialize PaddleOCR with direction classifier enabled
print("Initializing PaddleOCR...")
try:
    # Attempt newer PaddleOCR (3.x) parameters
    ocr = PaddleOCR(use_textline_orientation=True, lang='en')
except Exception:
    # Fallback to older PaddleOCR (2.x) parameters
    ocr = PaddleOCR(use_angle_cls=True, lang='en', show_log=False)


# Initialize AI / Deepfake detectors
print("Initializing AI Document detector (capcheck/ai-image-detection)...")
doc_detector = pipeline("image-classification", model="capcheck/ai-image-detection")

print("Initializing Deepfake Face detector (prithivMLmods/deepfake-detector-model-v1)...")
face_detector = pipeline("image-classification", model="prithivMLmods/deepfake-detector-model-v1")


# =====================================================================
# Programmatic Integrity Checks (AI/Template/Editing Detection)
# =====================================================================

def check_ai_generation(image_input) -> dict:
    """Classifies if the image is AI-generated/fake template or real using the ViT model."""
    try:
        results = doc_detector(image_input)
        if results:
            top = sorted(results, key=lambda x: x["score"], reverse=True)[0]
            return {"label": top["label"], "score": float(top["score"])}
    except Exception as e:
        print(f"Error checking AI generation: {e}")
    return {"label": "UNKNOWN", "score": 0.0}


def analyze_pdf_integrity(pdf_path: str) -> dict:
    """
    Checks PDF metadata and structure to identify if it's digitally generated.
    Passports and IDs must be scanned flat images. If digital text layers 
    or suspicious generator tools are found, we flag them.
    """
    flags = []
    metadata = {}
    ai_check = {"label": "UNKNOWN", "score": 0.0}
    
    try:
        reader_pdf = PdfReader(pdf_path)
        
        # 1. Check Metadata for generating software
        meta = reader_pdf.metadata
        if meta:
            for key, val in meta.items():
                metadata[key] = str(val)
                # Check for software names in metadata fields
                val_lower = str(val).lower()
                for signature in config.SUSPECT_CREATOR_SIGNATURES:
                    if signature in val_lower:
                        flags.append(f"Suspicious creator software signature found in metadata: {signature} ({key})")

        # 2. Check for digital text layers (passports/IDs should not have selectable text)
        has_digital_text = False
        for page in reader_pdf.pages:
            text = page.extract_text()
            if text and len(text.strip()) > 10:  # If significant digital text exists
                has_digital_text = True
                break
                
        if has_digital_text:
            flags.append("Digital text layers found. Scanned physical documents should not contain selectable digital text layers.")

        # 3. Check for AI Generation using the first page
        doc = fitz.open(pdf_path)
        if len(doc) > 0:
            pix = doc[0].get_pixmap(dpi=150)
            img_data = pix.tobytes("png")
            pil_img = Image.open(BytesIO(img_data))
            ai_check = check_ai_generation(pil_img)
            if ai_check["label"] == "FAKE" and ai_check["score"] > 0.8:
                flags.append(f"Suspicious: The document structure has a high probability ({ai_check['score']*100:.1f}%) of being AI-generated or digitally mocked up.")

    except Exception as e:
        print(f"Error analyzing PDF metadata: {e}")
        
    return {
        "is_suspicious": len(flags) > 0,
        "flags": flags,
        "metadata": metadata,
        "ai_generation_check": ai_check
    }


def analyze_image_integrity(image_path: str) -> dict:
    """
    Reads image EXIF tags to identify if the file was edited in digital 
    editing software (like Photoshop/GIMP) instead of captured by a camera/scanner.
    """
    flags = []
    metadata = {}
    ai_check = {"label": "UNKNOWN", "score": 0.0}
    
    try:
        img = Image.open(image_path)
        exif_data = img._getexif()
        
        if exif_data:
            for tag_id, value in exif_data.items():
                tag_name = TAGS.get(tag_id, tag_id)
                metadata[str(tag_name)] = str(value)
                
                # Check software fields
                if tag_name == "Software":
                    val_lower = str(value).lower()
                    for signature in config.SUSPECT_CREATOR_SIGNATURES:
                        if signature in val_lower:
                            flags.append(f"Editing software signature found in EXIF data: {value}")
                            
        # Check for AI Generation on the image directly
        ai_check = check_ai_generation(image_path)
        if ai_check["label"] == "FAKE" and ai_check["score"] > 0.8:
            flags.append(f"Suspicious: The image template has a high probability ({ai_check['score']*100:.1f}%) of being AI-generated or digitally mocked up.")
            
    except Exception as e:
        # Many uploaded files have EXIF stripped, which is normal
        pass
        
    return {
        "is_suspicious": len(flags) > 0,
        "flags": flags,
        "metadata": metadata,
        "ai_generation_check": ai_check
    }


# =====================================================================
# Document Processing and OCR Pipeline
# =====================================================================

def convert_pdf_to_images(pdf_path: str):
    """Converts a PDF file into a list of PIL Images using PyMuPDF."""
    try:
        # Open the PDF file
        doc = fitz.open(pdf_path)
        images = []
        
        for page in doc:
            # Render page to a pixmap (image surface)
            pix = page.get_pixmap(dpi=150)  # 150 DPI is ideal for OCR
            
            # Convert the pixmap to a PIL Image
            img_data = pix.tobytes("png")
            from io import BytesIO
            img = Image.open(BytesIO(img_data))
            images.append(img)
            
        return images
    except Exception as e:
        print(f"Error converting PDF {pdf_path}: {e}")
        return []



def extract_faces(image_input, output_base_name: str) -> list:
    """Detects and extracts faces from a PIL Image or image file path. Returns list of saved face file paths."""
    saved_paths = []
    try:
        # Load image into OpenCV format
        if isinstance(image_input, str):
            img = cv2.imread(image_input)
            if img is None:
                print(f"Could not read image file: {image_input}")
                return []
        else:
            # Convert PIL Image to OpenCV BGR image
            img = cv2.cvtColor(np.array(image_input), cv2.COLOR_RGB2BGR)

        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Load cascade classifier using OpenCV's built-in data path
        cascade_path = os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
        face_cascade = cv2.CascadeClassifier(cascade_path)

        if face_cascade.empty():
            print("Failed to load Haar Cascade classifier.")
            return []

        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(50, 50)
        )

        for i, (x, y, w, h) in enumerate(faces):
            # Crop with some padding (15% of width/height) to include the photo box nicely
            w_pad = int(w * 0.15)
            h_pad = int(h * 0.15)
            y1 = max(0, y - h_pad)
            y2 = min(img.shape[0], y + h + h_pad)
            x1 = max(0, x - w_pad)
            x2 = min(img.shape[1], x + w + w_pad)
            
            extracted_face = img[y1:y2, x1:x2]
            
            output_path = f"{output_base_name}_face_{i}.jpg"
            cv2.imwrite(output_path, extracted_face)
            
            # Perform deepfake detection on the face crop
            is_deepfake = False
            deepfake_score = 0.0
            try:
                results = face_detector(output_path)
                for res in results:
                    if res["label"].lower() == "fake":
                        deepfake_score = float(res["score"])
                is_deepfake = deepfake_score > 0.5
            except Exception as e:
                print(f"Error checking deepfake on face crop {output_path}: {e}")
                
            saved_paths.append({
                "face_image_path": output_path,
                "is_deepfake": is_deepfake,
                "deepfake_score": deepfake_score
            })
            
        return saved_paths
    except Exception as e:
        print(f"Error during face extraction: {e}")
        return []


def extract_text_from_image(image_input) -> str:
    """Performs OCR on an image using PaddleOCR and returns joined text."""
    try:
        # Convert PIL Image to numpy array if necessary
        if not isinstance(image_input, (str, bytes)):
            image_input = np.array(image_input)
            
        results = ocr.ocr(image_input, cls=True)
        
        extracted_text = []
        if results and results[0]:
            for line in results[0]:
                text_val = line[1][0]
                extracted_text.append(text_val)
                
        return "\n".join(extracted_text)
    except Exception as e:
        print(f"Error performing OCR: {e}")
        return ""


def query_groq_llm(prompt: str) -> dict:
    """Queries Groq API using JSON response format constraint."""
    headers = {
        "Authorization": f"Bearer {config.GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": config.GROQ_MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "response_format": {"type": "json_object"},  # Force JSON Output
        "temperature": 0.0  # Keep extraction highly deterministic
    }
    
    try:
        response = requests.post(config.GROQ_API_URL, headers=headers, json=payload)
        response.raise_for_status()
        res_data = response.json()
        content_str = res_data["choices"][0]["message"]["content"]
        return json.loads(content_str)
    except Exception as e:
        print(f"Error calling Groq API: {e}")
        return {"error": "Failed to parse text with Groq", "details": str(e)}


def analyze_document_text(ocr_text: str) -> dict:
    """Asks Llama (via Groq) to classify the text and extract KYC information."""
    prompt = f"""
    Analyze the following OCR-extracted text from a KYC document and return a JSON object.
    
    Rules for the output JSON structure:
    1. "document_type": Classify the document as one of these: {list(config.REQUIRED_FIELDS.keys())} ONLY if you are 100% sure otherwise determine the document heading from document text.
    2. "extracted_fields": A dictionary of key-value pairs of all personal/official details found in the text.
    3. "missing_fields": A list of missing required fields for the classified "document_type".
       Refer to the required fields mapping below:
       {json.dumps(config.REQUIRED_FIELDS, indent=2)}
       
       Important semantic alignment rules:
       - Treat synonymous or similar field names as the same field (e.g., "Father's Name" and "Name of Father" mean the same; "DOB" and "Date of Birth" mean the same). If a field is present under any synonym, it is NOT missing.
       - ONLY list fields that are defined in the required list for the classified "document_type". Do not list missing fields from other document types.
    4. "confidence_score": A float between 0.0 and 1.0 representing extraction quality.

    OCR Extracted Text:
    ---
    {ocr_text}
    ---
    """
    return query_groq_llm(prompt)


def process_single_document(file_path: str) -> dict:
    """Orchestrates file ingestion, physical checks, OCR, and classification."""
    print(f"\n--- [PROCESS_SINGLE_DOCUMENT START] ---")
    print(f"File path: {file_path}")
    if not os.path.exists(file_path):
        print(f"Error: File does not exist at {file_path}")
        return {"error": f"File does not exist: {file_path}"}
    
    _, ext = os.path.splitext(file_path.lower())
    base_name = os.path.splitext(os.path.basename(file_path))[0]
    
    # Ensure output folder for extracted faces exists
    os.makedirs("extracted_faces", exist_ok=True)
    
    # 1. Run Integrity/AI checks first
    print(f"Step 1: Running document integrity checks for extension '{ext}'...")
    integrity_result = {}
    if ext == ".pdf":
        integrity_result = analyze_pdf_integrity(file_path)
    elif ext in [".png", ".jpg", ".jpeg"]:
        integrity_result = analyze_image_integrity(file_path)
    
    print(f"Step 1 Output (Integrity Result):")
    print(f"  Is Suspicious: {integrity_result.get('is_suspicious')}")
    print(f"  Flags: {integrity_result.get('flags')}")
    print(f"  AI Check Label: {integrity_result.get('ai_generation_check', {}).get('label')}")
    print(f"  AI Check Score: {integrity_result.get('ai_generation_check', {}).get('score')}")
        
    # 2. Extract OCR Text and Faces
    print(f"Step 2: Starting OCR text and face extraction...")
    ocr_text = ""
    detected_faces = []
    if ext == ".pdf":
        print(f"  Converting PDF pages to images...")
        images = convert_pdf_to_images(file_path)
        print(f"  Converted {len(images)} pages.")
        page_texts = []
        for i, img in enumerate(images):
            print(f"  Extracting text from page {i}...")
            page_text = extract_text_from_image(img)
            page_texts.append(page_text)
            print(f"  Page {i} text length: {len(page_text)} characters.")
            output_name = f"extracted_faces/{base_name}_page_{i}"
            print(f"  Extracting faces from page {i}...")
            faces_saved = extract_faces(img, output_name)
            print(f"  Page {i} faces found: {len(faces_saved)}")
            for face in faces_saved:
                print(f"    Face path: {face.get('face_image_path')}, is_deepfake: {face.get('is_deepfake')} (score: {face.get('deepfake_score')})")
            detected_faces.extend(faces_saved)
        ocr_text = "\n\n".join(page_texts)
    elif ext in [".png", ".jpg", ".jpeg"]:
        print(f"  Extracting text from image...")
        ocr_text = extract_text_from_image(file_path)
        print(f"  Image text length: {len(ocr_text)} characters.")
        output_name = f"extracted_faces/{base_name}"
        print(f"  Extracting faces from image...")
        faces_saved = extract_faces(file_path, output_name)
        print(f"  Faces found: {len(faces_saved)}")
        for face in faces_saved:
            print(f"    Face path: {face.get('face_image_path')}, is_deepfake: {face.get('is_deepfake')} (score: {face.get('deepfake_score')})")
        detected_faces.extend(faces_saved)
    else:
        print(f"Error: Unsupported file type: {ext}")
        return {"error": f"Unsupported file type: {ext}"}
        
    if not ocr_text.strip():
        print(f"Error: No text could be extracted from the document.")
        return {
            "file_name": os.path.basename(file_path),
            "integrity_checks": integrity_result,
            "error": "No text could be extracted from the document",
            "raw_text": "",
            "detected_faces": detected_faces
        }
        
    # 3. Request LLM Analysis
    print(f"Step 3: Querying Groq LLM for text parsing and classification...")
    analysis = analyze_document_text(ocr_text)
    print(f"Step 3 Output (LLM Analysis):")
    print(f"  Document Type: {analysis.get('document_type')}")
    print(f"  Confidence Score: {analysis.get('confidence_score')}")
    print(f"  Missing Fields: {analysis.get('missing_fields')}")
    print(f"  Extracted Fields: {str(analysis.get('extracted_fields')).encode('ascii', errors='replace').decode('ascii')}")
    
    # 4. Merge results
    analysis["file_name"] = os.path.basename(file_path)
    analysis["integrity_checks"] = integrity_result
    analysis["raw_text"] = ocr_text
    analysis["detected_faces"] = detected_faces
    
    print(f"--- [PROCESS_SINGLE_DOCUMENT END] ---\n")
    return analysis


def process_multiple_documents(file_paths: list) -> list:
    """Processes multiple files and returns an aggregated result report."""
    results = []
    for path in file_paths:
        results.append(process_single_document(path))
    return results


if __name__ == "__main__":
    test_files = ["test_files/Vibhor_DL.pdf"]
    if test_files:
        print(json.dumps(process_multiple_documents(test_files), indent=4))
    else:
        print("Ready. Insert file paths in `test_files` to execute.")
