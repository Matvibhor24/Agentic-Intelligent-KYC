import os
import cv2
import numpy as np
import io
import fitz
from PIL import Image

def convert_pdf_to_images(pdf_path: str):
    """Converts a PDF file into a list of PIL Images using PyMuPDF."""
    try:
        doc = fitz.open(pdf_path)
        images = []
        for page in doc:
            pix = page.get_pixmap(dpi=150)
            img_data = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
            images.append(img)
        return images
    except Exception as e:
        print(f"Error converting PDF {pdf_path}: {e}")
        return []

def extract_faces(image_input, output_base_name: str) -> int:
    """Detects and extracts faces from a PIL Image or image file path."""
    try:
        # Load image into OpenCV format
        if isinstance(image_input, str):
            img = cv2.imread(image_input)
            if img is None:
                print(f"Could not read image file: {image_input}")
                return 0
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
            return 0

        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(50, 50)
        )

        face_count = 0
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
            print(f"Extracted: {output_path} (dim: {w}x{h})")
            face_count += 1

        return face_count
    except Exception as e:
        print(f"Error during face extraction: {e}")
        return 0

if __name__ == "__main__":
    test_files = [
        "test_files/Aadhar card.pdf",
        "test_files/Vibhor_DL.pdf",
        "test_files/vibhor_PAN.jpg",
        "test_files/Passport - Vibhor Mathur.pdf",
        "test_files/VIT IdCard.pdf"
    ]

    import shutil
    if os.path.exists("extracted_faces"):
        shutil.rmtree("extracted_faces")
    os.makedirs("extracted_faces", exist_ok=True)

    for file_path in test_files:
        if not os.path.exists(file_path):
            print(f"File not found: {file_path}")
            continue

        base_name = os.path.splitext(os.path.basename(file_path))[0]
        ext = os.path.splitext(file_path.lower())[1]

        print(f"\nProcessing {file_path}...")

        if ext == ".pdf":
            images = convert_pdf_to_images(file_path)
            for idx, img in enumerate(images):
                output_name = f"extracted_faces/{base_name}_page_{idx}"
                faces_found = extract_faces(img, output_name)
                if faces_found == 0:
                    print(f"No face detected on page {idx} of {file_path}")
        else:
            output_name = f"extracted_faces/{base_name}"
            faces_found = extract_faces(file_path, output_name)
            if faces_found == 0:
                print(f"No face detected in {file_path}")
