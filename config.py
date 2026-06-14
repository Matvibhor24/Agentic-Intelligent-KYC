# config.py
import os

# 1. Groq Cloud API Config
# Set your GROQ_API_KEY environment variable, or paste it directly below
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.1-8b-instant"  # Or "llama-3.1-70b-versatile"

# 3. KYC Verification Requirements
REQUIRED_FIELDS = {
    "passport": [
        "Given name",
        "Surname",
        "Passport No.",
        "Date of Birth",
        "Place of Birth",
        "Sex",
        "Date of Expiry",
        "Place of Issue",
        "Date of Issue",
        "Nationality",
        "Name of Father",
        "Name of Mother",
        "Name of Spouse",
        "Address"
    ],
    "drivers_license": [
        "Name",
        "DL No",
        "Issue of Date",
        "Blood Group",
        "Date of Birth",
        "Address"
    ],
    "Aadhar": [
        "Name",
        "DOB",
        "Gender",
        "Aadhar Number",
        "Address"
    ],
    "utility_bill": [
        "Full Name",
        "Address",
        "Issue Date",
        "Utility Provider"
    ],
    "Permanent Account Number Card": [
        "Name",
        "Father's Name",
        "Date of Birth",
        "PAN Number"
    ]
}

# 4. Suspect Software Signatures (for AI/Template generation detection)
SUSPECT_CREATOR_SIGNATURES = [
    "canvas", "reportlab", "pdfkit", "weasyprint", "fpdf", 
    "xhtml2pdf", "illustrator", "photoshop", "gimp", 
    "inkscape", "coreldraw", "word", "excel", "writer"
]
