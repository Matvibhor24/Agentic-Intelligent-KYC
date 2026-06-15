# domain_docs.py
# Maps each KYC domain to its required document uploads and welcome messaging.

# ─── Document type definitions ────────────────────────────────────────────────
# Each entry: internal key → display label, accepted file types, help text

DOC_TYPE_META = {
    "govt_photo_id": {
        "label": "Government Photo ID",
        "sublabel": "Aadhaar Card / Passport / Driving License",
        "accept": ["png", "jpg", "jpeg", "pdf"],
        "help": "Upload a clear scan or photo of any one government-issued photo ID.",
        "icon": "🪪",
    },
    "pan_card": {
        "label": "PAN Card",
        "sublabel": "Permanent Account Number Card",
        "accept": ["png", "jpg", "jpeg", "pdf"],
        "help": "Upload a clear scan or photo of your PAN card.",
        "icon": "🗂️",
    },
    "gst_certificate": {
        "label": "GST Registration Certificate",
        "sublabel": "GSTIN Certificate issued by Government",
        "accept": ["png", "jpg", "jpeg", "pdf"],
        "help": "Upload your GST registration certificate.",
        "icon": "📋",
    },
    "company_incorporation": {
        "label": "Company Incorporation Certificate",
        "sublabel": "Certificate of Incorporation (MCA / ROC)",
        "accept": ["png", "jpg", "jpeg", "pdf"],
        "help": "Upload your Certificate of Incorporation from MCA/ROC.",
        "icon": "🏢",
    },
    "utility_bill": {
        "label": "Proof of Address",
        "sublabel": "Utility Bill / Rent Agreement / Bank Statement (recent)",
        "accept": ["png", "jpg", "jpeg", "pdf"],
        "help": "Upload any recent address proof — utility bill, rent agreement, or bank statement header.",
        "icon": "📬",
    },
}

# ─── Domain document requirements ─────────────────────────────────────────────
# primary: always required
# additional: domain-specific extra documents

DOMAIN_DOC_REQUIREMENTS = {
    "personal_loan": {
        "primary": ["govt_photo_id"],
        "additional": ["pan_card"],
        "purpose_description": "bank loan verification",
        "welcome_detail": "I'll verify your identity, run compliance checks, and assess your financial profile to help process your loan application.",
    },
    "bank_account": {
        "primary": ["govt_photo_id"],
        "additional": ["pan_card"],
        "purpose_description": "bank account opening",
        "welcome_detail": "I'll verify your identity and run compliance checks required to open your new bank account.",
    },
    "amazon_seller": {
        "primary": ["govt_photo_id", "pan_card"],
        "additional": ["gst_certificate"],
        "purpose_description": "Amazon seller onboarding",
        "welcome_detail": "I'll verify your identity, validate your business credentials, and complete compliance checks required for your seller account.",
    },
    "vendor_onboarding": {
        "primary": ["govt_photo_id", "pan_card"],
        "additional": ["gst_certificate", "company_incorporation"],
        "purpose_description": "vendor compliance onboarding",
        "welcome_detail": "I'll verify your identity, validate company registration, and perform full corporate compliance screening.",
    },
    "insurance": {
        "primary": ["govt_photo_id"],
        "additional": ["pan_card"],
        "purpose_description": "insurance policy onboarding",
        "welcome_detail": "I'll verify your identity and run compliance and fraud checks required to process your insurance policy application.",
    },
    "crypto_exchange": {
        "primary": ["govt_photo_id"],
        "additional": ["pan_card"],
        "purpose_description": "crypto exchange registration",
        "welcome_detail": "I'll verify your identity, assess your risk profile, and complete AML/KYC checks required for your crypto trading account.",
    },
}

# ─── Domain → welcome messages (streamed by agent) ────────────────────────────
# These are the messages the agent emits at the greeting step.

def get_welcome_messages(domain: str, purpose_title: str) -> list:
    """Returns the sequence of agent greeting messages for a domain."""
    info = DOMAIN_DOC_REQUIREMENTS.get(domain, {})
    primary_docs = info.get("primary", ["govt_photo_id"])
    additional_docs = info.get("additional", [])
    welcome_detail = info.get("welcome_detail", "I'll guide you through the KYC verification process.")

    all_docs = primary_docs + additional_docs
    doc_lines = "\n".join(
        f"  {DOC_TYPE_META[d]['icon']} {DOC_TYPE_META[d]['label']} — {DOC_TYPE_META[d]['sublabel']}"
        for d in all_docs
        if d in DOC_TYPE_META
    )

    msg1 = (
        f"Hello! I'm your KYC Compliance Agent. I'll be guiding you through identity "
        f"verification for **{purpose_title}**. {welcome_detail}"
    )

    msg2 = (
        f"For this verification, I'll need the following documents from you:\n\n"
        f"{doc_lines}\n\n"
        f"Please upload these using the panel on the left. You can upload images (JPG, PNG) or PDF scans."
    )

    msg3 = (
        "Once you've uploaded your documents, I'll ask you to take a quick live selfie for "
        "facial biometric verification. Then I'll run all checks in the background and keep you posted."
    )

    return [msg1, msg2, msg3]


# ─── Enrichment field → doc hint mapping ──────────────────────────────────────
# Used to decide which doc type to request based on DOMAIN_REQUIREMENTS fields

FIELD_TO_DOC_TYPE = {
    "aadhaar":   "govt_photo_id",
    "pan":       "pan_card",
    "gst":       "gst_certificate",
    "cin":       "company_incorporation",
    "address":   "govt_photo_id",   # address comes from primary ID
    "name":      "govt_photo_id",
    "dob":       "govt_photo_id",
    "owner_name":"govt_photo_id",
}
