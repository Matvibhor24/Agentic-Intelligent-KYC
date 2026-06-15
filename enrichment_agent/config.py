# enrichment_agent/config.py

# Supported Domains and their required attributes
DOMAIN_REQUIREMENTS = {
    "bank_account": [
        "name", "dob", "pan", "aadhaar", "address", "phone", "email",
        "face_match_score", "pep_status", "sanctions_status"
    ],
    "personal_loan": [
        "name", "pan", "aadhaar", "address", "phone", "email",
        "employment_type", "monthly_income",
        "bank_statement_summary", "existing_liabilities",
        "credit_score"
    ],
    "amazon_seller": [
        "owner_name", "pan", "aadhaar", "gst",
        "business_name", "business_type",
        "business_age", "business_status",
        "bank_account", "website_present"
    ],
    "vendor_onboarding": [
        "company_name", "gst", "pan", "cin",
        "directors", "beneficial_owners",
        "business_age", "business_status",
        "adverse_media", "bank_account"
    ],
    "insurance": [
        "name", "dob", "pan", "aadhaar",
        "address", "phone", "email",
        "nominee", "risk_profile", "fraud_history"
    ],
    "crypto_exchange": [
        "name", "dob", "pan", "aadhaar",
        "address", "phone", "email",
        "wallet_address", "country_risk",
        "pep_status", "sanctions_status"
    ]
}

# Fields that can be automatically enriched via mock tools
ENRICHMENT_CAPABLE_FIELDS = {
    "business_age",
    "business_status",
    "company_status",
    "directors",
    "beneficial_owners",
    "website_present",
    "credit_score",
    "country_risk",
    "adverse_media",
    "risk_profile",
    "fraud_history"
}
