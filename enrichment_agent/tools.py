# enrichment_agent/tools.py

def enrich_business_age(current_data: dict) -> str:
    # Simulates fetching business age from business registry using business_name/company_name/gst
    name = current_data.get("business_name") or current_data.get("company_name") or "Business Entity"
    # Create a deterministic mock value based on the name length
    age = (len(name) % 10) + 1
    return f"{age} years"

def enrich_business_status(current_data: dict) -> str:
    # Simulates checking active status of a business registry
    return "Active"

def enrich_company_status(current_data: dict) -> str:
    # Simulates checking corporate filing status
    return "Active"

def enrich_directors(current_data: dict) -> list:
    # Simulates MCA/corporate filings database lookup for directors
    name = current_data.get("owner_name") or "Jane Doe"
    return [name, "John Smith"]

def enrich_beneficial_owners(current_data: dict) -> list:
    # Simulates ultimate beneficial owners lookup
    name = current_data.get("owner_name") or "Jane Doe"
    return [name]

def enrich_website_present(current_data: dict) -> bool:
    # Simulates scanning web presence or active domain verification
    return True

def enrich_credit_score(current_data: dict) -> int:
    # Simulates checking credit bureau (e.g. Experian/Equifax/CIBIL) using PAN/Name
    pan = current_data.get("pan", "")
    if pan:
        # Deterministic score based on PAN characters
        score = 650 + (sum(ord(c) for c in pan) % 150)
        return score
    return 720

def enrich_country_risk(current_data: dict) -> str:
    # Simulates checking country-level risk parameters based on phone code or location
    phone = str(current_data.get("phone", ""))
    if phone.startswith("+91") or phone.startswith("91") or len(phone) == 10:
        return "Low"
    return "Medium"

def enrich_adverse_media(current_data: dict) -> str:
    # Simulates searching global databases for negative news or legal issues
    return "No adverse media found"

def enrich_risk_profile(current_data: dict) -> str:
    # Simulates checking compliance risk category
    return "Low"

def enrich_fraud_history(current_data: dict) -> str:
    # Simulates blacklist/identity fraud database checks
    return "No records found"

# Mapping from enrichment-capable fields to their corresponding mock tool functions
ENRICHMENT_RESOLVERS = {
    "business_age": enrich_business_age,
    "business_status": enrich_business_status,
    "company_status": enrich_company_status,
    "directors": enrich_directors,
    "beneficial_owners": enrich_beneficial_owners,
    "website_present": enrich_website_present,
    "credit_score": enrich_credit_score,
    "country_risk": enrich_country_risk,
    "adverse_media": enrich_adverse_media,
    "risk_profile": enrich_risk_profile,
    "fraud_history": enrich_fraud_history
}
