
import json
import datetime
import random
import os
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# FATF Lists (as of Feb 2026 - based on search results)
FATF_BLACKLIST = [
    "DEMOCRATIC PEOPLE\'S REPUBLIC OF KOREA",
    "IRAN",
    "MYANMAR"
]

FATF_GREYLIST = [
    "DZ", "AO", "BO", "BG", "CM", "CI", "CD", "KE", "LA", "LB", "MC", "NA", "NP",
    "SS", "VE", "VN", "VG", "YE", "HT", "SY", "KW", "PG"
]

def generate_bank_statement(start_date, num_transactions, high_risk_spending=False, structuring_risk=False):
    transactions = []
    current_date = start_date
    for _ in range(num_transactions):
        amount = round(random.uniform(100, 50000), 2)
        tx_type = random.choice(["credit", "debit"])
        description = random.choice(["Grocery", "Restaurant", "Online Shopping", "Utility Bill", "ATM Withdrawal", "Salary Credit", "Loan EMI"])
        category = random.choice(["Food", "Shopping", "Bills", "Cash", "Income", "Loan"])

        if high_risk_spending and random.random() < 0.1: # 10% chance for high risk spending
            hr_cat = random.choice(["GAMBLING", "CASINO", "CRYPTO_EXCHANGE", "FOREX_TRADING"])
            description = f"Payment for {hr_cat}"
            category = hr_cat
            amount = round(random.uniform(5000, 20000), 2)

        transactions.append({
            "date": current_date.strftime("%Y-%m-%d"),
            "amount": amount,
            "type": tx_type,
            "description": description,
            "category": category,
            "counterparty_country": random.choice(["IN", "US", "GB", "AE"]) # Example countries
        })
        current_date += datetime.timedelta(days=random.randint(1, 3))

    if structuring_risk:
        # Add structuring transactions within a 30-day window
        structuring_start_date = start_date + datetime.timedelta(days=random.randint(10, 20))
        for i in range(random.randint(3, 5)): # 3 to 5 structuring transactions
            transactions.append({
                "date": (structuring_start_date + datetime.timedelta(days=i*random.randint(1, 5))).strftime("%Y-%m-%d"),
                "amount": round(random.uniform(45100, 49800), 2), # Within structuring range
                "type": "credit",
                "description": "Fund Transfer",
                "category": "Investments",
                "counterparty_country": "IN"
            })

    # Add some monthly salary and EMI for DTI calculation
    monthly_salary = round(random.uniform(50000, 150000), 2)
    monthly_emi = round(random.uniform(10000, 40000), 2)
    transactions.append({
        "date": (start_date + datetime.timedelta(days=1)).strftime("%Y-%m-%d"),
        "amount": monthly_salary,
        "type": "credit",
        "description": "Salary Credit",
        "category": "Income"
    })
    transactions.append({
        "date": (start_date + datetime.timedelta(days=5)).strftime("%Y-%m-%d"),
        "amount": monthly_emi,
        "type": "debit",
        "description": "Loan EMI",
        "category": "Loan"
    })

    return {
        "summary": {
            "monthly_salary": monthly_salary,
            "monthly_emi": monthly_emi,
            "cash_deposits": [] # For simplicity, not generating specific cash deposits here
        },
        "transactions": transactions
    }

def generate_itr_data(annual_income=None, tax_paid=None):
    if annual_income is None:
        annual_income = random.randint(300000, 2000000)
    if tax_paid is None:
        tax_paid = annual_income * random.uniform(0.05, 0.20)
    return {
        "income_details": {
            "gross_total_income": annual_income
        },
        "tax_details": {
            "taxes_paid": tax_paid
        }
    }

def generate_salary_slip(monthly_salary=None):
    if monthly_salary is None:
        monthly_salary = random.randint(25000, 150000)
    return {
        "earnings": {
            "gross_earnings": monthly_salary
        }
    }

def generate_dummy_data(scenario="clean"):
    clerk_output = {
        "full_name": "Rohan Sharma",
        "declared_income": random.randint(500000, 1500000),
        "employment_type": "salaried",
        "occupation": "Software Engineer",
        "declared_monthly_expenses": random.randint(20000, 50000),
        "country": "IN"
    }
    document_paths = {
        "bank_statement": str(DATA_DIR / "bank_statement_clean.json"),
        "itr": str(DATA_DIR / "itr_clean.json"),
        "salary": str(DATA_DIR / "salary_clean.json")
    }

    bs_data = generate_bank_statement(datetime.date(2023, 1, 1), 50)
    itr_data = generate_itr_data(clerk_output["declared_income"])
    sal_data = generate_salary_slip(bs_data["summary"]["monthly_salary"])

    if scenario == "structuring_risk":
        clerk_output["full_name"] = "Priya Singh"
        bs_data = generate_bank_statement(datetime.date(2023, 1, 1), 50, structuring_risk=True)
        document_paths["bank_statement"] = str(DATA_DIR / "bank_statement_structuring.json")

    elif scenario == "pep_sanction_risk":
        clerk_output["full_name"] = "JOHN DOE"
        clerk_output["occupation"] = "Politician"

    elif scenario == "adverse_media_risk":
        clerk_output["full_name"] = "VIJAY MALLYA FRAUD"

    elif scenario == "missing_itr":
        document_paths["itr"] = str(DATA_DIR / "itr_missing.json") # This file won't exist
        clerk_output["full_name"] = "Amit Kumar"

    elif scenario == "high_dti_risk":
        clerk_output["full_name"] = "Suresh Reddy"
        clerk_output["declared_income"] = 300000 # Low annual income
        bs_data = generate_bank_statement(datetime.date(2023, 1, 1), 50)
        bs_data["summary"]["monthly_salary"] = 20000 # Low monthly salary
        bs_data["summary"]["monthly_emi"] = 15000 # High EMI
        itr_data = generate_itr_data(clerk_output["declared_income"])
        sal_data = generate_salary_slip(bs_data["summary"]["monthly_salary"])
        document_paths["bank_statement"] = str(DATA_DIR / "bank_statement_high_dti.json")
        document_paths["itr"] = str(DATA_DIR / "itr_high_dti.json")
        document_paths["salary"] = str(DATA_DIR / "salary_high_dti.json")

    elif scenario == "high_risk_spending":
        clerk_output["full_name"] = "Deepak Gupta"
        bs_data = generate_bank_statement(datetime.date(2023, 1, 1), 50, high_risk_spending=True)
        document_paths["bank_statement"] = str(DATA_DIR / "bank_statement_high_risk_spending.json")

    elif scenario == "high_risk_country":
        clerk_output["full_name"] = "Ali Reza"
        clerk_output["country"] = random.choice(FATF_BLACKLIST + FATF_GREYLIST)
        # Add a transaction from a high-risk country
        bs_data["transactions"].append({
            "date": datetime.date(2023, 3, 15).strftime("%Y-%m-%d"),
            "amount": 100000,
            "type": "credit",
            "description": "International Transfer",
            "category": "Income",
            "counterparty_country": clerk_output["country"]
        })
        document_paths["bank_statement"] = str(DATA_DIR / "bank_statement_high_risk_country.json")

    # Write dummy data to files
    with open(document_paths["bank_statement"], "w") as f:
        json.dump(bs_data, f, indent=4)
    if "itr" in document_paths and not "missing" in document_paths["itr"]:
        with open(document_paths["itr"], "w") as f:
            json.dump(itr_data, f, indent=4)
    if "salary" in document_paths:
        with open(document_paths["salary"], "w") as f:
            json.dump(sal_data, f, indent=4)

    return clerk_output, document_paths

if __name__ == "__main__":
    print("Generating dummy data for various scenarios...")
    scenarios = [
        "clean",
        "structuring_risk",
        "pep_sanction_risk",
        "adverse_media_risk",
        "missing_itr",
        "high_dti_risk",
        "high_risk_spending",
        "high_risk_country"
    ]

    for s in scenarios:
        print(f"Generating data for scenario: {s}")
        clerk_output, document_paths = generate_dummy_data(s)
        print(f"  Clerk Output: {clerk_output}")
        print(f"  Document Paths: {document_paths}")

    print("Dummy data generation complete.")
