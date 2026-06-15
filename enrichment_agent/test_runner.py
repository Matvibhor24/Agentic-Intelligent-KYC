# enrichment_agent/test_runner.py
import sys
import os
import json

# Ensure parent directory is in the path so we can import modules correctly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from enrichment_agent.agent import enrichment_agent

def run_test_case(title: str, domain: str, current_data: dict):
    print("=" * 60)
    print(f"TEST CASE: {title}")
    print("=" * 60)
    print(f"Input Domain: {domain}")
    print(f"Input Current Data:\n{json.dumps(current_data, indent=2)}\n")
    
    # Invoke the LangGraph compiled graph
    initial_state = {
        "domain": domain,
        "current_data": current_data,
        "missing_attributes": [],
        "can_be_enriched": [],
        "need_user_input": [],
        "enriched_data": {},
        "enrichment_tasks": [],
        "errors": []
    }
    
    result = enrichment_agent.invoke(initial_state)
    
    # If errors occurred, print them and return
    if result.get("errors"):
        print("ERRORS DETECTED:")
        print(json.dumps(result["errors"], indent=2))
        print("\n")
        return
        
    # Format according to the requested Agent Output Schema
    formatted_output = {
        "domain": result.get("domain"),
        "missing_attributes": result.get("missing_attributes"),
        "can_be_enriched": result.get("can_be_enriched"),
        "need_user_input": result.get("need_user_input"),
        "enrichment_tasks": result.get("enrichment_tasks")
    }
    
    print("Agent Final State (Enriched Data):")
    print(json.dumps(result.get("enriched_data"), indent=2))
    print("\nFormatted Agent Output:")
    print(json.dumps(formatted_output, indent=2))
    print("\n")

if __name__ == "__main__":
    # Test Case 1: Amazon Seller (matches prompt example)
    run_test_case(
        title="Amazon Seller Enrichment",
        domain="amazon_seller",
        current_data={
            "owner_name": "John",
            "pan": "ABCDE1234F",
            "gst": "22AAAAA0000A1Z5"
        }
    )
    
    # Test Case 2: Vendor Onboarding (MCA director & beneficial owner lookup)
    run_test_case(
        title="Vendor Onboarding Enrichment",
        domain="vendor_onboarding",
        current_data={
            "company_name": "Acme Corp Ltd",
            "gst": "27AAACA1111A1Z0",
            "cin": "U12345DL2022PTC123456"
        }
    )
    
    # Test Case 3: Personal Loan (Credit score lookup using PAN)
    run_test_case(
        title="Personal Loan Credit Check",
        domain="personal_loan",
        current_data={
            "name": "Jane Doe",
            "pan": "XYZAB5678C",
            "address": "123 Main St",
            "phone": "9876543210"
        }
    )
    
    # Test Case 4: Invalid Domain (Error Handling Check)
    run_test_case(
        title="Unsupported Domain Check",
        domain="unsupported_domain_xyz",
        current_data={}
    )
