# neo4j_integration.py
"""
Persists a completed KYC session to Neo4j as a rich knowledge graph.

Graph schema
------------
(Customer)
    -[:HAS_IDENTITY]    -> (Identity)         PAN, Aadhaar, gender, DOB, father
    -[:HAS_CONTACT]     -> (ContactInfo)      email, phone
    -[:HAS_ADDRESS]     -> (Address)          full address string
    -[:HAS_FINANCIALS]  -> (FinancialProfile) employment, income, credit score
    -[:SUBMITTED]       -> (Document)         doc type, file name
    -[:ACCESSED_FROM]   -> (IPAddress)        ip, country, vpn flag
    -[:HAD_KYC_RESULT]  -> (KYCResult)        verdict, risk score, date, domain

Identity node (PAN / Aadhaar) acts as the unique merge key — if the same
person submits again, all new KYCResult nodes attach to the existing Customer.
"""

import os
import datetime


def _get_driver():
    """Create and return a Neo4j driver using env credentials."""
    from dotenv import load_dotenv
    load_dotenv(override=True)
    from neo4j import GraphDatabase
    url      = os.getenv("NEO4J_URI",     "bolt://localhost:7687")
    username = os.getenv("NEO4J_USERNAME", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "neo4jpassword")
    return GraphDatabase.driver(url, auth=(username, password))


# ── Public API ────────────────────────────────────────────────────────────────

def lookup_customer_from_graph(pan: str, aadhaar: str) -> dict | None:
    """
    Query Neo4j for an existing customer whose Identity node matches the
    supplied PAN or Aadhaar.

    Returns a dict with keys:
        name, dob, gender, father_name,
        email, phone, address,
        employment_type, monthly_income, credit_score,
        previous_verdicts   (list of past verdict strings)
    Returns None if no matching record is found.
    """
    try:
        driver = _get_driver()
        query = """
        MATCH (id:Identity)
        WHERE ($pan  <> '' AND id.pan     = $pan)
           OR ($aad  <> '' AND id.aadhaar = $aad)
        MATCH (c:Customer)-[:HAS_IDENTITY]->(id)
        OPTIONAL MATCH (c)-[:HAS_CONTACT]    ->(ct:ContactInfo)
        OPTIONAL MATCH (c)-[:HAS_ADDRESS]    ->(a:Address)
        OPTIONAL MATCH (c)-[:HAS_FINANCIALS] ->(f:FinancialProfile)
        OPTIONAL MATCH (c)-[:HAD_KYC_RESULT] ->(k:KYCResult)
        RETURN
            c.name           AS name,
            id.dob           AS dob,
            id.gender        AS gender,
            id.father_name   AS father_name,
            ct.email         AS email,
            ct.phone         AS phone,
            a.full_address   AS address,
            f.employment_type  AS employment_type,
            f.monthly_income   AS monthly_income,
            f.credit_score     AS credit_score,
            collect(k.verdict) AS previous_verdicts
        LIMIT 1
        """
        with driver.session() as s:
            result = s.run(query, pan=pan or "", aad=aadhaar or "")
            record = result.single()
        driver.close()

        if record is None:
            return None

        return {
            "name":              record.get("name")             or "",
            "dob":               record.get("dob")              or "",
            "gender":            record.get("gender")           or "",
            "father_name":       record.get("father_name")      or "",
            "email":             record.get("email")            or "",
            "phone":             record.get("phone")            or "",
            "address":           record.get("address")          or "",
            "employment_type":   record.get("employment_type")  or "",
            "monthly_income":    record.get("monthly_income")   or 0.0,
            "credit_score":      record.get("credit_score")     or 0,
            "previous_verdicts": list(record.get("previous_verdicts") or []),
        }

    except Exception as exc:
        print(f"[Neo4j Lookup] Could not query graph: {exc}")
        return None


def check_identity_consistency(existing: dict, current: dict) -> list[str]:
    """
    Compare a newly-extracted customer profile against an existing graph record.
    Returns a list of human-readable mismatch strings (empty = all clear).
    """
    mismatches = []

    def _norm(v):
        return str(v or "").strip().upper()

    # Name
    ex_name = _norm(existing.get("name"))
    cu_name = _norm(current.get("name") or current.get("owner_name"))
    if ex_name and cu_name and ex_name != cu_name:
        mismatches.append(f"Name mismatch: graph has '{ex_name}', submitted '{cu_name}'")

    # DOB
    ex_dob = _norm(existing.get("dob"))
    cu_dob = _norm(current.get("dob") or current.get("date_of_birth"))
    if ex_dob and cu_dob and ex_dob != cu_dob:
        mismatches.append(f"DOB mismatch: graph has '{ex_dob}', submitted '{cu_dob}'")

    # Gender
    ex_gen = _norm(existing.get("gender"))
    cu_gen = _norm(current.get("gender"))
    if ex_gen and cu_gen and ex_gen != cu_gen:
        mismatches.append(f"Gender mismatch: graph has '{ex_gen}', submitted '{cu_gen}'")

    # Father name
    ex_fath = _norm(existing.get("father_name"))
    cu_fath = _norm(current.get("father_name") or current.get("father's_name"))
    if ex_fath and cu_fath and ex_fath != cu_fath:
        mismatches.append(f"Father name mismatch: graph has '{ex_fath}', submitted '{cu_fath}'")

    return mismatches


def save_kyc_to_neo4j(state: dict):
    """
    Persists KYC customer info to Neo4j.

    - Merges Customer by PAN / Aadhaar (unique identity key) so returning
      applicants connect to their existing node.
    - All extracted data is stored as separate connected nodes.
    - Each KYC run creates a fresh immutable KYCResult node.
    """
    try:
        driver = _get_driver()

        # ── Compile all extracted + user-supplied data ───────────────────────
        current  = state.get("current_data")  or {}
        enriched = state.get("enriched_data") or {}
        c = {**current, **enriched}

        name    = (c.get("name") or c.get("owner_name")
                   or c.get("company_name") or "Unknown Applicant")
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Identity fields
        dob     = str(c.get("dob") or c.get("date_of_birth") or "")
        gender  = str(c.get("gender")  or "")
        pan     = str(c.get("pan")     or c.get("pan_number")    or "")
        aadhaar = str(c.get("aadhaar") or c.get("aadhar_number") or "")
        father  = str(c.get("father_name") or c.get("father's_name") or "")

        # Contact
        email = str(c.get("email") or "")
        phone = str(c.get("phone") or "")

        # Address
        address = str(c.get("address") or "")

        # Financial
        employment_type = str(c.get("employment_type")      or "")
        monthly_income  = float(c.get("monthly_income",  0.0) or 0.0)
        credit_score    = int(  c.get("credit_score",   0)    or 0)
        existing_liab   = float(c.get("existing_liabilities", 0.0) or 0.0)
        wallet_address  = str(c.get("wallet_address")   or "")

        # IP / location
        user_ip  = str(state.get("user_ip") or "127.0.0.1")
        ip_res   = state.get("ip_check")  or {}
        loc_res  = state.get("location")  or {}
        ip_flags = ip_res.get("flags", [])
        resolved = loc_res.get("resolved") if isinstance(loc_res.get("resolved"), dict) else {}
        country  = resolved.get("country", "Unknown")
        vpn_flag = bool(loc_res.get("vpn_detected", False)
                        or ip_res.get("status") == "flagged")

        # Documents
        doc_paths     = state.get("uploaded_doc_paths")  or {}
        doc_flags     = state.get("doc_integrity_flags") or []
        is_suspicious = len(doc_flags) > 0

        # Graph mismatch flags (set by enrichment_node)
        graph_mismatches = state.get("graph_mismatches") or []
        graph_flag = len(graph_mismatches) > 0

        # KYC outcome
        verdict      = str(  state.get("final_verdict", "HUMAN_REVIEW"))
        fusion_score = float(state.get("fusion_score",  0.0) or 0.0)
        reasons      = state.get("verdict_reasons") or []
        domain       = str(state.get("domain")        or "")
        purpose      = str(state.get("purpose_title") or "")

        with driver.session() as s:

            # ── 1. Identity node (unique merge key: PAN + Aadhaar) ───────────
            #    All sessions for the same person attach to this one node.
            s.run(
                """
                MERGE (id:Identity {pan: $pan, aadhaar: $aadhaar})
                SET   id.dob         = $dob,
                      id.gender      = $gender,
                      id.father_name = $father
                """,
                pan=pan, aadhaar=aadhaar, dob=dob, gender=gender, father=father,
            )

            # ── 2. Customer node — merge by name, then link to Identity ──────
            s.run(
                """
                MERGE (c:Customer {name: $name})
                SET   c.last_kyc       = $timestamp,
                      c.graph_flagged  = $graph_flag
                WITH  c
                MATCH (id:Identity {pan: $pan, aadhaar: $aadhaar})
                MERGE (c)-[:HAS_IDENTITY]->(id)
                """,
                name=name, timestamp=timestamp,
                pan=pan, aadhaar=aadhaar, graph_flag=graph_flag,
            )

            # ── 3. Contact node ──────────────────────────────────────────────
            if email or phone:
                s.run(
                    """
                    MERGE (ct:ContactInfo {email: $email})
                    SET   ct.phone = $phone
                    WITH  ct
                    MATCH (c:Customer {name: $name})
                    MERGE (c)-[:HAS_CONTACT]->(ct)
                    """,
                    name=name, email=email, phone=phone,
                )

            # ── 4. Address node ──────────────────────────────────────────────
            if address:
                s.run(
                    """
                    MERGE (a:Address {full_address: $address})
                    WITH  a
                    MATCH (c:Customer {name: $name})
                    MERGE (c)-[:HAS_ADDRESS]->(a)
                    """,
                    name=name, address=address,
                )

            # ── 5. Financial Profile node ────────────────────────────────────
            s.run(
                """
                MATCH (c:Customer {name: $name})
                MERGE (c)-[:HAS_FINANCIALS]->(f:FinancialProfile {name: $name})
                SET   f.employment_type      = $employment_type,
                      f.monthly_income       = $monthly_income,
                      f.credit_score         = $credit_score,
                      f.existing_liabilities = $existing_liab,
                      f.wallet_address       = $wallet_address
                """,
                name=name, employment_type=employment_type,
                monthly_income=monthly_income, credit_score=credit_score,
                existing_liab=existing_liab, wallet_address=wallet_address,
            )

            # ── 6. Document nodes ────────────────────────────────────────────
            for doc_type, path in doc_paths.items():
                if not path:
                    continue
                file_name = os.path.basename(str(path))
                s.run(
                    """
                    MERGE (d:Document {file_name: $file_name})
                    SET   d.doc_type      = $doc_type,
                          d.is_suspicious = $is_suspicious
                    WITH  d
                    MATCH (c:Customer {name: $name})
                    MERGE (c)-[:SUBMITTED]->(d)
                    """,
                    name=name, file_name=file_name,
                    doc_type=doc_type, is_suspicious=is_suspicious,
                )

            # ── 7. IP Address node ───────────────────────────────────────────
            s.run(
                """
                MERGE (ip:IPAddress {ip: $user_ip})
                SET   ip.country      = $country,
                      ip.vpn_detected = $vpn_flag,
                      ip.flags        = $ip_flags
                WITH  ip
                MATCH (c:Customer {name: $name})
                MERGE (c)-[:ACCESSED_FROM]->(ip)
                """,
                name=name, user_ip=user_ip,
                country=country, vpn_flag=vpn_flag, ip_flags=ip_flags,
            )

            # ── 8. KYCResult node (immutable audit record per run) ───────────
            s.run(
                """
                MATCH (c:Customer {name: $name})
                CREATE (k:KYCResult {
                    verdict:         $verdict,
                    risk_score:      $fusion_score,
                    date:            $timestamp,
                    domain:          $domain,
                    purpose:         $purpose,
                    reasons:         $reasons,
                    graph_mismatches: $graph_mismatches
                })
                CREATE (c)-[:HAD_KYC_RESULT]->(k)
                """,
                name=name, verdict=verdict, fusion_score=fusion_score,
                timestamp=timestamp, domain=domain, purpose=purpose,
                reasons=reasons, graph_mismatches=graph_mismatches,
            )

        driver.close()
        print(f"[Neo4j] Graph saved OK - Customer: {name} | Verdict: {verdict}"
              + (f" | GRAPH FLAGGED: {len(graph_mismatches)} mismatch(es)" if graph_flag else ""))

    except Exception as exc:
        import traceback
        print(f"[Neo4j Error] FAILED to save graph: {exc}")
        traceback.print_exc()
