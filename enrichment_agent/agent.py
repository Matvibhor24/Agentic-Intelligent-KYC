# enrichment_agent/agent.py
from typing import TypedDict, List, Dict, Any
from langgraph.graph import StateGraph, START, END

# Import configurations and tool resolvers
from enrichment_agent.config import DOMAIN_REQUIREMENTS, ENRICHMENT_CAPABLE_FIELDS
from enrichment_agent.tools import ENRICHMENT_RESOLVERS

# 1. Define the LangGraph State
class EnrichmentState(TypedDict):
    domain: str
    current_data: Dict[str, Any]
    missing_attributes: List[str]
    can_be_enriched: List[str]
    need_user_input: List[str]
    enriched_data: Dict[str, Any]
    enrichment_tasks: List[Dict[str, Any]]
    errors: List[str]

# 2. Define the first node: Analyze missing fields based on domain schema
def analyze_missing_fields(state: EnrichmentState) -> Dict[str, Any]:
    domain = state.get("domain")
    current_data = state.get("current_data") or {}
    
    if not domain or domain not in DOMAIN_REQUIREMENTS:
        return {
            "errors": [f"Unsupported or missing domain: '{domain}'"],
            "missing_attributes": [],
            "can_be_enriched": [],
            "need_user_input": []
        }
        
    required_fields = DOMAIN_REQUIREMENTS[domain]
    missing_attributes = []
    can_be_enriched = []
    need_user_input = []
    
    for field in required_fields:
        value = current_data.get(field)
        # A field is considered missing if it doesn't exist, is None, or is an empty string
        if value is None or value == "":
            missing_attributes.append(field)
            if field in ENRICHMENT_CAPABLE_FIELDS:
                can_be_enriched.append(field)
            else:
                need_user_input.append(field)
                
    return {
        "missing_attributes": missing_attributes,
        "can_be_enriched": can_be_enriched,
        "need_user_input": need_user_input,
        "errors": []
    }

# 3. Define the second node: Run mock/dummy tools for enrichment-capable fields
def run_enrichment(state: EnrichmentState) -> Dict[str, Any]:
    can_be_enriched = state.get("can_be_enriched") or []
    current_data = state.get("current_data") or {}
    
    # If there are errors in the previous node, skip enrichment
    if state.get("errors"):
        return {"enriched_data": {}, "enrichment_tasks": []}
        
    enriched_data = {}
    enrichment_tasks = []
    
    for field in can_be_enriched:
        resolver = ENRICHMENT_RESOLVERS.get(field)
        if resolver:
            try:
                # Merge current_data and already-enriched values for a complete context
                context = {**current_data, **enriched_data}
                resolved_value = resolver(context)
                
                enriched_data[field] = resolved_value
                enrichment_tasks.append({
                    "field": field,
                    "status": "SUCCESS",
                    "value": resolved_value
                })
            except Exception as e:
                enrichment_tasks.append({
                    "field": field,
                    "status": "FAILED",
                    "error": str(e)
                })
                
    return {
        "enriched_data": enriched_data,
        "enrichment_tasks": enrichment_tasks
    }

# 4. Construct the LangGraph Workflow
workflow = StateGraph(EnrichmentState)

# Add the nodes
workflow.add_node("analyze_missing_fields", analyze_missing_fields)
workflow.add_node("run_enrichment", run_enrichment)

# Add the edges (Linear sequence)
workflow.add_edge(START, "analyze_missing_fields")
workflow.add_edge("analyze_missing_fields", "run_enrichment")
workflow.add_edge("run_enrichment", END)

# Compile the graph
enrichment_agent = workflow.compile()
