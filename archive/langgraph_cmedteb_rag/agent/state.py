"""
Agent State Definition.
Defines the AgentState TypedDict, tracking query, rewritten_query, extracted_entities,
retrieved_docs, graph_triplets, compliance_check_result, messages, and retry count.
"""
from typing import TypedDict, List, Dict, Any, Optional

class AgentState(TypedDict, total=False):
    """LangGraph global state for the 3C After-Sales Agent."""
    query: str
    intent: str
    rewritten_query: str
    extracted_entities: List[str]
    retrieved_docs: List[Dict[str, Any]]
    graph_triplets: List[str]
    compliance_result: Optional[Dict[str, Any]]
    final_response: str
    retry_count: int
