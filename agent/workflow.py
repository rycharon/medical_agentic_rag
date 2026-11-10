"""
LangGraph Workflow Graph Construction.
Assembles the dual-loop state graph:
Loop 1: Intent Routing -> Query Rewrite / Entity Extract -> Hybrid + Graph Retrieval -> Reranker -> Grader -> Retry loop.
Loop 2: Compliance Auditor -> Response Generation / Rejection.
"""
