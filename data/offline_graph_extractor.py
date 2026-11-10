"""
Offline Knowledge Graph Extractor.
Extracts structured nodes (Product, Category, Brand, Spec, Policy, Condition)
and relationships (BELONGS_TO_CATEGORY, MANUFACTURED_BY, GOVERNED_BY, REQUIRES_CONDITION, EXCLUDES_CONDITION)
from raw 3C product & policy JSON data, generating Cypher statements and graph JSON exports.
"""

import json
from pathlib import Path
from typing import List, Dict, Any

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw"
GRAPH_DIR = BASE_DIR / "graph"
CYPHER_DIR = BASE_DIR / "cypher"

GRAPH_DIR.mkdir(parents=True, exist_ok=True)
CYPHER_DIR.mkdir(parents=True, exist_ok=True)

def extract_graph_elements():
    products_file = RAW_DIR / "products.json"
    policies_file = RAW_DIR / "policies.json"

    if not products_file.exists() or not policies_file.exists():
        raise FileNotFoundError("Raw data files missing. Please run seed_data_generator.py first.")

    with open(products_file, "r", encoding="utf-8") as f:
        products = json.load(f)

    with open(policies_file, "r", encoding="utf-8") as f:
        policies = json.load(f)

    nodes = {
        "products": [],
        "categories": set(),
        "brands": set(),
        "policies": [],
        "conditions": set()
    }
    relationships = []
    cypher_statements = []

    # Process Policies & Conditions
    for pol in policies:
        pol_id = pol["id"]
        nodes["policies"].append({
            "id": pol_id,
            "title": pol["title"],
            "category": pol["category"],
            "warranty_months": pol.get("warranty_terms", {}).get("duration_months", 12),
            "seven_day_return": pol.get("seven_day_return", {}).get("allowed", True)
        })

        cypher_statements.append(
            f"MERGE (pol:Policy {{id: '{pol_id}'}}) "
            f"SET pol.title = '{pol['title']}', "
            f"pol.category = '{pol['category']}', "
            f"pol.warranty_months = {pol.get('warranty_terms', {}).get('duration_months', 12)}, "
            f"pol.seven_day_return = {str(pol.get('seven_day_return', {}).get('allowed', True)).lower()};"
        )

        # 7-day return condition
        req_cond = pol.get("seven_day_return", {}).get("condition", "")
        if req_cond:
            cond_name = req_cond[:40]
            nodes["conditions"].add(cond_name)
            cypher_statements.append(f"MERGE (c:Condition {{name: '{cond_name}', type: 'required'}});")
            cypher_statements.append(
                f"MATCH (pol:Policy {{id: '{pol_id}'}}), (c:Condition {{name: '{cond_name}'}}) "
                f"MERGE (pol)-[:REQUIRES_CONDITION]->(c);"
            )
            relationships.append({"source": pol_id, "rel": "REQUIRES_CONDITION", "target": cond_name})

        # Exclusions (disqualifying conditions)
        for excl in pol.get("seven_day_return", {}).get("exclusions", []):
            nodes["conditions"].add(excl)
            cypher_statements.append(f"MERGE (c:Condition {{name: '{excl}', type: 'exclusion'}});")
            cypher_statements.append(
                f"MATCH (pol:Policy {{id: '{pol_id}'}}), (c:Condition {{name: '{excl}'}}) "
                f"MERGE (pol)-[:EXCLUDES_CONDITION]->(c);"
            )
            relationships.append({"source": pol_id, "rel": "EXCLUDES_CONDITION", "target": excl})

    # Process Products, Categories, Brands
    for prod in products:
        prod_id = prod["id"]
        prod_name = prod["name"]
        cat_name = prod["category"]
        brand_name = prod["brand"].split("/")[0].strip()
        price = prod["price"]
        sn_prefix = prod["sn_prefix"]
        policy_id = prod["policy_id"]

        nodes["products"].append(prod)
        nodes["categories"].add(cat_name)
        nodes["brands"].add(brand_name)

        cypher_statements.append(
            f"MERGE (p:Product {{id: '{prod_id}'}}) "
            f"SET p.name = '{prod_name}', p.price = {price}, p.sn_prefix = '{sn_prefix}', p.warranty_years = {prod['warranty_years']};"
        )
        cypher_statements.append(f"MERGE (cat:Category {{name: '{cat_name}'}});")
        cypher_statements.append(f"MERGE (b:Brand {{name: '{brand_name}'}});")

        cypher_statements.append(
            f"MATCH (p:Product {{id: '{prod_id}'}}), (cat:Category {{name: '{cat_name}'}}) "
            f"MERGE (p)-[:BELONGS_TO_CATEGORY]->(cat);"
        )
        cypher_statements.append(
            f"MATCH (p:Product {{id: '{prod_id}'}}), (b:Brand {{name: '{brand_name}'}}) "
            f"MERGE (p)-[:MANUFACTURED_BY]->(b);"
        )
        cypher_statements.append(
            f"MATCH (p:Product {{id: '{prod_id}'}}), (pol:Policy {{id: '{policy_id}'}}) "
            f"MERGE (p)-[:GOVERNED_BY]->(pol);"
        )

        relationships.append({"source": prod_id, "rel": "BELONGS_TO_CATEGORY", "target": cat_name})
        relationships.append({"source": prod_id, "rel": "MANUFACTURED_BY", "target": brand_name})
        relationships.append({"source": prod_id, "rel": "GOVERNED_BY", "target": policy_id})

    # Export graph data
    graph_export = {
        "nodes": {
            "products": nodes["products"],
            "categories": list(nodes["categories"]),
            "brands": list(nodes["brands"]),
            "policies": nodes["policies"],
            "conditions": list(nodes["conditions"])
        },
        "relationships": relationships
    }

    graph_json_path = GRAPH_DIR / "extracted_graph.json"
    with open(graph_json_path, "w", encoding="utf-8") as f:
        json.dump(graph_export, f, ensure_ascii=False, indent=2)

    cypher_file_path = CYPHER_DIR / "seed_graph.cypher"
    with open(cypher_file_path, "w", encoding="utf-8") as f:
        f.write("\n".join(cypher_statements) + "\n")

    print(f"[OK] Extracted Knowledge Graph elements:")
    print(f"  - Products: {len(nodes['products'])}")
    print(f"  - Categories: {len(nodes['categories'])}")
    print(f"  - Brands: {len(nodes['brands'])}")
    print(f"  - Policies: {len(nodes['policies'])}")
    print(f"  - Conditions: {len(nodes['conditions'])}")
    print(f"  - Relationships: {len(relationships)}")
    print(f"[OK] Exported to: {graph_json_path} and {cypher_file_path}")

if __name__ == "__main__":
    extract_graph_elements()
