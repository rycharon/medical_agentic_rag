// ==============================================================
// Neo4j 批量导入脚本 (LOAD CSV)
// 通过挂载的 /import 目录高效导入 nodes.csv 与 relationships.csv
// ==============================================================

// 1. 批量创建节点 (按标签分类加载)
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
CALL apoc.merge.node(
    [row[':LABEL']], 
    {nodeId: row.nodeId}, 
    {
        name: row.name, 
        category: row.category, 
        brand: row.brand, 
        price: toInteger(row.price), 
        keySpecs: row.keySpecs, 
        warrantySummary: row.warrantySummary
    }
) YIELD node
RETURN count(node) AS imported_nodes_count;

// 2. 批量创建拓扑关系边
LOAD CSV WITH HEADERS FROM 'file:///relationships.csv' AS row
MATCH (from {nodeId: row[':START_ID']})
MATCH (to {nodeId: row[':END_ID']})
CALL apoc.create.relationship(from, row[':TYPE'], {note: row.note}, to) YIELD rel
RETURN count(rel) AS imported_relationships_count;
