// ==============================================================
// 3C Digital Hardware & Compliance Knowledge Graph Schema
// Neo4j 5.x 约束、全文索引与初始架构定义
// ==============================================================

// 1. 唯一性约束 (Uniqueness Constraints)
CREATE CONSTRAINT unique_product_id IF NOT EXISTS FOR (p:Product) REQUIRE p.nodeId IS UNIQUE;
CREATE CONSTRAINT unique_category_id IF NOT EXISTS FOR (c:Category) REQUIRE c.nodeId IS UNIQUE;
CREATE CONSTRAINT unique_brand_id IF NOT EXISTS FOR (b:Brand) REQUIRE b.nodeId IS UNIQUE;
CREATE CONSTRAINT unique_spec_id IF NOT EXISTS FOR (s:SpecItem) REQUIRE s.nodeId IS UNIQUE;
CREATE CONSTRAINT unique_policy_id IF NOT EXISTS FOR (pol:PolicyRule) REQUIRE pol.nodeId IS UNIQUE;
CREATE CONSTRAINT unique_condition_id IF NOT EXISTS FOR (con:Condition) REQUIRE con.nodeId IS UNIQUE;

// 2. 全文检索索引 (Fulltext Indexes) - 用于混合图谱检索中通过关键词快速定位种子实体节点
CREATE FULLTEXT INDEX product_fulltext_index IF NOT EXISTS 
FOR (n:Product|SpecItem|PolicyRule) 
ON EACH [n.name, n.keySpecs, n.warrantySummary];
