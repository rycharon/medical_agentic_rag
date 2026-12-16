from pymilvus import MilvusClient

# Python 跑在 Windows 上，通过本机 19530 端口访问 Docker 里的 Milvus。
# timeout=5 表示连接超时设为 5 秒，避免服务未启动时一直等待。
client = MilvusClient(uri="http://127.0.0.1:19530", timeout=5)

try:
    # collection 可以先理解为一张用来存文本和向量的表。
    # list_collections() 只读取已有集合的名称，不会创建或修改任何数据。
    collections = client.list_collections(timeout=5)
    print("Milvus 连接成功")
    print("现有集合：", collections)
finally:
    # 无论查询成功还是报错，都关闭连接。
    client.close()
