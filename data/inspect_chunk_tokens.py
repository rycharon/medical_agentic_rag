import json
from pathlib import Path

from transformers import AutoTokenizer

# 脚本在 data 文件夹内，parents[1] 找到项目根目录。
PROJECT_DIR = Path(__file__).resolve().parents[1]

# 使用筛选后的文件，因为它是后面准备入库的数据。
INPUT_FILE = PROJECT_DIR / "data/processed/textbooks/chunks_c600_o80_v1_filtered.jsonl"

# 这里要和后续实际使用的 Embedding 模型保持一致。
MODEL_NAME = "BAAI/bge-small-zh-v1.5"

# 每次交给 tokenizer 128 条文本，避免一次生成所有 token ID。
BATCH_SIZE = 128


def main():
    # tokenizer 把文本转换成一串整数 ID。
    # 例如，一条文本得到 420 个 ID，就说明它占用 420 个 token。
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # 从 tokenizer 配置读取输入长度上限。
    token_limit = tokenizer.model_max_length

    # 读取 JSONL。每个非空行都是一条完整记录。
    with INPUT_FILE.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]

    longest = 0
    over_limit_count = 0
    examples = []

    # range 的第三个参数是步长。
    # start 依次是 0、128、256……每次取出一小批记录。
    for start in range(0, len(records), BATCH_SIZE):
        batch = records[start : start + BATCH_SIZE]
        texts = [record["text"] for record in batch]

        encoded = tokenizer(
            texts,
            # 加入模型实际使用的特殊 token，一并计入长度。
            add_special_tokens=True,
            # 必须关闭截断：如果先截到 512，就测不到原来超了多少。
            truncation=False,
            # 不填充短文本，这样每条记录保留自己的实际长度。
            padding=False,
            # 本次特意保留超长输入用于统计，不需要逐条打印警告。
            verbose=False,
        )

        # zip 把原记录和它对应的那串 token ID 配成一对。
        for record, token_ids in zip(batch, encoded["input_ids"]):
            token_count = len(token_ids)
            longest = max(longest, token_count)

            if token_count > token_limit:
                over_limit_count += 1

                # 只记录前三条例子，避免终端刷屏。
                if len(examples) < 3:
                    examples.append(
                        {
                            "chunk_id": record["metadata"]["chunk_id"],
                            "字符数": len(record["text"]),
                            "token 数": token_count,
                        }
                    )

    print("检查块数：", len(records))
    print("模型 token 上限：", token_limit)
    print("实测最大 token 数：", longest)
    print("超限块数：", over_limit_count)
    print("超限示例：", examples)


if __name__ == "__main__":
    main()
