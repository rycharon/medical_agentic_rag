"""批量构建 CMedTEB 的 Milvus 向量索引。用 --limit 执行独立的样本试跑。"""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from time import perf_counter

from config import settings

PROJECT_DIR = Path(__file__).resolve().parents[1]
CMEDTEB_DIR = PROJECT_DIR / "data" / "cmedteb"
SAMPLE_SEED = 42
ID_BYTES = 128
TITLE_BYTES = 256
FIELDS = ("chunk_id", "doc_id", "text", "start_index", "end_index")
V2_FIELDS = ("chunk_id", "doc_id", "text", "title", "retrieval_text", "start_index", "end_index")


def inspect_units(file):
    digest = hashlib.sha256()
    count = 0
    for count, line in enumerate(file, 1):
        digest.update(line)
    file.seek(0)
    return digest.hexdigest(), count


def index_identity(
    manifest,
    units_sha,
    count,
    dimension,
    limit=None,
    *,
    index_type=None,
    hnsw_m=None,
    hnsw_ef_construction=None,
):
    has_title = "title_injection_max_chars" in manifest.get("chunking", {})
    schema_version = 2 if has_title else 1
    fields = V2_FIELDS if has_title else FIELDS
    resolved_type = (index_type or settings.milvus_index_type).upper()
    if resolved_type not in {"FLAT", "HNSW"}:
        raise ValueError(f"不支持的 Milvus 索引类型：{resolved_type}")
    config = {
        "schema_version": schema_version,
        "fields": list(fields),
        "retrieval_units_file": "data/cmedteb/prepared/retrieval_units.jsonl",
        "retrieval_units_sha256": units_sha,
        "corpus_sha256": manifest["raw_files"]["corpus.jsonl"]["sha256"],
        "total_retrieval_units": count,
        "sample_limit": limit,
        "sample_seed": SAMPLE_SEED if limit is not None else None,
        "model": manifest["tokenizer"]["model"],
        "model_revision": manifest["tokenizer"]["model_revision"],
        "dimension": dimension,
        "max_text_utf8_bytes": manifest["chunking"]["max_observed_utf8_bytes"],
        "max_input_tokens": manifest["chunking"]["max_input_tokens"],
        "index_type": resolved_type,
        "metric_type": "COSINE",
    }
    if resolved_type == "HNSW":
        config["index_params"] = {
            "M": settings.milvus_hnsw_m if hnsw_m is None else hnsw_m,
            "efConstruction": (
                settings.milvus_hnsw_ef_construction
                if hnsw_ef_construction is None
                else hnsw_ef_construction
            ),
        }
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()
    suffix = f"_sample_{limit}" if limit is not None else ""
    return f"cmedteb_dense_v{schema_version}_{fingerprint[:12]}{suffix}", fingerprint, config


def selected_units(file, count, limit, text_limit, token_limit, *, fields=FIELDS):
    positions = set(random.Random(SAMPLE_SEED).sample(range(count), limit)) if limit else None
    seen = set()
    for position, line in enumerate(file):
        if positions is not None and position not in positions:
            continue
        item = json.loads(line)
        row = {field: item[field] for field in fields}
        chunk_id, doc_id, text = row["chunk_id"], row["doc_id"], row["text"]
        for value in (chunk_id, doc_id):
            if not isinstance(value, str) or not 0 < len(value.encode("utf-8")) <= ID_BYTES:
                raise ValueError(f"第 {position + 1} 行 ID 为空、类型无效或超过 {ID_BYTES} 字节")
        if "title" in row:
            title_val = row["title"]
            if not isinstance(title_val, str) or len(title_val.encode("utf-8")) > TITLE_BYTES:
                raise ValueError(f"{chunk_id} 的 title 类型无效或超过 {TITLE_BYTES} 字节")
        index_text = row.get("retrieval_text", text)
        size = len(index_text.encode("utf-8"))
        start, end = row["start_index"], row["end_index"]
        if not (0 < size <= text_limit and size == item["text_bytes"]):
            raise ValueError(f"{chunk_id} 的 UTF-8 字节数无效：{size}")
        if not 0 <= start < end or end - start != len(text):
            raise ValueError(f"{chunk_id} 的字符区间与正文长度不一致")
        if not 0 < item["token_count"] <= token_limit:
            raise ValueError(f"{chunk_id} 超过模型 token 限制或长度无效")
        if chunk_id in seen:
            raise ValueError(f"重复的 chunk_id：{chunk_id}")
        seen.add(chunk_id)
        yield row


def prepare_collection(
    client,
    name,
    version,
    dimension,
    text_limit,
    *,
    fields=FIELDS,
    index_type="FLAT",
    index_params=None,
):
    from pymilvus import DataType

    if not client.has_collection(name, timeout=10):
        schema = client.create_schema(auto_id=False, enable_dynamic_field=False, description=version)
        schema.add_field("chunk_id", DataType.VARCHAR, max_length=ID_BYTES, is_primary=True)
        schema.add_field("doc_id", DataType.VARCHAR, max_length=ID_BYTES)
        schema.add_field("text", DataType.VARCHAR, max_length=text_limit)
        if "title" in fields:
            schema.add_field("title", DataType.VARCHAR, max_length=TITLE_BYTES)
        if "retrieval_text" in fields:
            schema.add_field("retrieval_text", DataType.VARCHAR, max_length=text_limit)
        schema.add_field("start_index", DataType.INT64)
        schema.add_field("end_index", DataType.INT64)
        schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=dimension)
        client.create_collection(collection_name=name, schema=schema, timeout=30)

    details = client.describe_collection(name, timeout=10)
    db_fields = {field["name"]: field for field in details["fields"]}
    if (
        details["description"] != version
        or set(db_fields) != {*fields, "embedding"}
        or db_fields["embedding"]["params"]["dim"] != dimension
        or db_fields["text"]["params"]["max_length"] != text_limit
        or ("retrieval_text" in db_fields and db_fields["retrieval_text"]["params"]["max_length"] != text_limit)
        or not db_fields["chunk_id"].get("is_primary")
    ):
        raise RuntimeError(f"集合 {name} 的数据版本或字段定义不匹配")

    resolved_type = index_type.upper()
    if "embedding" not in client.list_indexes(name, field_name="embedding", timeout=10):
        index = client.prepare_index_params()
        add_kwargs = {"params": dict(index_params)} if index_params else {}
        index.add_index(
            field_name="embedding",
            index_name="embedding",
            index_type=resolved_type,
            metric_type="COSINE",
            **add_kwargs,
        )
        client.create_index(name, index_params=index, timeout=300)

    index = client.describe_index(name, "embedding", timeout=10)
    if (index["index_type"], index["metric_type"]) != (resolved_type, "COSINE"):
        raise RuntimeError(f"集合 {name} 的向量索引配置不匹配")
    if resolved_type == "HNSW" and index_params:
        actual_params = index.get("params") or {}
        for key, expected_val in index_params.items():
            actual_val = actual_params.get(key, index.get(key))
            if str(actual_val) != str(expected_val):
                raise RuntimeError(f"集合 {name} 的 HNSW 参数 {key} 不匹配：{actual_val} != {expected_val}")
    client.load_collection(name, timeout=120)


def write_vectors(client, name, model, units, expected, dimension, batch_size, *, fields=FIELDS):
    import numpy as np

    scanned = written = 0
    encode_seconds = upsert_seconds = 0.0
    sample = None
    while batch := list(islice(units, batch_size)):
        sample = sample or batch[0]
        ids = [row["chunk_id"] for row in batch]
        existing = client.get(
            name, ids=ids, output_fields=["chunk_id"], consistency_level="Strong", timeout=15
        )
        existing_ids = {row["chunk_id"] for row in existing}
        pending = [row for row in batch if row["chunk_id"] not in existing_ids]
        if pending:
            started = perf_counter()
            vectors = model.encode(
                [row.get("retrieval_text", row["text"]) for row in pending], batch_size=batch_size,
                normalize_embeddings=True, show_progress_bar=False,
            )
            encode_seconds += perf_counter() - started
            if vectors.shape != (len(pending), dimension) or not np.isfinite(vectors).all():
                raise RuntimeError(f"从 {ids[0]} 开始的批次向量维度或数值无效")
            if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=0.0, atol=1e-4):
                raise RuntimeError(f"从 {ids[0]} 开始的批次向量未归一化")

            rows = [
                {**row, "embedding": vector.tolist()}
                for row, vector in zip(pending, vectors, strict=True)
            ]
            started = perf_counter()
            result = client.upsert(name, data=rows, timeout=30)
            upsert_seconds += perf_counter() - started
            if result["upsert_count"] != len(rows):
                raise RuntimeError(f"从 {ids[0]} 开始的批次写入数量不符")
            written += result["upsert_count"]

        previous_scanned = scanned
        scanned += len(batch)
        if previous_scanned == 0 or scanned == expected or previous_scanned // 1000 != scanned // 1000:
            print(
                f"已扫描 {scanned:,}/{expected:,}，已写入 {written:,}，"
                f"已复用 {scanned - written:,}",
                flush=True,
            )

    if scanned != expected:
        raise RuntimeError(f"实际读取 {scanned} 条，预期 {expected} 条")
    started = perf_counter()
    if written:
        print(f"正在持久化集合 {name}…", flush=True)
        client.flush(name, timeout=180)
    flush_seconds = perf_counter() - started if written else 0.0
    actual = client.query(
        name, output_fields=["count(*)"], consistency_level="Strong", timeout=30
    )[0]["count(*)"]
    if actual != expected:
        raise RuntimeError(f"集合有 {actual} 条，预期 {expected} 条")

    stored = client.get(name, ids=[sample["chunk_id"]], output_fields=[*fields, "embedding"],
                        consistency_level="Strong", timeout=15)[0]
    if any(stored[field] != sample[field] for field in fields) or len(stored["embedding"]) != dimension:
        raise RuntimeError(f"回读的 {sample['chunk_id']} 字段或向量维度不符")
    return {
        "collection_count": actual,
        "written": written,
        "reused": scanned - written,
        "encode_seconds": encode_seconds,
        "upsert_seconds": upsert_seconds,
        "flush_seconds": flush_seconds,
        "encode_units_per_second": written / encode_seconds if written else None,
        "upsert_units_per_second": written / upsert_seconds if written else None,
        "readback_chunk_id": sample["chunk_id"],
    }


def peak_process_memory():
    if sys.platform == "win32":
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command",
             f"(Get-Process -Id {os.getpid()}).PeakWorkingSet64"],
            capture_output=True, text=True, check=True, timeout=5,
        )
        return int(result.stdout.strip())
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="固定种子抽取的检索单元数，留空时读取全量")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", help="编码设备，默认读取项目配置")
    parser.add_argument("--cpu-threads", type=int)
    parser.add_argument("--report-dir", type=Path, default=CMEDTEB_DIR / "index_runs")
    args = parser.parse_args()
    for option in ("limit", "batch_size", "cpu_threads"):
        value = getattr(args, option)
        if value is not None and value < 1:
            parser.error(f"--{option.replace('_', '-')} 必须为正整数")

    if not __package__:
        sys.path.insert(0, str(PROJECT_DIR))
    import torch
    from pymilvus import MilvusClient

    from config import settings
    from rag_modules.dense_retriever import load_embedding_model

    started = perf_counter()
    prepared = CMEDTEB_DIR / "prepared"
    manifest = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))
    model_name = manifest["tokenizer"]["model"]
    revision = manifest["tokenizer"]["model_revision"]
    token_limit = manifest["chunking"]["max_input_tokens"]
    text_limit = manifest["chunking"]["max_observed_utf8_bytes"]
    dimension = settings.embedding_dim
    device = args.device or settings.device
    if args.cpu_threads is not None:
        torch.set_num_threads(args.cpu_threads)
    if device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("当前 PyTorch 无法使用 CUDA，请选择可用设备")

    units_path = prepared / "retrieval_units.jsonl"
    with units_path.open("rb") as file:
        units_sha, count = inspect_units(file)
        if count != manifest["counts"]["retrieval_units"] or count == 0:
            raise ValueError("检索单元数量与阶段 1 清单不一致")
        if args.limit is not None and args.limit > count:
            parser.error(f"--limit 不能超过检索单元总数 {count:,}")

        name, fingerprint, config = index_identity(manifest, units_sha, count, dimension, args.limit)
        print(f"集合 {name}，设备 {device}，批大小 {args.batch_size}", flush=True)

        uri = f"http://{settings.milvus_host}:{settings.milvus_port}"
        client = MilvusClient(uri=uri, timeout=5)
        try:
            server = client.get_server_version(timeout=5)
            load_started = perf_counter()
            model = load_embedding_model(model_name=model_name, revision=revision, device=device)
            load_seconds = perf_counter() - load_started
            get_dimension = getattr(model, "get_embedding_dimension", None)
            if get_dimension is None:
                get_dimension = model.get_sentence_embedding_dimension
            if get_dimension() != dimension or model.max_seq_length != token_limit:
                raise ValueError("BGE 的向量维度或输入上限与当前配置不一致")

            gpu_device = model.device if model.device.type == "cuda" else None
            if device.startswith("cuda") and gpu_device is None:
                raise RuntimeError(f"要求使用 CUDA，BGE 实际加载到 {model.device}")
            if gpu_device is not None:
                torch.cuda.reset_peak_memory_stats(gpu_device)

            fields = tuple(config["fields"])
            prepare_collection(
                client,
                name,
                fingerprint,
                dimension,
                text_limit,
                fields=fields,
                index_type=config["index_type"],
                index_params=config.get("index_params"),
            )
            units = selected_units(file, count, args.limit, text_limit, token_limit, fields=fields)
            metrics = write_vectors(
                client, name, model, units, args.limit or count, dimension, args.batch_size, fields=fields
            )
            if gpu_device is not None:
                metrics["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(gpu_device)
                metrics["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved(gpu_device)
        finally:
            client.close()

    metrics["model_load_seconds"] = load_seconds
    metrics["elapsed_seconds"] = perf_counter() - started
    try:
        metrics["peak_python_working_set_bytes"] = peak_process_memory()
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        metrics["peak_python_working_set_bytes"] = None
        print(f"读取进程峰值内存失败：{exc}", file=sys.stderr)
    report = {
        "collection": name, "index_version": fingerprint, "config": config,
        "environment": {
            "device": str(model.device),
            "batch_size": args.batch_size,
            "torch_cpu_threads": torch.get_num_threads(),
            "torch": str(torch.__version__),
            "milvus": server,
        },
        "metrics": metrics,
    }
    args.report_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = args.report_dir / f"{name}_{timestamp}.json"
    with path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(f"集合 {metrics['collection_count']:,} 条，本次写入 {metrics['written']:,} 条")
    print(f"运行记录 {path}")


if __name__ == "__main__":
    main()
