import json
import numpy as np
from openai import embeddings
from sentence_transformers import SentenceTransformer
import faiss
from pathlib import Path
import os
import sqlite3

def get_embedding_qwen(texts, model_name="qwen-vl"):
    # 输入: texts = ["xxx", "yyy"]
    # 输出: list of list, 每个是向量
    return [[0.1, 0.2, ...], ...]
def get_embedding_Moka(text,model_name = "moka-ai/m3e-base"):
    model = SentenceTransformer(model_name)
    embeddings = model.encode(text,convert_to_numpy=True, normalize_embeddings=True)
    return embeddings

def get_embedding_bge(text,model_name="BAAI/bge-large-zh-v1.5"):
    JSON_FILE_PATH = 'insurance_rates_4.json'
    OUTPUT_VECTOR_FILE = 'product_embeddings.npy'
    MODEL_NAME = model_name
    model = SentenceTransformer(MODEL_NAME)
    # data = json.loads(Path(file_path).read_text())
    embeddings = model.encode(text, convert_to_numpy=True, normalize_embeddings=True)
    return embeddings


def save_embeddings(embeddings, save_path="embeddings.npy"):
    """
    把向量保存为 .npy 文件
    """
    np.save(save_path, embeddings)
    print(f"✅ Embeddings saved to {save_path}")

def embed_texts(model_name, texts):
    """
    向量化，更换不同模型
    """
    if model_name.startswith("qwen"):
        embeddings = get_embedding_qwen(texts, model_name=model_name)
    else:
        embeddings = get_embedding_bge(texts,model_name=model_name)
    return embeddings.astype(np.float32)


def extract_text_from_json(data, texts=None):
    """递归提取 JSON 里的所有文本字段"""
    if texts is None:
        texts = []
    if isinstance(data, dict):
        for k, v in data.items():
            extract_text_from_json(v, texts)
    elif isinstance(data, list):
        for item in data:
            extract_text_from_json(item, texts)
    else:
        # 如果是基础类型就转成字符串
        if data is not None and str(data).strip():
            texts.append(str(data))

    print(texts)
    return texts


def load_json_files(folder_path):
    """
    读取文件夹下所有 JSON 文件，保持每条记录的原始结构
    """
    all_records = []
    for file in os.listdir(folder_path):
        if file.endswith(".json"):
            with open(os.path.join(folder_path, file), "r", encoding="utf-8") as f:
                try:
                    data = json.load(f)
                    if isinstance(data, list):
                        for item in data:
                            all_records.append(item)
                    else:
                        all_records.append(data)
                except Exception as e:
                    print(f"❌ 解析 {file} 出错: {e}")
    return all_records
def prepare_texts_for_embedding(records):
    """
    把 JSON 对象转成字符串，用于向量化
    """
    return [json.dumps(record, ensure_ascii=False) for record in records]

def load_embeddings(save_path="embeddings.npy"):
    """
    加载之前保存的 .npy 文件
    """
    embeddings = np.load(save_path)
    print(f"✅ Embeddings loaded from {save_path}, shape={embeddings.shape}")
    return embeddings


def init_database(db_path="docs.db"):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content TEXT
        )
    """)
    conn.commit()
    return conn

def build_faiss_index(json_folder, model_name, db_path="docs.db", embedding_path="embeddings.npy"):
    # 1. 加载 JSON 数据
    records = load_json_files(json_folder)
    print(f"Loaded {len(records)} records")

    # 2. 向量化
    texts = prepare_texts_for_embedding(records)
    print(texts)
    embeddings = embed_texts(model_name, texts)
    print(f"Generated embeddings shape: {embeddings.shape}")

    # 3. 保存向量到 .npy
    save_embeddings(embeddings, embedding_path)

    # 4. 存数据库（保存原始 JSON）
    conn = init_database(db_path)
    cursor = conn.cursor()
    for record in records:
        cursor.execute("INSERT INTO documents(content) VALUES (?)",
                       (json.dumps(record, ensure_ascii=False),))
    conn.commit()

    # 5. 构建 FAISS 索引
    faiss.normalize_L2(embeddings)
    d = embeddings.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(embeddings)
    print("FAISS index built, total vectors:", index.ntotal)

    return index, conn


# index, conn = build_faiss_index("../RAG/data", model_name="BAAI/bge-large-zh-v1.5")
