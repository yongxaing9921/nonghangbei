# retrieve.py
import numpy as np
import sqlite3
import argparse
from embedding import embed_texts, build_faiss_index
import faiss
# ---------- 参数 ----------
TOP_K = 5               # 默认召回条数
JSON_DIR = "../RAG/data"      # json 文件夹
MODEL_NAME = "BAAI/bge-large-zh-v1.5"
DB_PATH = "docs.db"
# --------------------------

def load_faiss_index(json_folder, model_name, db_path="docs.db"):
    import pathlib, faiss, numpy as np
    npy_file = pathlib.Path("embeddings.npy")
    if npy_file.exists():
        embeddings = np.load(npy_file)
        d = embeddings.shape[1]
        index = faiss.IndexFlatL2(d)
        index.add(embeddings)
        print("✅ 从 product_embeddings.npy 加载 FAISS 索引，向量数：", index.ntotal)
    else:
        print("🔄 未找到缓存，重新构建索引…")
        index, _ = build_faiss_index(json_folder, model_name, db_path)
        emb = index.reconstruct_n(0, index.ntotal)
        np.save("product_embeddings.npy", emb)
    return index

def search_query(query, index, k=TOP_K):
    """
    输入 query，返回最相似的 k 条**完整 JSON 字符串**
    """
    # 1. 向量化
    q_emb = embed_texts(MODEL_NAME, [query])
    q_emb = np.asarray(q_emb).astype("float32")
    faiss.normalize_L2(q_emb)
    # 2. 检索
    D, I = index.search(q_emb, k)  # D:距离  I:下标
    # 3. 映射到原文本
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    results = []
    for idx in I[0]:
        cur.execute("SELECT content FROM documents WHERE id=?", (int(idx) + 1,))
        row = cur.fetchone()
        if row:
            results.append(row[0])
    conn.close()
    return results

def main():
    parser = argparse.ArgumentParser(description="RAG 召回示例")
    parser.add_argument("query", type=str, help="用户查询")
    parser.add_argument("-k", "--topk", type=int, default=TOP_K, help="召回条数")
    args = parser.parse_args()

    index = load_faiss_index(JSON_DIR, MODEL_NAME)
    hits = search_query(args.query, index, k=args.topk)
    print(f"\n🔍 查询：{args.query}\n")
    for i, txt in enumerate(hits, 1):
        print(f"【Top-{i}】{txt}\n")

if __name__ == "__main__":
    main()