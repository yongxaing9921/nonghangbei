# from langchain_community.document_loaders import PyPDFLoader
#
# loader = PyPDFLoader("flbe2.pdf")
# pages = loader.load()
# print(pages)

from langchain_community.document_loaders import JSONLoader

import json
from pathlib import Path
from pprint import pprint
import jq
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from torch.nn.functional import embedding

# =========================
# 配置
# =========================
JSON_FILE_PATH = 'insurance_rates.json'
OUTPUT_VECTOR_FILE = 'product_embeddings.npy'
MODEL_NAME = 'BAAI/bge-large-zh-v1.5'  # 推荐使用中文版 bge 模型（专为中文优化）
# 如果没有中文环境，可用 paraphrase-multilingual-MiniLM-L12-v2

# =========================
# 加载 embedding 模型（支持中文）
# =========================
print("加载 Embedding 模型...")
model = SentenceTransformer(MODEL_NAME)

file_path='insurance_rates.json'
data = json.loads(Path(file_path).read_text())
print(data)
embedding = model.encode(data, convert_to_numpy=True, normalize_embeddings=True)
print(embedding.shape)
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter

# Load the document, split it into chunks, embed each chunk and load it into the vector store.


from langchain_community.vectorstores import FAISS
import faiss
import numpy as np

# 假设你的向量是 numpy.ndarray 类型，形状 (N, D)
embeddings = np.array(embedding).astype('float32')
print(embeddings)
# 获取向量维度
d = embeddings.shape[1]

# 建立 IndexFlatL2 索引（最简单的欧式距离索引）
index = faiss.IndexFlatL2(d)

# 添加数据到索引
index.add(embeddings)

print("Total vectors in index:", index.ntotal)

# id2text = {i: text for i, text in enumerate(data)}
# query 向量 (比如用户输入的问题做embedding)

# query_embeddings = '一位sex是female，age是10，五年交费率是多少'
# query_embedding = model.encode(query_embeddings, convert_to_numpy=True, normalize_embeddings=True)
# query = np.array(query_embedding).astype("float32").reshape(1, -1)
# print(query)
# # 从 faiss 检索前 k 个
# D, I = index.search(query, k=10)
#
# # 输出结果
# for rank, idx in enumerate(I[0]):
#     print(f"Rank {rank+1} | Score: {D[0][rank]} | Text: {id2text[idx]}")


# db = FAISS.from_documents(data, emb_fn)# data = loader.load()
# loader = CSVLoader(file_path='insurance_rates.csv', csv_args={
#     'delimiter': ',',
#     'quotechar': '"',
#     'fieldnames': ['id', 'name', 'degree']
#     },
#     source_column='id'
# )
#
# loader.load()
# print(loader.load())


