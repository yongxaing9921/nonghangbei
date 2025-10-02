import os
import json
import sqlite3
import fitz  # PyMuPDF，用于PDF分割
import numpy as np
import faiss
from openpyxl.styles.builtins import output


#


################################
# 1. 读取 PDF 目录，按页转 JSON
################################
def pdfs_to_json(pdf_dir, output_json="pdf_records.json"):
    all_pages = []
    for file in os.listdir(pdf_dir):
        if file.endswith(".pdf"):
            pdf_path = os.path.join(pdf_dir, file)
            doc = fitz.open(pdf_path)
            for i in range(len(doc)):
                text = doc[i].get_text("text").strip()
                if text:
                    all_pages.append({
                        "type": "pdf_page",
                        "file": file,
                        "page": i + 1,
                        "content": text
                    })
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(all_pages, f, ensure_ascii=False, indent=2)
    print(f"✅ Saved {len(all_pages)} PDF pages into {output_json}")
    return output_json

output_json = pdfs_to_json('tk_sms')
print(output_json)
