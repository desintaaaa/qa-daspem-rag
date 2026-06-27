from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
import re

# ======================
# LOAD PDF
# ======================

PDF_FOLDER = Path("data/raw")
pdf_files = list(PDF_FOLDER.glob("*.pdf"))

structured_chunks = []

for pdf_file in pdf_files:

    loader = PyPDFLoader(str(pdf_file))
    documents = loader.load()

    full_text = "\n".join(
        [doc.page_content for doc in documents]
    )

    sections = re.split(
        r'(?=\d+\.\s*\d+)',
        full_text
    )

    for section in sections:

        section = section.strip()

        if len(section) > 50:

            structured_chunks.append(
                Document(
                    page_content=section,
                    metadata={
                        "source": pdf_file.name
                    }
                )
            )

print(f"Jumlah chunk: {len(structured_chunks)}")

# ======================
# EMBEDDING
# ======================

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

texts = [
    chunk.page_content
    for chunk in structured_chunks
]

embeddings = model.encode(texts)

# ======================
# FAISS
# ======================

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(
    np.array(embeddings).astype("float32")
)

# ======================
# SIMPAN VECTOR DB
# ======================

Path("vector_db").mkdir(exist_ok=True)

faiss.write_index(
    index,
    "vector_db/faiss_index.bin"
)

with open(
    "vector_db/chunks.pkl",
    "wb"
) as f:
    pickle.dump(
        structured_chunks,
        f
    )

print("\nVector database berhasil disimpan.")
print("faiss_index.bin")
print("chunks.pkl")