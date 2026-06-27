from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document
import faiss
import numpy as np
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

# ======================
# EMBEDDING MODEL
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
# USER QUESTION
# ======================

question = input("Masukkan pertanyaan: ")

query_embedding = model.encode([question])

distances, indices = index.search(
    np.array(query_embedding).astype("float32"),
    k=3
)

print("\n=== HASIL RETRIEVAL ===")

for rank, idx in enumerate(indices[0]):

    print(f"\nTOP {rank+1}")

    print(structured_chunks[idx].page_content[:700])

    print("\nSumber:")
    print(structured_chunks[idx].metadata)