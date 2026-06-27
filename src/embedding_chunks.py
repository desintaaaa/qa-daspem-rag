from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer
import re

# ==========================
# LOAD PDF
# ==========================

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

# ==========================
# LOAD EMBEDDING MODEL
# ==========================

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# ==========================
# EMBEDDING
# ==========================

texts = [
    chunk.page_content
    for chunk in structured_chunks
]

embeddings = model.encode(texts)

# ==========================
# OUTPUT
# ==========================

print(f"Jumlah chunk: {len(structured_chunks)}")
print(f"Jumlah embedding: {len(embeddings)}")
print(f"Dimensi embedding: {len(embeddings[0])}")

print("\n===== CHUNK PERTAMA =====\n")
print(structured_chunks[0].page_content[:300])

print("\n===== 10 NILAI PERTAMA =====\n")
print(embeddings[0][:10])