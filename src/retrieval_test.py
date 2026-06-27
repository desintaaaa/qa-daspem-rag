from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
import re

# ==========================
# LOAD DAN CHUNKING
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
# PERTANYAAN USER
# ==========================

question = input("Masukkan pertanyaan: ").lower()

print("\nMencari chunk yang relevan...\n")

found = False

for i, chunk in enumerate(structured_chunks):

    if any(
        word in chunk.page_content.lower()
        for word in question.split()
    ):

        print(f"===== CHUNK {i+1} =====\n")

        print(chunk.page_content[:1000])

        print("\nSumber:")
        print(chunk.metadata)

        found = True
        break

if not found:
    print("Tidak ditemukan chunk yang relevan.")