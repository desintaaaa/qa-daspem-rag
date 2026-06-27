from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
import re

# Folder PDF
PDF_FOLDER = Path("data/raw")

# Cari semua file PDF
pdf_files = list(PDF_FOLDER.glob("*.pdf"))

# Menyimpan seluruh chunk
structured_chunks = []

for pdf_file in pdf_files:

    loader = PyPDFLoader(str(pdf_file))
    documents = loader.load()

    # Gabungkan semua halaman menjadi satu teks
    full_text = "\n".join(
        [doc.page_content for doc in documents]
    )

    # Perbaikan regex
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

print(f"Jumlah structured chunk: {len(structured_chunks)}")

for i in range(min(5, len(structured_chunks))):

    print(f"\n===== CHUNK {i+1} =====\n")

    print(structured_chunks[i].page_content[:1000])

    print("\nMETADATA:")
    print(structured_chunks[i].metadata)