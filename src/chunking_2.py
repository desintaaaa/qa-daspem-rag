from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Folder PDF
PDF_FOLDER = Path("data/raw")

# Cari semua file PDF
pdf_files = list(PDF_FOLDER.glob("*.pdf"))

# Menyimpan seluruh halaman
all_documents = []

# Load semua PDF
for pdf_file in pdf_files:
    loader = PyPDFLoader(str(pdf_file))
    documents = loader.load()
    all_documents.extend(documents)

print(f"Total halaman: {len(all_documents)}")

# Eksperimen 2
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

# Proses chunking
chunks = text_splitter.split_documents(all_documents)

print(f"\nJumlah chunk: {len(chunks)}")

print("\n===== METADATA =====\n")
print(chunks[0].metadata)

# Menampilkan beberapa chunk pertama
for i in range(3):
    print(f"\n===== CHUNK {i+1} =====\n")
    print(chunks[i].page_content)