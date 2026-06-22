from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader

# Folder berisi semua PDF
PDF_FOLDER = Path("data/raw")

# Cari semua file PDF
pdf_files = list(PDF_FOLDER.glob("*.pdf"))

# Menyimpan seluruh halaman dari semua PDF
all_documents = []

print("=" * 50)
print(f"Ditemukan {len(pdf_files)} file PDF")
print("=" * 50)

# Load setiap PDF
for pdf_file in pdf_files:
    try:
        loader = PyPDFLoader(str(pdf_file))
        documents = loader.load()

        print(f"✓ {pdf_file.name} -> {len(documents)} halaman")

        # Gabungkan ke list utama
        all_documents.extend(documents)

    except Exception as e:
        print(f"✗ Gagal membaca {pdf_file.name}")
        print(f"  Error: {e}")

print("\n" + "=" * 50)
print(f"Total halaman yang berhasil dimuat: {len(all_documents)}")
print("=" * 50)

# Tampilkan contoh metadata
if all_documents:
    print("\n===== CONTOH METADATA =====")
    print(all_documents[0].metadata)

    print("\n===== CONTOH ISI HALAMAN PERTAMA =====")
    print(all_documents[0].page_content[:1000])