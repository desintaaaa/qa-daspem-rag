from sentence_transformers import SentenceTransformer

# Load model embedding
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Contoh teks
text = """
CPU merupakan otak komputer yang menjalankan instruksi program.
"""

embedding = model.encode(text)

print("Dimensi embedding:", len(embedding))

print("\n5 nilai pertama:")
print(embedding[:5])