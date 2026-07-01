import faiss
import pickle
import numpy as np
import pandas as pd
import time
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types

# =====================================================================
# 1. SETUP GEMINI CLIENT & RESOURCES
# =====================================================================
GEMINI_API_KEY = "INPUT_API_KEY" 
client = genai.Client(api_key=GEMINI_API_KEY)

print("Memuat database FAISS untuk pengujian...")
model_embedding = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
index = faiss.read_index("vector_db/faiss_index.bin")

with open("vector_db/chunks.pkl", "rb") as f:
    structured_chunks = pickle.load(f)

# =====================================================================
# 2. DATASET PERTANYAAN UJI (5 Pertanyaan Representatif RPS)
# =====================================================================
test_questions = [
    "Siapa penemu bahasa C?",
    "Bagaimana cara kerja call by reference pada fungsi C?",
    "Apa perbedaan antara konstanta karakter 'x' dan string \"x\"?",
    "Bagaimana cara mendeklarasikan array berdimensi satu di C?",
    "Jelaskan prinsip dasar algoritma sorting bubble sort!"
]

# =====================================================================
# 3. FUNGSI RAG PIPELINE (Hanya 1x Panggilan API per Pertanyaan)
# =====================================================================
def get_rag_response(question, max_retries=3, delay_seconds=10):
    # Retrieval Lokal via FAISS
    query_embedding = model_embedding.encode([question])
    _, indices = index.search(np.array(query_embedding).astype("float32"), k=3)
    
    contexts = []
    sources = set()
    for idx in indices[0]:
        contexts.append(structured_chunks[idx].page_content)
        sources.add(structured_chunks[idx].metadata.get("source", "Unknown"))
        
    context_text = "\n\n---\n\n".join(contexts)
    source_text = ", ".join(sources)
    
    system_instruction = f"""Anda adalah Asisten Akademik mata kuliah Dasar Pemrograman C.
Jawab pertanyaan berdasarkan dokumen referensi berikut secara detail dan ramah.
[DOKUMEN REFERENSI]
{context_text}"""
    
    # Proteksi Auto-Retry jika server sibuk
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model='gemini-2.5-flash',
                contents=question,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.3,
                )
            )
            return response.text, context_text, source_text
        except Exception as e:
            if "503" in str(e) or "429" in str(e):
                print(f"⚠️ Batasan kuota/server sibuk (Attempt {attempt+1}/{max_retries}). Menunggu...")
                time.sleep(delay_seconds)
            else:
                raise e
                
    return "Gagal mendapatkan respon akibat pembatasan kuota API.", context_text, source_text

# =====================================================================
# 4. EKSEKUSI PIPELINE LOGGER
# =====================================================================
if __name__ == "__main__":
    evaluation_results = []
    
    print(f"\nMemulai pengujian dan pencatatan RAG otomatis ({len(test_questions)} pertanyaan)...\n")
    
    for i, q in enumerate(test_questions):
        print(f"[{i+1}/{len(test_questions)}] Memproses pertanyaan: '{q}'")
        
        # Ambil jawaban chatbot
        ans, ctx, src = get_rag_response(q)
        
        # Simpan log terstruktur + kolom kosong untuk penilaian manual timmu
        evaluation_results.append({
            "No": i + 1,
            "Pertanyaan": q,
            "Sumber Terambil (FAISS)": src,
            "Konteks Dokumen": ctx,
            "Jawaban Chatbot (Gemini)": ans,
            "Skor Faithfulness (1-5)": "",
            "Skor Relevance (1-5)": "",
            "Catatan Review Kualitatif": ""
        })
        
        # Jeda aman antar request
        if i < len(test_questions) - 1:
            time.sleep(5)
    
    # Eksport ke Excel
    df = pd.DataFrame(evaluation_results)
    df.to_excel("data_evaluasi_rag.xlsx", index=False)
    
    print("\n==================================================")
    print("✓ Pencatatan Selesai! File siap diisi penilaian manual:")
    print("  -> data_evaluasi_rag.xlsx")
    print("==================================================")