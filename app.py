import streamlit as st
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types
from pydantic import BaseModel

# =====================================================================
# 1. CONFIGURATION & PAGE SETUP
# =====================================================================
st.set_page_config(
    page_title="Asisten Akademik Dasar Pemrograman",
    page_icon="💬",
    layout="wide"
)

# MASUKKAN API KEY KAMU DI SINI
GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]

@st.cache_resource
def init_resources():
    # Menggunakan cache agar database tidak di-load ulang setiap ada interaksi user
    model_embedding = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    index = faiss.read_index("vector_db/faiss_index.bin")
    with open("vector_db/chunks.pkl", "rb") as f:
        structured_chunks = pickle.load(f)
    client = genai.Client(api_key=GEMINI_API_KEY)
    return model_embedding, index, structured_chunks, client

model_embedding, index, structured_chunks, client = init_resources()

# =====================================================================
# 2. FUNGSI RETRIEVAL & CORE ENGINE
# =====================================================================
def retrieve_context(question, k=3):
    query_embedding = model_embedding.encode([question])
    distances, indices = index.search(
        np.array(query_embedding).astype("float32"), 
        k=k
    )
    contexts = []
    sources = set()
    for idx in indices[0]:
        contexts.append(structured_chunks[idx].page_content)
        sources.add(structured_chunks[idx].metadata.get("source", "Unknown"))
    return "\n\n---\n\n".join(contexts), ", ".join(sources)

class ChatResponse(BaseModel):
    is_relevant: bool
    answer: str

def get_chat_response(message, context):
    system_instruction = f"""Anda adalah Asisten Akademik mata kuliah Dasar Pemrograman menggunakan Bahasa C.
Tugas Anda adalah menjawab pertanyaan mahasiswa berdasarkan data modul perkuliahan yang diberikan di bawah ini.

[DOKUMEN MODUL REFERENSI]
{context}

[INSTRUKSI]
1. Jawablah menggunakan Bahasa Indonesia yang edukatif, jelas, dan ramah bagi mahasiswa.
2. Jika jawaban atau kodenya terdapat di dalam dokumen referensi, jelaskan secara terperinci.
3. Jika pertanyaan sama sekali tidak ada hubungannya dengan materi dasar pemrograman C di atas, jawab dengan sopan bahwa informasi tersebut tidak tersedia di modul kuliah.
4. Tentukan apakah pertanyaan tersebut relevan dengan materi dasar pemrograman menggunakan bahasa C. Set `is_relevant` ke `true` jika ya, dan `false` jika tidak.
"""
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=message,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.3,
            response_mime_type="application/json",
            response_schema=ChatResponse,
        )
    )
    return response.parsed

# =====================================================================
# 3. INTERFACE DESIGN (Chat UI & Toolbar)
# =====================================================================

st.markdown("<h1 style='text-align: center;'>Asisten Akademik Dasar Pemrograman Bahasa C</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #808495; font-size: 0.95rem; margin-bottom: 20px;'>Sistem Tanya Jawab Modul Kuliah Dasar Pemrograman oleh Dr. Wiranto, M.Kom, M.Cs.</p>", unsafe_allow_html=True)

# Toolbar horisontal untuk Info Sistem & Bersihkan Obrolan
col_space1, col_btn1, col_btn2, col_space2 = st.columns([1.5, 1, 1, 1.5])

with col_btn1:
    with st.popover("ℹ️ Info Sistem", use_container_width=True):
        st.markdown(
            """
            **Pipeline RAG:**
            - **Embedding:** `All-MiniLM-L6-v2`
            - **Vector DB:** `FAISS`
            - **LLM Engine:** `Gemini 2.5 Flash`
            
            **Cakupan Materi:**
            Modul Dasar Pemrograman C oleh Dr. Wiranto, M.Kom, M.Cs.
            """
        )

with col_btn2:
    if st.button("🗑️ Bersihkan Obrolan", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.write("---")

# Inisialisasi riwayat obrolan di session state jika belum ada
if "messages" not in st.session_state:
    st.session_state.messages = []

# 1. TAMPILKAN SEMUA RIWAYAT PESAN TERLEBIH DAHULU (Lama maupun yang Baru)
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 2. MASUKKAN INPUT USER DI BAGIAN PALING BAWAH
if user_query := st.chat_input("Ketik pertanyaan Anda seputar Dasar Pemrograman di sini..."):
    # Tampilkan pesan user secara instan di UI
    with st.chat_message("user"):
        st.markdown(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})

    # Proses RAG & LLM langsung berjalan di bawah input
    with st.chat_message("assistant"):
        with st.spinner("Mencari referensi modul dan merumuskan jawaban..."):
            try:
                # Ambil konteks dan panggil Gemini API
                context, sources = retrieve_context(user_query, k=3)
                chat_res = get_chat_response(user_query, context)
                if chat_res.is_relevant:
                    full_response = f"{chat_res.answer}\n\n📚 **Sumber Referensi:** `{sources}`"
                else:
                    full_response = chat_res.answer
                
                # Tampilkan jawaban bot
                st.markdown(full_response)
                st.session_state.messages.append({"role": "assistant", "content": full_response})
                
                # Rerun otomatis agar posisi input teks langsung turun ke bawah obrolan baru
                st.rerun()
            except Exception as e:
                st.error(f"Terjadi kesalahan: {str(e)}")
