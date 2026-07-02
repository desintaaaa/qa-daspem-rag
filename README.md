# Asisten Akademik Dasar Pemrograman C (RAG System)

Proyek ini adalah sistem tanya-jawab (*Question-Answering*) berbasis **RAG (Retrieval-Augmented Generation)** yang dirancang untuk bertindak sebagai Asisten Akademik mahasiswa pada mata kuliah Dasar Pemrograman menggunakan bahasa C berdasarkan modul perkuliahan resmi.

---

## 📝 Pendahuluan

### Latar Belakang
Dalam lingkungan akademik perguruan tinggi, mahasiswa sering kali dihadapkan pada volume materi perkuliahan yang besar, mulai dari slide presentasi, diktat, hingga buku teks berbentuk PDF. Proses pencarian informasi spesifik di dalam tumpukan dokumen tersebut secara manual memerlukan waktu yang tidak sedikit dan kurang efisien. Di sisi lain, Large Language Models (LLM) konvensional memiliki keterbatasan berupa fenomena halusinasi (*hallucination*) dan ketergantungan pada data pelatihan statis, sehingga tidak memiliki pengetahuan tentang materi lokal atau spesifik dari suatu mata kuliah.

Untuk menjembatani kebutuhan tersebut, pendekatan Retrieval-Augmented Generation (RAG) menjadi solusi yang sangat relevan. RAG mengintegrasikan pencarian dokumen dinamis (retrieval) dengan kemampuan pembuatan teks dari LLM. Dengan sistem ini, asisten tanya jawab tidak hanya menjawab berdasarkan pengetahuan umum, melainkan secara cerdas mengambil potongan materi yang paling relevan dari PDF modul kuliah sebagai basis kontekstual sebelum menghasilkan jawaban. Pendekatan ini memastikan jawaban yang diberikan bersifat faktual, kontekstual, dan meminimalkan risiko halusinasi informasi akademik.

### Rumusan Masalah
Berdasarkan latar belakang di atas, rumusan masalah dalam proyek TBP ini adalah:
1. Bagaimana cara melakukan ekstraksi (*ingestion*), pemotongan (*chunking*), dan representasi teks (*embedding*) yang optimal dari dokumen materi kuliah berformat PDF ke dalam Vector Database lokal?
2. Bagaimana mengintegrasikan Vector Database dengan Gemini API agar sistem mampu melakukan pencarian konteks secara presisi?
3. Bagaimana merancang *prompt engineering* yang terstruktur agar LLM menghasilkan jawaban akademik yang akurat, koheren, dan patuh pada batasan dokumen (*constraint*)?
4. Bagaimana mengukur performa sistem baik secara kuantitatif maupun kualitatif sesuai standar evaluasi NLP?

### Batasan Masalah
Agar implementasi sistem tetap terarah dan sesuai dengan spesifikasi yang telah ditentukan, ditentukan batasan-batasan masalah sebagai berikut:
* Sistem hanya menerima input berupa dokumen akademik lokal mata kuliah Dasar Pemrograman Sains Data UNS berformat PDF.
* Seluruh proses *ingestion*, *chunking*, *embedding*, dan penyimpanan Vector DB dilakukan secara lokal di perangkat komputer (menggunakan FAISS).
* Model Bahasa (LLM) menggunakan Gemini API (Free Tier) yang diakses secara daring melalui endpoint API resmi.
* Dokumen materi kuliah dan interaksi tanya jawab berfokus utama pada Bahasa Indonesia.

### Tujuan
Tujuan dari pengembangan sistem Asisten Tanya Jawab Akademik ini adalah:
* Membangun pipeline RAG lokal yang efisien untuk mengekstrak dan mengindeks pengetahuan dari dokumen materi kuliah.
* Menyediakan antarmuka yang interaktif bagi mahasiswa untuk mengajukan pertanyaan seputar materi kuliah.
* Menghasilkan sistem asisten akademik yang mampu memberikan jawaban dengan tingkat faktualitas tinggi berbasis dokumen referensi asli.

---

## ⚙️ Desain Arsitektur Pipeline RAG

Alur pemrosesan RAG berjalan dalam tahapan berikut secara berurutan:

```mermaid
graph TD
    User([Query Mahasiswa]) --> Embed[all-MiniLM-L6-v2 Embedder]
    Embed --> Retrieve[Pencarian FAISS Vector DB - L2 Distance]
    Retrieve --> TopK[Retrieval Context Top 3 Chunks]
    TopK --> PromptEng[Format Prompt dengan Konteks & Instruksi]
    PromptEng --> Gemini[Gemini 2.5 Flash API]
    Gemini --> Output([Jawaban Akhir + Sumber Referensi])
```

1. **Persiapan Data (Offline)**: Dokumen PDF modul di-ekstrak menjadi teks, dipotong per paragraf/sub-bab (*chunking*), diubah menjadi vektor menggunakan `sentence-transformers`, dan disimpan ke indeks FAISS lokal.
2. **Pencarian Konteks (Retrieval)**: Pertanyaan mahasiswa diubah menjadi vektor dan dicari 3 potongan modul terdekat (Top-3) dari FAISS.
3. **Penyusunan Jawaban (Generation)**: Konteks modul digabung bersama instruksi asisten ke dalam template prompt, kemudian model `gemini-2.5-flash` menyusun jawaban akhir yang ramah dan edukatif.

---

## 🚀 Langkah-Langkah Penggunaan

### Langkah 1: Instalasi Pustaka Pendukung
Jalankan perintah berikut di terminal Anda untuk menginstal semua pustaka Python yang diperlukan:
```bash
pip install streamlit sentence-transformers faiss-cpu google-genai numpy pypdf openpyxl
```

### Langkah 2: Masukkan Kunci API Gemini
1. Buka berkas `app.py`.
2. Tempelkan Kunci API Gemini Anda pada baris 19:
   ```python
   GEMINI_API_KEY = "KUNCI_API_GEMINI_ANDA"
   ```
3. Simpan berkas tersebut (`Ctrl + S`).

### Langkah 3: Inisialisasi Database Vektor
Jalankan skrip berikut untuk mengekstrak teks modul dan membuat indeks pencarian lokal:
```bash
python src/create_vector_db.py
```
*(Indeks pencarian FAISS akan tersimpan di dalam folder `vector_db/`)*.

### Langkah 4: Jalankan Aplikasi Web Asisten (Interface)
Mulai aplikasi web chat dengan perintah:
```bash
streamlit run app.py
```
Aplikasi asisten akademik akan otomatis terbuka di peramban web (*browser*) Anda (biasanya pada alamat `http://localhost:8501`).

### Langkah 5: Jalankan Evaluasi Otomatis (Opsional)
Untuk menguji keakuratan sistem RAG terhadap 10 kasus uji modul secara kuantitatif & kualitatif:
```bash
python evaluate_rag.py
```
Laporan evaluasi akan dihasilkan secara otomatis di berkas `laporan_evaluasi_rag.md`.

---

## 👥 Tim Pengembang & Tugas

* **Dev 1: Desinta Maheswari (Data & RAG Pipeline)**
  * Membuat skrip ekstraksi PDF materi kuliah (*data ingestion*).
  * Melakukan eksperimen ukuran pemotongan teks (*text chunking*).
  * Mengintegrasikan representasi kata (*embedding*) Hugging Face lokal.
  * Membangun database pencarian vektor menggunakan FAISS lokal.

* **Dev 2: Muhammad Riza Zaidaan (LLM & Interface)**
  * Menghubungkan database pencarian dengan Gemini API menggunakan Python SDK.
  * Merancang template prompt (*prompt engineering*) dengan instruksi dan batasan sistem.
  * Menyusun skrip evaluasi performa kuantitatif NLP dan analisis kualitatif LLM-Judge.
  * Membuat antarmuka pengguna interaktif berupa web chat berbasis Streamlit.