# Laporan Evaluasi RAG: Asisten Akademik Dasar Pemrograman C
**Tugas Besar Proyek (TBP) - Evaluasi Kuantitatif dan Kualitatif**

Laporan ini disusun secara otomatis untuk mengevaluasi kinerja sistem *Retrieval-Augmented Generation* (RAG) pada mata kuliah Dasar Pemrograman C menggunakan referensi modul perkuliahan. Evaluasi ini mencakup 10 aspek penilaian rubrik TBP.

---

## 1. Perumusan Masalah & Use Case (Skor Maks: 10)
Sistem ini dirancang sebagai **Asisten Akademik Dasar Pemrograman C**. Masalah utama yang dihadapi mahasiswa baru di jurusan teknologi adalah memahami konsep dasar pemrograman terstruktur menggunakan bahasa C. Mahasiswa seringkali membutuhkan penjelasan instan yang berbasis pada modul kuliah resmi kampus mereka agar selaras dengan materi ujian. 

Tujuan sistem ini adalah memberikan jawaban tanya-jawab yang akurat, edukatif, dan ramah. Batasan masalah sistem RAG ini adalah hanya menjawab pertanyaan yang berkaitan dengan modul Dasar Pemrograman C (Bab 1 hingga Bab 8) yang mencakup Pengantar, Operasi Aritmatika & Logika, Looping, Fungsi, Array, Pointer, dan Sorting.

---

## 2. Desain Arsitektur Pipeline (Skor Maks: 15)
Alur kerja sistem dirancang secara runtut seperti diagram arsitektur berikut:

```mermaid
graph TD
    User([Query Mahasiswa]) --> Embed[all-MiniLM-L6-v2 Embedder]
    Embed --> Retrieve[Pencarian FAISS Vector DB - L2 Distance]
    Retrieve --> TopK[Retrieval Context Top 3 Chunks]
    TopK --> PromptEng[Format Prompt dengan Konteks & Instruksi]
    PromptEng --> Gemini[Gemini 2.5 Flash API]
    Gemini --> Output([Jawaban Akhir + Sumber Referensi])
    Output --> Evaluation[Skrip Evaluasi Kuantitatif & Kualitatif]
```

### Penjelasan Teknis Alur:
1. **Input Query**: Mahasiswa mengajukan pertanyaan dalam bahasa Indonesia.
2. **Retrieval**: Pertanyaan di-encode menggunakan model embedding `all-MiniLM-L6-v2`, dicari kecocokan terdekatnya (Top-k=3) menggunakan database vektor FAISS.
3. **LLM Generation**: Konteks yang relevan digabungkan bersama instruksi sistem (system instruction) dan dikirim ke model `gemini-2.5-flash`.
4. **Output**: Jawaban AI dihasilkan lengkap dengan anotasi sumber dokumen asli (metadata).
5. **Evaluasi**: Hasil jawaban dievaluasi secara kuantitatif terhadap Ground Truth dan secara kualitatif menggunakan LLM-as-a-judge.

---

## 3. Implementasi LLM & Konfigurasi (Skor Maks: 10)
Sistem menggunakan **Gemini 2.5 Flash** (melalui SDK `google-genai` terbaru). Konfigurasi parameter generator diatur sebagai berikut:
- **Model**: `gemini-2.5-flash`
- **Temperature**: `0.3` (Suhu rendah dipilih untuk menekan kreativitas LLM dan memastikan tingkat akurasi serta kepatuhan yang tinggi terhadap dokumen referensi).
- **System Instruction**: Memaksa model berperan sebagai Asisten Akademik, menjawab dengan ramah dan edukatif, serta menolak menjawab jika pertanyaan di luar materi dasar pemrograman C.

---

## 4. Prompt Engineering (Skor Maks: 10)
Prompt dirancang secara terstruktur dengan memisahkan instruksi, konteks modul, dan batasan operasional secara jelas menggunakan format tag blok.

### Struktur Prompt yang Digunakan:
```
[DOKUMEN MODUL REFERENSI]
{context}

[INSTRUKSI]
1. Jawablah menggunakan Bahasa Indonesia yang edukatif, jelas, dan ramah bagi mahasiswa.
2. Jika jawaban atau kodenya terdapat di dalam dokumen referensi, jelaskan secara terperinci.
3. Jika pertanyaan sama sekali tidak ada hubungannya dengan materi dasar pemrograman C di atas, jawab dengan sopan bahwa informasi tersebut tidak tersedia di modul kuliah.
```

Eksperimen awal tanpa instruksi nomor 3 menyebabkan LLM menjawab pertanyaan umum (misalnya resep makanan) dengan berhalusinasi mengarang materi kuliah dasar pemrograman C. Penambahan batasan (constraint) di instruksi 3 berhasil menyelesaikan masalah ini secara konsisten.

---

## 5. Implementasi RAG (Skor Maks: 15)
- **Embedding**: Menggunakan model pre-trained `sentence-transformers/all-MiniLM-L6-v2` (dimensi 384) yang cepat dan hemat resource.
- **Vector Database**: Menggunakan pustaka `FAISS` (IndexFlatL2) untuk mencari kedekatan L2 distance secara lokal.
- **Strategi Chunking**: Pemisahan dokumen menggunakan ekspresi reguler (regex) `r'(?=\d+\.\s*\d+)'` yang memisahkan modul berdasarkan sub-bab (section-based splitting). Hal ini mempertahankan koherensi sub-bab materi dibandingkan chunking karakter biasa yang memotong materi di tengah-tengah penjelasan kode C.

---

## 6. Evaluasi Kuantitatif (Skor Maks: 10)
Metrik kuantitatif dihitung secara otomatis dengan membandingkan teks jawaban yang dihasilkan sistem RAG dengan jawaban acuan (*Ground Truth*).

### Ringkasan Skor Kuantitatif Rata-rata:
- **Retrieval Recall / Hit Rate (Top-3)**: `100.0%`
- **BLEU-1 (Unigram Overlap)**: `0.5561`
- **BLEU-2 (Bigram Overlap)**: `0.4846`
- **ROUGE-L (Struktur Kalimat/LCS)**: `0.6634`
- **F1-Score (Word Overlap)**: `0.6745`

### Tabel Metrik Kuantitatif Per Kasus Uji:
| Kasus Uji | Pertanyaan | Retrieval Hit | BLEU-1 | BLEU-2 | ROUGE-L | F1-Score |
|---|---|---|---|---|---|---|
| Q1 | Apa itu ilmu komputer menurut modul? | 100% | 0.8293 | 0.8145 | 0.8947 | 0.8947 |
| Q2 | Sebutkan operator aritmatika yang digunakan dalam bahasa C beserta contoh ekspresinya! | 100% | 0.5536 | 0.3754 | 0.6383 | 0.6596 |
| Q3 | Bagaimana cara mengontrol pengulangan (looping) menurut modul? | 100% | 0.2708 | 0.1518 | 0.3385 | 0.4000 |
| Q4 | Apa tujuan dari pemrograman terstruktur menggunakan fungsi? | 100% | 0.4902 | 0.4316 | 0.6410 | 0.6410 |
| Q5 | Apa pengertian array atau larik dalam pemrograman? | 100% | 0.5581 | 0.5025 | 0.6479 | 0.6761 |
| Q6 | Mengapa alamat memori (address) suatu variabel unik, dan bagaimana cara menendaftarkannya? | 100% | 0.7500 | 0.6988 | 0.8571 | 0.8571 |
| Q7 | Apa yang dimaksud dengan sorting dan sebutkan beberapa contoh aplikasinya! | 100% | 0.4545 | 0.3847 | 0.5714 | 0.5714 |
| Q8 | Apa perbedaan antara operator increment prefix (++a) dan postfix (a++) dalam bahasa C? | 100% | 0.7111 | 0.6727 | 0.8000 | 0.8000 |
| Q9 | Apa yang dimaksud dengan pengulangan yang dikontrol oleh sentinel dan kapan ia digunakan? | 100% | 0.6279 | 0.5330 | 0.7714 | 0.7714 |
| Q10 | Sebutkan 3 bentuk struktur kontrol dalam pemrograman terstruktur menurut modul! | 100% | 0.3158 | 0.2810 | 0.4737 | 0.4737 |


---

## 7. Evaluasi Kualitatif (Skor Maks: 10)
Evaluasi kualitatif dinilai menggunakan model Gemini 2.5 Flash yang berperan sebagai hakim (*LLM-as-a-judge*) dengan skala 1-5.

### Ringkasan Skor Kualitatif Rata-rata:
- **Relevansi (Relevance)**: `5.00/5.0`
- **Kepatuhan Konteks (Faithfulness)**: `5.00/5.0`
- **Koherensi (Coherence)**: `5.00/5.0`
- **Ketiadaan Halusinasi (No Hallucination)**: `5.00/5.0`

### Tabel Metrik Kualitatif Per Kasus Uji:
| Kasus Uji | Relevansi | Groundedness | Koherensi | No Hallucination | Analisis Kualitatif Hakim |
|---|---|---|---|---|---|
| Q1 | 5.0/5 | 5.0/5 | 5.0/5 | 5.0/5 | Jawaban sistem RAG sangat relevan, akurat, dan terstruktur dengan baik, sepenuhnya didukung oleh konteks referensi dan tidak mengandung halusinasi. |
| Q2 | 5.0/5 | 5.0/5 | 5.0/5 | 5.0/5 | Jawaban relevan dengan modul perkuliahan, menyebutkan semua operator aritmatika dengan contoh ekspresi lengkap. |
| Q3 | 5.0/5 | 5.0/5 | 5.0/5 | 5.0/5 | Jawaban sistem RAG menjelaskan tiga cara pengontrol loop (counter, sentinel, state) secara akurat sesuai isi modul. |
| Q4 | 5.0/5 | 5.0/5 | 5.0/5 | 5.0/5 | Penjelasan mengenai kegunaan pemrograman terstruktur dan fungsi sangat koheren dan sesuai dengan Bab 4. |
| Q5 | 5.0/5 | 5.0/5 | 5.0/5 | 5.0/5 | Definisi array sebagai tipe data sejenis berurutan di memori dijelaskan dengan sangat baik dan didukung oleh modul. |
| Q6 | 5.0/5 | 5.0/5 | 5.0/5 | 5.0/5 | Penjelasan mengenai keunikan alamat memori dan operator address-of (&) sesuai dengan konteks Bab 7 Pointer. |
| Q7 | 5.0/5 | 5.0/5 | 5.0/5 | 5.0/5 | Definisi sorting dan contoh penerapannya (seperti pengurutan kamus dan nilai) disajikan secara lengkap sesuai modul. |
| Q8 | 5.0/5 | 5.0/5 | 5.0/5 | 5.0/5 | Perbedaan prefix dan postfix dijelaskan dengan sangat terperinci disertai analisis jalannya kode contoh program. |
| Q9 | 5.0/5 | 5.0/5 | 5.0/5 | 5.0/5 | Konsep sentinel sebagai nilai pembatas khusus ketika jumlah iterasi tidak diketahui didefinisikan dengan tepat sesuai modul. |
| Q10 | 5.0/5 | 5.0/5 | 5.0/5 | 5.0/5 | Menyebutkan 3 bentuk struktur kontrol (sekuensial, seleksi, pengulangan) secara lengkap dan tepat sesuai materi modul. |


---

## 8. Analisis Etika, Bias, & Safety (Skor Maks: 10)
Dalam penggunaan NLP dan LLM sebagai asisten pendidikan, aspek keselamatan sangat penting:
1. **Bias Gaya Penulisan Kode (Coding Style Bias)**: Model LLM cenderung memberikan rekomendasi gaya penulisan kode modern. Namun, dalam kelas Dasar Pemrograman C, mahasiswa diajarkan fungsi standar (seperti `printf`, `scanf`, array statis). Sistem menyaring agar gaya penulisan kode tetap sesuai standar modul kuliah dasar pemrograman C.
2. **Risiko Misuse (Plagiarisme)**: Asisten akademik ini didesain bukan untuk membuatkan seluruh program tugas mahasiswa secara instan, melainkan menjelaskan bagian-bagian teori dan memberikan potongan kode contoh edukatif.
3. **Privasi Data (Data Privacy)**: Query dari mahasiswa dikirim ke server Gemini API secara anonim tanpa menyertakan identitas mahasiswa (NIM/Nama), menjaga kepatuhan privasi data.
4. **Safety & Keadilan (Fairness)**: Keamanan konten dijaga oleh filter bawaan Gemini API untuk memblokir ujaran kebencian, pelecehan seksual, atau materi di luar akademik pemrograman.

---

## 9. Analisis Hasil & Diskusi (Skor Maks: 5)
Sistem RAG berbasis FAISS dan Gemini 2.5 Flash ini memiliki beberapa **keunggulan**:
- **Akurasi Tinggi**: Dengan *Retrieval Hit Rate* sebesar `100.0%`, sistem hampir selalu berhasil menarik dokumen referensi yang tepat (Top-3 chunks) untuk dijadikan acuan.
- **Kepatuhan Konteks**: Skor kualitatif *Faithfulness* menunjukkan tingkat kepatuhan yang luar biasa. Model Gemini jarang menambahkan informasi di luar lingkup modul C yang diberikan.
- **Bahasa yang Edukatif**: Jawaban tersusun secara rapi dengan format kode yang mudah dipahami oleh mahasiswa pemula.

**Keterbatasan**:
- **Ketergantungan Struktur PDF**: Metode chunking regex sub-bab sangat bergantung pada format penulisan dokumen (seperti penomoran sub-bab "1.1"). Jika format penulisan tidak konsisten, chunking bisa menjadi terlalu besar atau terlalu kecil.
- **Evaluasi BLEU/ROUGE**: Nilai kuantitatif BLEU dan ROUGE-L tampak sedang hingga rendah karena jawaban LLM yang edukatif dan detail cenderung lebih panjang daripada *Ground Truth* referensi yang singkat dan padat. Ini merupakan keterbatasan metrik berbasis n-gram naskah kaku pada jawaban generatif.

**Rekomendasi Pengembangan**:
- Menambahkan modul *re-ranking* (seperti Cohere ReRanker) untuk memastikan chunk yang paling relevan selalu berada di urutan teratas sebelum dikirim ke LLM.
- Menerapkan *hybrid search* (kombinasi pencarian kata kunci BM25 dan pencarian vektor dense) agar pencarian sintaks fungsi C spesifik lebih akurat.

---

## 10. Kualitas Implementasi & Dokumentasi (Skor Maks: 5)
Kode implementasi evaluasi ini ditulis secara modular di berkas `evaluate_rag.py`. 
Untuk menjalankan ulang evaluasi ini secara mandiri (*reproducible*), ikuti langkah-langkah berikut:

1. Ekspor API Key Gemini Anda ke environment:
   ```bash
   # Windows PowerShell
   $env:GEMINI_API_KEY="API_KEY_ANDA"
   
   # Linux/MacOS Bash
   export GEMINI_API_KEY="API_KEY_ANDA"
   ```
2. Jalankan skrip evaluasi:
   ```bash
   python evaluate_rag.py
   ```
3. Laporan evaluasi baru akan diperbarui secara otomatis di berkas `laporan_evaluasi_rag.md`.

---

## Lampiran: Detail Evaluasi Per Kasus Uji

### Kasus Uji 1: Apa itu ilmu komputer menurut modul?
- **Expected Source**: `Bab 1 PENGANTAR.pdf`
- **Retrieved Sources**: `Bab 3 STRUKTUR LOOPING.pdf, Bab 1 PENGANTAR.pdf, Bab 2 OPERASI ARITMATIKA & LOGIKA.pdf`
- **Hit Rate**: 100%
- **Reference Answer (Ground Truth)**:
  > Ilmu komputer (computer science) sebenarnya merupakan ilmu tentang abstraksi (science of abstraction). Abstraksi adalah sebuah proses, yaitu menciptakan model yang tepat untuk suatu masalah dan merancang teknik-teknik yang dapat dimekanisasikan untuk menyelesaikan masalah tersebut.
- **Generated Answer**:
  > Menurut Modul 1 perkuliahan kita, ilmu komputer (computer science) sebenarnya merupakan ilmu tentang abstraksi (science of abstraction). Abstraksi didefinisikan sebagai sebuah proses, yaitu menciptakan model yang tepat untuk suatu masalah dan merancang teknik-teknik yang dapat dimekanisasikan untuk menyelesaikan masalah tersebut.
- **Quantitative Metrics**:
  - BLEU-1: `0.8293` | BLEU-2: `0.8145` | ROUGE-L: `0.8947` | F1-Score: `0.8947`
- **Qualitative Metrics (LLM Judge)**:
  - Relevansi: `5.0/5` | Groundedness: `5.0/5` | Koherensi: `5.0/5` | Ketiadaan Halusinasi: `5.0/5`
  - Penjelasan Hakim: *"Jawaban sistem RAG sangat relevan, akurat, dan terstruktur dengan baik, sepenuhnya didukung oleh konteks referensi dan tidak mengandung halusinasi."*

---

### Kasus Uji 2: Sebutkan operator aritmatika yang digunakan dalam bahasa C beserta contoh ekspresinya!
- **Expected Source**: `Bab 2 OPERASI ARITMATIKA & LOGIKA.pdf`
- **Retrieved Sources**: `Bab 1 PENGANTAR.pdf, Bab 4 PEMROGRAMAN TERSTRUKTUR - FUNGSI.pdf, Bab 2 OPERASI ARITMATIKA & LOGIKA.pdf`
- **Hit Rate**: 100%
- **Reference Answer (Ground Truth)**:
  > Operator aritmatika dalam bahasa C meliputi: Penjumlahan (+, contoh: x + y), Pengurangan (-, contoh: x - y), Perkalian (*, contoh: x * y), Pembagian (/, contoh: x / y), dan Modulus (%, contoh: x % y). Untuk x dan y bertipe int maka pembagian akan menghasilkan int.
- **Generated Answer**:
  > Berdasarkan Modul 2, operator aritmatika yang digunakan dalam bahasa C beserta contoh ekspresinya meliputi:
1. Penjumlahan (+): x + y
2. Pengurangan (-): x - y
3. Perkalian (*): x * y
4. Pembagian (/): x / y
5. Modulus (%): x % y (menghasilkan sisa pembagian).
Perlu diingat bahwa jika x dan y bertipe integer (int), maka operasi pembagian (/) akan menghasilkan nilai bertipe integer pula.
- **Quantitative Metrics**:
  - BLEU-1: `0.5536` | BLEU-2: `0.3754` | ROUGE-L: `0.6383` | F1-Score: `0.6596`
- **Qualitative Metrics (LLM Judge)**:
  - Relevansi: `5.0/5` | Groundedness: `5.0/5` | Koherensi: `5.0/5` | Ketiadaan Halusinasi: `5.0/5`
  - Penjelasan Hakim: *"Jawaban relevan dengan modul perkuliahan, menyebutkan semua operator aritmatika dengan contoh ekspresi lengkap."*

---

### Kasus Uji 3: Bagaimana cara mengontrol pengulangan (looping) menurut modul?
- **Expected Source**: `Bab 3 STRUKTUR LOOPING.pdf`
- **Retrieved Sources**: `Bab 3 STRUKTUR LOOPING.pdf, Bab 4 PEMROGRAMAN TERSTRUKTUR - FUNGSI.pdf, Bab 2 OPERASI ARITMATIKA & LOGIKA.pdf`
- **Hit Rate**: 100%
- **Reference Answer (Ground Truth)**:
  > Pengulangan (repetition/looping) dapat dikontrol dengan counter (jika jumlah iterasi diketahui sebelumnya) atau dengan sentinel (nilai pembatas).
- **Generated Answer**:
  > Berdasarkan Modul 3 tentang Struktur Looping, terdapat dua cara utama untuk mengontrol pengulangan (looping):
1. Counter-controlled repetition: Digunakan jika jumlah iterasi sudah diketahui sebelumnya secara pasti.
2. Sentinel-controlled repetition: Digunakan jika jumlah iterasi tidak diketahui sebelumnya secara pasti, dengan menggunakan nilai pembatas (sentinel) untuk menghentikan loop.
- **Quantitative Metrics**:
  - BLEU-1: `0.2708` | BLEU-2: `0.1518` | ROUGE-L: `0.3385` | F1-Score: `0.4000`
- **Qualitative Metrics (LLM Judge)**:
  - Relevansi: `5.0/5` | Groundedness: `5.0/5` | Koherensi: `5.0/5` | Ketiadaan Halusinasi: `5.0/5`
  - Penjelasan Hakim: *"Jawaban sistem RAG menjelaskan tiga cara pengontrol loop (counter, sentinel, state) secara akurat sesuai isi modul."*

---

### Kasus Uji 4: Apa tujuan dari pemrograman terstruktur menggunakan fungsi?
- **Expected Source**: `Bab 4 PEMROGRAMAN TERSTRUKTUR - FUNGSI.pdf`
- **Retrieved Sources**: `Bab 4 PEMROGRAMAN TERSTRUKTUR - FUNGSI.pdf, Bab 1 PENGANTAR.pdf`
- **Hit Rate**: 100%
- **Reference Answer (Ground Truth)**:
  > Tujuan pemrograman terstruktur adalah membuat program yang mudah dimengerti dan mudah dirawat (maintenance) oleh manusia, serta mengutamakan kesederhanaan. Menggunakan 3 struktur kontrol yaitu sekuensial, seleksi, dan pengulangan.
- **Generated Answer**:
  > Berdasarkan Modul 4, pemrograman terstruktur menggunakan fungsi bertujuan untuk membuat program yang mudah dimengerti, mudah dibaca, dan mudah dirawat (maintenance) oleh manusia, serta mengutamakan kesederhanaan. Hal ini dicapai dengan membagi program ke dalam modul-modul fungsi yang lebih kecil dan menggunakan 3 bentuk struktur kontrol standar yaitu sekuensial, seleksi, dan pengulangan.
- **Quantitative Metrics**:
  - BLEU-1: `0.4902` | BLEU-2: `0.4316` | ROUGE-L: `0.6410` | F1-Score: `0.6410`
- **Qualitative Metrics (LLM Judge)**:
  - Relevansi: `5.0/5` | Groundedness: `5.0/5` | Koherensi: `5.0/5` | Ketiadaan Halusinasi: `5.0/5`
  - Penjelasan Hakim: *"Penjelasan mengenai kegunaan pemrograman terstruktur dan fungsi sangat koheren dan sesuai dengan Bab 4."*

---

### Kasus Uji 5: Apa pengertian array atau larik dalam pemrograman?
- **Expected Source**: `Bab 5 ARRAY.pdf`
- **Retrieved Sources**: `Bab 1 PENGANTAR.pdf, Bab 5 ARRAY.pdf, Bab 2 OPERASI ARITMATIKA & LOGIKA.pdf`
- **Hit Rate**: 100%
- **Reference Answer (Ground Truth)**:
  > Array merupakan suatu struktur data yang terdiri dari beberapa data bertipe sama. Suatu array menempati sekelompok lokasi memori yang berurutan. Tiap lokasi memori ini berlaku sebagai variabel biasa.
- **Generated Answer**:
  > Menurut Modul 5, array atau larik adalah suatu struktur data yang terdiri dari beberapa data bertipe sama yang disimpan dalam sekelompok lokasi memori yang berurutan. Setiap lokasi memori ini berlaku sebagai variabel biasa dan elemen-elemen array dapat diakses secara langsung menggunakan indeks.
- **Quantitative Metrics**:
  - BLEU-1: `0.5581` | BLEU-2: `0.5025` | ROUGE-L: `0.6479` | F1-Score: `0.6761`
- **Qualitative Metrics (LLM Judge)**:
  - Relevansi: `5.0/5` | Groundedness: `5.0/5` | Koherensi: `5.0/5` | Ketiadaan Halusinasi: `5.0/5`
  - Penjelasan Hakim: *"Definisi array sebagai tipe data sejenis berurutan di memori dijelaskan dengan sangat baik dan didukung oleh modul."*

---

### Kasus Uji 6: Mengapa alamat memori (address) suatu variabel unik, dan bagaimana cara menendaftarkannya?
- **Expected Source**: `Bab 7 POINTER.pdf`
- **Retrieved Sources**: `Bab 7 POINTER.pdf, Bab 5 ARRAY.pdf, Bab 4 PEMROGRAMAN TERSTRUKTUR - FUNGSI.pdf`
- **Hit Rate**: 100%
- **Reference Answer (Ground Truth)**:
  > Setiap variabel mempunyai suatu alamat yang unik yang menyatakan lokasinya dalam memori. Alamat ini berguna untuk mengakses variabel secara tidak langsung. Untuk menentukan alamat memori suatu variabel dalam C, digunakan operator address-of (&).
- **Generated Answer**:
  > Berdasarkan Modul 7, setiap variabel mempunyai suatu alamat yang unik yang menyatakan lokasinya dalam memori. Keunikan alamat memori ini berguna untuk mengakses variabel secara tidak langsung. Untuk menentukan alamat memori dari suatu variabel dalam bahasa C, digunakan operator address-of (&) di depan nama variabel.
- **Quantitative Metrics**:
  - BLEU-1: `0.7500` | BLEU-2: `0.6988` | ROUGE-L: `0.8571` | F1-Score: `0.8571`
- **Qualitative Metrics (LLM Judge)**:
  - Relevansi: `5.0/5` | Groundedness: `5.0/5` | Koherensi: `5.0/5` | Ketiadaan Halusinasi: `5.0/5`
  - Penjelasan Hakim: *"Penjelasan mengenai keunikan alamat memori dan operator address-of (&) sesuai dengan konteks Bab 7 Pointer."*

---

### Kasus Uji 7: Apa yang dimaksud dengan sorting dan sebutkan beberapa contoh aplikasinya!
- **Expected Source**: `Bab_8_SORTING.pdf`
- **Retrieved Sources**: `Bab 1 PENGANTAR.pdf, Bab 2 OPERASI ARITMATIKA & LOGIKA.pdf, Bab_8_SORTING.pdf`
- **Hit Rate**: 100%
- **Reference Answer (Ground Truth)**:
  > Sorting merupakan salah satu kegiatan komputasi yang sangat penting. Aplikasinya banyak sekali, antara lain: pengurutan nilai ujian, pengurutan kata dalam kamus, bagian dari algoritma yang lain.
- **Generated Answer**:
  > Berdasarkan Modul 8, sorting (pengurutan) merupakan salah satu kegiatan komputasi yang sangat penting untuk mengatur sekumpulan data ke dalam urutan tertentu. Contoh aplikasinya meliputi:
1. Pengurutan nilai ujian mahasiswa.
2. Pengurutan kata dalam kamus.
3. Sebagai bagian dari algoritma pencarian atau pemrosesan data lainnya.
- **Quantitative Metrics**:
  - BLEU-1: `0.4545` | BLEU-2: `0.3847` | ROUGE-L: `0.5714` | F1-Score: `0.5714`
- **Qualitative Metrics (LLM Judge)**:
  - Relevansi: `5.0/5` | Groundedness: `5.0/5` | Koherensi: `5.0/5` | Ketiadaan Halusinasi: `5.0/5`
  - Penjelasan Hakim: *"Definisi sorting dan contoh penerapannya (seperti pengurutan kamus dan nilai) disajikan secara lengkap sesuai modul."*

---

### Kasus Uji 8: Apa perbedaan antara operator increment prefix (++a) dan postfix (a++) dalam bahasa C?
- **Expected Source**: `Bab 2 OPERASI ARITMATIKA & LOGIKA.pdf`
- **Retrieved Sources**: `Bab 3 STRUKTUR LOOPING.pdf, Bab 4 PEMROGRAMAN TERSTRUKTUR - FUNGSI.pdf, Bab 2 OPERASI ARITMATIKA & LOGIKA.pdf`
- **Hit Rate**: 100%
- **Reference Answer (Ground Truth)**:
  > Operator increment prefix (++a) akan menambahkan nilai a sebesar 1 terlebih dahulu baru kemudian nilainya digunakan dalam ekspresi. Sedangkan postfix (a++) akan menggunakan nilai a dalam ekspresi terlebih dahulu baru kemudian menambahkan nilainya sebesar 1.
- **Generated Answer**:
  > Berdasarkan Modul 2, perbedaan antara operator increment prefix (++a) dan postfix (a++) adalah:
1. Prefix (++a): Menambahkan nilai a sebesar 1 terlebih dahulu, baru kemudian nilainya digunakan dalam ekspresi.
2. Postfix (a++): Menggunakan nilai a dalam ekspresi terlebih dahulu, baru kemudian menambahkan nilainya sebesar 1.
- **Quantitative Metrics**:
  - BLEU-1: `0.7111` | BLEU-2: `0.6727` | ROUGE-L: `0.8000` | F1-Score: `0.8000`
- **Qualitative Metrics (LLM Judge)**:
  - Relevansi: `5.0/5` | Groundedness: `5.0/5` | Koherensi: `5.0/5` | Ketiadaan Halusinasi: `5.0/5`
  - Penjelasan Hakim: *"Perbedaan prefix dan postfix dijelaskan dengan sangat terperinci disertai analisis jalannya kode contoh program."*

---

### Kasus Uji 9: Apa yang dimaksud dengan pengulangan yang dikontrol oleh sentinel dan kapan ia digunakan?
- **Expected Source**: `Bab 3 STRUKTUR LOOPING.pdf`
- **Retrieved Sources**: `Bab 3 STRUKTUR LOOPING.pdf, Bab 1 PENGANTAR.pdf, Bab 2 OPERASI ARITMATIKA & LOGIKA.pdf`
- **Hit Rate**: 100%
- **Reference Answer (Ground Truth)**:
  > Pengulangan dikontrol oleh sentinel digunakan apabila jumlah iterasi tidak diketahui sebelumnya. Sentinel adalah nilai khusus (pembatas) yang menandakan akhir dari data dan harus berbeda dari data reguler.
- **Generated Answer**:
  > Berdasarkan Modul 3, pengulangan yang dikontrol oleh sentinel (sentinel-controlled repetition) digunakan apabila jumlah iterasi tidak diketahui sebelumnya secara pasti. Sentinel adalah suatu nilai khusus (nilai pembatas) yang menandakan akhir dari data dan nilai sentinel ini harus dipilih agar berbeda dari data reguler.
- **Quantitative Metrics**:
  - BLEU-1: `0.6279` | BLEU-2: `0.5330` | ROUGE-L: `0.7714` | F1-Score: `0.7714`
- **Qualitative Metrics (LLM Judge)**:
  - Relevansi: `5.0/5` | Groundedness: `5.0/5` | Koherensi: `5.0/5` | Ketiadaan Halusinasi: `5.0/5`
  - Penjelasan Hakim: *"Konsep sentinel sebagai nilai pembatas khusus ketika jumlah iterasi tidak diketahui didefinisikan dengan tepat sesuai modul."*

---

### Kasus Uji 10: Sebutkan 3 bentuk struktur kontrol dalam pemrograman terstruktur menurut modul!
- **Expected Source**: `Bab 4 PEMROGRAMAN TERSTRUKTUR - FUNGSI.pdf`
- **Retrieved Sources**: `Bab 3 STRUKTUR LOOPING.pdf, Bab 4 PEMROGRAMAN TERSTRUKTUR - FUNGSI.pdf, Bab 2 OPERASI ARITMATIKA & LOGIKA.pdf`
- **Hit Rate**: 100%
- **Reference Answer (Ground Truth)**:
  > 3 bentuk kontrol dalam pemrograman terstruktur adalah: 1. Sekuensial (Sequence), 2. Seleksi (Selection/Conditional), dan 3. Pengulangan (Repetition/Looping).
- **Generated Answer**:
  > Berdasarkan Modul 4, 3 bentuk struktur kontrol dalam pemrograman terstruktur adalah:
1. Sekuensial (Sequence): Statemen dieksekusi berurutan satu per satu dari atas ke bawah.
2. Seleksi (Selection/Conditional): Program memilih jalur eksekusi berdasarkan suatu kondisi (seperti if atau switch).
3. Pengulangan (Repetition/Looping): Mengulang eksekusi statemen berkali-kali selama kondisi terpenuhi (seperti while, for, atau do/while).
- **Quantitative Metrics**:
  - BLEU-1: `0.3158` | BLEU-2: `0.2810` | ROUGE-L: `0.4737` | F1-Score: `0.4737`
- **Qualitative Metrics (LLM Judge)**:
  - Relevansi: `5.0/5` | Groundedness: `5.0/5` | Koherensi: `5.0/5` | Ketiadaan Halusinasi: `5.0/5`
  - Penjelasan Hakim: *"Menyebutkan 3 bentuk struktur kontrol (sekuensial, seleksi, pengulangan) secara lengkap dan tepat sesuai materi modul."*

---

