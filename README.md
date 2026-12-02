# TK Anmedsos: Topik Diskusi Penonton YouTube tentang Pergeseran Pekerjaan akibat AI

Pipeline penelitian komentar dari tiga video YouTube: FRONTLINE (`5dZ_lvDgevk`), Y Combinator
(`IqwSb2hO1jE`), dan The Diary Of A CEO (`Lf5oqGOCRCM`). RQ1 mengidentifikasi topik diskusi tentang
pergeseran pekerjaan akibat AI dengan BERTopic dan LLM. RQ2 merangkum *stance* terhadap narasi
penggantian pekerjaan dan sentimen komentar menurut topik LLM dan video.

## Struktur proyek

```text
SourceCode-TKAnmedsos/
├── scripts/
│   ├── 01_video_details.py      metadata video (YouTube Data API)
│   ├── 02_comment_threads.py    komentar utama
│   ├── 03_comment_replies.py    balasan komentar
│   ├── 04_prepare_dataset.py    JSON mentah ke dataset interim
│   ├── 05_clean_dataset.py      pembersihan dan filter bahasa, spam, serta relevansi
│   ├── cleaning_rules.py        aturan regex untuk skrip 05
│   ├── 06_prepare_dataset.py    gabungan tiga video dan sampel validasi
│   ├── 07_validate_dataset.py   validasi struktur dataset gabungan
│   ├── 08_bertopic.py           pemodelan topik BERTopic
│   ├── 09_llm_topics.py         pemodelan topik LLM dan perbandingan dengan BERTopic
│   ├── 10_scope_topics.py       penilaian cakupan topik
│   ├── 11_visualize_topics.py   fungsi bantu visualisasi dan tabel RQ1
│   ├── 11_gold_sample.py        sampling berstrata dan penggabungan anotasi RQ2
│   ├── 12_sentiment.py          prediksi dan evaluasi sentimen
│   ├── 13_stance.py             prediksi dan evaluasi stance
│   ├── 14_rq2_analysis.py       distribusi, tabel silang, dan grafik RQ2
│   ├── label_text.py            korpus RQ2, normalisasi label, dan evaluasi bersama
│   ├── topic_text.py            korpus dan normalisasi teks untuk pemodelan topik
│   ├── run_paths.py             penamaan dan pemilihan folder hasil
│   └── scope_anchors.json       kalimat jangkar untuk skrip 10
├── Analisis Deskriptif/descriptive_analysis.py
├── notebook/dataset_display.ipynb
├── data/
│   ├── raw/                     respons API (JSON)
│   ├── interim/                 keluaran skrip 04
│   └── processed/               dataset, hasil analisis, dan artefak evaluasi
├── models/                      cache model yang diunduh
├── requirements.txt
└── .env                         kunci API lokal
```

Run penggabungan dataset, analisis deskriptif, dan pemodelan membuat folder bertimestamp UTC
di `data/processed/`. Skrip 07 menyimpan laporan validasi di folder dataset. Tahap `merge` pada
skrip gold menyimpan hasil anotasi di folder sampel. Skrip lanjutan biasanya mencari run
terbaru yang memiliki berkas prasyarat. Gunakan `--input` atau opsi pemilihan run untuk
mereproduksi hasil dari versi dataset tertentu.

## Instalasi

Gunakan Python 3.13 dari lingkungan virtual proyek.

```powershell
python -m pip install -r requirements.txt
```

Buat file `.env` di folder utama:

```dotenv
YOUTUBE_API_KEY=...
YOUTUBE_VIDEO_ID=...      # video yang diproses skrip pengumpulan
OPENAI_API_KEY=...        # tahap LLM di skrip 09, 12, dan 13
```

Model embedding `all-mpnet-base-v2` serta model RoBERTa dan NLI diunduh ke `models/` saat pertama
digunakan. Tahap LLM yang mengirim permintaan ke OpenAI API dapat dikenai biaya.

## Menjalankan

Jalankan perintah dari folder `SourceCode-TKAnmedsos`.

### 1. Pengumpulan dan pembersihan data

Untuk setiap video, isi `YOUTUBE_VIDEO_ID` dan ganti nilai `$video` dengan ID yang sama.

```powershell
$video = '5dZ_lvDgevk'
python .\scripts\01_video_details.py
python .\scripts\02_comment_threads.py
python .\scripts\03_comment_replies.py
python .\scripts\04_prepare_dataset.py --video-id $video
python .\scripts\05_clean_dataset.py --video-id $video --output ".\data\processed\cleaned_$($video)_tk3"
```

### 2. Dataset gabungan, validasi, dan analisis deskriptif

```powershell
python .\scripts\06_prepare_dataset.py
python .\scripts\07_validate_dataset.py
python ".\Analisis Deskriptif\descriptive_analysis.py"
```

Skrip 06 menggabungkan tiga keluaran `cleaned_<ID>_tk3`. Skrip 07 memeriksa konsistensi dataset
dan merangkum telaah sampel jika `validasi_manual_tk3.csv` tersedia. Analisis deskriptif membuat
profil dataset, alasan eksklusi, profil kategori narasi, serta tabel dan grafik volume komentar.

### 3. Pemodelan topik (RQ1)

```powershell
python .\scripts\08_bertopic.py
python .\scripts\09_llm_topics.py all
```

BERTopic menghasilkan klaster, kata kunci, komentar representatif, dan ID topik per komentar.
Skrip 09 menemukan kandidat topik (`discover`), menyatukannya ke buku kode (`consolidate`), dan
melabeli komentar (`assign`). Varian bawaan `definitions` menghasilkan
`assignments_definitions.parquet`, yang menjadi masukan RQ2.

Untuk membandingkan dua run yang sudah tersedia, ganti nilai `$bert` dan `$llm` dengan nama
folder run yang dipilih.

```powershell
$bert = '.\data\processed\bertopic_tk3_<waktu>'
$llm = '.\data\processed\llm_tk3_<waktu>'
python .\scripts\09_llm_topics.py compare --run $llm --bertopic $bert
python .\scripts\10_scope_topics.py --bertopic $bert --llm-run $llm
```

Tahap `compare` memasangkan hasil melalui `comment_id` dan menghitung NMI, ARI, serta tabel silang
topik. Skrip 10 membandingkan embedding dengan kalimat jangkar dari `scope_anchors.json` untuk
menilai cakupan. `11_visualize_topics.py` saat ini menyediakan fungsi bantu. Tabel silang tahap
`compare` tersedia sebagai sumber data heatmap.

Skrip 09 menyimpan jawaban API di `calls_<tahap>.jsonl`. Opsi `--reuse-cache $llm` pada run baru
memakai ulang jawaban yang cocok. Permintaan yang belum tersedia di cache tetap dikirim ke API.

### 4. Sampel anotasi untuk evaluasi RQ2

```powershell
python .\scripts\11_gold_sample.py sample
```

Skrip mengambil sampel berstrata menurut topik LLM. Ukuran bawaannya **200 komentar**, terdiri
atas 50 komentar pada split `dev` untuk kalibrasi atau contoh *few-shot* dan 150 komentar pada
split `test` untuk evaluasi. Dua penilai mengisi `label_A.xlsx` dan `label_B.xlsx` secara independen
dengan mengikuti `panduan_label.md`. Setelah keduanya selesai, gabungkan anotasi:

```powershell
python .\scripts\11_gold_sample.py merge
```

Tahap `merge` menghitung kesepakatan dan Cohen’s kappa jika dua penilai mengisi label. Selesaikan
perbedaan pada kolom `stance_final` dan `sentiment_final` di `gold_merged.xlsx` sebelum evaluasi.
Gunakan `--gold-dir` saat memilih folder anotasi tertentu.

### 5. Prediksi, evaluasi, dan visualisasi RQ2

```powershell
python .\scripts\12_sentiment.py --methods roberta vader llm_zeroshot
python .\scripts\13_stance.py --methods llm_zeroshot nli
python .\scripts\14_rq2_analysis.py --stance-method llm_zeroshot --sentiment-method llm_zeroshot
```

- **Sentimen (12)** mengklasifikasikan nada keseluruhan komentar sebagai negatif, netral, atau
  positif. Metode yang tersedia adalah RoBERTa, VADER, dan LLM *zero-shot* atau *few-shot*.
  Gunakan `--calibrate` untuk mengalibrasi RoBERTa pada split `dev`.
- **Stance (13)** mengklasifikasikan sikap terhadap narasi bahwa AI sedang atau akan menggantikan
  pekerjaan manusia. Labelnya `menerima`, `menolak`, dan `tidak_ada`. Metodenya meliputi LLM
  *zero-shot*, LLM *few-shot*, dan NLI berbasis BART. Komentar induk dapat menjadi konteks balasan.
- **Analisis RQ2 (14)** menggabungkan topik LLM, stance, dan sentimen melalui `comment_id`. Keluaran
  mencakup distribusi per topik dan video, tabel silang stance × sentimen, interval Wilson untuk
  proporsi stance, uji asosiasi dengan Cramér’s V, dan grafik PNG. Perbandingan per video dan
  tabel silang keseluruhan memakai subset komentar yang membahas pergeseran pekerjaan.

Skrip 12 dan 13 melaporkan akurasi, macro-F1, dan F1 per kelas jika anotasi gold tersedia. Untuk
uji awal, gunakan `--llm-subset gold` pada skrip 12 atau `--subset gold` pada skrip 13. Opsi
`--dry-run` memperkirakan beban panggilan LLM sebelum permintaan dikirim.

Skrip 14 membutuhkan prediksi dari run yang mencakup seluruh dataset. Gunakan `--stance` dan
`--sentiment` untuk mengunci run tertentu. Mode pemilihan metode `auto` memakai macro-F1 test
tertinggi di antara metode yang memiliki prediksi lengkap jika evaluasi test tersedia.

## Konfigurasi utama

| Skrip | Parameter | Bawaan |
| --- | --- | --- |
| 05 | Cakupan relevansi | `work` (AI dan pekerjaan) |
| 08 | Model embedding | `all-mpnet-base-v2`, maksimum 256 token |
| 08 | UMAP dan HDBSCAN | `n_neighbors` 15, 5 dimensi, `min_cluster_size` 20, `min_samples` 10 |
| 08 | Kata kunci | c-TF-IDF, KeyBERTInspired, dan MMR 0,3 |
| 09 | Model LLM | `gpt-5.6-terra` untuk discover dan consolidate, `gpt-5.6-luna` untuk assign |
| 09 | Sampel discover dan batch assign | 600 dan 20 komentar |
| 10 | Aturan cakupan | Margin > 0. Topik dalam cakupan jika ≥ 50% komentarnya masuk cakupan |
| 11 gold | Sampel evaluasi | 200 komentar, 50 dev, minimum 3 per topik, seed 42 |
| 12 | Model lokal | `cardiffnlp/twitter-roberta-base-sentiment-latest` dan VADER |
| 13 | Model NLI | `facebook/bart-large-mnli` |
| 14 | Ukuran kelompok kecil | Kurang dari 30 komentar |

Gunakan `python .\scripts\<nama_skrip>.py --help` untuk melihat opsi skrip yang memiliki CLI.

## Keluaran untuk laporan

| Folder di `data/processed/` | Keluaran utama |
| --- | --- |
| `data_tk3_<waktu>/` | `dataset_tk3.csv`, `dataset_tk3.parquet`, sampel validasi, dan `hasil_validasi_tk3.json` dari skrip 07 |
| `deskriptif_<waktu>/` | Profil dataset, alasan eksklusi, dan distribusi awal kategori narasi |
| `bertopic_tk3_<waktu>/` | `topic_codebook.csv` dan `doc_topics.parquet` |
| `llm_tk3_<waktu>/` | `codebook.md`, `assignments_<varian>.parquet`, dan `compare_<run_bertopic>/compare_bertopic_by_llm_topic.csv` |
| `scope_tk3_<waktu>/` | Penilaian cakupan topik dan tabel silang BERTopic × LLM jika kedua hasil dipakai |
| `gold_tk3_<waktu>/` | `gold_merged.xlsx` dan `agreement.json` setelah penggabungan anotasi |
| `sentiment_tk3_<waktu>/` dan `stance_tk3_<waktu>/` | Prediksi, `metrics_test.csv`, dan contoh kesalahan jika gold tersedia |
| `rq2_tk3_<waktu>/` | `rq2_summary.json`, distribusi per topik dan video, `stance_x_sentiment.csv`, `fig_stance_by_topic.png`, dan `fig_stance_x_sentiment.png` |

Data komentar, berkas anotasi, cache API, dan `.env` disimpan secara lokal.
