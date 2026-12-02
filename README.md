# TK Anmedsos: Topik Diskusi Penonton YouTube tentang Pergeseran Pekerjaan akibat AI

Kode untuk mengumpulkan komentar YouTube, menyiapkan dataset, analisis deskriptif, dan pemodelan topik
(BERTopic dan LLM) dari tiga video: `5dZ_lvDgevk` (FRONTLINE), `IqwSb2hO1jE` (Y Combinator),
`Lf5oqGOCRCM` (The Diary Of A CEO).

## Struktur proyek

```
SourceCode-TKAnmedsos/
├── scripts/
│   ├── 01_video_details.py      metadata video (YouTube Data API)
│   ├── 02_comment_threads.py    komentar utama
│   ├── 03_comment_replies.py    balasan komentar
│   ├── 04_prepare_dataset.py    JSON mentah -> tabel (data/interim)
│   ├── 05_clean_dataset.py      pembersihan, filter bahasa/spam/relevansi, label frame
│   ├── cleaning_rules.py        aturan regex untuk skrip 05
│   ├── 06_prepare_dataset.py    gabungkan tiga video -> dataset_tk3
│   ├── 07_validate_dataset.py   validasi struktur dataset_tk3
│   ├── 08_bertopic.py           pemodelan topik BERTopic
│   ├── 09_llm_topics.py         pemodelan topik dengan LLM (OpenAI API)
│   ├── 10_scope_topics.py       label cakupan topik (dalam/di luar cakupan)
│   ├── 11_visualize_topics.py   gambar dan tabel hasil
│   ├── topic_text.py            fungsi bersama skrip 08-11
│   ├── run_paths.py             penamaan dan pemilihan folder hasil
│   └── scope_anchors.json       kalimat jangkar untuk skrip 10
├── Analisis Deskriptif/descriptive_analysis.py
├── notebook/dataset_display.ipynb
├── data/
│   ├── raw/                     respons API (JSON)
│   ├── interim/                 keluaran skrip 04
│   └── processed/               keluaran skrip 05-11
├── models/                      cache model embedding (tidak di-commit)
├── requirements.txt
└── .env                         kunci API (tidak di-commit)
```

Setiap run skrip 06-11 menulis ke folder baru `data/processed/<nama>_<waktu UTC>/` sehingga hasil lama tidak
tertimpa. Skrip berikutnya otomatis memakai run terbaru yang selesai (berisi file `SUCCESS`).

## Instalasi

Python 3.13.

```powershell
pip install -r requirements.txt
pip install matplotlib
```

Buat file `.env` di folder utama:

```
YOUTUBE_API_KEY=...
YOUTUBE_VIDEO_ID=...      # video yang diproses skrip 01-05
OPENAI_API_KEY=...        # hanya untuk skrip 09
```

Model embedding `all-mpnet-base-v2` diunduh otomatis ke `models/` pada run pertama skrip 08.

## Menjalankan

Jalankan dari folder `SourceCode-TKAnmedsos`.

**1. Pengumpulan dan pembersihan data (per video).** Isi `YOUTUBE_VIDEO_ID`, lalu:

```powershell
python .\scripts\01_video_details.py
python .\scripts\02_comment_threads.py
python .\scripts\03_comment_replies.py
python .\scripts\04_prepare_dataset.py --video-id <ID>
python .\scripts\05_clean_dataset.py --video-id <ID> --output .\data\processed\cleaned_<ID>_tk3
```

**2. Dataset gabungan dan validasi.**

```powershell
python .\scripts\06_prepare_dataset.py
python .\scripts\07_validate_dataset.py
python ".\Analisis Deskriptif\descriptive_analysis.py"
```

**3. Pemodelan topik dan hasil.**

```powershell
python .\scripts\08_bertopic.py
python .\scripts\09_llm_topics.py
python .\scripts\10_scope_topics.py
python .\scripts\11_visualize_topics.py
```

Skrip 09 menyimpan setiap jawaban API di `calls_<tahap>.jsonl`. Untuk mengulang hasil tanpa biaya API,
jalankan `python .\scripts\09_llm_topics.py --reuse-cache <folder llm_tk3_...>`.

## Konfigurasi utama

| Skrip | Parameter | Nilai |
| --- | --- | --- |
| 05 | cakupan relevansi | `work` (AI dan pekerjaan) |
| 08 | model embedding | `all-mpnet-base-v2`, maks. 256 token |
| 08 | UMAP | `n_neighbors` 15, 5 dimensi |
| 08 | HDBSCAN | `min_cluster_size` 20, `min_samples` 10 |
| 08 | kata kunci | c-TF-IDF (`reduce_frequent_words`), KeyBERTInspired, MMR 0,3 |
| 09 | model | `gpt-5.6-terra` (discover, consolidate), `gpt-5.6-luna` (assign) |
| 09 | sampel discover, batch assign | 600 komentar, 20 komentar |
| 10 | aturan cakupan | margin > 0; topik dalam cakupan jika ≥ 50% komentar |
| semua | seed | 42 |

Parameter lain dapat dilihat dengan `python .\scripts\<skrip>.py --help`; parameter setiap run tercatat di
`run_summary.json` atau `usage.json` pada folder hasilnya.

## Keluaran untuk laporan

- `data/processed/figures_tk3_<waktu>/`: gambar `fig01`-`fig08`, `tabel_topik_bertopic.md`,
  `tabel_topik_llm.md`, dan `ringkasan.md` (keterangan gambar dan NMI/ARI).
- `data/processed/bertopic_tk3_<waktu>/topic_codebook.csv`: kata kunci dan komentar representatif per topik.
- `data/processed/llm_tk3_<waktu>/codebook.md`: kodebook topik LLM.

Data komentar tidak dipublikasikan; folder `data/` dan `.env` tidak di-commit.
