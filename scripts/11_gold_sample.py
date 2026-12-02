r'''
Sampel gold untuk evaluasi sentimen (skrip 12) dan stance (skrip 13) pada RQ2.

Tahap:
    sample  Ambil N komentar acak (bawaan 200), berstrata menurut topik LLM skrip 09 (minimal 3 per topik,
            sisanya proporsional), lalu bagi menjadi split dev (bawaan 50; untuk memilih threshold dan contoh
            few-shot) dan test (sisanya; hanya untuk evaluasi akhir). Hasil ke folder baru
            data/processed/gold_tk3_<waktu UTC>:
                label_A.xlsx, label_B.xlsx   file pelabelan identik untuk dua pelabel (dropdown stance/sentimen)
                gold_key.csv                 comment_id, split, topik, video (jangan dibuka pelabel; menjaga label buta)
                panduan_label.md             definisi dan aturan pelabelan
    merge   Gabungkan label_A.xlsx dan label_B.xlsx (B opsional), hitung Cohen's kappa, tulis gold_merged.xlsx.
            Kolom *_final terisi otomatis jika kedua pelabel sepakat (atau hanya ada satu pelabel); baris yang
            tidak sepakat ditandai kuning dan kolom *_final-nya diisi manual setelah diskusi.
            gold_merged.xlsx inilah yang dibaca skrip 12 dan 13.

Cara run (Windows PowerShell, dari folder SourceCode-TKAnmedsos), setelah skrip 07 dan 09:
    python .\scripts\11_gold_sample.py sample
    (isi label_A.xlsx dan label_B.xlsx secara terpisah, tanpa berdiskusi)
    python .\scripts\11_gold_sample.py merge
    (isi *_final yang kosong di gold_merged.xlsx untuk baris kuning)

Pilihan:
    --size 200 --dev 50 --seed 42    ukuran sampel, ukuran split dev, seed
    --min-per-topic 3                minimal komentar per topik LLM (termasuk OTHER)
    --gold-dir FOLDER                untuk merge: folder gold tertentu (bawaan: gold_tk3_* terbaru)
    --force                          untuk merge: timpa gold_merged.xlsx yang sudah ada (isian *_final hilang)

Catatan: karena ada jatah minimal per topik, topik kecil sedikit terwakili berlebih. Sampel ini untuk
membandingkan metode, bukan untuk memperkirakan proporsi stance/sentimen populasi.
'''
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_text import (  # noqa: E402
    GOLD_BASE, GOLD_MERGED, PROCESSED, SEED, SENTIMENT_LABELS, STANCE_LABELS, STANCE_TARGET_ID,
    latest_run, load_corpus, normalize_label, versioned_output, write_json)

ANNOTATOR_FILES = {"a": "label_A.xlsx", "b": "label_B.xlsx"}
SHEET_COLUMNS = ["no", "comment_id", "video", "jenis", "komentar_induk", "komentar", "stance", "sentimen", "catatan"]

GUIDE = """# Panduan pelabelan stance dan sentimen (gold set RQ2)

Setiap komentar diberi **dua label yang berdiri sendiri**: stance dan sentimen. Isi kolom `stance` dan `sentimen`
lewat dropdown. Kolom `catatan` boleh diisi untuk kasus ragu. Kerjakan file kalian masing-masing
(`label_A.xlsx` atau `label_B.xlsx`) **tanpa berdiskusi** sampai selesai, supaya kesepakatan antar-pelabel
(Cohen's kappa) bisa dihitung secara jujur. Jangan membuka `gold_key.csv` (berisi topik) saat melabeli.

Untuk balasan (`jenis = reply`), `komentar_induk` hanya konteks. Yang dilabeli adalah komentar balasannya.
Kalau balasan hanya menyetujui induknya ("Exactly", "This"), balasan itu mengambil stance induknya.

## 1. Stance

**Target:** {target}.

| Label | Kapan dipakai |
|---|---|
| `menerima` | Komentar memperlakukan penggantian pekerjaan, pekerja, atau tugas oleh AI sebagai hal yang **sedang atau akan terjadi**, apa pun emosinya (takut, marah, pasrah, senang). |
| `menolak` | Komentar **membantah, meragukan, atau mengecilkan** narasi itu: AI tidak mampu, hanya hype atau klaim berlebihan, PHK sebenarnya karena alasan lain dan AI hanya dalih, AI hanya alat bantu dan bukan pengganti, atau pekerjaan baru akan menggantikan yang hilang. |
| `tidak_ada` | Tidak ada posisi terhadap narasi itu: pertanyaan, lelucon tanpa posisi, komentar tentang pembawa acara, atau hanya membahas aspek lain AI. Juga untuk komentar yang benar-benar seimbang tanpa condong ke mana pun. |

Aturan untuk kasus sulit:
- **Premis bersyarat.** "If AI takes all the jobs, who will buy the products?" Kalau komentar bernalar dari premis
  bahwa penggantian terjadi tanpa membantahnya, labelnya `menerima`. Kalau argumen itu dipakai untuk menyimpulkan
  bahwa penggantian tidak akan terjadi ("...so companies won't do it"), labelnya `menolak`.
- **Solusi kebijakan.** "We need UBI before AI takes our jobs" = `menerima`, karena penggantian dianggap akan terjadi.
- **Sebagian.** "AI will replace junior devs but never seniors" = `menerima`, karena ada penggantian yang diakui.
  "AI can't replace anyone, it just helps" = `menolak`.
- **Pengalaman pribadi.** "I was laid off and replaced by a chatbot" = `menerima`.
- **Sarkasme.** Labeli maksud sebenarnya, bukan kata-katanya.
- **Campuran.** Pilih posisi yang dominan. Gunakan `tidak_ada` hanya kalau memang tidak condong.

## 2. Sentimen

Nada emosi yang diungkapkan penulis secara keseluruhan, **terlepas dari stance**.

| Label | Kapan dipakai |
|---|---|
| `negatif` | Takut, marah, kecewa, sinis, mengejek, putus asa. |
| `netral` | Informatif, bertanya, deskriptif, atau tanpa emosi yang jelas. |
| `positif` | Senang, optimis, kagum, bersyukur, memuji. |

Sarkasme dilabeli menurut emosi sebenarnya, biasanya `negatif`. Campuran: pilih yang dominan.

## 3. Stance dan sentimen itu berbeda (contoh ilustrasi)

| Komentar | Stance | Sentimen |
|---|---|---|
| "My job is gone in 5 years and nobody cares. Terrifying." | menerima | negatif |
| "Can't wait for AI to take over boring office jobs!" | menerima | positif |
| "This 'AI will replace everyone' talk is pure hype to pump stocks." | menolak | negatif |
| "Relax, AI is just a tool, it makes my work faster and better." | menolak | positif |
| "What camera was this filmed on?" | tidak_ada | netral |

## 4. Setelah selesai

Salah satu anggota menjalankan `python .\\scripts\\11_gold_sample.py merge`. Skrip menghitung kappa dan menulis
`gold_merged.xlsx`. Baris berwarna kuning adalah baris yang labelnya tidak sepakat. Diskusikan, lalu isi kolom
`stance_final`/`sentiment_final` yang kosong. Kalau hanya satu orang yang melabeli, `label_B.xlsx` boleh dibiarkan
kosong; label A langsung menjadi label final, tapi kappa tidak bisa dilaporkan.
"""


def allocate(sizes, total, minimum):
    """Jatah per strata: minimal `minimum` (dibatasi ukuran strata), sisa dibagi proporsional (largest remainder)."""
    base = {k: min(minimum, n) for k, n in sizes.items()}
    rest = total - sum(base.values())
    if rest < 0:
        raise ValueError(f"--size {total} terlalu kecil untuk {len(sizes)} topik x minimal {minimum}.")
    room = {k: sizes[k] - base[k] for k in sizes}
    pool = sum(room.values())
    quota = {k: rest * room[k] / pool for k in sizes}
    extra = {k: int(quota[k]) for k in sizes}
    for k in sorted(sizes, key=lambda k: quota[k] - extra[k], reverse=True)[:rest - sum(extra.values())]:
        extra[k] += 1
    return {k: base[k] + min(extra[k], room[k]) for k in sizes}


def write_sheet(path, rows):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    book = Workbook()
    sheet = book.active
    sheet.title = "label"
    sheet.append(SHEET_COLUMNS)
    for row in rows.itertuples(index=False):
        sheet.append([getattr(row, c) if c not in ("stance", "sentimen", "catatan") else None for c in SHEET_COLUMNS])
    widths = {"no": 5, "comment_id": 12, "video": 16, "jenis": 7, "komentar_induk": 45, "komentar": 80,
              "stance": 13, "sentimen": 11, "catatan": 30}
    for index, column in enumerate(SHEET_COLUMNS, start=1):
        letter = sheet.cell(row=1, column=index).column_letter
        sheet.column_dimensions[letter].width = widths[column]
        sheet.cell(row=1, column=index).font = Font(bold=True)
        if column in ("stance", "sentimen"):
            sheet.cell(row=1, column=index).fill = PatternFill("solid", fgColor="DDEBF7")
    for cells in sheet.iter_rows(min_row=2):
        for cell in cells:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    last = len(rows) + 1
    for column, labels in (("stance", STANCE_LABELS), ("sentimen", SENTIMENT_LABELS)):
        letter = sheet.cell(row=1, column=SHEET_COLUMNS.index(column) + 1).column_letter
        rule = DataValidation(type="list", formula1='"' + ",".join(labels) + '"', allow_blank=True,
                              showErrorMessage=True, errorTitle="Label tidak valid",
                              error="Pilih dari daftar: " + ", ".join(labels))
        sheet.add_data_validation(rule)
        rule.add(f"{letter}2:{letter}{last}")
    sheet.freeze_panes = "F2"
    sheet.auto_filter.ref = f"A1:{sheet.cell(row=1, column=len(SHEET_COLUMNS)).column_letter}{last}"
    book.save(path)


def stage_sample(args):
    corpus, lineage = load_corpus(args.input, args.validation, args.llm_run, args.variant)
    sizes = corpus["llm_topic_name"].value_counts().sort_index().to_dict()
    quota = allocate(sizes, args.size, args.min_per_topic)
    picked = pd.concat([
        corpus.loc[corpus["llm_topic_name"].eq(topic)].sample(n, random_state=args.seed)
        for topic, n in quota.items() if n
    ])
    from sklearn.model_selection import train_test_split
    dev_ids, _ = train_test_split(picked["comment_id"], train_size=args.dev, random_state=args.seed,
                                  stratify=picked["llm_topic_name"])
    picked["split"] = picked["comment_id"].isin(set(dev_ids)).map({True: "dev", False: "test"})
    picked = picked.sample(frac=1, random_state=args.seed).reset_index(drop=True)
    picked["no"] = range(1, len(picked) + 1)
    picked["video"] = picked["channel_title"]
    picked["jenis"] = picked["comment_type"]
    picked["komentar_induk"] = picked["parent_input"].fillna("")
    picked["komentar"] = picked["text_input"]

    output = versioned_output(args.output)
    for name in ANNOTATOR_FILES.values():
        write_sheet(output / name, picked)
    picked[["no", "comment_id", "split", "video_id", "channel_title", "comment_type", "llm_topic",
            "llm_topic_name", "llm_is_job_shift", "relevance_confidence"]].to_csv(
        output / "gold_key.csv", index=False, encoding="utf-8-sig")
    (output / "panduan_label.md").write_text(GUIDE.format(target=STANCE_TARGET_ID), encoding="utf-8")
    summary = {
        "size": len(picked), "dev": int(picked["split"].eq("dev").sum()),
        "test": int(picked["split"].eq("test").sum()), "seed": args.seed,
        "min_per_topic": args.min_per_topic, "quota_per_topic": quota,
        "by_video": picked["channel_title"].value_counts().to_dict(),
        "by_comment_type": picked["comment_type"].value_counts().to_dict(),
        "stance_target": STANCE_TARGET_ID, "lineage": lineage,
    }
    write_json(output / "gold_summary.json", summary)
    print(pd.Series(quota).to_string())
    print(f"Sampel gold: {len(picked)} komentar (dev {summary['dev']}, test {summary['test']}). Folder: {output}")


def read_annotator(path):
    table = pd.read_excel(path, dtype={"comment_id": "string"})
    missing = {"comment_id", "stance", "sentimen"} - set(table.columns)
    if missing:
        raise ValueError(f"Kolom hilang di {path.name}: {', '.join(sorted(missing))}")
    table["stance"] = table["stance"].map(lambda v: normalize_label(v, "stance"))
    table["sentiment"] = table["sentimen"].map(lambda v: normalize_label(v, "sentiment"))
    table["catatan"] = table.get("catatan", pd.Series(dtype="object")).fillna("")
    return table[["comment_id", "stance", "sentiment", "catatan"]]


def stage_merge(args):
    from sklearn.metrics import cohen_kappa_score
    folder = Path(args.gold_dir).resolve() if args.gold_dir else latest_run(GOLD_BASE, "gold_key.csv")
    target = folder / GOLD_MERGED
    if target.exists() and not args.force:
        raise ValueError(f"{target} sudah ada (mungkin sudah berisi *_final). Pakai --force untuk menimpa.")
    key = pd.read_csv(folder / "gold_key.csv", dtype={"comment_id": "string"}, encoding="utf-8-sig")
    sheet = pd.read_excel(folder / ANNOTATOR_FILES["a"], dtype={"comment_id": "string"})
    labels = {}
    for who, name in ANNOTATOR_FILES.items():
        table = read_annotator(folder / name)
        if set(table["comment_id"]) != set(key["comment_id"]):
            raise ValueError(f"comment_id di {name} tidak sama dengan gold_key.csv (baris terhapus/ditambah?).")
        if table[["stance", "sentiment"]].notna().any().any():
            labels[who] = table.set_index("comment_id")
    if "a" not in labels:
        raise ValueError("label_A.xlsx masih kosong.")

    merged = key[["no", "comment_id", "split"]].merge(
        sheet[["comment_id", "video", "jenis", "komentar_induk", "komentar"]], on="comment_id")
    report = {"folder": str(folder), "annotators": sorted(labels), "tasks": {}}
    for task in ("stance", "sentiment"):
        a = merged["comment_id"].map(labels["a"][task])
        merged[f"{task}_a"] = a
        if "b" in labels:
            b = merged["comment_id"].map(labels["b"][task])
            merged[f"{task}_b"] = b
            both = a.notna() & b.notna()
            agree = both & a.eq(b)
            merged[f"{task}_final"] = a.where(agree)
            merged[f"{task}_agree"] = agree.where(both)
            report["tasks"][task] = {
                "labeled_a": int(a.notna().sum()), "labeled_b": int(b.notna().sum()), "both": int(both.sum()),
                "agreement": round(float(agree.sum() / both.sum()), 4) if both.any() else None,
                "cohen_kappa": round(float(cohen_kappa_score(a[both], b[both])), 4) if both.sum() > 1 else None,
                "disagreements": int((both & ~agree).sum()),
            }
        else:
            merged[f"{task}_final"] = a
            report["tasks"][task] = {"labeled_a": int(a.notna().sum()), "cohen_kappa": None}
    merged["catatan_a"] = merged["comment_id"].map(labels["a"]["catatan"])
    if "b" in labels:
        merged["catatan_b"] = merged["comment_id"].map(labels["b"]["catatan"])

    order = ["no", "comment_id", "split", "video", "jenis", "komentar_induk", "komentar"]
    for task in ("stance", "sentiment"):
        order += [c for c in (f"{task}_a", f"{task}_b", f"{task}_final", f"{task}_agree") if c in merged]
    order += [c for c in ("catatan_a", "catatan_b") if c in merged]
    merged = merged[order].sort_values("no")
    write_merged(target, merged)
    write_json(folder / "agreement.json", report)
    for task, info in report["tasks"].items():
        print(f"{task}: kappa {info.get('cohen_kappa')}, tidak sepakat {info.get('disagreements', '-')}, "
              f"final kosong {int(merged[f'{task}_final'].isna().sum())}")
    print(f"Ditulis: {target}. Isi *_final yang kosong (baris kuning) sebelum menjalankan skrip 12/13.")


def write_merged(path, merged):
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    merged.to_excel(path, index=False, sheet_name="gold")
    book = load_workbook(path)
    sheet = book["gold"]
    columns = list(merged.columns)
    yellow = PatternFill("solid", fgColor="FFF2CC")
    for index, column in enumerate(columns, start=1):
        letter = sheet.cell(row=1, column=index).column_letter
        sheet.column_dimensions[letter].width = {"komentar": 70, "komentar_induk": 40}.get(column, 13)
        sheet.cell(row=1, column=index).font = Font(bold=True)
    for task, labels in (("stance", STANCE_LABELS), ("sentiment", SENTIMENT_LABELS)):
        col = columns.index(f"{task}_final") + 1
        letter = sheet.cell(row=1, column=col).column_letter
        rule = DataValidation(type="list", formula1='"' + ",".join(labels) + '"', allow_blank=True)
        sheet.add_data_validation(rule)
        rule.add(f"{letter}2:{letter}{len(merged) + 1}")
        for row in range(2, len(merged) + 2):
            if sheet.cell(row=row, column=col).value in (None, ""):
                sheet.cell(row=row, column=col).fill = yellow
    for cells in sheet.iter_rows(min_row=2):
        for cell in cells:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    sheet.freeze_panes = "H2"
    book.save(path)


def main():
    parser = argparse.ArgumentParser(description="Sampel gold stance/sentimen untuk RQ2.")
    parser.add_argument("stage", choices=["sample", "merge"])
    parser.add_argument("--input", type=Path, help="Folder keluaran skrip 06. Bawaan: run terbaru yang selesai.")
    parser.add_argument("--validation", type=Path, help="Laporan skrip 07 (bawaan <input>/hasil_validasi_tk3.json).")
    parser.add_argument("--llm-run", type=Path, help="Run skrip 09. Bawaan: llm_tk3_* terbaru dengan assignments.")
    parser.add_argument("--variant", default="definitions", help="Varian assignments skrip 09.")
    parser.add_argument("--output", type=Path, default=GOLD_BASE, help="Nama dasar folder hasil (penanda waktu ditambahkan).")
    parser.add_argument("--size", type=int, default=200)
    parser.add_argument("--dev", type=int, default=50)
    parser.add_argument("--min-per-topic", type=int, default=3)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--gold-dir", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        stage_sample(args) if args.stage == "sample" else stage_merge(args)
    except (OSError, ImportError, KeyError, ValueError) as error:
        parser.exit(1, f"Tahap {args.stage} gagal: {error}\n")


if __name__ == "__main__":
    main()
