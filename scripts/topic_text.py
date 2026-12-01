r'''
Fungsi bersama untuk pemodelan topik (dipakai skrip 08 dan 09). Bukan skrip yang dijalankan sendiri.

Alur data:
    05 cleaning dan klasifikasi -> 06 dataset_tk3 -> 07 validasi struktur -> 08 BERTopic / 09 LLM -> 10 scope

load_dataset() membaca dataset_tk3.parquet hanya jika skrip 07 menyatakan validasi lolos, lalu
menambahkan kolom teks untuk model. Tidak ada pemilihan ulang komentar: semua baris dataset_tk3
dipakai, kecuali baris yang teksnya kosong setelah penanda dihapus (tidak bisa di-embed).
    text_model         text_clean tanpa penanda [User], [Intensified], dan nama emoji
    parent_text_model  versi yang sama dari parent_text_clean (konteks untuk balasan)
    word_count_model   jumlah kata text_model

Skrip 07 memeriksa struktur dan konsistensi, bukan kebenaran isi setiap komentar. Status anotasi
manual dari laporan 07 ikut dikembalikan dan dicatat di ringkasan run skrip 08 dan 09.
keep_ids (opsional) membatasi ke comment_id tertentu, untuk analisis sensitivitas dari skrip 10.
'''
import json
import re
from pathlib import Path

import pandas as pd

from run_paths import DEFAULT_INPUT, PROCESSED, latest_run, resolve_dataset_run, timestamp, versioned_output

REPORT_NAME = "hasil_validasi_tk3.json"

PLACEHOLDERS = re.compile(r"\[(?:User|Intensified)\]")
# nama emoji dari library emoji, mis. face_with_rolling_eyes, beserta penanda ulang "x6"
EMOJI_NAME = re.compile(r"\b[a-z]+(?:_[a-z0-9]+)+\b(?:\s+x\d+\b)?")
SPACES = re.compile(r"\s+")

# Sumber dan pembicara yang sering muncul sebagai kata kunci tanpa menjelaskan isi topik.
SOURCE_MENTIONS = re.compile(
    r"\b(?:frontline[\s-]+pbs(?:\s*\|\s*official)?|pbs[\s-]+frontline|"
    r"(?:the[\s-]+)?diary[\s-]+of[\s-]+(?:a[\s-]+)?ceo|thediaryofaceo|doac|"
    r"y[\s-]*combinator|yc|(?:ed(?:ward)?[\s-]+)?zitron|(?:steven[\s-]+)?bartlett|"
    r"(?:garry|gary)[\s-]+tan)\b(?:['’]s\b)?",
    re.IGNORECASE,
)
FRONTLINE_WORK = re.compile(
    r"\bfrontline(?=[\s-]+(?:jobs?|workers?|roles?|work|staff|employees?|teams?|nurses?|"
    r"personnel|services?|positions?|healthcare|health)\b)", re.IGNORECASE,
)
FRONTLINE_CHANNEL = re.compile(r"\b(?:frontline|pbs)\b(?:['’]s\b)?", re.IGNORECASE)
GUEST_FIRST_NAMES = {
    "IqwSb2hO1jE": re.compile(r"\bgarry\b(?:['’]s\b)?", re.IGNORECASE),
    "Lf5oqGOCRCM": re.compile(
        r"(?<!special )(?<!higher )(?<!general )\b(?:ed|steven)\b(?:['’]s\b)?",
        re.IGNORECASE,
    ),
}
BERTOPIC_EXPANSIONS = {
    "ppl": "people", "idk": "I do not know", "imo": "in my opinion",
    "imho": "in my opinion", "w/": "with", "w/o": "without", "b/c": "because",
    "it'll": "it will",
    "don't": "do not", "doesn't": "does not", "can't": "cannot", "won't": "will not",
}
SHORT_FORM = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(key) for key in sorted(BERTOPIC_EXPANSIONS, key=len, reverse=True))
    + r")(?!\w)", re.IGNORECASE,
)
TOPIC_TOKEN_PATTERN = r"(?u)\b[a-zA-Z][a-zA-Z']+\b"
TOPIC_TOKEN = re.compile(TOPIC_TOKEN_PATTERN)
KNOWN_PLURALS = {
    "hallucinations": "hallucination", "llms": "llm", "ceos": "ceo",
    "jobs": "job", "workers": "worker", "tasks": "task", "drivers": "driver",
    "developers": "developer", "employees": "employee", "skills": "skill",
    "layoffs": "layoff", "taxes": "tax", "technologies": "technology",
    "analyses": "analysis", "children": "child", "indices": "index",
}
NON_PLURALS = {"analysis", "bias", "business", "news", "series", "species", "status", "yes"}


def build_text_model(text):
    if not isinstance(text, str):
        return None
    text = PLACEHOLDERS.sub(" ", text)
    text = EMOJI_NAME.sub(" ", text)
    return SPACES.sub(" ", text).strip()


def build_bertopic_text(text, video_id):
    """Siapkan teks embedding BERTopic dengan ekspansi singkatan dan penghapusan nama sumber."""
    if not isinstance(text, str):
        return None
    text = text.replace("’", "'")
    text = SOURCE_MENTIONS.sub(" ", text)
    text = FRONTLINE_CHANNEL.sub(" ", FRONTLINE_WORK.sub("front-line", text))
    first_names = GUEST_FIRST_NAMES.get(video_id)
    if first_names is not None:
        text = first_names.sub(" ", text)
    text = SHORT_FORM.sub(lambda match: BERTOPIC_EXPANSIONS[match.group().lower()], text)
    return SPACES.sub(" ", text).strip()


def build_bertopic_terms(docs):
    """Satukan bentuk jamak untuk c-TF-IDF tanpa mengubah tata bahasa teks embedding."""
    vocabulary = {match.group().lower() for doc in docs for match in TOPIC_TOKEN.finditer(doc)}
    singulars = dict(KNOWN_PLURALS)
    for token in sorted(vocabulary):
        if token in singulars or token in NON_PLURALS or len(token) < 4 or token.endswith(("ss", "us", "is")):
            continue
        candidates = []
        if token.endswith("ies"):
            candidates.append(token[:-3] + "y")
        if token.endswith(("ches", "shes", "sses", "xes", "zzes", "oes")):
            candidates.append(token[:-2])
        if token.endswith("s"):
            candidates.append(token[:-1])
        for singular in candidates:
            if len(singular) >= 3 and singular in vocabulary:
                singulars[token] = singular
                break

    terms = [TOPIC_TOKEN.sub(lambda match: singulars.get(match.group().lower(), match.group()), doc) for doc in docs]
    return terms, {token: singulars[token] for token in sorted(vocabulary & singulars.keys())}


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_dataset(folder=None, report_path=None, require_manual_audit=False, keep_ids=None):
    """Kembalikan (dataset siap model, info asal-usul). Gagal dengan ValueError jika rantai 06-07 tidak lengkap."""
    folder = resolve_dataset_run(folder)
    report_path = Path(report_path or folder / REPORT_NAME).resolve()
    dataset_path = folder / "dataset_tk3.parquet"
    for path, step in ((folder / "SUCCESS", "06"), (dataset_path, "06"),
                       (folder / "ringkasan_tk3.json", "06"), (report_path, "07")):
        if not path.is_file():
            raise ValueError(f"File dari skrip {step} tidak ditemukan: {path}")

    report = _read_json(report_path)
    if report.get("validation_passed") is not True:
        issues = "; ".join(report.get("issues", [])) or "tanpa rincian"
        raise ValueError(f"Laporan skrip 07 menyatakan validasi belum lolos: {issues}")
    if report_path.stat().st_mtime < dataset_path.stat().st_mtime:
        raise ValueError("dataset_tk3.parquet lebih baru dari laporan skrip 07. Jalankan ulang skrip 07.")
    audit = report.get("manual_audit", {})
    reviewed = int(audit.get("reviewed_rows", 0))
    if require_manual_audit and reviewed == 0:
        raise ValueError("Belum ada anotasi manual yang tercatat di laporan skrip 07 (validasi_manual_tk3.csv).")

    dataset = pd.read_parquet(dataset_path)
    if len(dataset) != report["analysis_rows"]:
        raise ValueError(f"Jumlah baris dataset ({len(dataset):,}) berbeda dari laporan skrip 07 "
                         f"({report['analysis_rows']:,}). Jalankan ulang skrip 07.")
    if dataset["comment_id"].duplicated().any():
        raise ValueError("comment_id ganda di dataset_tk3")

    dataset["text_model"] = dataset["text_clean"].map(build_text_model)
    dataset["parent_text_model"] = dataset["parent_text_clean"].map(build_text_model)
    dataset["word_count_model"] = dataset["text_model"].str.split().str.len()
    empty = dataset["text_model"].fillna("").eq("")
    dataset = dataset.loc[~empty].reset_index(drop=True)
    kept_by_ids = None
    if keep_ids:
        keep_path = Path(keep_ids).resolve()
        wanted = set(pd.read_csv(keep_path, dtype={"comment_id": str})["comment_id"])
        dataset = dataset[dataset["comment_id"].isin(wanted)].reset_index(drop=True)
        if dataset.empty:
            raise ValueError(f"Tidak ada comment_id dari {keep_path} yang cocok dengan dataset_tk3")
        kept_by_ids = {"file": str(keep_path), "ids_in_file": len(wanted), "rows_kept": len(dataset)}

    summary_06 = _read_json(folder / "ringkasan_tk3.json")
    lineage = {
        "input_folder": str(folder),
        "validation_report": str(report_path),
        "dataset_status_06": summary_06.get("status"),
        "validation_passed_07": True,
        "cleaning_configuration_05": summary_06.get("configuration"),
        "script_sha256_05": summary_06.get("script_sha256"),
        "rules_sha256_05": summary_06.get("rules_sha256"),
        "manual_audit_status_07": audit.get("status"),
        "manual_audit_reviewed_rows_07": reviewed,
        "dataset_rows": int(len(dataset) + empty.sum()),
        "dropped_empty_text_model": int(empty.sum()),
        "rows_used": len(dataset),
        "keep_ids": kept_by_ids,
    }
    if reviewed == 0:
        print("Catatan: belum ada anotasi manual di laporan 07; data baru tervalidasi secara struktur.")
    return dataset, lineage
