r'''
Fungsi bersama untuk RQ2 (sentimen dan stance). Dipakai skrip 11, 12, 13, 14; bukan skrip yang dijalankan sendiri.

Alur data RQ2:
    06 dataset_tk3 + 07 validasi + 09 topik LLM
        -> 11 sampel gold (dilabeli manual)
        -> 12 sentimen, 13 stance (dievaluasi pada gold)
        -> 14 analisis RQ2 (stance dan sentimen per topik LLM)

load_corpus() menggabungkan dataset_tk3 (lewat topic_text.load_dataset, jadi tetap mensyaratkan validasi 07)
dengan assignments topik LLM dari skrip 09 berdasarkan comment_id. Jumlah dan ID komentar harus sama persis.

Teks untuk sentimen/stance (text_input) dibuat dari text_clean, BUKAN text_model, karena penekanan dan emoji
adalah sinyal sentimen:
    kata[Intensified]  -> KATA     (penanda penekanan dari skrip 05: huruf kapital, huruf dipanjangkan, bold)
    nama_emoji         -> emoji    (hanya nama bergaris bawah, mis. face_with_tears_of_joy; nama satu kata
                                    seperti "fire" dibiarkan karena bisa kata biasa)
    nama_emoji x6      -> emoji diulang (maks. 3)
    [User]             -> @user    (konvensi model cardiffnlp)

Label:
    stance (target: narasi "AI menggantikan pekerjaan manusia"): menerima | menolak | tidak_ada
    sentimen: negatif | netral | positif
'''
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_paths import PROCESSED, latest_run, timestamp, versioned_output  # noqa: E402,F401
from topic_text import load_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEED = 42

STANCE_LABELS = ["menerima", "menolak", "tidak_ada"]
SENTIMENT_LABELS = ["negatif", "netral", "positif"]
TASK_LABELS = {"stance": STANCE_LABELS, "sentiment": SENTIMENT_LABELS}
# sinonim yang diterima saat membaca label manual (huruf besar/kecil diabaikan)
SYNONYMS = {
    "stance": {"menerima": "menerima", "terima": "menerima", "accept": "menerima", "favor": "menerima",
               "menolak": "menolak", "tolak": "menolak", "ragu": "menolak", "reject": "menolak",
               "against": "menolak", "tidak_ada": "tidak_ada", "tidak ada": "tidak_ada", "none": "tidak_ada",
               "netral": "tidak_ada"},
    "sentiment": {"negatif": "negatif", "negative": "negatif", "neg": "negatif",
                  "netral": "netral", "neutral": "netral", "neu": "netral",
                  "positif": "positif", "positive": "positif", "pos": "positif"},
}

STANCE_TARGET = "AI is replacing, or will replace, human jobs or workers"
STANCE_TARGET_ID = "Narasi bahwa AI sedang atau akan menggantikan pekerjaan/pekerja manusia"

GOLD_BASE = PROCESSED / "gold_tk3"
GOLD_MERGED = "gold_merged.xlsx"
LLM_BASE = PROCESSED / "llm_tk3"

INTENSIFIED = re.compile(r"([^\W\d_]+(?:'[^\W\d_]+)?)\[Intensified\]")
LEFTOVER_TAG = re.compile(r"\[Intensified\]")
EMOJI_TOKEN = re.compile(r"\b([a-z0-9]+(?:_[a-z0-9]+)+)\b(?:\s+x(\d+)\b)?")
_EMOJI_MAP = None


def _emoji_map():
    """Nama emoji versi skrip 05 (non-word -> _, huruf kecil) -> karakter emoji."""
    global _EMOJI_MAP
    if _EMOJI_MAP is None:
        _EMOJI_MAP = {}
        try:
            import emoji
        except ImportError:
            return _EMOJI_MAP
        for char, data in emoji.EMOJI_DATA.items():
            name = re.sub(r"[^\w]+", "_", data["en"].strip(":").strip()).strip("_").lower()
            if len(char) == 2 and all(0x1F1E6 <= ord(c) <= 0x1F1FF for c in char):
                _EMOJI_MAP.setdefault(f"flag_{name}", char)
            elif "_" in name:
                _EMOJI_MAP.setdefault(name, char)
    return _EMOJI_MAP


def prepare_text(text):
    """text_clean -> teks masukan model sentimen/stance (lihat docstring modul)."""
    if text is None or (isinstance(text, float) and pd.isna(text)) or text is pd.NA:
        return ""
    text = INTENSIFIED.sub(lambda m: m.group(1).upper(), str(text))
    text = LEFTOVER_TAG.sub("", text).replace("[User]", "@user")
    names = _emoji_map()
    if names:
        def swap(match):
            char = names.get(match.group(1))
            if char is None:
                return match.group(0)
            return char * min(int(match.group(2) or 1), 3)
        text = EMOJI_TOKEN.sub(swap, text)
    return text.strip()


def load_corpus(input_folder=None, validation=None, llm_run=None, variant="definitions"):
    """dataset_tk3 (lolos 07) + topik LLM (09). Mengembalikan (tabel, lineage)."""
    corpus, lineage = load_dataset(input_folder, validation)
    if llm_run:
        llm_file = Path(llm_run) / f"assignments_{variant}.parquet"
    else:
        llm_file = latest_run(LLM_BASE, f"assignments_{variant}.parquet") / f"assignments_{variant}.parquet"
    if not llm_file.is_file():
        raise ValueError(f"File assignments skrip 09 tidak ditemukan: {llm_file}")
    topics = pd.read_parquet(llm_file, columns=[
        "comment_id", "llm_topic", "llm_topic_name", "llm_is_job_shift", "llm_confidence", "llm_secondary"])
    if set(topics["comment_id"]) != set(corpus["comment_id"]) or topics["comment_id"].duplicated().any():
        raise ValueError(f"comment_id di {llm_file.name} tidak sama dengan dataset_tk3 "
                         f"({len(topics):,} vs {len(corpus):,} baris). Hasil 09 berasal dari dataset lain.")
    table = corpus.merge(topics, on="comment_id", validate="one_to_one")
    table["text_input"] = table["text_clean"].map(prepare_text)
    table["parent_input"] = table["parent_text_clean"].map(prepare_text)
    lineage = dict(lineage, llm_assignments=str(llm_file.resolve()), llm_variant=variant)
    return table, lineage


def normalize_label(value, task):
    if value is None or (isinstance(value, float) and pd.isna(value)) or value is pd.NA:
        return None
    key = " ".join(str(value).strip().lower().replace("-", "_").split())
    if not key:
        return None
    label = SYNONYMS[task].get(key) or SYNONYMS[task].get(key.replace(" ", "_"))
    if label is None:
        raise ValueError(f"Label {task} tidak dikenal: {value!r}. Pilihan: {', '.join(TASK_LABELS[task])}")
    return label


def read_table(path):
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        return pd.read_excel(path, dtype={"comment_id": "string"})
    return pd.read_csv(path, dtype={"comment_id": "string"}, keep_default_na=False, encoding="utf-8-sig")


def find_gold(path=None):
    """File gold hasil `11_gold_sample.py merge` (bawaan: run gold_tk3_* terbaru)."""
    if path:
        path = Path(path)
        return path / GOLD_MERGED if path.is_dir() else path
    return latest_run(GOLD_BASE, GOLD_MERGED) / GOLD_MERGED


def load_gold(task, path=None, required=True):
    """Label gold final untuk task ('stance'/'sentiment'): DataFrame comment_id, split, gold.

    Hanya baris dengan label final terisi yang dikembalikan. Mengembalikan None jika gold belum ada
    dan required=False.
    """
    try:
        gold_path = find_gold(path)
        if not gold_path.is_file():
            raise ValueError(f"File gold tidak ditemukan: {gold_path}")
    except ValueError:
        if required:
            raise
        return None, None
    table = read_table(gold_path)
    column = f"{task}_final"
    if column not in table or "split" not in table:
        raise ValueError(f"{gold_path.name} tidak memiliki kolom {column}/split. Jalankan 11_gold_sample.py merge.")
    table["gold"] = table[column].map(lambda v: normalize_label(v, task))
    table = table.loc[table["gold"].notna(), ["comment_id", "split", "gold"]].copy()
    table["comment_id"] = table["comment_id"].astype(str)
    if table.empty:
        if required:
            raise ValueError(f"Kolom {column} di {gold_path} masih kosong.")
        return None, gold_path
    return table, gold_path


def evaluate(gold, pred, labels):
    """Metrik klasifikasi: accuracy, macro-F1, per kelas, confusion matrix (baris = gold)."""
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
    gold, pred = list(gold), list(pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        gold, pred, labels=labels, zero_division=0)
    return {
        "n": len(gold),
        "accuracy": round(float(accuracy_score(gold, pred)), 4),
        "macro_f1": round(float(f1_score(gold, pred, labels=labels, average="macro", zero_division=0)), 4),
        "per_class": {label: {"precision": round(float(p), 4), "recall": round(float(r), 4),
                              "f1": round(float(f), 4), "support": int(s)}
                      for label, p, r, f, s in zip(labels, precision, recall, f1, support)},
        "confusion_matrix": {"labels": labels,
                             "rows_gold_cols_pred": confusion_matrix(gold, pred, labels=labels).tolist()},
    }


def evaluate_methods(predictions, gold, methods, labels, split="test"):
    """Evaluasi beberapa kolom prediksi pada split gold tertentu. Mengembalikan (dict, tabel ringkas)."""
    rows, report = [], {}
    subset = gold if split is None else gold.loc[gold["split"].eq(split)]
    merged = subset.merge(predictions, on="comment_id", how="left", validate="one_to_one")
    for method in methods:
        valid = merged[method].notna()
        result = evaluate(merged.loc[valid, "gold"], merged.loc[valid, method], labels)
        result["missing_predictions"] = int((~valid).sum())
        report[method] = result
        rows.append({"method": method, "split": split or "all", "n": result["n"],
                     "accuracy": result["accuracy"], "macro_f1": result["macro_f1"],
                     **{f"f1_{label}": result["per_class"][label]["f1"] for label in labels}})
    return report, pd.DataFrame(rows)


OFFSET_GRID = [round(x, 2) for x in np.arange(-1.5, 1.51, 0.25)]


def tune_offsets(probs, gold, labels):
    """Kalibrasi: cari pergeseran log-probabilitas per kelas (kelas pertama = 0) yang memaksimalkan
    macro-F1 pada data dev. Mengoreksi model yang terlalu sering/jarang memilih satu kelas.
    Seri diputus ke pergeseran terkecil. Mengembalikan (offsets per label, macro-F1 dev)."""
    from sklearn.metrics import f1_score
    logp = np.log(np.clip(np.asarray(probs, dtype=float), 1e-9, 1.0))
    gold = list(gold)
    best_key, best = None, None
    for first in OFFSET_GRID:
        for second in OFFSET_GRID:
            offsets = np.array([0.0, first, second])
            pred = np.array(labels)[(logp + offsets).argmax(axis=1)]
            key = (f1_score(gold, pred, labels=labels, average="macro", zero_division=0), -abs(first) - abs(second))
            if best_key is None or key > best_key:
                best_key, best = key, offsets
    return dict(zip(labels, best.tolist())), round(float(best_key[0]), 4)


def apply_offsets(probs, offsets, labels):
    logp = np.log(np.clip(np.asarray(probs, dtype=float), 1e-9, 1.0))
    return np.array(labels)[(logp + np.array([offsets[label] for label in labels])).argmax(axis=1)]


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
