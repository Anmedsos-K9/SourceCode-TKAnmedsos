r'''
Sentimen (negatif/netral/positif) untuk semua komentar dataset_tk3. Dimensi kedua RQ2, pembanding stance (skrip 13).

Metode:
    roberta  cardiffnlp/twitter-roberta-base-sentiment-latest (RoBERTa yang di-fine-tune pada ~124 juta tweet,
             3 kelas). Komentar lebih dari 512 token dipotong menjadi beberapa bagian, lalu probabilitasnya
             dirata-rata dengan bobot panjang bagian (tidak ada teks yang dibuang).
    vader    VADER (lexicon + aturan untuk media sosial: huruf kapital, emoji, negasi). Skor compound diubah
             menjadi label dengan threshold t: > t positif, < -t negatif, selain itu netral. t dipilih dari
             kandidat pada split DEV gold (macro-F1 tertinggi); tanpa gold dipakai 0.05 (anjuran pembuat VADER).

Teks masukan: text_input dari scripts/label_text.py (text_clean dengan penekanan dikembalikan jadi KAPITAL
dan nama emoji dikembalikan jadi emoji).

Evaluasi: jika gold_merged.xlsx dari skrip 11 sudah berisi sentiment_final, kedua metode dievaluasi pada split
TEST (accuracy, macro-F1, F1 per kelas, confusion matrix) dan contoh salah prediksi ditulis untuk error analysis.
Tanpa gold, prediksi tetap dibuat dan evaluasi dilewati.

Cara run (Windows PowerShell, dari folder SourceCode-TKAnmedsos), setelah skrip 07, 09 (dan 11 merge untuk evaluasi):
    python .\scripts\12_sentiment.py
    Hasil ke folder baru data/processed/sentiment_tk3_<waktu UTC>.
Pilihan:
    --methods roberta vader     metode yang dijalankan (bawaan keduanya)
    --gold FILE/FOLDER          gold tertentu (bawaan: gold_tk3_* terbaru yang punya gold_merged.xlsx)
    --batch-size 16             batch RoBERTa; turunkan jika kehabisan memori
    --mock                      ganti RoBERTa dengan prediksi palsu (hanya uji alur kode tanpa unduh model)
Model diunduh ke folder models (sama seperti skrip 08). Perlu paket torch, transformers, vaderSentiment.
'''
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LIB_DIR = ROOT / "pylibs"
MODEL_DIR = ROOT / "models"
if LIB_DIR.is_dir():
    sys.path.append(str(LIB_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_text import (  # noqa: E402
    PROCESSED, SENTIMENT_LABELS, SYNONYMS, evaluate, evaluate_methods, load_corpus, load_gold,
    versioned_output, write_json)

ROBERTA_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
VADER_THRESHOLDS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
VADER_DEFAULT = 0.05


def roberta_predict(texts, args):
    """Probabilitas [negatif, netral, positif] per teks, dengan pemotongan per 512 token."""
    if args.mock:
        rows = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            raw = np.array([digest[0], digest[1], digest[2]], dtype=float) + 1
            rows.append(raw / raw.sum())
        return np.vstack(rows), np.ones(len(texts), dtype=int), "mock"

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.roberta_model, cache_dir=str(MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(args.roberta_model, cache_dir=str(MODEL_DIR))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    # urutan kolom keluaran model -> urutan SENTIMENT_LABELS
    id2label = {i: SYNONYMS["sentiment"][name.lower()] for i, name in model.config.id2label.items()}
    order = [next(i for i, name in id2label.items() if name == label) for label in SENTIMENT_LABELS]

    # token pembuka/penutup ditambahkan manual (<s> ... </s> untuk RoBERTa) agar sama di transformers 4 dan 5
    start_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    end_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else end_id
    model_limit = getattr(tokenizer, "model_max_length", None) or args.max_length
    window = min(args.max_length, model_limit, 512) - 2
    pieces = []  # (indeks teks, token ids satu bagian)
    for index, text in enumerate(texts):
        ids = tokenizer(text, add_special_tokens=False)["input_ids"] or [tokenizer.unk_token_id]
        pieces += [(index, ids[start:start + window]) for start in range(0, len(ids), window)]
    pieces.sort(key=lambda item: len(item[1]))  # batch dengan panjang mirip agar cepat

    sums = np.zeros((len(texts), len(SENTIMENT_LABELS)))
    weights = np.zeros(len(texts))
    chunks = np.zeros(len(texts), dtype=int)
    with torch.no_grad():
        for start in range(0, len(pieces), args.batch_size):
            batch = pieces[start:start + args.batch_size]
            rows = [[start_id] + ids + [end_id] for _, ids in batch]
            width = max(len(row) for row in rows)
            encoded = {
                "input_ids": torch.tensor([row + [pad_id] * (width - len(row)) for row in rows], device=device),
                "attention_mask": torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in rows],
                                               device=device),
            }
            probs = torch.softmax(model(**encoded).logits, dim=-1).cpu().numpy()[:, order]
            for (index, ids), prob in zip(batch, probs):
                sums[index] += prob * len(ids)
                weights[index] += len(ids)
                chunks[index] += 1
            if start // args.batch_size % 20 == 0:
                print(f"  RoBERTa {min(start + args.batch_size, len(pieces)):,}/{len(pieces):,} bagian")
    return sums / weights[:, None], chunks, device


def vader_scores(texts):
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    analyzer = SentimentIntensityAnalyzer()
    return np.array([analyzer.polarity_scores(text)["compound"] for text in texts])


def vader_labels(compound, threshold):
    return np.where(compound > threshold, "positif", np.where(compound < -threshold, "negatif", "netral"))


def run(args):
    corpus, lineage = load_corpus(args.input, args.validation, args.llm_run, args.variant)
    gold, gold_path = load_gold("sentiment", args.gold, required=False)
    if gold is not None:
        unknown = set(gold["comment_id"]) - set(corpus["comment_id"])
        if unknown:
            raise ValueError(f"{len(unknown)} comment_id gold tidak ada di dataset_tk3 (gold dari dataset lain?).")
    output = versioned_output(args.output)
    print(f"Folder hasil: {output}\nGold: {gold_path if gold is not None else 'belum ada (evaluasi dilewati)'}")

    texts = corpus["text_input"].tolist()
    predictions = corpus[["comment_id", "video_id", "channel_title", "comment_type",
                          "llm_topic", "llm_topic_name", "llm_is_job_shift"]].copy()
    summary = {"arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               "lineage": lineage, "gold": str(gold_path) if gold is not None else None, "methods": {}}
    methods = []

    if "roberta" in args.methods:
        probs, chunks, device = roberta_predict(texts, args)
        for column, label in enumerate(SENTIMENT_LABELS):
            predictions[f"roberta_p_{label}"] = probs[:, column].round(4)
        predictions["roberta_label"] = np.array(SENTIMENT_LABELS)[probs.argmax(axis=1)]
        predictions["roberta_chunks"] = chunks
        summary["methods"]["roberta"] = {"model": "mock" if args.mock else args.roberta_model, "device": device,
                                         "max_length": args.max_length,
                                         "comments_split_into_chunks": int((chunks > 1).sum())}
        methods.append("roberta_label")

    if "vader" in args.methods:
        compound = vader_scores(texts)
        predictions["vader_compound"] = compound.round(4)
        threshold, tuning = VADER_DEFAULT, []
        dev = gold.loc[gold["split"].eq("dev")] if gold is not None else None
        if dev is not None and len(dev):
            scores = dev.merge(predictions[["comment_id", "vader_compound"]], on="comment_id")
            for candidate in VADER_THRESHOLDS:
                result = evaluate(scores["gold"], vader_labels(scores["vader_compound"].to_numpy(), candidate),
                                  SENTIMENT_LABELS)
                tuning.append({"threshold": candidate, "dev_macro_f1": result["macro_f1"],
                               "dev_accuracy": result["accuracy"]})
            threshold = max(tuning, key=lambda row: (row["dev_macro_f1"], -row["threshold"]))["threshold"]
            pd.DataFrame(tuning).to_csv(output / "vader_threshold_dev.csv", index=False)
        predictions["vader_label"] = vader_labels(compound, threshold)
        summary["methods"]["vader"] = {"threshold": threshold,
                                       "threshold_source": "dev macro-F1" if tuning else "default 0.05",
                                       "tuning": tuning}
        methods.append("vader_label")

    for method in methods:
        summary["methods"][method.removesuffix("_label")]["distribution_all"] = (
            predictions[method].value_counts().reindex(SENTIMENT_LABELS, fill_value=0).to_dict())

    if gold is not None and gold["split"].eq("test").any():
        report, table = evaluate_methods(predictions, gold, methods, SENTIMENT_LABELS, split="test")
        table.to_csv(output / "metrics_test.csv", index=False)
        summary["evaluation_test"] = report
        errors = gold.loc[gold["split"].eq("test")].merge(
            predictions[["comment_id", *methods]], on="comment_id").merge(
            corpus[["comment_id", "comment_type", "text_input", "parent_input"]], on="comment_id")
        errors = errors.loc[errors[methods].ne(errors["gold"], axis=0).any(axis=1)]
        errors.to_csv(output / "errors_test.csv", index=False, encoding="utf-8-sig")
        print(table.to_string(index=False))
        if len(methods) > 1:
            agreement = float((predictions[methods[0]] == predictions[methods[1]]).mean())
            summary["agreement_between_methods_all"] = round(agreement, 4)
    if len(methods) > 1:
        pd.crosstab(predictions[methods[0]], predictions[methods[1]]).to_csv(output / "crosstab_methods.csv")

    predictions.to_parquet(output / "sentiment_predictions.parquet", index=False)
    predictions.to_csv(output / "sentiment_predictions.csv", index=False, encoding="utf-8-sig")
    write_json(output / "run_summary.json", summary)
    (output / "SUCCESS").write_text("Sentiment run completed.\n", encoding="utf-8")
    for method in methods:
        print(f"{method}: {summary['methods'][method.removesuffix('_label')]['distribution_all']}")
    print(f"Selesai: {len(predictions):,} komentar. Hasil: {output}")


def main():
    parser = argparse.ArgumentParser(description="Sentimen komentar dataset_tk3 (RQ2).")
    parser.add_argument("--input", type=Path, help="Folder keluaran skrip 06. Bawaan: run terbaru yang selesai.")
    parser.add_argument("--validation", type=Path, help="Laporan skrip 07 (bawaan <input>/hasil_validasi_tk3.json).")
    parser.add_argument("--llm-run", type=Path, help="Run skrip 09. Bawaan: llm_tk3_* terbaru dengan assignments.")
    parser.add_argument("--variant", default="definitions")
    parser.add_argument("--gold", type=Path, help="gold_merged.xlsx atau foldernya. Bawaan: gold_tk3_* terbaru.")
    parser.add_argument("--output", type=Path, default=PROCESSED / "sentiment_tk3")
    parser.add_argument("--methods", nargs="+", choices=["roberta", "vader"], default=["roberta", "vader"])
    parser.add_argument("--roberta-model", default=ROBERTA_MODEL)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--mock", action="store_true", help="RoBERTa palsu, hanya untuk menguji alur.")
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ImportError, KeyError, ValueError) as error:
        parser.exit(1, f"Skrip 12 gagal: {error}\n")


if __name__ == "__main__":
    main()
