r'''
Sentimen (negatif/netral/positif) untuk semua komentar dataset_tk3. Dimensi kedua RQ2, pembanding stance (skrip 13).

Metode:
    roberta  cardiffnlp/twitter-roberta-base-sentiment-latest (RoBERTa yang di-fine-tune pada ~124 juta tweet,
             3 kelas). Komentar lebih dari 512 token dipotong menjadi beberapa bagian, lalu probabilitasnya
             dirata-rata dengan bobot panjang bagian (tidak ada teks yang dibuang).
    vader    VADER (lexicon + aturan untuk media sosial: huruf kapital, emoji, negasi). Skor compound diubah
             menjadi label dengan threshold t: > t positif, < -t negatif, selain itu netral. t dipilih dari
             kandidat pada split DEV gold (macro-F1 tertinggi); tanpa gold dipakai 0.05 (anjuran pembuat VADER).
    llm_zeroshot / llm_fewshot  (tidak ikut bawaan karena berbayar) LLM lewat OpenAI API dengan klien dan cache yang
             sama seperti skrip 09/13. Few-shot memakai contoh dari split DEV (bawaan 2 per label). Untuk balasan,
             komentar induk diberikan sebagai konteks. Jawaban di-cache di calls_sentiment_<metode>.jsonl.

Teks masukan: text_input dari scripts/label_text.py (text_clean dengan penekanan dikembalikan jadi KAPITAL
dan nama emoji dikembalikan jadi emoji).

Evaluasi: jika gold_merged.xlsx dari skrip 11 sudah berisi sentiment_final, kedua metode dievaluasi pada split
TEST (accuracy, macro-F1, F1 per kelas, confusion matrix) dan contoh salah prediksi ditulis untuk error analysis.
Tanpa gold, prediksi tetap dibuat dan evaluasi dilewati.

Cara run (Windows PowerShell, dari folder SourceCode-TKAnmedsos), setelah skrip 07, 09 (dan 11 merge untuk evaluasi):
    python .\scripts\12_sentiment.py
    LLM, hemat: bandingkan dulu pada komentar gold, lalu jalankan metode terbaik ke semua komentar:
        python .\scripts\12_sentiment.py --methods roberta llm_zeroshot llm_fewshot --llm-subset gold
        python .\scripts\12_sentiment.py --methods roberta vader llm_fewshot
    Perkiraan beban API tanpa memanggilnya: tambahkan --dry-run.
    Hasil ke folder baru data/processed/sentiment_tk3_<waktu UTC>.
Pilihan:
    --methods roberta vader     metode yang dijalankan (bawaan keduanya; tambah llm_zeroshot/llm_fewshot untuk LLM)
    --llm-subset all|gold       LLM untuk semua komentar (bawaan) atau hanya komentar gold
    --model --llm-batch-size --workers --reuse-cache   sama seperti skrip 13
    --gold FILE/FOLDER          gold tertentu (bawaan: gold_tk3_* terbaru yang punya gold_merged.xlsx)
    --calibrate                 tambahan roberta_cal_label, dikalibrasi di split dev
    --roberta-model NAMA        model sentimen lain dengan label neg/neu/pos (mis. finiteautomata/bertweet-base-sentiment-analysis)
    --eval-split test|dev       split evaluasi (bawaan test); pakai dev selama memperbaiki metode
    --batch-size 16             batch RoBERTa; turunkan jika kehabisan memori
    --mock                      ganti RoBERTa dengan prediksi palsu (hanya uji alur kode tanpa unduh model)
Model diunduh ke folder models (sama seperti skrip 08). Perlu paket torch, transformers, vaderSentiment.
'''
import argparse
import hashlib
import shutil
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
    PROCESSED, SENTIMENT_LABELS, SYNONYMS, apply_offsets, evaluate, evaluate_methods, load_corpus, load_gold,
    tune_offsets, versioned_output, write_json)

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


LLM_METHODS = ["llm_zeroshot", "llm_fewshot"]
CODES = {"negative": "negatif", "neutral": "netral", "positive": "positif"}
LABEL_TO_CODE = {v: k for k, v in CODES.items()}
SYSTEM = """\
You annotate YouTube comments from discussions about AI and jobs. For each comment, label the SENTIMENT: the \
overall emotional tone the commenter expresses.

- negative: fear, anger, frustration, disappointment, cynicism, mockery, despair.
- neutral: informative, descriptive, questioning, or no clear emotion.
- positive: happiness, optimism, admiration, gratitude, praise, excitement.

Judge the emotion, not the opinion: a comment can accept that AI will replace jobs and still be positive \
("can't wait for AI to take over boring work") or deny it and be negative ("this hype is a scam"). Read sarcasm \
by its intended emotion (usually negative). When emotions are mixed, choose the dominant one. A reply may show \
the comment it replies to as PARENT: use it only as context and label the REPLY itself. Confidence is low, \
medium, or high.
{examples}
Always answer by calling the record_sentiments tool, with one entry per comment id."""
TOOL = {
    "name": "record_sentiments",
    "description": "Record the sentiment of every comment.",
    "input_schema": {"type": "object", "properties": {"sentiments": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "string"}, "sentiment": {"type": "string", "enum": list(CODES)},
                       "confidence": {"type": "string", "enum": ["low", "medium", "high"]}},
        "required": ["id", "sentiment", "confidence"]}}},
        "required": ["sentiments"]},
}


def llm_topics_module():
    """Klien OpenAI dan cache jawaban dari skrip 09, agar perilaku API identik dengan tahap topik."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("llm_topics", Path(__file__).resolve().parent / "09_llm_topics.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MockClient:
    """Pengganti tanpa API: kata kunci sederhana, hanya untuk menguji alur kode."""
    NEGATIVE = ["scary", "hate", "worse", "terrible", "sad", "afraid", "scam", "angry", "awful"]
    POSITIVE = ["great", "love", "good", "amazing", "excited", "thank", "awesome", "hope"]

    def call(self, model, system, user, tool, max_tokens):
        rows = []
        for line in user.splitlines():
            if not line.startswith("["):
                continue
            key, text = line.split("]", 1)
            text = text.lower().split("reply:")[-1]
            label = ("negative" if any(w in text for w in self.NEGATIVE)
                     else "positive" if any(w in text for w in self.POSITIVE) else "neutral")
            rows.append({"id": key.lstrip("["), "sentiment": label, "confidence": "low"})
        return {"sentiments": rows}, {"input_tokens": len(system + user) // 4, "output_tokens": 15 * len(rows)}


def clip(text, limit):
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + " ..."


def render(keys, rows, limit):
    lines = []
    for key, row in zip(keys, rows.itertuples()):
        if row.parent_input:
            lines.append(f"[{key}] PARENT: {clip(row.parent_input, 400)} || REPLY: {clip(row.text_input, limit)}")
        else:
            lines.append(f"[{key}] {clip(row.text_input, limit)}")
    return "Comments:\n" + "\n".join(lines)


def fewshot_examples(corpus, gold, args):
    """Contoh few-shot dari split DEV: per label, diambil acak dengan seed tetap."""
    if gold is None:
        raise ValueError("llm_fewshot butuh gold_merged.xlsx berisi sentiment_final.")
    dev = gold.loc[gold["split"].eq("dev")].merge(corpus, on="comment_id")
    picked = []
    for label in SENTIMENT_LABELS:
        pool = dev.loc[dev["gold"].eq(label)].sort_values("comment_id")
        if len(pool) < args.fewshot_per_class:
            raise ValueError(f"Split dev hanya punya {len(pool)} contoh '{label}' (butuh {args.fewshot_per_class}). "
                             "Turunkan --fewshot-per-class.")
        picked.append(pool.sample(args.fewshot_per_class, random_state=args.seed))
    picked = pd.concat(picked).sample(frac=1, random_state=args.seed)
    lines = ["", "LABELED EXAMPLES (from the same dataset)"]
    for row in picked.itertuples():
        body = (f"PARENT: {clip(row.parent_input, 300)} || REPLY: {clip(row.text_input, 600)}"
                if row.parent_input else clip(row.text_input, 600))
        lines.append(f"- {body}\n  -> {LABEL_TO_CODE[row.gold]}")
    return "\n".join(lines) + "\n", picked["comment_id"].tolist()


def run_llm(method, corpus, gold, args, output, summary):
    import concurrent.futures
    examples, example_ids = ("", [])
    if method == "llm_fewshot":
        examples, example_ids = fewshot_examples(corpus, gold, args)
    system = SYSTEM.format(examples=examples)
    table = corpus.sort_values("comment_id").reset_index(drop=True)
    batches = [table.iloc[i:i + args.batch_size_llm] for i in range(0, len(table), args.batch_size_llm)]
    if args.dry_run:
        chars = sum(len(system) + len(render([f"c{n + 1}" for n in range(len(b))], b, args.clip)) for b in batches)
        print(f"[dry-run {method}] panggilan: {len(batches)}; perkiraan token input: {chars // 4:,} "
              "(kasar, 4 karakter per token). Tidak ada panggilan API yang dibuat.")
        return None
    topics = llm_topics_module()
    client = MockClient() if args.mock else topics.RealClient(args.temperature, args.reasoning_effort)
    caller = topics.CachedCaller(client, output / f"calls_sentiment_{method}.jsonl", args.workers)

    def run_batch(batch):
        wanted = {f"c{n + 1}": cid for n, cid in enumerate(batch["comment_id"])}
        got, attempts = {}, 0
        while attempts < 3:
            pending = [k for k in wanted if k not in got]
            if not pending:
                break
            sub = batch.iloc[[int(k[1:]) - 1 for k in pending]]
            result = caller.call(args.model, system, render(pending, sub, args.clip), TOOL, 2048)
            for item in result.get("sentiments", []):
                if item.get("id") in pending and item.get("sentiment") in CODES:
                    got.setdefault(item["id"], item)
            attempts += 1
        return [{"comment_id": cid, f"{method}_label": CODES[got[k]["sentiment"]] if k in got else None,
                 f"{method}_confidence": got.get(k, {}).get("confidence")} for k, cid in wanted.items()]

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for rows in pool.map(run_batch, batches) for row in rows]
    result = pd.DataFrame(rows)
    missing = int(result[f"{method}_label"].isna().sum())
    summary["methods"][method] = {
        "model": "mock" if args.mock else args.model, "temperature": args.temperature,
        "prompt_sha256": hashlib.sha256(system.encode("utf-8")).hexdigest(), "subset": args.llm_subset,
        "fewshot_example_ids": example_ids, "batch_size": args.batch_size_llm, "clip_chars": args.clip,
        "missing": missing, **caller.usage}
    (output / f"prompt_sentiment_{method}.txt").write_text(system, encoding="utf-8")
    print(f"{method}: panggilan baru {caller.usage['calls']}, dari cache {caller.usage['cached']}, tanpa label {missing}")
    return result


def run(args):
    corpus, lineage = load_corpus(args.input, args.validation, args.llm_run, args.variant)
    gold, gold_path = load_gold("sentiment", args.gold, required=False)
    if gold is not None:
        unknown = set(gold["comment_id"]) - set(corpus["comment_id"])
        if unknown:
            raise ValueError(f"{len(unknown)} comment_id gold tidak ada di dataset_tk3 (gold dari dataset lain?).")
    llm_methods = [m for m in args.methods if m in LLM_METHODS]
    if llm_methods and args.llm_subset == "gold" and gold is None:
        raise ValueError("--llm-subset gold butuh gold_merged.xlsx berisi sentiment_final.")
    llm_corpus = (corpus.loc[corpus["comment_id"].isin(set(gold["comment_id"]))]
                  if llm_methods and args.llm_subset == "gold" else corpus)
    if args.dry_run:
        for method in llm_methods:
            run_llm(method, llm_corpus, gold, args, None, {"methods": {}})
        return
    output = versioned_output(args.output)
    if args.reuse_cache:
        for file in sorted(Path(args.reuse_cache).glob("calls_sentiment_*.jsonl")):
            shutil.copy2(file, output / file.name)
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
        dev = gold.loc[gold["split"].eq("dev")] if gold is not None else None
        calibration = None
        if args.calibrate and (dev is None or dev.empty):
            print("Kalibrasi RoBERTa dilewati: belum ada gold split dev.")
        elif args.calibrate:
            position = dict(zip(predictions["comment_id"], range(len(predictions))))
            offsets, dev_f1 = tune_offsets(probs[[position[c] for c in dev["comment_id"]]], dev["gold"],
                                           SENTIMENT_LABELS)
            predictions["roberta_cal_label"] = apply_offsets(probs, offsets, SENTIMENT_LABELS)
            calibration = {"offsets": offsets, "dev_macro_f1": dev_f1, "dev_n": len(dev)}
            print(f"Kalibrasi RoBERTa pada dev (n={len(dev)}): offsets {offsets}, macro-F1 dev {dev_f1}")
        summary["methods"]["roberta"] = {"model": "mock" if args.mock else args.roberta_model, "device": device,
                                         "max_length": args.max_length,
                                         "comments_split_into_chunks": int((chunks > 1).sum()),
                                         "calibration": calibration}
        methods.append("roberta_label")
        if calibration:
            methods.append("roberta_cal_label")
            summary["methods"]["roberta_cal"] = {"based_on": "roberta", **calibration}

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

    for method in llm_methods:
        result = run_llm(method, llm_corpus, gold, args, output, summary)
        predictions = predictions.merge(result, on="comment_id", how="left", validate="one_to_one")
        methods.append(f"{method}_label")

    for method in methods:
        summary["methods"][method.removesuffix("_label")]["distribution_all"] = (
            predictions[method].value_counts().reindex(SENTIMENT_LABELS, fill_value=0).to_dict())

    split = args.eval_split
    if gold is not None and gold["split"].eq(split).any():
        example_ids = set(summary["methods"].get("llm_fewshot", {}).get("fewshot_example_ids", []))
        evaluated = gold
        if split == "dev" and example_ids:
            evaluated = gold.loc[~gold["comment_id"].isin(example_ids)]
            summary["dev_excluded_fewshot_examples"] = len(example_ids)
        elif example_ids:
            assert not example_ids & set(gold.loc[gold["split"].eq("test"), "comment_id"]), "contoh few-shot dari test"
        report, table = evaluate_methods(predictions, evaluated, methods, SENTIMENT_LABELS, split=split)
        table.to_csv(output / f"metrics_{split}.csv", index=False)
        summary[f"evaluation_{split}"] = report
        if split == "dev" and "vader_label" in methods:
            summary["note_dev"] = "Threshold VADER dipilih di dev, jadi skor dev VADER cenderung optimistis."
        errors = evaluated.loc[evaluated["split"].eq(split)].merge(
            predictions[["comment_id", *methods]], on="comment_id").merge(
            corpus[["comment_id", "comment_type", "text_input", "parent_input"]], on="comment_id")
        errors = errors.loc[errors[methods].ne(errors["gold"], axis=0).any(axis=1)]
        errors.to_csv(output / f"errors_{split}.csv", index=False, encoding="utf-8-sig")
        print(f"Evaluasi split {split}:")
        print(table.to_string(index=False))
        if len(methods) > 1:
            agreement = float((predictions[methods[0]] == predictions[methods[1]]).mean())
            summary["agreement_between_methods_all"] = round(agreement, 4)
    if len(methods) > 1:
        pd.crosstab(predictions[methods[0]], predictions[methods[1]]).to_csv(output / "crosstab_methods.csv")

    predictions.to_parquet(output / "sentiment_predictions.parquet", index=False)
    predictions.to_csv(output / "sentiment_predictions.csv", index=False, encoding="utf-8-sig")
    write_json(output / "run_summary.json", summary)
    partial = " (llm gold)" if llm_methods and args.llm_subset == "gold" else " (all)"
    (output / "SUCCESS").write_text(f"Sentiment run completed{partial}.\n", encoding="utf-8")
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
    parser.add_argument("--methods", nargs="+", choices=["roberta", "vader"] + LLM_METHODS,
                        default=["roberta", "vader"], help="llm_* berbayar (OpenAI API), tidak ikut bawaan.")
    parser.add_argument("--llm-subset", choices=["all", "gold"], default="all",
                        help="Metode LLM untuk semua komentar atau hanya komentar gold (hemat, untuk membandingkan).")
    parser.add_argument("--model", default="gpt-5.6-luna")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high"])
    parser.add_argument("--llm-batch-size", dest="batch_size_llm", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--clip", type=int, default=2000, help="Batas karakter komentar yang dikirim ke LLM.")
    parser.add_argument("--fewshot-per-class", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reuse-cache", type=Path, help="Salin calls_sentiment_*.jsonl dari run sentimen lain.")
    parser.add_argument("--dry-run", action="store_true", help="Perkiraan panggilan/token LLM tanpa API.")
    parser.add_argument("--roberta-model", default=ROBERTA_MODEL)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--calibrate", action="store_true",
                        help="Tambah roberta_cal_label: pergeseran per kelas dipilih pada split dev (gratis).")
    parser.add_argument("--eval-split", choices=["dev", "test"], default="test",
                        help="dev untuk iterasi/perbaikan metode; test hanya untuk evaluasi akhir.")
    parser.add_argument("--mock", action="store_true", help="RoBERTa palsu, hanya untuk menguji alur.")
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ImportError, KeyError, ValueError) as error:
        parser.exit(1, f"Skrip 12 gagal: {error}\n")


if __name__ == "__main__":
    main()
