r'''
Stance detection untuk RQ2: sikap komentar terhadap narasi "AI sedang/akan menggantikan pekerjaan manusia".
Label: menerima | menolak | tidak_ada (definisi lengkap di panduan_label.md dari skrip 11).

Metode:
    llm_zeroshot  LLM (OpenAI API, sama seperti skrip 09) dengan definisi label saja.
    llm_fewshot   LLM dengan definisi + contoh berlabel dari split DEV gold (bawaan 2 per kelas).
                  Contoh tidak pernah berasal dari split TEST, jadi evaluasi tidak bocor.
    nli           Zero-shot NLI (facebook/bart-large-mnli), baseline non-generatif tanpa training:
                  premis = komentar, hipotesis = target stance.
                  entailment -> menerima, contradiction -> menolak, neutral -> tidak_ada (argmax).
LLM melihat komentar induk sebagai konteks untuk balasan; NLI hanya melihat komentar itu sendiri.

Cara run (Windows PowerShell, dari folder SourceCode-TKAnmedsos). Isi OPENAI_API_KEY=... di .env.
Alur yang disarankan (hemat biaya):
    1. Bandingkan metode pada komentar gold saja (200 komentar):
         python .\scripts\13_stance.py --subset gold
    2. Pilih metode terbaik menurut metrics_test.csv, lalu jalankan pada semua komentar:
         python .\scripts\13_stance.py --methods llm_fewshot nli
       (nli gratis, jadi boleh selalu ikut sebagai pembanding)
    Uji alur tanpa API/model: --mock. Perkiraan biaya tanpa memanggil API: --dry-run.

Pilihan:
    --methods llm_zeroshot llm_fewshot nli   metode (bawaan ketiganya)
    --subset all|gold                        semua komentar (bawaan) atau hanya komentar gold
    --gold FILE/FOLDER                       gold_merged.xlsx (bawaan: gold_tk3_* terbaru); wajib untuk llm_fewshot
    --fewshot-per-class 2                    jumlah contoh per label untuk few-shot
    --model gpt-5.6-luna                     model LLM (bawaan sama dengan tahap assign skrip 09)
    --batch-size 10 --workers 4              komentar per panggilan API, panggilan paralel
    --reuse-cache FOLDER                     salin calls_*.jsonl dari run stance lain (jawaban sama tidak dibayar lagi)
Hasil ke folder baru data/processed/stance_tk3_<waktu UTC>. Setiap jawaban API disimpan di
calls_<metode>.jsonl dengan kunci hash (model, prompt, input), jadi bisa direproduksi.
'''
import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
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
    PROCESSED, SEED, STANCE_LABELS, STANCE_TARGET, evaluate_methods, load_corpus, load_gold,
    versioned_output, write_json)

# klien OpenAI dan cache jawaban dipakai ulang dari skrip 09 agar perilaku API identik
_spec = importlib.util.spec_from_file_location("llm_topics", Path(__file__).resolve().parent / "09_llm_topics.py")
llm_topics = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(llm_topics)

LLM_METHODS = ["llm_zeroshot", "llm_fewshot"]
CODES = {"accept": "menerima", "reject": "menolak", "none": "tidak_ada"}
LABEL_TO_CODE = {v: k for k, v in CODES.items()}
NLI_MODEL = "facebook/bart-large-mnli"
NLI_HYPOTHESIS = "AI is replacing or will replace human jobs."

SYSTEM = """\
You annotate YouTube comments for a study of how audiences respond to the narrative that AI is replacing human \
jobs. For each comment, label the commenter's STANCE toward this target: "{target}".

- accept: the comment treats AI replacing jobs, workers or tasks as happening or likely, whatever the emotion \
(fear, anger, resignation, excitement). This includes reasoning from that premise without disputing it (for \
example "who will buy products if AI takes all the jobs?"), calls for UBI or retraining because jobs will \
disappear, partial replacement ("juniors will be replaced, seniors won't"), and personal experience of being \
replaced.
- reject: the comment denies, doubts or downplays the narrative: AI is not capable enough, it is hype or \
overpromise, layoffs blamed on AI really have other causes, AI only assists rather than replaces, or new jobs \
will offset the losses. Using a "who will buy the products" argument to conclude replacement will NOT happen \
is reject.
- none: no position on the target: questions, jokes without a position, remarks about the host or video, \
other aspects of AI, or a genuinely balanced comment with no lean.

Judge the stance, not the emotion: a fearful comment can be accept, a cheerful one can be reject. Read sarcasm \
by its intended meaning. When a comment mixes positions, choose the dominant one. A reply may show the comment \
it replies to as PARENT: use it only as context and label the REPLY itself; a bare agreement such as "Exactly" \
takes the parent's stance. Confidence is low, medium, or high.
{examples}
Always answer by calling the record_stances tool, with one entry per comment id."""

TOOL = {
    "name": "record_stances",
    "description": "Record the stance of every comment.",
    "input_schema": {"type": "object", "properties": {"stances": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "string"}, "stance": {"type": "string", "enum": list(CODES)},
                       "confidence": {"type": "string", "enum": ["low", "medium", "high"]}},
        "required": ["id", "stance", "confidence"]}}},
        "required": ["stances"]},
}


class MockClient:
    """Pengganti tanpa API: kata kunci sederhana, hanya untuk menguji alur kode."""
    REJECT = ["hype", "bubble", "can't", "cannot", "never", "scam", "overpromis", "not going to"]
    ACCEPT = ["replace", "lose", "lost", "jobs", "unemploy", "laid off", "ubi"]

    def call(self, model, system, user, tool, max_tokens):
        rows = []
        for line in user.splitlines():
            if not line.startswith("["):
                continue
            key, text = line.split("]", 1)
            text = text.lower().split("reply:")[-1]
            stance = ("reject" if any(w in text for w in self.REJECT)
                      else "accept" if any(w in text for w in self.ACCEPT) else "none")
            rows.append({"id": key.lstrip("["), "stance": stance, "confidence": "low"})
        return {"stances": rows}, {"input_tokens": len(system + user) // 4, "output_tokens": 15 * len(rows)}


def clip(text, limit):
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + " ..."


def render(keys, rows, args):
    lines = []
    for key, row in zip(keys, rows.itertuples()):
        if row.parent_input:
            lines.append(f"[{key}] PARENT: {clip(row.parent_input, 400)} || REPLY: {clip(row.text_input, args.clip)}")
        else:
            lines.append(f"[{key}] {clip(row.text_input, args.clip)}")
    return "Comments:\n" + "\n".join(lines)


def fewshot_examples(corpus, gold, args):
    """Contoh few-shot dari split DEV: per label, diambil acak dengan seed tetap."""
    if gold is None:
        raise ValueError("llm_fewshot butuh gold_merged.xlsx berisi stance_final (jalankan skrip 11 merge).")
    dev = gold.loc[gold["split"].eq("dev")].merge(corpus, on="comment_id")
    picked = []
    for label in STANCE_LABELS:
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
    examples, example_ids = ("", [])
    if method == "llm_fewshot":
        examples, example_ids = fewshot_examples(corpus, gold, args)
    system = SYSTEM.format(target=STANCE_TARGET, examples=examples)
    table = corpus.sort_values("comment_id").reset_index(drop=True)
    batches = [table.iloc[i:i + args.batch_size] for i in range(0, len(table), args.batch_size)]
    if args.dry_run:
        chars = sum(len(system) + len(render([f"c{n + 1}" for n in range(len(b))], b, args)) for b in batches)
        print(f"[dry-run {method}] panggilan: {len(batches)}; perkiraan token input: {chars // 4:,} "
              "(kasar, 4 karakter per token). Tidak ada panggilan API yang dibuat.")
        return None
    client = MockClient() if args.mock else llm_topics.RealClient(args.temperature, args.reasoning_effort)
    caller = llm_topics.CachedCaller(client, output / f"calls_{method}.jsonl", args.workers)

    def run_batch(batch):
        wanted = {f"c{n + 1}": cid for n, cid in enumerate(batch["comment_id"])}
        got, attempts = {}, 0
        while attempts < 3:
            pending = [k for k in wanted if k not in got]
            if not pending:
                break
            sub = batch.iloc[[int(k[1:]) - 1 for k in pending]]
            result = caller.call(args.model, system, render(pending, sub, args), TOOL, 2048)
            for item in result.get("stances", []):
                if item.get("id") in pending and item.get("stance") in CODES:
                    got.setdefault(item["id"], item)
            attempts += 1
        return [{"comment_id": cid, f"{method}_label": CODES[got[k]["stance"]] if k in got else None,
                 f"{method}_confidence": got.get(k, {}).get("confidence")} for k, cid in wanted.items()]

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for rows in pool.map(run_batch, batches) for row in rows]
    result = pd.DataFrame(rows)
    missing = int(result[f"{method}_label"].isna().sum())
    summary["methods"][method] = {
        "model": "mock" if args.mock else args.model, "temperature": args.temperature,
        "prompt_sha256": hashlib.sha256(system.encode("utf-8")).hexdigest(),
        "fewshot_example_ids": example_ids, "batch_size": args.batch_size, "clip_chars": args.clip,
        "missing": missing, **caller.usage}
    (output / f"prompt_{method}.txt").write_text(system, encoding="utf-8")
    print(f"{method}: panggilan baru {caller.usage['calls']}, dari cache {caller.usage['cached']}, tanpa label {missing}")
    return result


def run_nli(corpus, args, summary):
    texts = corpus["text_input"].tolist()
    if args.mock:
        probs = []
        for text in texts:
            raw = np.frombuffer(hashlib.sha256(text.encode("utf-8")).digest()[:3], dtype=np.uint8).astype(float) + 1
            probs.append(raw / raw.sum())
        probs, device = np.vstack(probs), "mock"
    else:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.nli_model, cache_dir=str(MODEL_DIR))
        model = AutoModelForSequenceClassification.from_pretrained(args.nli_model, cache_dir=str(MODEL_DIR))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device).eval()
        label2id = {name.lower(): i for name, i in model.config.label2id.items()}
        order = [label2id["entailment"], label2id["contradiction"], label2id["neutral"]]  # = STANCE_LABELS
        max_length = min(args.nli_max_length, getattr(tokenizer, "model_max_length", None) or args.nli_max_length)
        index = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        probs = np.zeros((len(texts), 3))
        with torch.no_grad():
            for start in range(0, len(index), args.nli_batch_size):
                chunk = index[start:start + args.nli_batch_size]
                encoded = tokenizer([texts[i] for i in chunk], [args.nli_hypothesis] * len(chunk),
                                    truncation="only_first", max_length=max_length, padding=True,
                                    return_tensors="pt").to(device)
                probs[chunk] = torch.softmax(model(**encoded).logits, dim=-1).cpu().numpy()[:, order]
                if start // args.nli_batch_size % 25 == 0:
                    print(f"  NLI {min(start + args.nli_batch_size, len(index)):,}/{len(index):,}")
    result = corpus[["comment_id"]].copy()
    for column, label in enumerate(STANCE_LABELS):
        result[f"nli_p_{label}"] = probs[:, column].round(4)
    result["nli_label"] = np.array(STANCE_LABELS)[probs.argmax(axis=1)]
    summary["methods"]["nli"] = {"model": "mock" if args.mock else args.nli_model, "device": device,
                                 "hypothesis": args.nli_hypothesis, "max_length": args.nli_max_length,
                                 "mapping": "entailment->menerima, contradiction->menolak, neutral->tidak_ada"}
    return result


def run(args):
    corpus, lineage = load_corpus(args.input, args.validation, args.llm_run, args.variant)
    gold, gold_path = load_gold("stance", args.gold, required=args.subset == "gold" or "llm_fewshot" in args.methods)
    if gold is not None and set(gold["comment_id"]) - set(corpus["comment_id"]):
        raise ValueError("Sebagian comment_id gold tidak ada di dataset_tk3 (gold dari dataset lain?).")
    if args.subset == "gold":
        corpus = corpus.loc[corpus["comment_id"].isin(set(gold["comment_id"]))].reset_index(drop=True)
    output = None
    if not args.dry_run:
        output = versioned_output(args.output)
        if args.reuse_cache:
            for file in sorted(Path(args.reuse_cache).glob("calls_*.jsonl")):
                shutil.copy2(file, output / file.name)
        print(f"Folder hasil: {output}")
    print(f"Komentar: {len(corpus):,} ({args.subset}); gold: {gold_path if gold is not None else 'belum ada'}")

    summary = {"arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               "lineage": lineage, "gold": str(gold_path) if gold is not None else None,
               "target": STANCE_TARGET, "methods": {}}
    predictions = corpus[["comment_id", "video_id", "channel_title", "comment_type",
                          "llm_topic", "llm_topic_name", "llm_is_job_shift"]].copy()
    methods = []
    for method in args.methods:
        if method in LLM_METHODS:
            result = run_llm(method, corpus, gold, args, output, summary)
        elif args.dry_run:
            continue
        else:
            result = run_nli(corpus, args, summary)
        if result is not None:
            predictions = predictions.merge(result, on="comment_id", validate="one_to_one")
            methods.append(f"{method}_label")
    if args.dry_run:
        return

    for method in methods:
        summary["methods"][method.removesuffix("_label")]["distribution"] = (
            predictions[method].value_counts().reindex(STANCE_LABELS, fill_value=0).to_dict())
    if gold is not None and gold["split"].eq("test").any():
        test = gold.loc[gold["split"].eq("test")]
        if "llm_fewshot" in args.methods:
            leaked = set(summary["methods"]["llm_fewshot"]["fewshot_example_ids"]) & set(test["comment_id"])
            assert not leaked, "contoh few-shot berasal dari split test"
        report, table = evaluate_methods(predictions, gold, methods, STANCE_LABELS, split="test")
        table.to_csv(output / "metrics_test.csv", index=False)
        summary["evaluation_test"] = report
        errors = test.merge(predictions[["comment_id", *methods]], on="comment_id").merge(
            corpus[["comment_id", "comment_type", "text_input", "parent_input"]], on="comment_id")
        errors.loc[errors[methods].ne(errors["gold"], axis=0).any(axis=1)].to_csv(
            output / "errors_test.csv", index=False, encoding="utf-8-sig")
        print(table.to_string(index=False))
    if len(methods) > 1:
        summary["pairwise_agreement"] = {
            f"{a}|{b}": round(float((predictions[a] == predictions[b]).mean()), 4)
            for i, a in enumerate(methods) for b in methods[i + 1:]}

    predictions.to_parquet(output / "stance_predictions.parquet", index=False)
    predictions.to_csv(output / "stance_predictions.csv", index=False, encoding="utf-8-sig")
    write_json(output / "run_summary.json", summary)
    (output / "SUCCESS").write_text(f"Stance run completed ({args.subset}).\n", encoding="utf-8")
    for method in methods:
        print(f"{method}: {summary['methods'][method.removesuffix('_label')]['distribution']}")
    print(f"Selesai: {len(predictions):,} komentar. Hasil: {output}")


def main():
    parser = argparse.ArgumentParser(description="Stance terhadap narasi penggantian pekerjaan oleh AI (RQ2).")
    parser.add_argument("--input", type=Path, help="Folder keluaran skrip 06. Bawaan: run terbaru yang selesai.")
    parser.add_argument("--validation", type=Path, help="Laporan skrip 07 (bawaan <input>/hasil_validasi_tk3.json).")
    parser.add_argument("--llm-run", type=Path, help="Run skrip 09. Bawaan: llm_tk3_* terbaru dengan assignments.")
    parser.add_argument("--variant", default="definitions", help="Varian assignments topik skrip 09.")
    parser.add_argument("--gold", type=Path, help="gold_merged.xlsx atau foldernya. Bawaan: gold_tk3_* terbaru.")
    parser.add_argument("--output", type=Path, default=PROCESSED / "stance_tk3")
    parser.add_argument("--methods", nargs="+", choices=LLM_METHODS + ["nli"], default=LLM_METHODS + ["nli"])
    parser.add_argument("--subset", choices=["all", "gold"], default="all")
    parser.add_argument("--model", default="gpt-5.6-luna")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high"])
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--clip", type=int, default=2000, help="Batas karakter komentar yang dikirim ke LLM.")
    parser.add_argument("--fewshot-per-class", type=int, default=2)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--reuse-cache", type=Path)
    parser.add_argument("--nli-model", default=NLI_MODEL)
    parser.add_argument("--nli-hypothesis", default=NLI_HYPOTHESIS)
    parser.add_argument("--nli-max-length", type=int, default=1024)
    parser.add_argument("--nli-batch-size", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true", help="Perkiraan jumlah panggilan/token LLM tanpa API.")
    parser.add_argument("--mock", action="store_true", help="LLM dan NLI palsu, hanya untuk menguji alur.")
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ImportError, KeyError, ValueError) as error:
        parser.exit(1, f"Skrip 13 gagal: {error}\n")


if __name__ == "__main__":
    main()
