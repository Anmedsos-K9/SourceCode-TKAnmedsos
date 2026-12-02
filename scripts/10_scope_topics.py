r'''
Penilaian cakupan (scope) topik secara otomatis untuk hasil BERTopic (skrip 08) dan LLM (skrip 09).
Dijalankan SETELAH 08 dan 09. Skrip ini tidak mengubah topik dan tidak menggabungkan kedua metode:
hasil 08 dan 09 tetap terpisah, skrip ini hanya memberi label in/out scope dan membandingkannya.

Cara kerja:
    1. Setiap komentar di-embed dengan model yang sama dengan skrip 08 (embeddings.npy dipakai ulang jika ada).
    2. Kalimat anchor di scripts/scope_anchors.json di-embed dengan model yang sama.
       Famili in-scope = enam frame pergeseran pekerjaan; famili off-scope = tema yang dikecualikan.
    3. margin = (kemiripan tertinggi ke anchor in-scope) - (kemiripan tertinggi ke anchor off-scope).
       Komentar in scope jika margin > 0; ambang 0 berasal dari definisi, bukan dari bentuk distribusi.
    4. Topik in scope jika porsi komentarnya dengan margin > 0 minimal --topic-share (bawaan 0.5).
       Label dihitung ulang pada margin -0.05, 0, +0.05 (tabel sensitivitas); topik yang berubah = borderline.
    5. Audit bias: frame anchor mana yang paling cocok untuk komentar in scope, dan porsi in scope per kolom
       frame_* dari skrip 05 (pembanding regex, bukan sumber anchor).
    6. Perbandingan BERTopic vs LLM (NMI, ARI) pada semua komentar dan pada komentar in scope saja.

Cara run (Windows PowerShell, dari folder SourceCode-TKAnmedsos):
    python .\scripts\10_scope_topics.py
    Bawaan: run bertopic_tk3_* terbaru (skrip 08) dan run llm_tk3_* terbaru yang punya
    assignments_definitions.parquet (skrip 09). Hasil ke folder baru data/processed/scope_tk3_<waktu UTC>.
    --bertopic FOLDER / --llm-run FOLDER   pakai run tertentu (mis. run lama bertopic_run1_tk3)
    --llm-assignments FILE                 pakai file assignments tertentu
    --variant fewshot                      pakai assignments_<varian>.parquet
    --no-llm                               hanya BERTopic yang dinilai

Validasi opsional (sekali saja, tidak wajib untuk menjalankan alur):
    --audit-sample 100              tulis audit_sample.csv berisi 100 komentar acak tanpa skor; isi kolom human_in_scope (1/0)
    --audit-labels path\audit.csv   hitung precision, recall, F1, kappa skor otomatis terhadap label manual

Analisis sensitivitas opsional: in_scope_comment_ids.csv dapat diberikan ke skrip 08 dan 09 lewat --keep-ids
untuk menjalankan ulang kedua metode hanya pada komentar in scope (gunakan folder --output baru).
'''
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from topic_text import PROCESSED, latest_run, versioned_output  # noqa: E402  (scripts/topic_text.py)

ROOT = Path(__file__).resolve().parents[1]
LIB_DIR = ROOT / "pylibs"
MODEL_DIR = ROOT / "models"
if LIB_DIR.is_dir():
    sys.path.append(str(LIB_DIR))
DEFAULT_ANCHORS = Path(__file__).resolve().parent / "scope_anchors.json"
SEED = 42
FRAME_COLUMNS = [
    "frame_replacement", "frame_use_at_work", "frame_skills",
    "frame_capability", "frame_augmentation", "frame_transformation",
]
# bukan topik: outlier BERTopic, serta OTHER (kategori luar-cakupan milik LLM sendiri) dan UNASSIGNED
NON_TOPICS = {"bertopic": {-1}, "llm": {"UNASSIGNED", "OTHER"}}


# ------------------------------------------------------------------ anchors
def load_anchors(path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    families = []
    for side in ("in_scope", "off_scope"):
        groups = raw.get(side) or {}
        if not groups:
            raise ValueError(f"{path.name}: bagian {side} kosong")
        for name, sentences in groups.items():
            if not sentences:
                raise ValueError(f"{path.name}: famili {name} kosong")
            families.append({"side": side, "family": name, "sentences": list(sentences)})
    sizes = {len(f["sentences"]) for f in families}
    counts = {side: sum(f["side"] == side for f in families) for side in ("in_scope", "off_scope")}
    if len(sizes) != 1 or counts["in_scope"] != counts["off_scope"]:
        print(f"Peringatan: anchor tidak seimbang (kalimat per famili {sorted(sizes)}, famili {counts}). "
              "Skor maksimum bisa condong ke sisi dengan anchor lebih banyak.")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return families, digest


# --------------------------------------------------------------- embeddings
def embed(docs, anchors, args, bertopic_dir, run_args):
    """Embedding komentar dan anchor dengan model dan pengaturan yang sama seperti skrip 08."""
    if args.embedder == "tfidf":  # hanya untuk uji alur tanpa internet; hasil TIDAK bermakna
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize
        vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit(docs + anchors)
        return normalize(vectorizer.transform(docs)).toarray(), normalize(vectorizer.transform(anchors)).toarray(), "tfidf"

    from sentence_transformers import SentenceTransformer
    model_name = args.st_model or run_args.get("st_model") or "all-mpnet-base-v2"
    max_len = args.max_seq_length or run_args.get("max_seq_length") or 256
    model = SentenceTransformer(model_name, cache_folder=str(MODEL_DIR))
    model.max_seq_length = min(int(max_len), model.max_seq_length)

    cache = bertopic_dir / "embeddings.npy"
    doc_vectors = None
    if run_args.get("embedder", "st") == "st" and run_args.get("st_model", model_name) == model_name and cache.is_file():
        stored = np.load(cache)
        if stored.shape[0] == len(docs):
            doc_vectors = stored
            print(f"Embedding komentar dipakai ulang dari {cache}")
        else:
            print(f"embeddings.npy berisi {stored.shape[0]} baris, dokumen {len(docs)}; embedding dihitung ulang.")
    if doc_vectors is None:
        doc_vectors = np.asarray(model.encode(docs, batch_size=args.batch_size, show_progress_bar=True,
                                              normalize_embeddings=True))
        np.save(args.output / "embeddings.npy", doc_vectors)
    anchor_vectors = np.asarray(model.encode(anchors, batch_size=args.batch_size, normalize_embeddings=True))
    return doc_vectors, anchor_vectors, model_name


# ------------------------------------------------------------------ scoring
def score_comments(doc_vectors, anchor_vectors, families):
    sims = doc_vectors @ anchor_vectors.T
    family_scores, start = {}, 0
    for family in families:
        end = start + len(family["sentences"])
        family_scores[(family["side"], family["family"])] = sims[:, start:end].max(axis=1)
        start = end
    table = pd.DataFrame({f"sim_{side}__{name}": values for (side, name), values in family_scores.items()})
    in_cols = [c for c in table if c.startswith("sim_in_scope__")]
    off_cols = [c for c in table if c.startswith("sim_off_scope__")]
    table["in_score"] = table[in_cols].max(axis=1)
    table["off_score"] = table[off_cols].max(axis=1)
    table["margin"] = table["in_score"] - table["off_score"]
    table["best_in_family"] = table[in_cols].idxmax(axis=1).str.replace("sim_in_scope__", "", regex=False)
    table["best_off_family"] = table[off_cols].idxmax(axis=1).str.replace("sim_off_scope__", "", regex=False)
    return table


def topic_scope(frame, topic_col, margins, topic_share, non_topics, names=None):
    rows = []
    for topic, members in frame.groupby(topic_col):
        row = {"topic": topic, "size": len(members), "share_of_corpus": round(len(members) / len(frame), 4)}
        if names is not None:
            row["topic_name"] = names.get(topic, str(topic))
        row["median_margin"] = round(float(members["margin"].median()), 4)
        labels = []
        for m in margins:
            share = float((members["margin"] > m).mean())
            row[f"share_in_scope_m{m:+.2f}"] = round(share, 3)
            labels.append(share >= topic_share)
        row["top_in_family"] = members["best_in_family"].value_counts().idxmax()
        row["top_off_family"] = members["best_off_family"].value_counts().idxmax()
        if topic in non_topics:
            row["scope_label"] = "not_a_topic"
            row["stable_across_margins"] = True
        else:
            main = labels[margins.index(0.0)] if 0.0 in margins else labels[len(labels) // 2]
            row["scope_label"] = "in_scope" if main else "out_of_scope"
            row["stable_across_margins"] = len(set(labels)) == 1
        rows.append(row)
    table = pd.DataFrame(rows)
    table["scope_label"] = np.where(
        (table["scope_label"] != "not_a_topic") & ~table["stable_across_margins"],
        table["scope_label"] + "_borderline", table["scope_label"])
    return table.sort_values("size", ascending=False).reset_index(drop=True)


def frame_audit(scored):
    """Audit bias: apakah anchor membuat satu frame mendominasi dan frame lain terbuang."""
    in_scope = scored[scored["margin"] > 0]
    best = in_scope["best_in_family"].value_counts(normalize=True).rename("share_of_in_scope_comments")
    rows = []
    for column in FRAME_COLUMNS:
        if column not in scored:
            continue
        tagged = scored[scored[column].astype(bool)]
        rows.append({"regex_frame": column, "comments_tagged": len(tagged),
                     "share_in_scope": round(float((tagged["margin"] > 0).mean()), 3) if len(tagged) else None})
    regex = pd.DataFrame(rows)
    return best.round(3).rename_axis("anchor_family").reset_index(), regex


def agreement(frame, mask=None):
    from sklearn.metrics import adjusted_rand_score, cohen_kappa_score, normalized_mutual_info_score
    data = frame if mask is None else frame[mask]
    usable = data[data["bertopic_topic"].ne(-1) & data["llm_topic"].ne("UNASSIGNED")]
    result = {"comments": int(len(usable))}
    if len(usable) > 1:
        result["nmi"] = round(float(normalized_mutual_info_score(usable["llm_topic"], usable["bertopic_topic"].astype(str))), 4)
        result["ari"] = round(float(adjusted_rand_score(usable["llm_topic"], usable["bertopic_topic"].astype(str))), 4)
        a, b = usable["bertopic_topic_in_scope"], usable["llm_topic_in_scope"]
        result["scope_label_agreement"] = round(float((a == b).mean()), 4)
        result["scope_label_kappa"] = round(float(cohen_kappa_score(a, b)), 4) if a.nunique() > 1 or b.nunique() > 1 else None
    return result


# -------------------------------------------------------------------- audit
def write_audit_sample(scored, n, output):
    rng = random.Random(SEED)
    picks = rng.sample(range(len(scored)), min(n, len(scored)))
    sample = scored.iloc[picks][["comment_id", "text_model", "parent_text_model"]].copy()
    sample["human_in_scope"] = ""
    sample["notes"] = ""
    path = output / "audit_sample.csv"
    sample.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"Sampel audit ({len(sample)} komentar, tanpa skor) ditulis ke {path}. Isi human_in_scope dengan 1 atau 0.")


def evaluate_audit(scored, path):
    from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support
    labels = pd.read_csv(path, dtype={"comment_id": str})
    mapping = {"1": 1, "0": 0, "yes": 1, "no": 0, "y": 1, "n": 0, "true": 1, "false": 0, "in": 1, "out": 0}
    labels["human"] = labels["human_in_scope"].astype(str).str.strip().str.lower().map(mapping)
    labels = labels.dropna(subset=["human"]).merge(scored[["comment_id", "margin"]], on="comment_id")
    if labels.empty:
        raise ValueError(f"Tidak ada label human_in_scope yang terisi di {path}")
    truth, pred = labels["human"].astype(int), (labels["margin"] > 0).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(truth, pred, average="binary", zero_division=0)
    return {"labelled_comments": int(len(labels)), "precision": round(float(precision), 3),
            "recall": round(float(recall), 3), "f1": round(float(f1), 3),
            "accuracy": round(float((truth == pred).mean()), 3),
            "kappa": round(float(cohen_kappa_score(truth, pred)), 3)}


# ---------------------------------------------------------------------- run
def run(args):
    families, anchor_digest = load_anchors(args.anchors)
    args.bertopic = latest_run(args.bertopic, "SUCCESS")
    if args.no_llm:
        args.llm_assignments = None
    elif not args.llm_assignments:
        llm_run = latest_run(args.llm_run, f"assignments_{args.variant}.parquet")
        args.llm_assignments = llm_run / f"assignments_{args.variant}.parquet"
    print(f"BERTopic: {args.bertopic}\nLLM: {args.llm_assignments}")
    args.output = versioned_output(args.output)
    print(f"Folder hasil: {args.output}")
    docs_table = pd.read_parquet(args.bertopic / "doc_topics.parquet")
    run_summary = json.loads((args.bertopic / "run_summary.json").read_text(encoding="utf-8"))
    run_args = run_summary.get("arguments", {})
    docs = docs_table["text_model"].tolist()
    anchors = [s for f in families for s in f["sentences"]]
    doc_vectors, anchor_vectors, model_name = embed(docs, anchors, args, args.bertopic, run_args)

    scores = score_comments(doc_vectors, anchor_vectors, families)
    scored = pd.concat([docs_table.reset_index(drop=True), scores], axis=1)
    scored["comment_in_scope"] = scored["margin"] > 0

    # BERTopic
    keywords = {}
    codebook_path = args.bertopic / "topic_codebook.csv"
    if codebook_path.is_file():
        keywords = pd.read_csv(codebook_path).set_index("topic")["keywords"].to_dict()
    bert_scope = topic_scope(scored, "topic", args.margins, args.topic_share, NON_TOPICS["bertopic"])
    bert_scope.insert(2, "keywords", bert_scope["topic"].map(keywords))
    bert_scope.to_csv(args.output / "topic_scope_bertopic.csv", index=False, encoding="utf-8-sig")
    bert_in = set(bert_scope.loc[bert_scope["scope_label"].str.startswith("in_scope"), "topic"])
    scored["bertopic_topic_in_scope"] = scored["topic"].isin(bert_in)

    summary = {
        "output_folder": str(args.output),
        "bertopic_run": str(args.bertopic),
        "llm_assignments": str(args.llm_assignments) if args.llm_assignments else None,
        "embedding_model": model_name,
        "anchors_file": str(args.anchors), "anchors_sha256": anchor_digest,
        "anchor_families": {side: [f["family"] for f in families if f["side"] == side] for side in ("in_scope", "off_scope")},
        "rule": {"comment_in_scope": "margin > 0", "topic_in_scope": f"share(margin > 0) >= {args.topic_share}",
                 "sensitivity_margins": args.margins},
        "comments": int(len(scored)),
        "share_comments_in_scope": round(float(scored["comment_in_scope"].mean()), 4),
        "bertopic": {
            "topics": int((bert_scope["scope_label"] != "not_a_topic").sum()),
            "topics_in_scope": int(bert_scope["scope_label"].str.startswith("in_scope").sum()),
            "topics_borderline": int(bert_scope["scope_label"].str.endswith("_borderline").sum()),
            "share_comments_in_in_scope_topics": round(float(scored["bertopic_topic_in_scope"].mean()), 4),
        },
    }

    # LLM
    if args.llm_assignments:
        llm = pd.read_parquet(args.llm_assignments)[["comment_id", "llm_topic", "llm_topic_name"]]
        merged = scored.merge(llm, on="comment_id", how="inner")
        if len(merged) < len(scored):
            print(f"Catatan: {len(scored) - len(merged)} komentar tidak punya hasil LLM (mis. assign pakai --sample).")
        names = dict(zip(merged["llm_topic"], merged["llm_topic_name"]))
        llm_scope = topic_scope(merged, "llm_topic", args.margins, args.topic_share, NON_TOPICS["llm"], names)
        llm_scope.to_csv(args.output / "topic_scope_llm.csv", index=False, encoding="utf-8-sig")
        llm_in = set(llm_scope.loc[llm_scope["scope_label"].str.startswith("in_scope"), "topic"])
        merged["llm_topic_in_scope"] = merged["llm_topic"].isin(llm_in)
        merged = merged.rename(columns={"topic": "bertopic_topic"})
        summary["llm"] = {
            "comments": int(len(merged)),
            "topics": int((llm_scope["scope_label"] != "not_a_topic").sum()),
            "topics_in_scope": int(llm_scope["scope_label"].str.startswith("in_scope").sum()),
            "topics_borderline": int(llm_scope["scope_label"].str.endswith("_borderline").sum()),
            "share_comments_in_in_scope_topics": round(float(merged["llm_topic_in_scope"].mean()), 4),
            "share_other": round(float(merged["llm_topic"].eq("OTHER").mean()), 4),
            "share_of_other_scored_in_scope": round(float(merged.loc[merged["llm_topic"].eq("OTHER"), "comment_in_scope"].mean()), 4)
            if merged["llm_topic"].eq("OTHER").any() else None,
        }
        summary["comparison"] = {
            "all_comments": agreement(merged),
            "in_scope_comments_only": agreement(merged, merged["comment_in_scope"]),
        }
        cross = pd.crosstab(merged["bertopic_topic"], merged["llm_topic_name"])
        cross.to_csv(args.output / "crosstab_bertopic_by_llm.csv")
        scored = scored.merge(merged[["comment_id", "llm_topic", "llm_topic_name", "llm_topic_in_scope"]],
                              on="comment_id", how="left")

    # audit bias dan keluaran per komentar
    by_family, by_regex = frame_audit(scored)
    by_family.to_csv(args.output / "audit_anchor_family.csv", index=False)
    by_regex.to_csv(args.output / "audit_regex_frames.csv", index=False)
    summary["bias_audit"] = {
        "in_scope_share_by_best_anchor_family": dict(zip(by_family["anchor_family"], by_family["share_of_in_scope_comments"])),
        "share_in_scope_by_regex_frame": dict(zip(by_regex["regex_frame"], by_regex["share_in_scope"])),
    }
    keep = [c for c in ["comment_id", "video_id", "comment_type", "published_month_utc", "topic", "llm_topic",
                        "llm_topic_name", "in_score", "off_score", "margin", "best_in_family", "best_off_family",
                        "comment_in_scope", "bertopic_topic_in_scope", "llm_topic_in_scope", "text_model"] if c in scored]
    scored[keep + [c for c in scored if c.startswith("sim_")]].to_parquet(args.output / "comment_scope.parquet", index=False)
    scored.loc[scored["comment_in_scope"], ["comment_id"]].to_csv(args.output / "in_scope_comment_ids.csv", index=False)

    if args.audit_sample:
        write_audit_sample(scored, args.audit_sample, args.output)
    if args.audit_labels:
        summary["manual_audit"] = evaluate_audit(scored, args.audit_labels)

    (args.output / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output / "SUCCESS").write_text("Scope scoring completed.\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in summary if k in ("share_comments_in_scope", "bertopic", "llm", "comparison")}, indent=2))
    print(f"Hasil di {args.output}")


def main():
    parser = argparse.ArgumentParser(description="Label in/out scope otomatis untuk topik BERTopic dan LLM.")
    parser.add_argument("--bertopic", type=Path, default=PROCESSED / "bertopic_tk3",
                        help="Run skrip 08 (folder, atau nama dasar -> run terbaru).")
    parser.add_argument("--llm-run", type=Path, default=PROCESSED / "llm_tk3",
                        help="Run skrip 09 (folder, atau nama dasar -> run terbaru yang punya assignments).")
    parser.add_argument("--variant", default="definitions", help="Varian assignments skrip 09.")
    parser.add_argument("--llm-assignments", type=Path, help="File assignments tertentu (mengganti --llm-run).")
    parser.add_argument("--no-llm", action="store_true", help="Hanya menilai topik BERTopic.")
    parser.add_argument("--output", type=Path, default=PROCESSED / "scope_tk3",
                        help="Nama dasar folder hasil; penanda waktu UTC ditambahkan otomatis.")
    parser.add_argument("--anchors", type=Path, default=DEFAULT_ANCHORS)
    parser.add_argument("--topic-share", type=float, default=0.5,
                        help="Topik in scope jika porsi komentar dengan margin > 0 minimal nilai ini.")
    parser.add_argument("--margins", type=float, nargs="+", default=[-0.05, 0.0, 0.05],
                        help="Margin untuk tabel sensitivitas (label utama memakai 0).")
    parser.add_argument("--embedder", choices=["st", "tfidf"], default="st")
    parser.add_argument("--st-model", help="Bawaan: model yang dipakai skrip 08 (dari run_summary.json).")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-seq-length", type=int)
    parser.add_argument("--audit-sample", type=int, default=0)
    parser.add_argument("--audit-labels", type=Path)
    args = parser.parse_args()
    for name in ("bertopic", "llm_run", "llm_assignments", "output", "anchors", "audit_labels"):
        if getattr(args, name):
            setattr(args, name, getattr(args, name).resolve())
    args.margins = sorted(set(args.margins) | {0.0})
    try:
        run(args)
    except (OSError, ImportError, KeyError, ValueError) as error:
        parser.exit(1, f"Penilaian scope gagal: {error}\n")


if __name__ == "__main__":
    main()
