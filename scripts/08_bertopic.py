r'''
Pemodelan topik BERTopic pada dataset_tk3 (keluaran skrip 06, lolos validasi skrip 07).

Cara run (dari folder SourceCode-TKAnmedsos):
    python .\scripts\08_bertopic.py

Hasil: data/processed/bertopic_tk3_<waktu UTC>/ (topic_codebook.csv, doc_topics.parquet, embeddings.npy,
run_summary.json). Opsi penting:
    --min-cluster-size 20     ukuran klaster minimum HDBSCAN
    --representation          keybert-mmr (bawaan) | keybert | ctfidf; hanya mengubah kata kunci
    --batch-size 8            turunkan jika memori tidak cukup
    --reduce-outliers         pindahkan outlier (-1) ke topik terdekat (tidak dipakai di laporan)
    --embedder tfidf          uji alur tanpa model embedding; hasil tidak untuk analisis
'''
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# pylibs: paket opsional yang dipasang dengan pip --target; models: cache model embedding
LIB_DIR = ROOT / "pylibs"
MODEL_DIR = ROOT / "models"
if LIB_DIR.is_dir():
    sys.path.append(str(LIB_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from topic_text import (  
    PROCESSED, TOPIC_TOKEN, TOPIC_TOKEN_PATTERN,
    build_bertopic_terms, build_bertopic_text, load_dataset, versioned_output,
)
SEED = 42
FRAME_COLUMNS = [
    "frame_replacement", "frame_use_at_work", "frame_skills",
    "frame_capability", "frame_augmentation", "frame_transformation",
]


def compute_embeddings(docs, args, output):
    cache = output / "embeddings.npy"
    if args.embedder == "st":
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(args.st_model, cache_folder=str(MODEL_DIR))
        model.max_seq_length = min(args.max_seq_length, model.max_seq_length)
        embeddings = np.asarray(model.encode(docs, batch_size=args.batch_size, show_progress_bar=True,
                                             normalize_embeddings=True))
        np.save(cache, embeddings)
        return embeddings, model
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize
    matrix = TfidfVectorizer(stop_words="english", min_df=3, sublinear_tf=True).fit_transform(docs)
    reduced = TruncatedSVD(n_components=100, random_state=SEED).fit_transform(matrix)
    embeddings = normalize(reduced)
    np.save(cache, embeddings)
    return embeddings, None


def build_model(args, embedding_model):
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    umap_model = UMAP(n_neighbors=args.n_neighbors, n_components=5, min_dist=0.0,
                      metric="cosine", random_state=SEED)
    hdbscan_model = HDBSCAN(min_cluster_size=args.min_cluster_size, min_samples=args.min_samples,
                            metric="euclidean", cluster_selection_method="eom", prediction_data=True)
    vectorizer = CountVectorizer(stop_words="english", ngram_range=(1, 2), min_df=args.min_df,
                                 max_df=0.5, token_pattern=TOPIC_TOKEN_PATTERN)
    # representasi hanya memengaruhi kata kunci, bukan anggota topik
    representation = None
    if args.representation in ("keybert", "keybert-mmr") and embedding_model is not None:
        from bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance
        representation = KeyBERTInspired(random_state=SEED)
        if args.representation == "keybert-mmr":
            representation = [KeyBERTInspired(top_n_words=30, random_state=SEED),
                              MaximalMarginalRelevance(diversity=args.mmr_diversity, top_n_words=10)]
    elif args.representation != "ctfidf":
        print("Model embedding tidak tersedia (--embedder tfidf); kata kunci memakai c-TF-IDF.")
    from bertopic.vectorizers import ClassTfidfTransformer
    # kurangi bobot kata yang umum di semua topik
    ctfidf_model = ClassTfidfTransformer(reduce_frequent_words=True)
    model = BERTopic(
        embedding_model=embedding_model, umap_model=umap_model, hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer, ctfidf_model=ctfidf_model, representation_model=representation,
        top_n_words=10, calculate_probabilities=False, verbose=True,
    )
    return model, vectorizer


def codebook(model, corpus, docs, topics, embeddings):
    frame = corpus.assign(topic=topics)
    rng = random.Random(SEED)
    rows = []
    totals = frame["video_id"].value_counts().to_dict()
    for topic_id, members in frame.groupby("topic"):
        words = [w for w, _ in (model.get_topic(topic_id) or [])]
        positions = list(members.index)
        representative = []
        if topic_id != -1:
            vectors = embeddings[positions]
            centroid = vectors.mean(axis=0)
            closest = np.argsort(-(vectors @ centroid))[:10]
            representative = [docs[positions[i]] for i in closest]
        sample = [docs[i] for i in rng.sample(positions, min(5, len(positions)))]
        row = {
            "topic": topic_id,
            "size": len(members),
            "share_of_corpus": round(len(members) / len(frame), 4),
            "keywords": ", ".join(words),
            "share_low_relevance_confidence": round(float(members["relevance_confidence"].eq("low").mean()), 3),
            "share_replies": round(float(members["comment_type"].eq("reply").mean()), 3),
            "median_words": float(members["word_count_model"].median()),
        }
        for video_id, total in sorted(totals.items()):
            row[f"share_of_video_{video_id}"] = round(
                float(members["video_id"].eq(video_id).sum()) / total, 4)
        for name in FRAME_COLUMNS:
            row[name + "_share"] = round(float(members[name].mean()), 3)
        for number, text in enumerate(representative[:10], start=1):
            row[f"representative_{number:02d}"] = text.replace("\n", " ")[:400]
        for number, text in enumerate(sample, start=1):
            row[f"random_{number}"] = text.replace("\n", " ")[:400]
        rows.append(row)
    sheet = pd.DataFrame(rows)
    outlier = sheet["topic"].eq(-1)
    return pd.concat([sheet[~outlier].sort_values("size", ascending=False), sheet[outlier]], ignore_index=True)


def run(args):
    corpus, lineage = load_dataset(args.input, args.validation, args.require_manual_audit, args.keep_ids)
    corpus["text_model"] = [
        build_bertopic_text(text, video_id) for text, video_id in zip(corpus["text_model"], corpus["video_id"])
    ]
    corpus["parent_text_model"] = [
        build_bertopic_text(text, video_id) for text, video_id in zip(corpus["parent_text_model"], corpus["video_id"])
    ]
    usable = corpus["text_model"].map(lambda text: bool(TOPIC_TOKEN.search(text)))
    dropped = int((~usable).sum())
    corpus = corpus.loc[usable].reset_index(drop=True)
    if corpus.empty:
        raise ValueError("Tidak ada teks BERTopic yang tersisa setelah penghapusan nama sumber dan penanda.")
    corpus["word_count_model"] = corpus["text_model"].str.split().str.len()
    lineage["dropped_empty_bertopic_text"] = dropped
    lineage["rows_used"] = len(corpus)
    if dropped:
        print(f"Teks tanpa kata setelah normalisasi BERTopic: {dropped} komentar dilewati.")

    docs = corpus["text_model"].tolist()
    term_docs, singulars = build_bertopic_terms(docs)
    output = versioned_output(args.output)
    print(f"Folder hasil: {output}")

    embeddings, embedding_model = compute_embeddings(docs, args, output)
    model, vectorizer = build_model(args, embedding_model)
    topics, _ = model.fit_transform(term_docs, embeddings)
    original_topics = list(topics)
    outlier_before = float(np.mean(np.array(topics) == -1))

    if args.reduce_outliers:
        topics = model.reduce_outliers(term_docs, topics, strategy="embeddings", embeddings=embeddings)
        model.update_topics(term_docs, topics=topics, vectorizer_model=vectorizer)
        topics = list(topics)

    sheet = codebook(model, corpus, docs, topics, embeddings)
    sheet.to_csv(output / "topic_codebook.csv", index=False, encoding="utf-8-sig")

    keep = ["comment_id", "video_id", "comment_type", "published_at", "published_month_utc",
            "relevance_confidence", *FRAME_COLUMNS, "text_clean", "text_model", "parent_text_model", "word_count_model"]
    assignments = corpus[keep].copy()
    assignments["text_topic_terms"] = term_docs
    assignments["topic"] = topics
    assignments["topic_before_outlier_reduction"] = original_topics
    assignments.to_parquet(output / "doc_topics.parquet", index=False)

    over_time = pd.crosstab(assignments["published_month_utc"], assignments["topic"])
    over_time.to_csv(output / "topic_counts_by_month.csv")
    per_video = pd.crosstab(assignments["topic"], assignments["video_id"])
    per_video.to_csv(output / "topic_counts_by_video.csv")

    frame_table = corpus.assign(topic=topics).groupby("topic")[FRAME_COLUMNS].mean().round(3)
    frame_table.to_csv(output / "topic_vs_regex_frames.csv")

    real_topics = [t for t in set(topics) if t != -1]
    summary = {
        "output_folder": str(output),
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "seed": SEED,
        "documents": len(docs),
        "keyword_plural_to_singular": singulars,
        "topics_found": len(real_topics),
        "outlier_share_before_reduction": round(outlier_before, 4),
        "outlier_share_final": round(float(np.mean(np.array(topics) == -1)), 4),
        "largest_topic_share": round(float(pd.Series(topics).loc[lambda s: s != -1].value_counts(normalize=True).max()), 4),
        "lineage": lineage,
    }
    (output / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.save_model:
        model.save(str(output / "bertopic_model"), serialization="safetensors", save_ctfidf=True)
    (output / "SUCCESS").write_text("BERTopic run completed.\n", encoding="utf-8")
    print(f"Topik ditemukan: {len(real_topics)}; outlier akhir: {summary['outlier_share_final']:.1%}")
    print(f"Hasil di {output}")


def main():
    parser = argparse.ArgumentParser(description="Jalankan BERTopic pada dataset_tk3 yang sudah divalidasi.")
    parser.add_argument("--input", type=Path, help="Folder keluaran skrip 06. Bawaan: run terbaru yang selesai.")
    parser.add_argument("--validation", type=Path, help="Laporan skrip 07 (bawaan <input>/hasil_validasi_tk3.json).")
    parser.add_argument("--require-manual-audit", action="store_true",
                        help="Gagal jika laporan 07 belum mencatat anotasi manual.")
    parser.add_argument("--output", type=Path, default=PROCESSED / "bertopic_tk3",
                        help="Nama dasar folder hasil; penanda waktu UTC ditambahkan otomatis.")
    parser.add_argument("--embedder", choices=["st", "tfidf"], default="st")
    parser.add_argument("--st-model", default="all-mpnet-base-v2")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch embedding; turunkan jika kehabisan memori.")
    parser.add_argument("--max-seq-length", type=int, default=256, help="Batas token per komentar untuk embedding.")
    parser.add_argument("--min-cluster-size", type=int, default=20)
    parser.add_argument("--min-samples", type=int, default=10)
    parser.add_argument("--n-neighbors", type=int, default=15)
    parser.add_argument("--min-df", type=int, default=5)
    parser.add_argument("--representation", choices=["keybert-mmr", "keybert", "ctfidf"], default="keybert-mmr",
                        help="Cara memilih kata kunci topik (tidak mengubah anggota topik).")
    parser.add_argument("--mmr-diversity", type=float, default=0.3)
    parser.add_argument("--reduce-outliers", action="store_true")
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--keep-ids", type=Path, help="CSV dengan kolom comment_id; hanya komentar ini yang dimodelkan.")
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ImportError, KeyError, ValueError) as error:
        parser.exit(1, f"BERTopic gagal: {error}\n")


if __name__ == "__main__":
    main()
