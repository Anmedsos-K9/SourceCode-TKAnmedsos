r'''
Analisis RQ2: bagaimana sikap (stance) dan sentimen audiens terhadap narasi penggantian pekerjaan oleh AI
berdasarkan topik LLM (skrip 09). Analisis temporal (RQ3) tidak dikerjakan di sini.

Masukan (bawaan: run terbaru yang selesai):
    09 topik LLM              llm_tk3_*/assignments_definitions.parquet
    12 sentimen               sentiment_tk3_*/sentiment_predictions.parquet
    13 stance (subset all)    stance_tk3_*/stance_predictions.parquet berisi SEMUA komentar
Metode yang dipakai (--stance-method / --sentiment-method):
    auto (bawaan) = metode dengan macro-F1 test tertinggi di run_summary.json skrip 12/13;
    tanpa evaluasi gold: llm_fewshot > llm_zeroshot > nli untuk stance, roberta > vader untuk sentimen.

Keluaran ke folder baru data/processed/rq2_tk3_<waktu UTC>:
    stance_by_topic.csv            jumlah dan persen stance per topik, CI 95% Wilson, net stance (%menerima - %menolak)
    sentiment_by_topic.csv         jumlah dan persen sentimen per topik
    stance_x_sentiment.csv         tabel silang stance x sentimen (komentar job shift), jumlah dan persen baris
    stance_x_sentiment_by_topic.csv  per topik: porsi kombinasi penting, mis. menerima+negatif (penerimaan
                                   bernada negatif) dan menolak+negatif (penolakan sinis)
    stance_by_video.csv, sentiment_by_video.csv   konteks per video (bukan temporal)
    examples.csv                   contoh komentar per topik x stance untuk pembahasan kualitatif
    fig_stance_by_topic.png        diverging stacked bar stance per topik
    fig_stance_x_sentiment.png     heatmap stance x sentimen
    rq2_summary.json               ringkasan, metode terpilih, uji chi-square dan Cramer's V stance vs sentimen
Topik dengan n < --min-n (bawaan 30) ditandai small_n; persentasenya kurang stabil.
Topik OTHER (bukan pergeseran pekerjaan menurut 09) tetap ditulis di tabel, tetapi tidak masuk grafik
dan tabel silang utama.

Cara run (Windows PowerShell, dari folder SourceCode-TKAnmedsos), setelah skrip 12 dan 13 (subset all):
    python .\scripts\14_rq2_analysis.py
'''
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_text import (  # noqa: E402
    PROCESSED, SEED, SENTIMENT_LABELS, STANCE_LABELS, latest_run, load_corpus, versioned_output, write_json)

OTHER = "OTHER"
STANCE_FALLBACK = ["llm_fewshot_label", "llm_zeroshot_label", "nli_label"]
SENTIMENT_FALLBACK = ["llm_fewshot_label", "llm_zeroshot_label", "roberta_cal_label", "roberta_label", "vader_label"]
# palet diverging (biru = menerima, merah = menolak, abu-abu netral di tengah); teks memakai tinta teks
COLORS = {"menolak": "#ec4647", "tidak_ada": "#cfcfcf", "menerima": "#257de0"}
TEXT_PRIMARY, TEXT_SECONDARY = "#191919", "#666666"


def pick_method(folder, requested, fallback, predictions):
    summary = json.loads((folder / "run_summary.json").read_text(encoding="utf-8"))
    # hanya metode yang punya label untuk SEMUA komentar (run --subset/--llm-subset gold tidak lengkap)
    available = [m for m in fallback if m in predictions and predictions[m].notna().all()]
    if requested != "auto":
        column = requested if requested.endswith("_label") else f"{requested}_label"
        if column not in available:
            raise ValueError(f"Metode {requested} tidak tersedia lengkap di {folder.name} "
                             f"(tersedia: {', '.join(available) or '-'}).")
        return column, "dipilih manual"
    evaluation = summary.get("evaluation_test") or {}
    scored = {m: r["macro_f1"] for m, r in evaluation.items() if m in available}
    if scored:
        best = max(scored, key=scored.get)
        return best, f"macro-F1 test tertinggi ({scored[best]})"
    if not available:
        raise ValueError(f"Tidak ada kolom prediksi yang dikenal di {folder.name}.")
    return available[0], "urutan bawaan (belum ada evaluasi gold)"


def latest_full_stance_run():
    """Run stance_tk3_* terbaru yang dijalankan pada semua komentar (bukan --subset gold)."""
    runs = sorted(f for f in PROCESSED.glob("stance_tk3_*")
                  if (f / "SUCCESS").is_file() and "(all)" in (f / "SUCCESS").read_text(encoding="utf-8"))
    if not runs:
        raise ValueError("Belum ada run skrip 13 pada semua komentar. Jalankan 13_stance.py tanpa --subset gold.")
    return runs[-1]


def latest_full_sentiment_run():
    """Run sentiment_tk3_* terbaru yang selesai dan bukan run LLM khusus komentar gold."""
    runs = sorted(f for f in PROCESSED.glob("sentiment_tk3_*")
                  if (f / "SUCCESS").is_file() and "(llm gold)" not in (f / "SUCCESS").read_text(encoding="utf-8"))
    if not runs:
        raise ValueError("Belum ada run skrip 12 yang lengkap. Jalankan 12_sentiment.py (tanpa --llm-subset gold).")
    return runs[-1]


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(100 * (centre - half), 1), round(100 * (centre + half), 1))


def distribution(table, group, column, labels, min_n):
    rows = []
    for name, part in table.groupby(group, sort=False):
        counts = part[column].value_counts().reindex(labels, fill_value=0)
        n = int(counts.sum())
        row = {group: name, "n": n, "small_n": n < min_n}
        for label in labels:
            row[f"n_{label}"] = int(counts[label])
            row[f"pct_{label}"] = round(100 * counts[label] / n, 1) if n else np.nan
        rows.append((row, counts, n))
    out = []
    for row, counts, n in rows:
        if labels == STANCE_LABELS:
            for label in ("menerima", "menolak"):
                row[f"ci95_{label}_low"], row[f"ci95_{label}_high"] = wilson(int(counts[label]), n)
            row["net_stance"] = round(row["pct_menerima"] - row["pct_menolak"], 1)
        out.append(row)
    result = pd.DataFrame(out).sort_values("n", ascending=False)
    if group == "llm_topic_name":
        result = pd.concat([result.loc[result[group].ne(OTHER)], result.loc[result[group].eq(OTHER)]])
    return result.reset_index(drop=True)


def combination_by_topic(table, min_n):
    rows = []
    for topic, part in table.groupby("llm_topic_name"):
        n = len(part)
        pairs = pd.crosstab(part["stance"], part["sentiment"]).reindex(
            index=STANCE_LABELS, columns=SENTIMENT_LABELS, fill_value=0)
        row = {"llm_topic_name": topic, "n": n, "small_n": n < min_n}
        for stance in STANCE_LABELS:
            for sentiment in SENTIMENT_LABELS:
                row[f"pct_{stance}_{sentiment}"] = round(100 * pairs.loc[stance, sentiment] / n, 1)
        accept = pairs.loc["menerima"].sum()
        row["share_of_menerima_that_is_negatif"] = round(100 * pairs.loc["menerima", "negatif"] / accept, 1) if accept else np.nan
        rows.append(row)
    result = pd.DataFrame(rows).sort_values("n", ascending=False)
    return pd.concat([result.loc[result["llm_topic_name"].ne(OTHER)],
                      result.loc[result["llm_topic_name"].eq(OTHER)]]).reset_index(drop=True)


def association(table):
    from scipy.stats import chi2_contingency
    observed = pd.crosstab(table["stance"], table["sentiment"])
    chi2, p, dof, _ = chi2_contingency(observed)
    n = observed.to_numpy().sum()
    cramers_v = np.sqrt(chi2 / (n * (min(observed.shape) - 1)))
    return {"chi2": round(float(chi2), 2), "dof": int(dof), "p_value": float(p), "n": int(n),
            "cramers_v": round(float(cramers_v), 3),
            "note": "Cramer's V mendekati 0 = stance dan sentimen hampir independen; mendekati 1 = hampir sama."}


def pick_examples(table, per_cell, confidence_column):
    rows = []
    for (topic, stance), part in table.groupby(["llm_topic_name", "stance"]):
        if confidence_column and confidence_column in part:
            rank = part[confidence_column].map({"high": 0, "medium": 1, "low": 2}).fillna(3)
            part = part.assign(_rank=rank).sort_values(["_rank", "comment_id"])
            part = part.loc[part["_rank"].eq(part["_rank"].min())]
        rows.append(part.sample(min(per_cell, len(part)), random_state=SEED))
    columns = ["llm_topic_name", "stance", "sentiment", "channel_title", "comment_type", "comment_id",
               "text_clean", "parent_text_clean"]
    return pd.concat(rows)[columns].sort_values(["llm_topic_name", "stance"])


def plot_stance_by_topic(table, path, method):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = table.loc[table["llm_topic_name"].ne(OTHER)].sort_values("net_stance")
    labels = [f"{t}  (n={n}{', n kecil' if s else ''})" for t, n, s in
              zip(data["llm_topic_name"], data["n"], data["small_n"])]
    reject, neutral, accept = data["pct_menolak"].to_numpy(), data["pct_tidak_ada"].to_numpy(), data["pct_menerima"].to_numpy()
    left = -(reject + neutral / 2)  # dipusatkan di tengah segmen netral
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(data) + 1.6))
    y = np.arange(len(data))
    segments = [("menolak", left, reject), ("tidak_ada", left + reject, neutral), ("menerima", left + reject + neutral, accept)]
    for name, start, width in segments:
        ax.barh(y, width, left=start, height=0.62, color=COLORS[name], edgecolor="white", linewidth=2,
                label={"menolak": "Menolak/meragukan", "tidak_ada": "Tidak ada sikap", "menerima": "Menerima"}[name])
        for yi, s, w in zip(y, start, width):
            if w >= 7 and name != "tidak_ada":
                ax.text(s + w / 2, yi, f"{w:.0f}%", ha="center", va="center", fontsize=8, color="white")
    ax.axvline(0, color=TEXT_SECONDARY, linewidth=0.8)
    ax.set_yticks(y, labels, fontsize=8.5, color=TEXT_PRIMARY)
    ticks = np.arange(-100, 101, 25)
    ax.set_xticks(ticks, [f"{abs(t)}%" for t in ticks], fontsize=8, color=TEXT_SECONDARY)
    ax.set_xlim(-100, 100)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#dddddd")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#eeeeee", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title(f"Stance terhadap narasi penggantian pekerjaan oleh AI, per topik\n"
                 f"(dipusatkan pada 'tidak ada sikap'; diurutkan menurut net stance; metode: {method})",
                 fontsize=10, color=TEXT_PRIMARY, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06 if len(data) > 8 else -0.12), ncol=3,
              frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_crosstab(crosstab, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    share = crosstab.div(crosstab.to_numpy().sum()) * 100
    cmap = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#257de0", "#0b3d7a"])
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.imshow(share.to_numpy(), cmap=cmap, vmin=0, aspect="auto")
    for i in range(share.shape[0]):
        for j in range(share.shape[1]):
            value = share.iat[i, j]
            ax.text(j, i, f"{crosstab.iat[i, j]:,}\n({value:.1f}%)", ha="center", va="center", fontsize=8.5,
                    color="white" if value > share.to_numpy().max() * 0.55 else TEXT_PRIMARY)
    ax.set_xticks(range(len(SENTIMENT_LABELS)), SENTIMENT_LABELS, fontsize=9)
    ax.set_yticks(range(len(STANCE_LABELS)), STANCE_LABELS, fontsize=9)
    ax.set_xlabel("Sentimen", fontsize=9, color=TEXT_SECONDARY)
    ax.set_ylabel("Stance", fontsize=9, color=TEXT_SECONDARY)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Stance x sentimen (komentar job shift)", fontsize=10, loc="left", color=TEXT_PRIMARY)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run(args):
    corpus, lineage = load_corpus(args.input, args.validation, args.llm_run, args.variant)
    stance_dir = (args.stance or latest_full_stance_run()).resolve()
    sentiment_dir = (args.sentiment or latest_full_sentiment_run()).resolve()
    stance = pd.read_parquet(stance_dir / "stance_predictions.parquet")
    sentiment = pd.read_parquet(sentiment_dir / "sentiment_predictions.parquet")
    for name, frame, folder in (("stance", stance, stance_dir), ("sentimen", sentiment, sentiment_dir)):
        if set(frame["comment_id"]) != set(corpus["comment_id"]):
            raise ValueError(f"Prediksi {name} di {folder.name} tidak mencakup semua {len(corpus):,} komentar "
                             f"({len(frame):,} baris). Jalankan skrip {'13' if name == 'stance' else '12'} dengan subset all.")
    stance_col, stance_why = pick_method(stance_dir, args.stance_method, STANCE_FALLBACK, stance)
    sentiment_col, sentiment_why = pick_method(sentiment_dir, args.sentiment_method, SENTIMENT_FALLBACK, sentiment)
    confidence_col = stance_col.replace("_label", "_confidence")
    # ganti nama sebelum merge: stance dan sentimen bisa memakai nama metode yang sama (mis. llm_zeroshot_label)
    stance_part = stance[["comment_id", stance_col]].rename(columns={stance_col: "stance"})
    if confidence_col in stance:
        stance_part["stance_confidence"] = stance[confidence_col].to_numpy()
    sentiment_part = sentiment[["comment_id", sentiment_col]].rename(columns={sentiment_col: "sentiment"})
    table = (corpus.merge(stance_part, on="comment_id", validate="one_to_one")
             .merge(sentiment_part, on="comment_id", validate="one_to_one"))
    missing = int(table["stance"].isna().sum() + table["sentiment"].isna().sum())
    table = table.dropna(subset=["stance", "sentiment"])
    job = table.loc[table["llm_is_job_shift"]]

    output = versioned_output(args.output)
    stance_topic = distribution(table, "llm_topic_name", "stance", STANCE_LABELS, args.min_n)
    sentiment_topic = distribution(table, "llm_topic_name", "sentiment", SENTIMENT_LABELS, args.min_n)
    stance_topic.to_csv(output / "stance_by_topic.csv", index=False, encoding="utf-8-sig")
    sentiment_topic.to_csv(output / "sentiment_by_topic.csv", index=False, encoding="utf-8-sig")
    distribution(job, "channel_title", "stance", STANCE_LABELS, args.min_n).to_csv(
        output / "stance_by_video.csv", index=False, encoding="utf-8-sig")
    distribution(job, "channel_title", "sentiment", SENTIMENT_LABELS, args.min_n).to_csv(
        output / "sentiment_by_video.csv", index=False, encoding="utf-8-sig")

    crosstab = pd.crosstab(job["stance"], job["sentiment"]).reindex(
        index=STANCE_LABELS, columns=SENTIMENT_LABELS, fill_value=0)
    row_pct = crosstab.div(crosstab.sum(axis=1).replace(0, np.nan), axis=0).mul(100).round(1)
    pd.concat({"n": crosstab, "pct_baris": row_pct}, axis=1).to_csv(output / "stance_x_sentiment.csv", encoding="utf-8-sig")
    combination_by_topic(table, args.min_n).to_csv(output / "stance_x_sentiment_by_topic.csv", index=False,
                                                   encoding="utf-8-sig")
    pick_examples(job, args.examples, "stance_confidence" if "stance_confidence" in table else None).to_csv(
        output / "examples.csv", index=False, encoding="utf-8-sig")
    plot_stance_by_topic(stance_topic, output / "fig_stance_by_topic.png", stance_col.removesuffix("_label"))
    plot_crosstab(crosstab, output / "fig_stance_x_sentiment.png")

    overall = {name: frame[col].value_counts().reindex(labels, fill_value=0).to_dict()
               for name, frame, col, labels in (("stance_job_shift", job, "stance", STANCE_LABELS),
                                                 ("sentiment_job_shift", job, "sentiment", SENTIMENT_LABELS))}
    summary = {
        "stance_run": str(stance_dir), "stance_method": stance_col, "stance_method_reason": stance_why,
        "sentiment_run": str(sentiment_dir), "sentiment_method": sentiment_col, "sentiment_method_reason": sentiment_why,
        "comments_all": len(table), "comments_job_shift": len(job), "comments_dropped_missing_label": missing,
        "overall": overall,
        "stance_vs_sentiment_association_job_shift": association(job),
        "accept_with_negative_share_of_accept": round(
            100 * crosstab.loc["menerima", "negatif"] / max(crosstab.loc["menerima"].sum(), 1), 1),
        "min_n": args.min_n, "lineage": lineage,
    }
    write_json(output / "rq2_summary.json", summary)
    (output / "SUCCESS").write_text("RQ2 analysis completed.\n", encoding="utf-8")
    print(f"Stance: {stance_col} ({stance_why}); sentimen: {sentiment_col} ({sentiment_why})")
    print(stance_topic[["llm_topic_name", "n", "pct_menerima", "pct_menolak", "pct_tidak_ada", "net_stance"]].to_string(index=False))
    print(crosstab.to_string())
    print(f"Cramer's V stance vs sentimen: {summary['stance_vs_sentiment_association_job_shift']['cramers_v']}")
    print(f"Hasil: {output}")


def main():
    parser = argparse.ArgumentParser(description="Analisis RQ2: stance dan sentimen per topik LLM.")
    parser.add_argument("--input", type=Path, help="Folder keluaran skrip 06. Bawaan: run terbaru yang selesai.")
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--llm-run", type=Path, help="Run skrip 09. Bawaan: llm_tk3_* terbaru dengan assignments.")
    parser.add_argument("--variant", default="definitions")
    parser.add_argument("--stance", type=Path, help="Run skrip 13 (subset all). Bawaan: stance_tk3_* terbaru.")
    parser.add_argument("--sentiment", type=Path, help="Run skrip 12. Bawaan: sentiment_tk3_* terbaru.")
    parser.add_argument("--stance-method", default="auto", help="auto | llm_fewshot | llm_zeroshot | nli")
    parser.add_argument("--sentiment-method", default="auto", help="auto | roberta | vader")
    parser.add_argument("--min-n", type=int, default=30)
    parser.add_argument("--examples", type=int, default=2, help="Contoh komentar per topik x stance.")
    parser.add_argument("--output", type=Path, default=PROCESSED / "rq2_tk3")
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ImportError, KeyError, ValueError) as error:
        parser.exit(1, f"Skrip 14 gagal: {error}\n")


if __name__ == "__main__":
    main()
