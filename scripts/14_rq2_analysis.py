r'''
Analisis RQ2: bagaimana sikap (stance) dan sentimen audiens terhadap narasi penggantian pekerjaan oleh AI
berdasarkan topik LLM (skrip 09). Analisis temporal (RQ3) tidak dikerjakan di sini.

Masukan (bawaan: run terbaru yang selesai):
    09 topik LLM              llm_tk3_*/assignments_definitions.parquet
    12 sentimen               sentiment_tk3_*/sentiment_predictions.parquet
    13 stance (subset all)    stance_tk3_*/stance_predictions.parquet berisi SEMUA komentar
    anotasi topik tim         annotation/anotasi_topik_tk3.xlsx, sheet "Evaluasi LLM" (--annotation)
Stance dan sentimen dilabeli untuk semua komentar; anotasi hanya menentukan topik mana yang dianalisis.
Topik berlabel "Relevan" = komentar pergeseran pekerjaan (kolom relevan). Tanpa file anotasi dipakai
llm_is_job_shift dari skrip 09 (semua topik selain OTHER).
Metode yang dipakai (--stance-method / --sentiment-method):
    auto (bawaan) = metode dengan macro-F1 test tertinggi di run_summary.json skrip 12/13;
    tanpa evaluasi gold: llm_fewshot > llm_zeroshot > nli untuk stance, roberta > vader untuk sentimen.

Keluaran ke folder baru data/processed/rq2_tk3_<waktu UTC>:
    stance_by_topic.csv            jumlah dan persen stance per topik, CI 95% Wilson, net stance (%menerima - %menolak)
    sentiment_by_topic.csv         jumlah dan persen sentimen per topik
    stance_x_sentiment.csv         tabel silang stance x sentimen (topik relevan), jumlah dan persen baris
    stance_x_sentiment_by_topic.csv  per topik: porsi kombinasi penting, mis. menerima+negatif (penerimaan
                                   bernada negatif) dan menolak+negatif (penolakan sinis)
    stance_by_video.csv, sentiment_by_video.csv   konteks per video (bukan temporal)
    examples.csv                   contoh komentar per topik x stance untuk pembahasan kualitatif
    fig_stance_by_topic.png        diverging stacked bar stance per topik
    fig_stance_x_sentiment.png     heatmap stance x sentimen
    fig_sentiment_by_topic.png     diverging stacked bar sentimen per topik
    fig_accept_tone_by_topic.png   nada penerimaan: komposisi sentimen komentar 'menerima' per topik
    fig_by_video.png               stance dan sentimen per video (dua panel)
    rq2_summary.json               ringkasan, metode terpilih, uji chi-square dan Cramer's V stance vs sentimen
Topik dengan n < --min-n (bawaan 30) ditandai small_n; persentasenya kurang stabil.
Topik tidak relevan dan OTHER tetap ditulis di tabel (relevan = False), tetapi tidak masuk grafik,
tabel silang, tabel per video, dan contoh.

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
ROOT = Path(__file__).resolve().parents[1]
ANNOTATION = ROOT / "annotation" / "anotasi_topik_tk3.xlsx"
ANNOTATION_SHEET = "Evaluasi LLM"
ANNOTATION_ID, ANNOTATION_LABEL = "ID topik", "Penilaian relevansi langsung"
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


def load_annotation(path, corpus):
    """Topik LLM berlabel "Relevan" dari anotasi tim. Mengembalikan (set ID topik, info)."""
    path = Path(path)
    table = pd.read_excel(path, sheet_name=ANNOTATION_SHEET, dtype=str)
    missing = {ANNOTATION_ID, ANNOTATION_LABEL} - set(table.columns)
    if missing:
        raise ValueError(f"Kolom hilang di {path.name} sheet {ANNOTATION_SHEET}: {', '.join(sorted(missing))}")
    table = table.dropna(subset=[ANNOTATION_ID])
    ids = table[ANNOTATION_ID].str.strip()
    labels = table[ANNOTATION_LABEL].fillna("").str.strip().str.lower()
    topics = set(corpus["llm_topic"])
    unknown = set(ids) - topics
    if unknown:
        raise ValueError(f"ID topik di anotasi tidak ada di run skrip 09: {', '.join(sorted(unknown))}")
    unlabeled = sorted(topics - set(ids) - {OTHER})
    if unlabeled:
        raise ValueError(f"Topik skrip 09 belum dianotasi: {', '.join(unlabeled)}")
    relevant = set(ids[labels.eq("relevan")])
    info = {"file": str(path.resolve()), "relevant_topics": sorted(relevant),
            "not_relevant_topics": sorted(set(ids) - relevant)}
    return relevant, info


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
    result = pd.DataFrame(out)
    if group == "llm_topic_name":
        relevant = table.drop_duplicates(group).set_index(group)["relevan"]
        result.insert(1, "relevan", result[group].map(relevant).astype(bool))
        return result.sort_values(["relevan", "n"], ascending=False).reset_index(drop=True)
    return result.sort_values("n", ascending=False).reset_index(drop=True)


def combination_by_topic(table, min_n):
    rows = []
    for topic, part in table.groupby("llm_topic_name"):
        n = len(part)
        pairs = pd.crosstab(part["stance"], part["sentiment"]).reindex(
            index=STANCE_LABELS, columns=SENTIMENT_LABELS, fill_value=0)
        row = {"llm_topic_name": topic, "relevan": bool(part["relevan"].iat[0]), "n": n, "small_n": n < min_n}
        for stance in STANCE_LABELS:
            for sentiment in SENTIMENT_LABELS:
                row[f"pct_{stance}_{sentiment}"] = round(100 * pairs.loc[stance, sentiment] / n, 1)
        accept = pairs.loc["menerima"].sum()
        row["share_of_menerima_that_is_negatif"] = round(100 * pairs.loc["menerima", "negatif"] / accept, 1) if accept else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["relevan", "n"], ascending=False).reset_index(drop=True)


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


STANCE_STYLE = {"order": ["menolak", "tidak_ada", "menerima"],
                "names": {"menolak": "Menolak/meragukan", "tidak_ada": "Tidak ada sikap", "menerima": "Menerima"},
                "colors": COLORS}
SENTIMENT_STYLE = {"order": ["negatif", "netral", "positif"],
                   "names": {"negatif": "Negatif", "netral": "Netral", "positif": "Positif"},
                   "colors": {"negatif": COLORS["menolak"], "netral": COLORS["tidak_ada"],
                              "positif": COLORS["menerima"]}}


def _style_axis(ax, plt, data_len):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#dddddd")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#eeeeee", linewidth=0.6)
    ax.set_axisbelow(True)


def _title(ax, title, subtitle):
    ax.set_title(title, fontsize=10.5, color=TEXT_PRIMARY, loc="left", pad=22)
    ax.text(0, 1.012, subtitle, transform=ax.transAxes, fontsize=8, color=TEXT_SECONDARY, va="bottom")


def plot_diverging(table, path, style, title, subtitle, sort_by):
    """Diverging stacked bar per topik: kelas kiri | tengah (dipusatkan di 0) | kelas kanan."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    left_name, mid_name, right_name = style["order"]
    data = table.loc[table["relevan"]].sort_values(sort_by)
    labels = [f"{t}  (n={n}{', n kecil' if s else ''})" for t, n, s in
              zip(data["llm_topic_name"], data["n"], data["small_n"])]
    left_w, mid_w, right_w = (data[f"pct_{k}"].to_numpy() for k in style["order"])
    start = -(left_w + mid_w / 2)
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(data) + 1.9))
    y = np.arange(len(data))
    for name, begin, width in ((left_name, start, left_w), (mid_name, start + left_w, mid_w),
                               (right_name, start + left_w + mid_w, right_w)):
        ax.barh(y, width, left=begin, height=0.62, color=style["colors"][name], edgecolor="white", linewidth=2,
                label=style["names"][name])
        for yi, b, w in zip(y, begin, width):
            if w >= 7:
                ax.text(b + w / 2, yi, f"{w:.0f}%", ha="center", va="center", fontsize=8,
                        color=TEXT_PRIMARY if name == mid_name else "white")
    ax.axvline(0, color=TEXT_SECONDARY, linewidth=0.8)
    ax.set_yticks(y, labels, fontsize=8.5, color=TEXT_PRIMARY)
    ticks = np.arange(-100, 101, 25)
    ax.set_xticks(ticks, [f"{abs(t)}%" for t in ticks], fontsize=8, color=TEXT_SECONDARY)
    ax.set_xlim(-100, 100)
    _style_axis(ax, plt, len(data))
    _title(ax, title, subtitle)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.05 if len(data) > 8 else -0.12), ncol=3,
              frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_stance_by_topic(table, path, method):
    plot_diverging(table, path, STANCE_STYLE, "Stance terhadap narasi penggantian pekerjaan oleh AI, per topik",
                   f"Dipusatkan pada 'tidak ada sikap'; diurutkan menurut net stance. Metode: {method}.",
                   "net_stance")


def plot_sentiment_by_topic(table, path, method):
    data = table.assign(net_sentiment=table["pct_positif"] - table["pct_negatif"])
    plot_diverging(data, path, SENTIMENT_STYLE, "Sentimen komentar per topik",
                   f"Dipusatkan pada 'netral'; diurutkan menurut selisih positif dan negatif. Metode: {method}.",
                   "net_sentiment")


def _stacked(ax, names, rows, style, label_min=7):
    """Bar 100% bertumpuk horizontal; rows = list of dict pct per kelas."""
    y = np.arange(len(names))
    left = np.zeros(len(names))
    for key in style["order"]:
        width = np.array([row[key] for row in rows], dtype=float)
        ax.barh(y, width, left=left, height=0.62, color=style["colors"][key], edgecolor="white", linewidth=2,
                label=style["names"][key])
        for yi, l, w in zip(y, left, width):
            if w >= label_min:
                ax.text(l + w / 2, yi, f"{w:.0f}%", ha="center", va="center", fontsize=8,
                        color=TEXT_PRIMARY if key == style["order"][1] else "white")
        left += width
    ax.set_yticks(y, names, fontsize=8.5, color=TEXT_PRIMARY)
    ax.set_xlim(0, 100)
    ax.set_xticks(np.arange(0, 101, 25), [f"{t}%" for t in range(0, 101, 25)], fontsize=8, color=TEXT_SECONDARY)


def plot_accept_tone_by_topic(table, path, min_n):
    """Komposisi sentimen di antara komentar yang MENERIMA narasi, per topik."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    accept = table.loc[table["stance"].eq("menerima") & table["relevan"]]
    counts = pd.crosstab(accept["llm_topic_name"], accept["sentiment"]).reindex(
        columns=SENTIMENT_LABELS, fill_value=0)
    totals = counts.sum(axis=1)
    pct = counts.div(totals, axis=0).mul(100)
    order = pct.sort_values(["negatif", "positif"], ascending=[True, False]).index
    names = [f"{t}  (n={totals[t]}{', n kecil' if totals[t] < min_n else ''})" for t in order]
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(order) + 1.9))
    _stacked(ax, names, [pct.loc[t].to_dict() for t in order], SENTIMENT_STYLE)
    _style_axis(ax, plt, len(order))
    _title(ax, "Nada penerimaan per topik",
           "Sentimen komentar yang menerima narasi penggantian; n = jumlah komentar 'menerima'.")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.05 if len(order) > 8 else -0.12), ncol=3,
              frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_by_video(stance_video, sentiment_video, path):
    """Dua panel: stance dan sentimen per video (topik relevan)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = stance_video.sort_values("n", ascending=True)["channel_title"].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.55 * len(order) + 2.2), sharey=True)
    for ax, frame, style, title in ((axes[0], stance_video, STANCE_STYLE, "Stance"),
                                    (axes[1], sentiment_video, SENTIMENT_STYLE, "Sentimen")):
        frame = frame.set_index("channel_title").loc[order]
        names = [f"{v}  (n={n:,})".replace(",", ".") for v, n in zip(order, frame["n"])]
        _stacked(ax, names, [{k: frame.loc[v, f"pct_{k}"] for k in style["order"]} for v in order], style)
        _style_axis(ax, plt, len(order))
        ax.set_title(title, fontsize=10, color=TEXT_PRIMARY, loc="left")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle("Stance dan sentimen per video (komentar yang membahas pergeseran pekerjaan)",
                 fontsize=10.5, color=TEXT_PRIMARY, x=0.01, ha="left")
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
    ax.set_title("Stance x sentimen (topik relevan)", fontsize=10, loc="left", color=TEXT_PRIMARY)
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
    annotation_path = args.annotation or (ANNOTATION if ANNOTATION.is_file() else None)
    if annotation_path:
        relevant, annotation = load_annotation(annotation_path, table)
        table["relevan"] = table["llm_topic"].isin(relevant)
    else:
        annotation = {"file": None, "note": "tanpa anotasi tim; relevan = llm_is_job_shift skrip 09"}
        table["relevan"] = table["llm_is_job_shift"].astype(bool)
    job = table.loc[table["relevan"]]

    output = versioned_output(args.output)
    stance_topic = distribution(table, "llm_topic_name", "stance", STANCE_LABELS, args.min_n)
    sentiment_topic = distribution(table, "llm_topic_name", "sentiment", SENTIMENT_LABELS, args.min_n)
    stance_topic.to_csv(output / "stance_by_topic.csv", index=False, encoding="utf-8-sig")
    sentiment_topic.to_csv(output / "sentiment_by_topic.csv", index=False, encoding="utf-8-sig")
    stance_video = distribution(job, "channel_title", "stance", STANCE_LABELS, args.min_n)
    sentiment_video = distribution(job, "channel_title", "sentiment", SENTIMENT_LABELS, args.min_n)
    stance_video.to_csv(output / "stance_by_video.csv", index=False, encoding="utf-8-sig")
    sentiment_video.to_csv(output / "sentiment_by_video.csv", index=False, encoding="utf-8-sig")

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
    plot_sentiment_by_topic(sentiment_topic, output / "fig_sentiment_by_topic.png", sentiment_col.removesuffix("_label"))
    plot_accept_tone_by_topic(table, output / "fig_accept_tone_by_topic.png", args.min_n)
    plot_by_video(stance_video, sentiment_video, output / "fig_by_video.png")

    overall = {name: frame[col].value_counts().reindex(labels, fill_value=0).to_dict()
               for name, frame, col, labels in (("stance_relevant", job, "stance", STANCE_LABELS),
                                                 ("sentiment_relevant", job, "sentiment", SENTIMENT_LABELS))}
    summary = {
        "stance_run": str(stance_dir), "stance_method": stance_col, "stance_method_reason": stance_why,
        "sentiment_run": str(sentiment_dir), "sentiment_method": sentiment_col, "sentiment_method_reason": sentiment_why,
        "annotation": annotation,
        "comments_all": len(table), "comments_relevant": len(job), "comments_dropped_missing_label": missing,
        "overall": overall,
        "stance_vs_sentiment_association_relevant": association(job),
        "accept_with_negative_share_of_accept": round(
            100 * crosstab.loc["menerima", "negatif"] / max(crosstab.loc["menerima"].sum(), 1), 1),
        "min_n": args.min_n, "lineage": lineage,
    }
    write_json(output / "rq2_summary.json", summary)
    (output / "SUCCESS").write_text("RQ2 analysis completed.\n", encoding="utf-8")
    print(f"Stance: {stance_col} ({stance_why}); sentimen: {sentiment_col} ({sentiment_why})")
    print(f"Anotasi: {annotation['file'] or 'tidak ada'}; komentar relevan {len(job):,} dari {len(table):,}")
    print(stance_topic[["llm_topic_name", "relevan", "n", "pct_menerima", "pct_menolak", "pct_tidak_ada", "net_stance"]].to_string(index=False))
    print(crosstab.to_string())
    print(f"Cramer's V stance vs sentimen: {summary['stance_vs_sentiment_association_relevant']['cramers_v']}")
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
    parser.add_argument("--annotation", type=Path,
                        help=f"File anotasi topik tim (sheet '{ANNOTATION_SHEET}'). Bawaan: {ANNOTATION.relative_to(ROOT)} jika ada.")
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