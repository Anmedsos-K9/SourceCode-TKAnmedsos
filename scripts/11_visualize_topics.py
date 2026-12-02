r'''
Gambar dan tabel hasil pemodelan topik untuk laporan (BERTopic skrip 08, LLM skrip 09, scope skrip 10).
Skrip ini hanya membaca hasil; tidak mengubah topik dan tidak menggabungkan kedua metode.

Cara run (Windows PowerShell, dari folder SourceCode-TKAnmedsos):
    python .\scripts\11_visualize_topics.py
    Bawaan: run bertopic_tk3_* terbaru, run llm_tk3_* terbaru yang punya assignments_definitions.parquet,
    dan run scope_tk3_* terbaru yang memakai kedua run itu (jika ada).
    Hasil ke folder baru data/processed/figures_tk3_<waktu UTC>.
    --bertopic FOLDER / --llm-run FOLDER / --scope FOLDER   pakai run tertentu
    --variant fewshot                                       pakai assignments_<varian>.parquet

Keluaran:
    fig01_komposisi_komentar.png     nasib komentar per metode (topik in scope, borderline, out of scope, outlier/OTHER)
    fig02_topik_bertopic.png         ukuran topik BERTopic, diwarnai label scope
    fig03_topik_llm.png              ukuran topik LLM, diwarnai label scope
    fig04a_padanan_bertopic_ke_llm.png  heatmap: ke topik LLM mana komentar tiap topik BERTopic jatuh
    fig04b_padanan_llm_ke_bertopic.png  heatmap: ke topik BERTopic mana (termasuk outlier) komentar tiap topik LLM jatuh
    fig05_peta_topik_bertopic.png    peta 2D embedding komentar (UMAP), nomor topik di pusat klaster
    fig06_hierarki_topik_bertopic.png dendrogram kedekatan topik BERTopic (centroid embedding)
    fig07_topik_llm_per_video.png    porsi topik LLM di tiap video + rata-rata antarvideo
    fig08_topik_bertopic_per_video.png porsi topik BERTopic di tiap video + rata-rata antarvideo
    tabel_.csv / tabel_.md         tabel pendukung; ringkasan.md berisi keterangan gambar dan angka kunci

Catatan: kolom contoh_komentar di tabel CSV adalah kutipan asli; parafrasekan sebelum dipakai di laporan.
'''
import argparse
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LIB_DIR = ROOT / "pylibs"
if LIB_DIR.is_dir():
    sys.path.append(str(LIB_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from topic_text import PROCESSED, latest_run, versioned_output  # noqa: E402  (scripts/topic_text.py)
try:  # run dataset berversi (run_paths.py); folder data_tk3 lama sebagai cadangan
    from run_paths import resolve_dataset_run  # noqa: E402
except ImportError:
    resolve_dataset_run = None

SEED = 42
# Palet: biru = in scope, biru muda + arsiran = borderline, oranye = out of scope, abu-abu = bukan topik.
COLORS = {
    "in_scope": "#257de0",
    "in_scope_borderline": "#84b9f3",
    "out_of_scope_borderline": "#f9b48f",
    "out_of_scope": "#f47230",
    "not_a_topic": "#b5b5b5",
    "unknown": "#257de0",
}
HATCH = {"in_scope_borderline": "///", "out_of_scope_borderline": "///"}
LABELS_ID = {
    "in_scope": "Dalam cakupan",
    "in_scope_borderline": "Dalam cakupan (borderline)",
    "out_of_scope_borderline": "Di luar cakupan (borderline)",
    "out_of_scope": "Di luar cakupan",
    "not_a_topic": "Outlier / OTHER",
}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ_CMAP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


# ------------------------------------------------------------------ helpers
def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT,
        "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100, "savefig.dpi": 200,
        "savefig.bbox": "tight", "legend.frameon": False, "hatch.color": "#ffffff", "hatch.linewidth": 1.0,
    })
    return plt


def save(fig, output, name, captions, caption):
    fig.savefig(output / name, facecolor="white")
    import matplotlib.pyplot as plt
    plt.close(fig)
    captions.append((name, caption))
    print(f"  {name}")


def legend(ax, **kwargs):
    """Legenda tanpa duplikat, urutan tetap mengikuti LABELS_ID."""
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    order = list(LABELS_ID.values())
    keys = sorted(unique, key=lambda k: order.index(k) if k in order else -1)
    if len(keys) > 1:
        ax.legend([unique[k] for k in keys], keys, fontsize=8, **kwargs)


def short(text, n):
    text = str(text)
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def bertopic_label(topic, keywords):
    if topic == -1:
        return "-1 · outlier"
    words = [w.strip() for w in str(keywords).split(",") if w.strip()][:3]
    return f"{topic} · " + " / ".join(words)


def video_label(title, published):
    year = pd.to_datetime(published, utc=True, errors="coerce")
    year = f" ({year.year})" if pd.notna(year) else ""
    return short(title, 70) + year


def md_table(frame):
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(str(v).replace("|", "/").replace("\n", " ") for v in row) + " |")
    return "\n".join(lines) + "\n"


def write_table(frame, output, stem, md_columns=None):
    frame.to_csv(output / f"{stem}.csv", index=False, encoding="utf-8-sig")