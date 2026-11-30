r'''
Analisis deskriptif dataset TK 3 yang dihasilkan skrip 06.

Jalankan dari folder utama proyek di PowerShell:
    .\env\Scripts\python.exe ".\Analisis Deskriptif\descriptive_analysis.py"

Gunakan --input untuk memilih folder keluaran skrip 06 yang berbeda.
Gunakan --output untuk memilih folder hasil baru. Secara bawaan hasil
disimpan di subfolder deskriptif pada folder input.
'''

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import pandas as pd


DEFAULT_INPUT = Path(__file__).resolve().parents[1] / "data" / "processed" / "data_tk3"
INPUT_COLUMNS = [
    "video_id", "comment_id", "channel_title", "comment_type", "published_at",
    "video_published_at", "relevance_confidence",
]


def load_inputs(folder):
    if not (folder / "SUCCESS").is_file():
        raise ValueError(f"Folder input belum memiliki penanda SUCCESS dari skrip 06: {folder}")

    summary = json.loads((folder / "ringkasan_tk3.json").read_text(encoding="utf-8"))
    frame_columns = [f"frame_{frame}" for frame in summary["configuration"]["frames"]]
    dataset = pd.read_csv(
        folder / "dataset_tk3.csv",
        usecols=[*INPUT_COLUMNS, *frame_columns],
        dtype="string",
        keep_default_na=False,
    )
    for column in ("published_at", "video_published_at"):
        dataset[column] = pd.to_datetime(dataset[column], utc=True, errors="coerce", format="ISO8601")
    if (
        dataset.empty or dataset["comment_id"].str.strip().eq("").any()
        or dataset["comment_id"].duplicated().any()
        or dataset[["published_at", "video_published_at"]].isna().any().any()
        or dataset["published_at"].lt(dataset["video_published_at"]).any()
        or not dataset["comment_type"].isin(["main", "reply"]).all()
    ):
        raise ValueError("Dataset kosong atau memiliki ID, waktu, atau tipe komentar yang tidak valid.")
    if not dataset[frame_columns].isin(["True", "False"]).all().all():
        raise ValueError("Kolom kategori harus berisi nilai True atau False.")
    dataset[frame_columns] = dataset[frame_columns].eq("True")
    return dataset, summary


def summarize(dataset, summary):
    videos = pd.DataFrame(summary["videos"]).set_index("video_id")
    if videos.index.has_duplicates or set(dataset["video_id"]) - set(videos.index):
        raise ValueError("Daftar video pada dataset dan ringkasan skrip 06 berbeda.")

    counts = (dataset.groupby(["video_id", "comment_type"]).size().unstack(fill_value=0)
              .reindex(index=videos.index, columns=["main", "reply"], fill_value=0))
    profile = videos[["video_title", "unique_comments"]].copy()
    profile["channel_title"] = dataset.groupby("video_id")["channel_title"].first().reindex(videos.index)
    profile["channel_title"] = profile["channel_title"].fillna(
        profile["video_title"].fillna(videos.index.to_series())
    )
    profile["main_comments"] = counts["main"]
    profile["replies"] = counts["reply"]
    profile["analysis_rows"] = counts.sum(axis=1)
    profile["retained_pct"] = (
        100 * profile["analysis_rows"] / profile["unique_comments"].where(profile["unique_comments"].gt(0))
    ).round(2)
    profile["share_of_dataset_pct"] = (100 * profile["analysis_rows"] / len(dataset)).round(2)
    dates = dataset.groupby("video_id")["published_at"].agg(first_comment_utc="min", last_comment_utc="max")
    profile = profile.join(dates)
    if (
        len(dataset) != summary["total_analysis_rows"]
        or profile["unique_comments"].sum() != summary["total_unique_interim_rows"]
        or not profile["analysis_rows"].eq(videos["analysis_rows"]).all()
        or not profile["main_comments"].eq(videos["analysis_main"]).all()
        or not profile["replies"].eq(videos["analysis_replies"]).all()
    ):
        raise ValueError("Jumlah komentar tidak cocok dengan ringkasan skrip 06.")

    exclusions = []
    for video_id, video in videos.iterrows():
        reasons = video["excluded_by_reason"]
        if sum(reasons.values()) != video["unique_comments"] - video["analysis_rows"]:
            raise ValueError(f"Jumlah eksklusi tidak cocok untuk {video_id}.")
        for reason, count in reasons.items():
            exclusions.append((video_id, reason, count, round(100 * count / video["unique_comments"], 2)))
    exclusions = pd.DataFrame(
        exclusions, columns=["video_id", "exclusion_reason", "removed", "pct_of_unique_interim"]
    )

    monthly = []
    for video_id, rows in dataset.groupby("video_id", sort=False):
        month = rows["published_at"].dt.strftime("%Y-%m")
        counts = (rows.groupby([month, "comment_type"]).size().unstack(fill_value=0)
                  .reindex(columns=["main", "reply"], fill_value=0))
        months = pd.period_range(month.min(), month.max(), freq="M").astype(str)
        counts = counts.reindex(months, fill_value=0).rename(columns={"main": "main_comments", "reply": "replies"})
        counts["total_comments"] = counts.sum(axis=1)
        counts["video_id"] = video_id
        monthly.append(counts.rename_axis("month_utc").reset_index())
    monthly = pd.concat(monthly, ignore_index=True)
    return profile.reset_index(), exclusions, monthly


def summarize_frames(dataset, profile, frames):
    rows = []
    for video in profile.itertuples(index=False):
        comments = dataset.loc[dataset["video_id"].eq(video.video_id)]
        low_confidence = comments["relevance_confidence"].eq("low")
        for frame in frames:
            mask = comments[f"frame_{frame}"]
            count = int(mask.sum())
            rows.append({
                "video_id": video.video_id,
                "channel_title": video.channel_title,
                "frame": frame,
                "video_total_comments": video.analysis_rows,
                "comments_with_frame": count,
                "pct_of_video_comments": round(100 * count / video.analysis_rows, 2)
                if video.analysis_rows else None,
                "low_relevance_confidence": int((mask & low_confidence).sum()),
            })
    return pd.DataFrame(rows)


def summarize_first_four_weeks(dataset):
    rows = []
    for video_id, comments in dataset.groupby("video_id", sort=False):
        age_days = (comments["published_at"] - comments["video_published_at"]).dt.total_seconds() / 86400
        total = int(age_days.lt(28).sum())
        for week in range(4):
            start_day, end_day = 7 * week, 7 * (week + 1)
            count = int((age_days.ge(start_day) & age_days.lt(end_day)).sum())
            rows.append({
                "video_id": video_id,
                "week_label": f"Minggu {week + 1}",
                "start_day_inclusive": start_day,
                "end_day_exclusive": end_day,
                "total_comments": count,
                "first_28_days_comments": total,
                "pct_of_first_28_days": round(100 * count / total, 2) if total else None,
                "pct_of_video_comments_in_first_28_days": round(100 * total / len(comments), 2),
                "has_observed_comment_from_day_28": bool(age_days.ge(28).any()),
            })
    return pd.DataFrame(rows)


def save_volume_chart(path, profile, volumes, period_column, title, note):
    width, panel_height = 920, 218
    height = 94 + panel_height * len(profile)
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox=f"0 0 {width} {height}",
                     role="img", style="background:white;font-family:Arial,sans-serif;fill:#172b45")
    ET.SubElement(svg, "title").text = title
    ET.SubElement(svg, "text", x="22", y="31", style="font-size:22px;font-weight:bold").text = title
    left, right = 76, 884
    # Use the same y-axis across videos.
    peak = int(volumes["total_comments"].max())
    tick_step = max(1, (peak + 2) // 3)
    ceiling = 3 * tick_step
    for panel, video in enumerate(profile.itertuples(index=False)):
        rows = volumes.loc[volumes["video_id"].eq(video.video_id)]
        heading = 66 + panel * panel_height
        top, bottom = heading + 20, heading + 161
        ET.SubElement(svg, "text", x=str(left), y=str(heading), style="font-size:16px;font-weight:bold").text = (
            f"{video.channel_title} ({video.analysis_rows} komentar)"
        )
        if rows.empty:
            ET.SubElement(svg, "text", x=str(left), y=str(top + 38)).text = "Tidak ada komentar yang lolos cleaning."
            continue
        for tick in range(0, ceiling + 1, tick_step):
            y = bottom - tick / ceiling * (bottom - top)
            ET.SubElement(svg, "line", x1=str(left), y1=str(y), x2=str(right), y2=str(y), stroke="#cbd5e1")
            ET.SubElement(svg, "text", x=str(left - 9), y=str(y + 4),
                          style="font-size:12px;text-anchor:end").text = str(tick)
        slot = (right - left) / len(rows)
        tick_indices = set(range(0, len(rows), max(1, (len(rows) + 5) // 6)))
        if len(rows) <= 8:
            tick_indices.add(len(rows) - 1)
        for index, row in enumerate(rows.itertuples(index=False)):
            period = getattr(row, period_column)
            x = left + (index + 0.5) * slot
            bar_height = row.total_comments / ceiling * (bottom - top)
            bar_width = min(56, slot * 0.75)
            if bar_height:
                bar = ET.SubElement(svg, "rect", x=str(x - bar_width / 2), y=str(bottom - bar_height),
                                    width=str(bar_width), height=str(bar_height), fill="#176985")
                ET.SubElement(bar, "title").text = f"{period}: {row.total_comments} komentar"
            if index in tick_indices:
                ET.SubElement(svg, "text", x=str(x), y=str(bottom + 19),
                              style="font-size:12px;text-anchor:middle").text = period
    ET.SubElement(svg, "text", x="22", y=str(height - 15), style="font-size:13px").text = note
    ET.ElementTree(svg).write(path, encoding="utf-8", xml_declaration=True)


def run(source, output):
    dataset, summary = load_inputs(source)
    profile, exclusions, monthly = summarize(dataset, summary)
    frames = summarize_frames(dataset, profile, summary["configuration"]["frames"])
    four_weeks = summarize_first_four_weeks(dataset)
    output.mkdir(parents=True, exist_ok=False)
    for filename, table in {
        "profil_dataset.csv": profile,
        "alasan_eksklusi.csv": exclusions,
        "volume_bulanan.csv": monthly,
        "profil_kategori_narasi.csv": frames,
        "volume_empat_minggu_pertama.csv": four_weeks,
    }.items():
        table.to_csv(output / filename, index=False, encoding="utf-8-sig")
    save_volume_chart(
        output / "volume_bulanan.svg", profile, monthly, "month_utc",
        "Volume komentar yang lolos cleaning per bulan UTC",
        "Rentang bulan berbeda per video. Bulan pertama dan terakhir bisa parsial.",
    )
    save_volume_chart(
        output / "volume_empat_minggu_pertama.svg", profile, four_weeks, "week_label",
        "Volume komentar pada empat minggu pertama setelah unggah",
        "Setiap minggu mencakup tujuh hari sejak unggah. Grafik menghitung komentar yang lolos cleaning.",
    )

    print(f"Komentar unik pada interim: {summary['total_unique_interim_rows']:,}")
    print(f"Komentar yang lolos cleaning: {len(dataset):,}")
    for video in profile.itertuples(index=False):
        print(f"- {video.channel_title}: {video.analysis_rows:,} komentar "
              f"({video.share_of_dataset_pct:.2f}% dari dataset gabungan)")
    print(f"Hasil analisis deskriptif: {output}")


def main():
    parser = argparse.ArgumentParser(description="Buat tabel dan grafik deskriptif dataset TK 3.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                        help="Folder keluaran skrip 06. Bawaan: data/processed/data_tk3.")
    parser.add_argument("--output", type=Path,
                        help="Folder hasil baru. Bawaan: subfolder deskriptif pada folder input.")
    args = parser.parse_args()
    source = args.input.resolve()
    output = args.output.resolve() if args.output else source / "deskriptif"
    try:
        run(source, output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Analisis deskriptif gagal: {error}\n")


if __name__ == "__main__":
    main()
