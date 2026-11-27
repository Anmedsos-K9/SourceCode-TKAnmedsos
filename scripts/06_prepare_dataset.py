r'''
Gabungkan tiga keluaran cleaning TK 3 yang sudah tersedia di data/processed.

Jalankan dari folder utama proyek di PowerShell:
    .\env\Scripts\python.exe .\scripts\06_prepare_dataset.py --output .\data\processed\data_tk3

Gunakan nama folder output yang belum ada. Hasilnya mencakup dataset_tk3
dan sampel_validasi_tk3 dalam format CSV dan Parquet, serta ringkasan_tk3.json.
'''
import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
VIDEO_IDS = ("5dZ_lvDgevk", "IqwSb2hO1jE", "Lf5oqGOCRCM")
FRAMES = ["replacement", "use_at_work", "skills", "capability", "augmentation", "transformation"]
CONFIGURATION = {
    "relevance_scope": "work",
    "include_thread_context": False,
    "frames": FRAMES,
}
FRAME_COLUMNS = [f"frame_{frame}" for frame in FRAMES]
ANALYSIS_COLUMNS = [
    "video_id", "video_title", "channel_title", "video_published_at",
    "comment_id", "parent_id", "comment_type", "text_clean", "parent_text_clean",
    "published_at", "published_date_utc", "published_week_utc", "published_month_utc",
    "days_since_video_published", "narrative_frame", *FRAME_COLUMNS, "relevance_confidence",
]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def processed_sources():
    sources = {video_id: PROCESSED / f"cleaned_{video_id}_tk3" for video_id in VIDEO_IDS}
    missing = [folder.name for folder in sources.values() if not (folder / "SUCCESS").is_file()]
    if missing:
        raise ValueError(f"Keluaran cleaning TK 3 belum tersedia atau belum lengkap: {', '.join(missing)}")

    fingerprints = {}
    for video_id, folder in sources.items():
        manifest = read_json(folder / "manifest.json")
        arguments = manifest["arguments"]
        if arguments.get("video_id") != video_id or any(
            arguments.get(name) != value for name, value in CONFIGURATION.items()
        ):
            raise ValueError(f"Konfigurasi cleaning TK 3 tidak cocok di {folder.name}")
        fingerprints[folder.name] = (manifest.get("script_sha256"), manifest.get("rules_sha256"))

    if len(set(fingerprints.values())) != 1 or any(not all(value) for value in fingerprints.values()):
        raise ValueError("Versi skrip atau aturan cleaning berbeda di antara keluaran TK 3.")
    return sources, next(iter(fingerprints.values()))


def build_dataset(output):
    sources, (script_sha256, rules_sha256) = processed_sources()
    import pandas as pd

    tables, samples, video_stats = [], [], []
    for video_id, cleaned in sources.items():
        summary = read_json(cleaned / "summary.json")
        table = pd.read_parquet(cleaned / "comments_analysis.parquet", columns=ANALYSIS_COLUMNS)
        audit = pd.read_parquet(
            cleaned / "comments_all_flagged.parquet",
            columns=["comment_id", "include_in_analysis", "exclusion_reason"],
        )
        included_ids = audit.loc[audit["include_in_analysis"], "comment_id"]
        if (
            not table["video_id"].eq(video_id).all()
            or len(audit) != summary["unique_comments"]
            or len(table) != summary["analysis_rows"]
            or len(included_ids) != len(table)
            or set(included_ids) != set(table["comment_id"])
        ):
            raise ValueError(f"Dataset dan catatan audit tidak cocok untuk {video_id}")

        sample = pd.read_csv(
            cleaned / "validation_sample.csv", dtype={"comment_id": "string"}, keep_default_na=False
        )
        sample.insert(0, "video_id", video_id)
        sample = sample.merge(audit, on="comment_id", how="left", validate="one_to_one")
        if sample["include_in_analysis"].isna().any():
            raise ValueError(f"Ada ID sampel yang tidak ditemukan di audit untuk {video_id}")

        tables.append(table)
        samples.append(sample)
        video_stats.append({
            "video_id": video_id,
            "video_title": str(table["video_title"].iloc[0]) if not table.empty else None,
            "interim_session": summary["interim_session"],
            "cleaning_folder": cleaned.name,
            "raw_entries": summary["raw_entries"],
            "unique_comments": summary["unique_comments"],
            "analysis_rows": summary["analysis_rows"],
            "analysis_main": summary["analysis_main"],
            "analysis_replies": summary["analysis_replies"],
            "validation_sample_rows": len(sample),
            "excluded_by_reason": summary["distributions"]["exclusion_reason"],
            "frame_counts_multilabel": summary["distributions"]["narrative_frame_in_analysis"],
            "monthly_counts_observed": summary["distributions"]["analysis_by_month"],
        })

    dataset = pd.concat(tables, ignore_index=True).sort_values(
        ["published_at", "video_id", "comment_id"], ignore_index=True
    )
    required = ["comment_id", "video_id", "published_at", "text_clean", "comment_type"]
    if (
        dataset.empty or dataset[required].isna().any().any()
        or dataset["comment_id"].duplicated().any()
        or dataset["text_clean"].str.strip().eq("").any()
        or str(dataset["published_at"].dt.tz) != "UTC"
    ):
        raise ValueError("Dataset gabungan gagal pemeriksaan struktur")

    validation = pd.concat(samples, ignore_index=True)
    artifacts = {
        "dataset_tk3": dataset,
        "sampel_validasi_tk3": validation,
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, frame in artifacts.items():
        parquet_path = output / f"{name}.parquet"
        frame.to_parquet(parquet_path, index=False)
        pd.testing.assert_frame_equal(pd.read_parquet(parquet_path), frame)
        frame.to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")

    summary = {
        "status": "validated_structure_pending_manual_annotation",
        "configuration": CONFIGURATION,
        "script_sha256": script_sha256,
        "rules_sha256": rules_sha256,
        "total_unique_interim_rows": sum(item["unique_comments"] for item in video_stats),
        "total_analysis_rows": len(dataset),
        "total_validation_sample_rows": len(validation),
        "videos": video_stats,
    }
    (output / "ringkasan_tk3.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output / "SUCCESS").write_text("TK 3 dataset completed.\n", encoding="utf-8")
    print(f"Dataset TK 3 selesai: {len(dataset):,} komentar di {output}")


def main():
    parser = argparse.ArgumentParser(
        description="Periksa dan gabungkan tiga keluaran processed TK 3 yang sudah tersedia."
    )
    parser.add_argument(
        "--output", type=Path, required=True,
        help="Folder hasil baru, misalnya data/processed/tk3_local.",
    )
    args = parser.parse_args()
    try:
        build_dataset(args.output.resolve())
    except (OSError, ImportError, KeyError, ValueError) as error:
        parser.exit(1, f"Persiapan TK 3 gagal: {error}\n")


if __name__ == "__main__":
    main()
