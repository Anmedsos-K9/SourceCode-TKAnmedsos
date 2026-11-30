r'''
Periksa keluaran skrip 06 dan buat ringkasan untuk Subbab 4.1.

Jalankan dari folder utama proyek di PowerShell:
    .\env\Scripts\python.exe .\scripts\07_validate_dataset.py

Input bawaan: data/processed/data_tk3.
Output bawaan: hasil_validasi_tk3.json di folder input.
Gunakan --input untuk dataset lain dan --output untuk nama laporan baru.
'''

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data" / "processed" / "data_tk3"
INTERIM_ROOT = ROOT / "data" / "interim"
BOOLEAN = {"True": True, "False": False}
REVIEW_DECISIONS = {"eligible", "exclude", "context_only", "uncertain"}


def read_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Kolom wajib tidak ditemukan di {path.name}: {', '.join(sorted(missing))}")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"Ada baris dengan jumlah kolom tidak sesuai di {path.name}.")
    return rows


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def utc_timestamp(value):
    try:
        timestamp = datetime.fromisoformat(value)
    except ValueError:
        return None
    return timestamp if timestamp.utcoffset() == timedelta(0) else None


def inspect_rows(rows, frames):
    checks = Counter(dict.fromkeys((
        "empty_required_values", "duplicate_comment_ids", "invalid_comment_types",
        "invalid_utc_timestamps", "comments_before_video_upload", "month_utc_mismatch",
        "invalid_parent_id", "inconsistent_parent_in_dataset", "invalid_frame_encoding",
        "frame_label_mismatch", "replies_without_parent_text", "comments_without_frame",
    ), 0))
    ids = {}
    videos = {}
    frame_columns = {frame: f"frame_{frame}" for frame in frames}
    for row in rows:
        video = videos.setdefault(row["video_id"], Counter())
        video["analysis_rows"] += 1
        comment_id = row["comment_id"]
        checks["empty_required_values"] += any(
            not row[field].strip() for field in ("comment_id", "video_id", "text_clean", "published_at")
        )
        checks["duplicate_comment_ids"] += comment_id in ids
        ids[comment_id] = row

        kind = row["comment_type"]
        if kind == "main":
            video["analysis_main"] += 1
            checks["invalid_parent_id"] += bool(row["parent_id"].strip())
        elif kind == "reply":
            video["analysis_replies"] += 1
            checks["invalid_parent_id"] += not row["parent_id"].strip() or row["parent_id"] == comment_id
            checks["replies_without_parent_text"] += not row["parent_text_clean"].strip()
        else:
            checks["invalid_comment_types"] += 1

        published = utc_timestamp(row["published_at"])
        uploaded = utc_timestamp(row["video_published_at"])
        if published is None or uploaded is None:
            checks["invalid_utc_timestamps"] += 1
        else:
            checks["comments_before_video_upload"] += published < uploaded
            checks["month_utc_mismatch"] += published.strftime("%Y-%m") != row["published_month_utc"]

        values = {frame: row[column] for frame, column in frame_columns.items()}
        if any(value not in BOOLEAN for value in values.values()):
            checks["invalid_frame_encoding"] += 1
            continue
        detected = {frame for frame, value in values.items() if BOOLEAN[value]}
        recorded = set(filter(None, row["narrative_frame"].split(";")))
        checks["frame_label_mismatch"] += detected != recorded
        checks["comments_without_frame"] += not detected
        video.update({f"frame_{frame}": 1 for frame in detected})
        video["low_relevance_confidence"] += row["relevance_confidence"] == "low"

    for row in rows:
        if row["comment_type"] != "reply":
            continue
        parent = ids.get(row["parent_id"])
        # A parent may be outside the analysis dataset because it was filtered out.
        if parent is not None and (parent["video_id"] != row["video_id"] or parent["comment_type"] != "main"):
            checks["inconsistent_parent_in_dataset"] += 1
    return ids, videos, checks


def inspect_sample(folder, ids, videos, frames, issues):
    sample = read_csv(
        folder / "sampel_validasi_tk3.csv",
        ["comment_id", "video_id", "include_in_analysis", "narrative_frame", "exclusion_reason"],
    )
    sample_by_id = {r["comment_id"]: r for r in sample}
    if len(sample_by_id) != len(sample) or "" in sample_by_id:
        issues.append("Sampel validasi memiliki ID kosong atau duplikat.")
    if any(
        row["video_id"] not in videos
        or row["include_in_analysis"] not in BOOLEAN
        or (row["include_in_analysis"] == "True") != (row["comment_id"] in ids)
        or (row["comment_id"] in ids and any(
            ids[row["comment_id"]][field] != row[field] for field in ("video_id", "narrative_frame")
        ))
        for row in sample
    ):
        issues.append("Status inklusi, ID video, atau label kategori pada sampel tidak cocok dengan dataset.")

    counts = Counter(row["video_id"] for row in sample)
    audit_path = folder / "validasi_manual_tk3.csv"
    if not audit_path.is_file():
        return counts, {"status": "audit_file_not_found", "reviewed_rows": 0}

    audit = read_csv(
        audit_path,
        ["comment_id", "video_id", "automatic_included", "automatic_frames", "review_decision", "review_frames"],
    )
    decisions = {"included": Counter(), "excluded": Counter()}
    compared = changed = 0
    seen = set()
    for row in audit:
        comment_id = row["comment_id"]
        original = sample_by_id.get(comment_id)
        decision = row["review_decision"]
        revised = set(filter(None, row["review_frames"].split(";")))
        if (
            comment_id in seen or original is None or original["video_id"] != row["video_id"]
            or original["include_in_analysis"] != row["automatic_included"]
            or original["narrative_frame"] != row["automatic_frames"]
            or decision not in REVIEW_DECISIONS or revised - frames
        ):
            issues.append(f"Baris audit tidak cocok dengan sampel atau skema: {comment_id}.")
            continue
        seen.add(comment_id)
        included = row["automatic_included"] == "True"
        decisions["included" if included else "excluded"][decision] += 1
        if included and decision == "eligible":
            compared += 1
            changed += revised != set(filter(None, row["automatic_frames"].split(";")))
    return counts, {
        "status": "existing_audit_summarized",
        "reviewed_rows": len(seen),
        "decisions_by_automatic_status": decisions,
        "included_relevant_rows_compared": compared,
        "included_relevant_rows_with_frame_difference": changed,
        "note": "Angka menggambarkan sampel yang ditelaah. Skrip merangkum keputusan yang sudah tercatat.",
    }


def validate(folder, interim_root):
    if not (folder / "SUCCESS").is_file():
        raise ValueError(f"Folder belum memiliki penanda SUCCESS dari skrip 06: {folder}")
    summary = read_json(folder / "ringkasan_tk3.json")
    frames = set(summary["configuration"]["frames"])
    rows = read_csv(folder / "dataset_tk3.csv", [
        "comment_id", "video_id", "text_clean", "published_at", "video_published_at", "published_month_utc",
        "comment_type", "parent_id", "parent_text_clean", "narrative_frame", "relevance_confidence",
        *[f"frame_{name}" for name in frames],
    ])
    ids, observed, checks = inspect_rows(rows, frames)
    warnings_only = {"replies_without_parent_text", "comments_without_frame"}
    issues = [f"{key}: {count} baris" for key, count in checks.items() if count and key not in warnings_only]
    warnings = [f"{key}: {checks[key]} baris" for key in sorted(warnings_only) if checks[key]]
    videos = {video["video_id"]: video for video in summary["videos"]}
    if len(videos) != len(summary["videos"]) or set(observed) - set(videos):
        issues.append("Daftar video berbeda antara dataset dan ringkasan skrip 06.")
    if not rows or len(rows) != summary["total_analysis_rows"]:
        issues.append("Jumlah baris analisis tidak cocok dengan ringkasan skrip 06.")
    if sum(v["unique_comments"] for v in videos.values()) != summary["total_unique_interim_rows"]:
        issues.append("Jumlah komentar unik per video tidak cocok dengan total interim.")

    sample_counts, audit = inspect_sample(folder, ids, videos, frames, issues)
    if sum(sample_counts.values()) != summary["total_validation_sample_rows"]:
        issues.append("Jumlah sampel tidak cocok dengan ringkasan skrip 06.")

    by_video = []
    for video_id, video in videos.items():
        expected = ("analysis_rows", "analysis_main", "analysis_replies")
        counts = observed.get(video_id, Counter())
        if any(counts[key] != video[key] for key in expected):
            issues.append(f"Jumlah komentar utama atau balasan tidak cocok untuk {video_id}.")
        if sum(video["excluded_by_reason"].values()) != video["unique_comments"] - counts["analysis_rows"]:
            issues.append(f"Jumlah eksklusi tidak cocok untuk {video_id}.")
        if sample_counts[video_id] != video["validation_sample_rows"]:
            issues.append(f"Jumlah sampel tidak cocok untuk {video_id}.")
        if any(counts[f"frame_{frame}"] != video["frame_counts_multilabel"].get(frame) for frame in frames):
            issues.append(f"Jumlah kategori tidak cocok untuk {video_id}.")

        session = video["interim_session"]
        if Path(session).name != session or session in {"", ".", ".."}:
            raise ValueError(f"Nama sesi interim tidak valid untuk {video_id}.")
        interim_path = interim_root / session / "summary.json"
        pagination = reply_differences = None
        if interim_path.is_file():
            interim = read_json(interim_path)
            pagination = interim["pagination_chains_validated"]
            reply_differences = interim["parents_with_reply_count_difference"]
            if interim["video_id"] != video_id or interim["total_unique_comments"] != video["unique_comments"]:
                issues.append(f"ID video atau jumlah komentar berbeda dari catatan interim untuk {video_id}.")
            if pagination is not True:
                issues.append(f"Pagination belum tervalidasi untuk {video_id}.")
            if reply_differences:
                warnings.append(f"Selisih jumlah balasan untuk {video_id}: {reply_differences} komentar induk.")
        else:
            warnings.append(f"Ringkasan interim tidak tersedia untuk memeriksa pagination {video_id}.")
        by_video.append({
            "video_id": video_id,
            "video_title": video["video_title"],
            "raw_entries": video["raw_entries"],
            "unique_interim_comments": video["unique_comments"],
            "duplicate_observations_removed": video["raw_entries"] - video["unique_comments"],
            "analysis_rows": counts["analysis_rows"],
            "main_comments": counts["analysis_main"],
            "replies": counts["analysis_replies"],
            "low_relevance_confidence": counts["low_relevance_confidence"],
            "validation_sample_rows": sample_counts[video_id],
            "pagination_chains_validated": pagination,
            "parents_with_reply_count_difference": reply_differences,
        })

    return {
        "validation_passed": not issues,
        "analysis_rows": len(rows),
        "unique_interim_comments": summary["total_unique_interim_rows"],
        "duplicate_observations_removed": sum(v["duplicate_observations_removed"] for v in by_video),
        "low_relevance_confidence": sum(v["low_relevance_confidence"] for v in by_video),
        "validation_sample_rows": sum(sample_counts.values()),
        "row_checks": checks,
        "by_video": by_video,
        "manual_audit": audit,
        "issues": issues,
        "warnings": warnings,
    }


def main():
    parser = argparse.ArgumentParser(description="Periksa hasil skrip 06 dan buat ringkasan untuk Subbab 4.1.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Folder keluaran skrip 06.")
    parser.add_argument("--output", type=Path, help="Lokasi file JSON baru. Bawaan: hasil_validasi_tk3.json.")
    args = parser.parse_args()
    output = args.output or args.input / "hasil_validasi_tk3.json"
    try:
        report = validate(args.input, INTERIM_ROOT)
        with output.open("x", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2)
            file.write("\n")
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Validasi gagal: {error}\n")

    print(f"Jumlah baris analisis: {report['analysis_rows']:,}")
    print(f"Baris telaah sampel tercatat: {report['manual_audit']['reviewed_rows']:,}")
    for warning in report["warnings"]:
        print(f"Catatan: {warning}")
    for issue in report["issues"]:
        print(f"Masalah: {issue}")
    print(f"Laporan validasi: {output}")
    return 0 if report["validation_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
