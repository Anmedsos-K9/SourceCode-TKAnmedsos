"""Penamaan folder hasil dan pemilihan run untuk pipeline TK 3."""

import re
from datetime import datetime, timezone
from pathlib import Path


PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
DEFAULT_INPUT = PROCESSED / "data_tk3"
VERSION_SUFFIX = re.compile(r"_\d{8}T\d{6}_\d{6}Z")


def timestamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")


def versioned_output(base):
    """Buat folder baru <base>_<waktu UTC>."""
    base = Path(base).resolve()
    folder = base.with_name(f"{base.name}_{timestamp()}")
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def latest_run(path, marker, *, prefer_versioned=False):
    """Pilih folder langsung atau run terbaru yang memiliki penanda selesai."""
    path = Path(path).resolve()
    ready = (path / marker).exists()
    if ready and not prefer_versioned:
        return path

    candidates = sorted(
        folder for folder in path.parent.glob(f"{path.name}_*")
        if (folder / marker).exists()
        and (not prefer_versioned or VERSION_SUFFIX.fullmatch(folder.name[len(path.name):]))
    )
    if candidates:
        return candidates[-1]
    if ready:
        return path
    raise ValueError(f"Tidak ada run {path.name} atau {path.name}_<waktu> yang berisi {marker} di {path.parent}")


def resolve_dataset_run(folder=None):
    """Default memakai run berversi terbaru, dengan folder lama sebagai cadangan."""
    return latest_run(folder or DEFAULT_INPUT, "SUCCESS", prefer_versioned=folder is None)
