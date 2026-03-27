from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_DATA_DIR = Path("data")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Normaliza nombres legacy con hash a nombres canonicos basados en DOI."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directorio raiz de datos del proyecto.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Ejecuta los cambios. Sin este flag, solo muestra el plan.",
    )
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=None,
        help="Directorio donde archivar archivos legacy con hash si ya existe un canonico.",
    )
    return parser.parse_args()


def canonicalize_name(name: str) -> str:
    if "__doi-" in name:
        prefix, suffix = name.split("__", 1)
        return suffix
    return name


def resolve_archive_dir(data_dir: Path, archive_dir: Path | None) -> Path:
    return archive_dir or (data_dir / "_legacy_hashed_names")


def archive_path(archive_root: Path, original_path: Path, relative_root: Path) -> Path:
    return archive_root / original_path.relative_to(relative_root)


def normalize_claim_files(
    claims_dir: Path, archive_root: Path, data_dir: Path, apply: bool
) -> dict[str, int]:
    renamed = 0
    archived_duplicates = 0
    skipped = 0

    for path in sorted(claims_dir.glob("*__doi-*.claims.json")):
        target = claims_dir / canonicalize_name(path.name)
        if target == path:
            skipped += 1
            continue

        if target.exists():
            if apply:
                archive_target = archive_path(archive_root, path, data_dir)
                archive_target.parent.mkdir(parents=True, exist_ok=True)
                if archive_target.exists():
                    raise SystemExit(f"Ya existe un archivo archivado en {archive_target}")
                path.rename(archive_target)
            archived_duplicates += 1
            continue

        if apply:
            path.rename(target)
        renamed += 1

    return {
        "claims_renamed": renamed,
        "claims_archived_duplicates": archived_duplicates,
        "claims_skipped": skipped,
    }


def normalize_filtered_dirs(
    filtered_dir: Path, archive_root: Path, data_dir: Path, apply: bool
) -> dict[str, int]:
    renamed_dirs = 0
    renamed_files = 0
    archived_duplicates = 0

    for legacy_dir in sorted(path for path in filtered_dir.iterdir() if path.is_dir()):
        canonical_dir_name = canonicalize_name(legacy_dir.name)
        target_dir = filtered_dir / canonical_dir_name

        if canonical_dir_name == legacy_dir.name:
            continue

        if not target_dir.exists():
            if apply:
                legacy_dir.rename(target_dir)
            renamed_dirs += 1
            continue

        for legacy_file in sorted(legacy_dir.iterdir()):
            if not legacy_file.is_file():
                continue

            target_file = target_dir / canonicalize_name(legacy_file.name)
            if target_file.exists():
                if apply:
                    archive_target = archive_path(archive_root, legacy_file, data_dir)
                    archive_target.parent.mkdir(parents=True, exist_ok=True)
                    if archive_target.exists():
                        raise SystemExit(f"Ya existe un archivo archivado en {archive_target}")
                    legacy_file.rename(archive_target)
                archived_duplicates += 1
                continue

            if apply:
                legacy_file.rename(target_file)
            renamed_files += 1

        if apply:
            remaining = list(legacy_dir.iterdir())
            if remaining:
                archive_target_dir = archive_path(archive_root, legacy_dir, data_dir)
                archive_target_dir.parent.mkdir(parents=True, exist_ok=True)
                if archive_target_dir.exists():
                    raise SystemExit(f"Ya existe un directorio archivado en {archive_target_dir}")
                legacy_dir.rename(archive_target_dir)
                continue
            legacy_dir.rmdir()

    return {
        "filtered_dirs_renamed": renamed_dirs,
        "filtered_files_renamed": renamed_files,
        "filtered_archived_duplicates": archived_duplicates,
    }


def main() -> None:
    args = parse_args()
    claims_dir = args.data_dir / "claims"
    filtered_dir = args.data_dir / "filtered"
    archive_root = resolve_archive_dir(args.data_dir, args.archive_dir)

    if not claims_dir.exists() or not filtered_dir.exists():
        raise SystemExit(f"No se encontro la estructura esperada dentro de {args.data_dir}")

    summary = {
        "mode": "apply" if args.apply else "dry-run",
        "data_dir": str(args.data_dir),
        "archive_dir": str(archive_root),
    }
    summary.update(
        normalize_claim_files(
            claims_dir,
            archive_root=archive_root,
            data_dir=args.data_dir,
            apply=args.apply,
        )
    )
    summary.update(
        normalize_filtered_dirs(
            filtered_dir,
            archive_root=archive_root,
            data_dir=args.data_dir,
            apply=args.apply,
        )
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
