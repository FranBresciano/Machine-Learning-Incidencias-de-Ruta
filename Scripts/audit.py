import hashlib
from collections import defaultdict
from pathlib import Path

from PIL import Image, UnidentifiedImageError

DATASET_ROOT = Path("Fotos") / "Categorias de Incidencias"
REPORT_PATH = Path("audit_report.txt")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def iter_images(root: Path):
    for f in root.rglob("*"):
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS:
            yield f


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def has_non_ascii(name: str) -> bool:
    try:
        name.encode("ascii")
        return False
    except UnicodeEncodeError:
        return True


def audit(root: Path):
    all_images = list(iter_images(root))
    total = len(all_images)
    print(f"Found {total} images under '{root}'. Starting audit...\n")

    hash_map: dict[str, list[Path]] = defaultdict(list)
    corrupt: list[Path] = []
    images_per_class: dict[str, int] = defaultdict(int)

    for i, img_path in enumerate(all_images, 1):
        if i % 500 == 0 or i == total:
            print(f"  Processing {i}/{total}...")

        class_label = img_path.parent.name
        images_per_class[class_label] += 1

        digest = md5(img_path)
        hash_map[digest].append(img_path)

        try:
            with Image.open(img_path) as im:
                im.verify()
        except (UnidentifiedImageError, Exception):
            corrupt.append(img_path)

    duplicates = {h: paths for h, paths in hash_map.items() if len(paths) > 1}

    folder_issues: list[Path] = []
    for folder in root.rglob("*"):
        if folder.is_dir() and has_non_ascii(folder.name):
            folder_issues.append(folder)

    return images_per_class, duplicates, corrupt, folder_issues, total


def write_report(images_per_class, duplicates, corrupt, folder_issues, total):
    lines = []

    lines.append("=" * 60)
    lines.append("DATASET AUDIT REPORT")
    lines.append("=" * 60)
    lines.append("")

    # 1. Images per class
    lines.append("── IMAGES PER CLASS ─────────────────────────────────────")
    for class_name in sorted(images_per_class):
        lines.append(f"  {class_name:<35} {images_per_class[class_name]:>5}")
    lines.append(f"\n  Total images: {total}")
    lines.append("")

    # 2. Duplicates
    lines.append("── DUPLICATE IMAGES ──────────────────────────────────────")
    if duplicates:
        for digest, paths in sorted(duplicates.items()):
            lines.append(f"\n  Hash: {digest}")
            for p in paths:
                rel = p.relative_to(DATASET_ROOT)
                lines.append(f"    {rel}")
        dup_file_count = sum(len(v) for v in duplicates.values())
        lines.append(f"\n  Duplicate groups : {len(duplicates)}")
        lines.append(f"  Affected files   : {dup_file_count}")
    else:
        lines.append("  No duplicates found.")
    lines.append("")

    # 3. Corrupt files
    lines.append("── CORRUPT FILES ─────────────────────────────────────────")
    if corrupt:
        for p in corrupt:
            rel = p.relative_to(DATASET_ROOT)
            lines.append(f"  {rel}")
        lines.append(f"\n  Total corrupt files: {len(corrupt)}")
    else:
        lines.append("  No corrupt files found.")
    lines.append("")

    # 4. Folder encoding issues
    lines.append("── FOLDER ENCODING ISSUES ────────────────────────────────")
    if folder_issues:
        for f in folder_issues:
            lines.append(f"  {f}")
        lines.append(f"\n  Total problematic folders: {len(folder_issues)}")
    else:
        lines.append("  No non-ASCII folder names found.")
    lines.append("")

    # 5. Summary
    lines.append("── SUMMARY ───────────────────────────────────────────────")
    lines.append(f"  Total images scanned : {total}")
    lines.append(f"  Classes found        : {len(images_per_class)}")
    lines.append(f"  Duplicate groups     : {len(duplicates)}")
    lines.append(f"  Corrupt files        : {len(corrupt)}")
    lines.append(f"  Folder name issues   : {len(folder_issues)}")
    lines.append("")

    report_text = "\n".join(lines)
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    return report_text


def main():
    if not DATASET_ROOT.is_dir():
        raise FileNotFoundError(f"'{DATASET_ROOT}' not found. Run from the ML/ directory.")

    images_per_class, duplicates, corrupt, folder_issues, total = audit(DATASET_ROOT)

    print("\nWriting report...")
    report = write_report(images_per_class, duplicates, corrupt, folder_issues, total)

    print(f"\nReport saved to '{REPORT_PATH}'")
    print("\n── SUMMARY ───────────────────────────────────────────────")
    print(f"  Total images scanned : {total}")
    print(f"  Classes found        : {len(images_per_class)}")
    print(f"  Duplicate groups     : {len(duplicates)}")
    print(f"  Corrupt files        : {len(corrupt)}")
    print(f"  Folder name issues   : {len(folder_issues)}")


if __name__ == "__main__":
    main()
