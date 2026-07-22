import hashlib
import shutil
from collections import Counter, defaultdict
from pathlib import Path

DATASET_ROOT = Path("Fotos") / "Categorias de Incidencias"
PLAN_PATH = Path("duplicates_plan.txt")
LOG_PATH = Path("duplicates_log.txt")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

def _normalize(name: str) -> str:
    return name.replace("ñ", "n").replace("Ñ", "N")


# ── Helpers ────────────────────────────────────────────────────────────────────

def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_images(root: Path):
    for f in root.rglob("*"):
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS:
            yield f


def rel(path: Path) -> Path:
    return path.relative_to(DATASET_ROOT)


# ── Duplicate detection ────────────────────────────────────────────────────────

def find_duplicates(root: Path):
    all_images = sorted(iter_images(root))
    total = len(all_images)
    print(f"Scanning {total} images...")

    hash_map: dict[str, list[Path]] = defaultdict(list)
    for i, img in enumerate(all_images, 1):
        if i % 500 == 0 or i == total:
            print(f"  Hashed {i}/{total}")
        hash_map[md5(img)].append(img)

    return {h: sorted(paths) for h, paths in hash_map.items() if len(paths) > 1}


def classify_groups(dup_groups: dict[str, list[Path]]):
    type1: list[list[Path]] = []  # same folder
    type2: list[list[Path]] = []  # different folders
    for paths in dup_groups.values():
        folders = {p.parent for p in paths}
        if len(folders) == 1:
            type1.append(paths)
        else:
            type2.append(paths)
    return type1, type2


# ── Resolution logic ───────────────────────────────────────────────────────────

def resolve_type1(group: list[Path]) -> tuple[Path, list[Path]]:
    keep = group[0]          # already sorted alphabetically
    delete = group[1:]
    return keep, delete


def resolve_type2(groups: list[list[Path]]) -> list[tuple[Path, list[Path]]]:
    # Count how many cross-class groups each folder appears in
    folder_freq: Counter = Counter()
    for group in groups:
        for p in group:
            folder_freq[p.parent] += 1

    resolved = []
    for group in groups:
        # Rank by global folder frequency (desc), then filename (asc) as tiebreak
        ranked = sorted(group, key=lambda p: (-folder_freq[p.parent], p.name))
        keep = ranked[0]
        delete = ranked[1:]
        resolved.append((keep, delete))
    return resolved


# ── Plan writer ────────────────────────────────────────────────────────────────

def write_plan(type1_groups, type2_resolved, folder_renames_found):
    lines = []
    lines.append("=" * 65)
    lines.append("DUPLICATES PLAN  (review before confirming)")
    lines.append("=" * 65)
    lines.append("")

    lines.append(f"── TYPE 1: Same-class duplicates ({len(type1_groups)} groups) ─────────")
    for group in type1_groups:
        keep, delete = resolve_type1(group)
        lines.append(f"\n  KEEP   {rel(keep)}")
        for d in delete:
            lines.append(f"  DELETE {rel(d)}")

    lines.append("")
    lines.append(f"── TYPE 2: Cross-class duplicates ({len(type2_resolved)} groups) ────────")
    for keep, delete in type2_resolved:
        lines.append(f"\n  KEEP   {rel(keep)}  [class: {keep.parent.name}]")
        for d in delete:
            lines.append(f"  DELETE {rel(d)}  [class: {d.parent.name}]")

    lines.append("")
    lines.append(f"── FOLDER RENAMES ({len(folder_renames_found)}) ──────────────────────────────")
    if folder_renames_found:
        for old, new in folder_renames_found:
            lines.append(f"  RENAME {old}  →  {new}")
    else:
        lines.append("  None found.")

    lines.append("")
    t1_deletes = sum(len(resolve_type1(g)[1]) for g in type1_groups)
    t2_deletes = sum(len(d) for _, d in type2_resolved)
    lines.append("── TOTALS ───────────────────────────────────────────────────")
    lines.append(f"  Files to delete : {t1_deletes + t2_deletes}")
    lines.append(f"  Folders to rename: {len(folder_renames_found)}")

    text = "\n".join(lines)
    PLAN_PATH.write_text(text, encoding="utf-8")
    return text


# ── Execution ──────────────────────────────────────────────────────────────────

def execute(type1_groups, type2_resolved, folder_renames_found):
    log_lines = []

    def log(msg):
        print(msg)
        log_lines.append(msg)

    log("── Type 1 deletions ──────────────────────────────────────────")
    for group in type1_groups:
        keep, to_delete = resolve_type1(group)
        log(f"  KEEP   {rel(keep)}")
        for d in to_delete:
            d.unlink()
            log(f"  DELETED {rel(d)}")

    log("\n── Type 2 deletions ──────────────────────────────────────────")
    for keep, to_delete in type2_resolved:
        log(f"  KEEP   {rel(keep)}  [{keep.parent.name}]")
        for d in to_delete:
            d.unlink()
            log(f"  DELETED {rel(d)}  [{d.parent.name}]")

    log("\n── Folder renames ────────────────────────────────────────────")
    if folder_renames_found:
        for old_path, new_path in folder_renames_found:
            shutil.move(str(old_path), new_path)
            log(f"  RENAMED {old_path.name}  →  {new_path.name}")
    else:
        log("  No folders to rename.")

    LOG_PATH.write_text("\n".join(log_lines), encoding="utf-8")


# ── Folder rename discovery ────────────────────────────────────────────────────

def find_folder_renames(root: Path) -> list[tuple[Path, Path]]:
    found = []
    for folder in root.rglob("*"):
        if folder.is_dir():
            new_name = _normalize(folder.name)
            if new_name != folder.name:
                found.append((folder, folder.parent / new_name))
    return found


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    if not DATASET_ROOT.is_dir():
        raise FileNotFoundError(f"'{DATASET_ROOT}' not found. Run from the ML/ directory.")

    dup_groups = find_duplicates(DATASET_ROOT)
    type1_groups, type2_groups = classify_groups(dup_groups)
    type2_resolved = resolve_type2(type2_groups)
    folder_renames_found = find_folder_renames(DATASET_ROOT)

    print(f"\nType 1 (same-class) groups : {len(type1_groups)}")
    print(f"Type 2 (cross-class) groups: {len(type2_groups)}")
    print(f"Folder renames found       : {len(folder_renames_found)}")

    write_plan(type1_groups, type2_resolved, folder_renames_found)
    print(f"\nPlan written to '{PLAN_PATH}'. Review it before continuing.")
    print("─" * 50)

    answer = input("Proceed? (y/n): ").strip().lower()
    if answer != "y":
        print("Aborted. No files were changed.")
        return

    execute(type1_groups, type2_resolved, folder_renames_found)

    t1_deleted = sum(len(resolve_type1(g)[1]) for g in type1_groups)
    t2_deleted = sum(len(d) for _, d in type2_resolved)
    print(f"\n── Summary ──────────────────────────────────────────────────")
    print(f"  Type 1 groups processed : {len(type1_groups)}  ({t1_deleted} files deleted)")
    print(f"  Type 2 groups processed : {len(type2_groups)}  ({t2_deleted} files deleted)")
    print(f"  Folders renamed         : {len(folder_renames_found)}")
    print(f"  Log saved to '{LOG_PATH}'")


if __name__ == "__main__":
    main()
