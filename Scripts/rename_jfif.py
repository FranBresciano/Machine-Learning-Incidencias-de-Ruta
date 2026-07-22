from pathlib import Path

SEARCH_ROOTS = [
    Path("Fotos") / "Categorias de Incidencias",
    Path("Fotos") / "Con Codigo",
]


def main():
    all_jfifs = []
    for root in SEARCH_ROOTS:
        if root.is_dir():
            all_jfifs.extend(root.rglob("*.jfif"))

    if not all_jfifs:
        print("No .jfif files found.")
        return

    print(f"Found {len(all_jfifs)} .jfif files. Renaming to .jpg...")

    renamed = 0
    skipped = 0
    for src in all_jfifs:
        dst = src.with_suffix(".jpg")
        if dst.exists():
            print(f"  SKIP (target exists): {src.name}")
            skipped += 1
        else:
            src.rename(dst)
            renamed += 1

    print(f"\nDone. Renamed: {renamed}  |  Skipped (conflict): {skipped}")


if __name__ == "__main__":
    main()
