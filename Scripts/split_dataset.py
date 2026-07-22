import random
import shutil
from pathlib import Path

SOURCE = Path("Fotos") / "Dataset"
SPLITS = {
    "train": 0.70,
    "val":   0.15,
    "test":  0.15,
}
SEED = 42
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SMALL_CLASS_THRESHOLD = 10
TRAIN_WARN_THRESHOLD  = 10


def collect_images(class_dir: Path) -> list[Path]:
    return sorted(
        f for f in class_dir.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    )


def split_images(images: list[Path], rng: random.Random) -> dict[str, list[Path]]:
    n = len(images)
    shuffled = images[:]
    rng.shuffle(shuffled)

    if n < SMALL_CLASS_THRESHOLD:
        # guarantee at least 1 in val and 1 in test
        test  = [shuffled[-1]]
        val   = [shuffled[-2]] if n >= 2 else []
        train = shuffled[:-2] if n >= 2 else shuffled[:-1]
    else:
        n_test  = max(1, round(n * SPLITS["test"]))
        n_val   = max(1, round(n * SPLITS["val"]))
        n_train = n - n_val - n_test
        train = shuffled[:n_train]
        val   = shuffled[n_train:n_train + n_val]
        test  = shuffled[n_train + n_val:]

    return {"train": train, "val": val, "test": test}


def clear_outputs(roots: list[Path]) -> bool:
    existing = [p for p in roots if p.exists()]
    if not existing:
        return True
    print("The following output folders already exist and will be cleared:")
    for p in existing:
        print(f"  {p}/")
    answer = input("Clear them and proceed? (y/n): ").strip().lower()
    if answer != "y":
        print("Aborted.")
        return False
    for p in existing:
        shutil.rmtree(p)
        print(f"  Cleared {p}/")
    return True


def main():
    if not SOURCE.is_dir():
        raise FileNotFoundError(f"'{SOURCE}' not found. Run from the ML/ directory.")

    output_roots = {split: Path("Fotos") / split for split in SPLITS}

    if not clear_outputs(list(output_roots.values())):
        return

    rng = random.Random(SEED)
    class_dirs = sorted(d for d in SOURCE.iterdir() if d.is_dir())

    summary: list[dict] = []
    total_copied = 0

    for class_dir in class_dirs:
        images = collect_images(class_dir)
        if not images:
            continue

        label = class_dir.name
        assignment = split_images(images, rng)

        counts = {}
        for split, files in assignment.items():
            dst_dir = output_roots[split] / label
            dst_dir.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy2(f, dst_dir / f.name)
            counts[split] = len(files)

        n = len(images)
        total_copied += n
        summary.append({
            "label":  label,
            "total":  n,
            "train":  counts["train"],
            "val":    counts["val"],
            "test":   counts["test"],
        })

    # ── Summary table ──────────────────────────────────────────────────────────
    col_w = 20
    print(f"\n{'─'*78}")
    print(f"  {'Class':<{col_w}} {'Total':>6}  {'Train':>6} {'Val':>5} {'Test':>5}  "
          f"{'Tr%':>5} {'Va%':>5} {'Te%':>5}")
    print(f"  {'─'*col_w} {'─'*6}  {'─'*6} {'─'*5} {'─'*5}  {'─'*5} {'─'*5} {'─'*5}")

    sum_total = sum_train = sum_val = sum_test = 0
    for row in summary:
        n = row["total"]
        tr, va, te = row["train"], row["val"], row["test"]
        print(f"  {row['label']:<{col_w}} {n:>6}  {tr:>6} {va:>5} {te:>5}  "
              f"{tr/n*100:>4.0f}% {va/n*100:>4.0f}% {te/n*100:>4.0f}%")
        sum_total += n; sum_train += tr; sum_val += va; sum_test += te

    print(f"  {'─'*col_w} {'─'*6}  {'─'*6} {'─'*5} {'─'*5}  {'─'*5} {'─'*5} {'─'*5}")
    print(f"  {'TOTAL':<{col_w}} {sum_total:>6}  {sum_train:>6} {sum_val:>5} {sum_test:>5}  "
          f"{sum_train/sum_total*100:>4.0f}% {sum_val/sum_total*100:>4.0f}% "
          f"{sum_test/sum_total*100:>4.0f}%")
    print(f"{'─'*78}")
    print(f"\n  Images copied : {total_copied}")
    print(f"  Classes       : {len(summary)}")
    for split, root in output_roots.items():
        print(f"  {split:<6} → {root}/")

    # ── Warnings ───────────────────────────────────────────────────────────────
    warnings = [r for r in summary if r["train"] < TRAIN_WARN_THRESHOLD]
    if warnings:
        print(f"\n  ⚠  Classes with fewer than {TRAIN_WARN_THRESHOLD} train images "
              f"(consider augmentation):")
        for r in warnings:
            print(f"     {r['label']:<{col_w}}  train={r['train']}")


if __name__ == "__main__":
    main()
