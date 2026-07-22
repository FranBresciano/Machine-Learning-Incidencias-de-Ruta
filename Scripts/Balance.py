import os

BASE = r"x:\CarpetaWindows\ORT\Tesis\ML\Fotos\Categorias de Incidencias"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp"}

def count_images(folder):
    return sum(
        1 for f in os.listdir(folder)
        if os.path.isfile(os.path.join(folder, f)) and os.path.splitext(f)[1].lower() in IMG_EXTS
    )

total = 0
lines = []

categories = sorted(d for d in os.listdir(BASE) if os.path.isdir(os.path.join(BASE, d)))

for cat in categories:
    cat_path = os.path.join(BASE, cat)
    subcats = sorted(d for d in os.listdir(cat_path) if os.path.isdir(os.path.join(cat_path, d)))
    cat_total = 0
    sub_lines = []

    root_count = count_images(cat_path)
    if root_count > 0:
        cat_total += root_count
        sub_lines.append(f"    {'(sin subcategoria)':<30} {root_count:>5} fotos")

    for sub in subcats:
        sub_path = os.path.join(cat_path, sub)
        count = count_images(sub_path)
        cat_total += count
        sub_lines.append(f"    {sub:<30} {count:>5} fotos")

    total += cat_total
    lines.append(f"\n{cat} [{cat_total} fotos]")
    lines.extend(sub_lines)

lines.append(f"\n{'='*50}")
lines.append(f"TOTAL: {total} fotos")

output = "\n".join(lines)
print(output)

with open("Balance.txt", "w", encoding="utf-8") as f:
    f.write(output)

print("\nBalance guardado en Balance.txt")
