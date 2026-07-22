import shutil
from pathlib import Path

BASE = Path(r"X:\CarpetaWindows\ORT\Tesis\ML\Fotos")

MERGES = [
    # (clases a fusionar, nombre destino)
    (["BTB Des1", "BTB Des2"], "BTB Des"),
    (["BTB Fis1", "BTB Fis2"], "BTB Fis"),
    (["CMA Des1", "CMA Des2"], "CMA Des"),
    (["CMA Fis1"], "CMA Fis"),
    (["VDanC"],    "V Dan"),
]

for split in ["train", "val", "test"]:
    split_dir = BASE / split
    print(f"\n── {split.upper()} ──")

    for clases, destino in MERGES:
        dest_dir = split_dir / destino
        dest_dir.mkdir(exist_ok=True)

        for clase in clases:
            src_dir = split_dir / clase
            if not src_dir.exists():
                print(f"  ⚠ No encontrada: {clase}")
                continue

            fotos = list(src_dir.iterdir())
            for foto in fotos:
                dest_file = dest_dir / foto.name
                # evitar colisiones de nombre
                if dest_file.exists():
                    dest_file = dest_dir / f"{clase}_{foto.name}"
                shutil.move(str(foto), str(dest_file))

            src_dir.rmdir()
            print(f"  ✓ {clase} → {destino} ({len(fotos)} fotos)")

print("\nMerge completo.")
print("Clases resultantes:")
for clase in sorted((BASE / 'train').iterdir()):
    n = len(list(clase.iterdir()))
    print(f"  {clase.name:<20} {n:>4} fotos en train")