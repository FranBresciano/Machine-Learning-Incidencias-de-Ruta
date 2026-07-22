import pandas as pd
import shutil
import os

EXCEL_PATH = r"X:\CarpetaWindows\ORT\Tesis\ML\FotosCodigos.xlsx"
FOTOS_PATH = r"X:\CarpetaWindows\ORT\Tesis\ML\test\Con Codigo"
OUTPUT_PATH = r"X:\CarpetaWindows\ORT\Tesis\ML\Fotos\Categorias de Incidencias"

print("EXCEL:", EXCEL_PATH)
print("FOTOS:", FOTOS_PATH)
print("OUTPUT:", OUTPUT_PATH)
print("OUTPUT exists:", os.path.exists(OUTPUT_PATH))

# ── BUILD FOLDER LOOKUP MAP ────────────────────────────────────────────────────
# Key: folder name with spaces removed and ñ→n, lowercased  → Value: full path
# This handles Excel codes like "DefDef" matching folder "Def Def",
# "Accidente a Tercero" as a top-level category, etc.

def normalize(name):
    return name.replace(" ", "").replace("ñ", "n").replace("Ñ", "N").lower()

folder_map = {}

for entry in os.scandir(OUTPUT_PATH):
    if not entry.is_dir():
        continue
    # top-level category folder (e.g. "Accidente a Tercero")
    key = normalize(entry.name)
    folder_map.setdefault(key, entry.path)
    # class subfolders inside the category
    for sub in os.scandir(entry.path):
        if sub.is_dir():
            key = normalize(sub.name)
            folder_map.setdefault(key, sub.path)

print(f"Folder map built: {len(folder_map)} entries\n")

# ── LOAD TABLE ─────────────────────────────────────────────────────────────────
df = pd.read_excel(EXCEL_PATH)
CODE_COL = "Número incidencia"
TYPE_COL = "Código tema incidencia"

# ── PROCESS ────────────────────────────────────────────────────────────────────
not_found_file = []
not_found_folder = {}
moved = 0

for _, row in df.iterrows():
    code = str(row[CODE_COL]).strip()
    tipo = str(row[TYPE_COL]).strip()

    # find matching photo — filename starts with code + " - " or code + "-"
    matched = None
    for fname in os.listdir(FOTOS_PATH):
        if fname.startswith(code + " - ") or fname.startswith(code + "-"):
            matched = fname
            break

    if matched is None:
        not_found_file.append(code)
        continue

    dest_dir = folder_map.get(normalize(tipo))

    if dest_dir is None:
        not_found_folder[tipo] = not_found_folder.get(tipo, 0) + 1
        continue

    src = os.path.join(FOTOS_PATH, matched)
    dst = os.path.join(dest_dir, matched)
    shutil.move(src, dst)
    moved += 1

print(f"Done — moved: {moved}")
print(f"Files not in source folder: {len(not_found_file)}")

if not_found_folder:
    print(f"\nTipo codes with no matching folder ({len(not_found_folder)} unique):")
    for tipo, count in sorted(not_found_folder.items()):
        print(f"  '{tipo}' ({count} images)")
