"""Télécharge des photos de test libres de droits (licence Unsplash) dans data/.

Usage : python scripts/download_samples.py
Les images sont redimensionnées (côté max 1536 px). Un fichier data/eval.csv de départ est créé.
"""
from __future__ import annotations

import csv
import io
import sys
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

# (nom de fichier, identifiant Unsplash, page source)
SCENES = [
    ("salon_vide_001.jpg", "vfIx29EsLHA"),     # empty living room — Grovemade
    ("piece_fenetre_002.jpg", "7ebJDMqjElU"),  # empty room with a large window — Lisa Anna
    ("piece_vide_003.jpg", "nphgNqnEyjk"),     # empty room — Israa Hilles
    ("piece_bibliotheque_004.jpg", "puEH-81OV50"),  # room with bookshelves — Interial Co.
]
FURNITURE = [
    ("canape_blanc.jpg", "kcxZ-YUZ8VE"),       # white couch on white floor — Kevin Shek
    ("canape_coussins.jpg", "17NCG_wOkMY"),    # white sofa with throw pillows — Vinicius Amano
    ("fauteuil_gris.jpg", "SoIVYqEgnRQ"),      # gray sofa chair — Joshua Lawrence
]
EVAL = [  # scène, meuble, cx, base_y, width, catégorie
    ("salon_vide_001.jpg", "canape_blanc.jpg", 50, 88, 45, "canapé"),
    ("piece_fenetre_002.jpg", "canape_coussins.jpg", 45, 90, 45, "canapé"),
    ("piece_vide_003.jpg", "fauteuil_gris.jpg", 60, 88, 25, "fauteuil"),
    ("piece_bibliotheque_004.jpg", "canape_blanc.jpg", 50, 90, 40, "canapé"),
]


def fetch(photo_id: str, dest: Path, max_side: int = 1536) -> bool:
    url = f"https://unsplash.com/photos/{photo_id}/download?force=true"
    try:
        r = requests.get(url, timeout=60, allow_redirects=True, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        img = Image.open(io.BytesIO(r.content)).convert("RGB")
        img.thumbnail((max_side, max_side), Image.LANCZOS)
        dest.parent.mkdir(parents=True, exist_ok=True)
        img.save(dest, quality=92)
        print(f"  [OK] {dest.relative_to(ROOT)}  {img.size}")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"  [!!] {photo_id} : {e}")
        return False


def main() -> None:
    print("Scènes :")
    ok_s = {n for n, pid in SCENES if fetch(pid, ROOT / "data" / "scenes" / n)}
    print("Meubles :")
    ok_f = {n for n, pid in FURNITURE if fetch(pid, ROOT / "data" / "furniture" / n)}

    rows = [r for r in EVAL if r[0] in ok_s and r[1] in ok_f]
    with open(ROOT / "data" / "eval.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scene", "furniture", "cx", "base_y", "width", "categorie", "couleur", "matiere"])
        for s, m, cx, by, wd, cat in rows:
            w.writerow([f"data/scenes/{s}", f"data/furniture/{m}", cx, by, wd, cat, "", ""])
    print(f"\n{len(ok_s)} scènes, {len(ok_f)} meubles, {len(rows)} lignes dans data/eval.csv")
    if not ok_s or not ok_f:
        print("\nUnsplash bloque les téléchargements automatiques depuis certains serveurs (erreur 403).\n"
              "Télécharge les photos à la main depuis https://unsplash.com/photos/<identifiant> "
              "(bouton « Download free ») et charge-les directement dans la démo.")


if __name__ == "__main__":
    main()
