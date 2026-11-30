"""Évaluation quantitative : baseline vs harmonisé vs pipeline complet (+ ablation sans IP-Adapter).

Entrée : un CSV (par défaut data/eval.csv) avec les colonnes
    scene,furniture,cx,base_y,width,categorie,couleur,matiere
(cx, base_y, width en % de l'image, comme dans la démo).

Usage :
    python scripts/evaluate.py --csv data/eval.csv --steps 25 --ablation
Sorties : outputs/eval/<horodatage>/resultats.csv, resume.json et les images.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from btl_studio.evaluation import ClipScorer, Dinov2Similarity, background_preservation_lpips, summarize  # noqa: E402
from btl_studio.pipeline import BTLStudio  # noqa: E402
from btl_studio.placement import box_from_sliders  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "data" / "eval.csv"))
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--mode", default="harmoniser")
    ap.add_argument("--ablation", action="store_true", help="ajoute la variante sans IP-Adapter")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    rows_in = list(csv.DictReader(open(args.csv, encoding="utf-8")))
    if args.limit:
        rows_in = rows_in[: args.limit]
    out = ROOT / "outputs" / "eval" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    studio = BTLStudio()
    dino, clip = Dinov2Similarity(), ClipScorer()
    results, prepared = [], []

    for i, r in enumerate(rows_in):
        scene = Image.open(ROOT / r["scene"]).convert("RGB")
        furniture = Image.open(ROOT / r["furniture"])
        fiche = {k: r[k] for k in ("categorie", "couleur", "matiere") if r.get(k)}
        box = box_from_sliders(scene.size, float(r["cx"]), float(r["base_y"]), float(r["width"]))
        res = studio.prepare(scene, furniture, box=box, fiche=fiche)
        prepared.append((i, scene, res))

        t = time.time()
        studio.generate(res, mode=args.mode, num_variants=1, steps=args.steps)
        dt = time.time() - t
        outputs = {"baseline": res.baseline, "harmonise": res.harmonized, "pipeline": res.variants[0]}
        for name, img in outputs.items():
            img.save(out / f"{i:03d}_{name}.png")
            results.append({
                "id": i, "methode": name, "scene": r["scene"], "furniture": r["furniture"],
                "fidelite_dinov2": dino(res.furniture_rgba, img, res.placement.box),
                "lpips_hors_masque": background_preservation_lpips(scene, img, res.placement.mask),
                "clipscore": clip(img, res.prompt),
                "latence_s": dt if name == "pipeline" else 0.0,
            })
        print(f"[{i + 1}/{len(rows_in)}] {r['scene']} + {r['furniture']} : {dt:.0f} s")

    if args.ablation:  # même scènes, IP-Adapter désactivé
        studio.free_generator()
        studio.use_ip_adapter = False
        for i, scene, res in prepared:
            t = time.time()
            studio.generate(res, mode=args.mode, num_variants=1, steps=args.steps)
            img = res.variants[0]
            img.save(out / f"{i:03d}_sans_ip_adapter.png")
            results.append({
                "id": i, "methode": "sans_ip_adapter", "scene": rows_in[i]["scene"],
                "furniture": rows_in[i]["furniture"],
                "fidelite_dinov2": dino(res.furniture_rgba, img, res.placement.box),
                "lpips_hors_masque": background_preservation_lpips(scene, img, res.placement.mask),
                "clipscore": clip(img, res.prompt), "latence_s": time.time() - t,
            })

    with open(out / "resultats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    resume = summarize(results)
    json.dump(resume, open(out / "resume.json", "w"), indent=2, ensure_ascii=False)

    print(f"\nRésultats : {out}")
    print(f"{'méthode':<18}{'DINOv2 ↑':>10}{'LPIPS ↓':>10}{'CLIP ↑':>9}")
    for m, d in resume.items():
        print(f"{m:<18}{d['fidelite_dinov2']:>10.3f}{d['lpips_hors_masque']:>10.4f}{d['clipscore']:>9.1f}")


if __name__ == "__main__":
    main()
