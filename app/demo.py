"""Démo Gradio BTL Studio — pipeline complet.

Lancer : python app/demo.py            (local)
         python app/demo.py --share    (Colab : génère un lien public *.gradio.live)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import gradio as gr
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from btl_studio.pipeline import BTLStudio  # noqa: E402
from btl_studio.placement import box_from_sliders  # noqa: E402

STUDIO: BTLStudio | None = None
STATE: dict = {}


def studio() -> BTLStudio:
    global STUDIO
    if STUDIO is None:
        STUDIO = BTLStudio()
    return STUDIO


def fiche_from(cat, nom, couleur, matiere, dims, prix) -> dict:
    f = {"nom": nom, "categorie": cat, "couleur": couleur, "matiere": matiere,
         "dimensions_cm": dims, "prix_mad": prix}
    return {k: v for k, v in f.items() if v not in (None, "", 0)}


def prepare(scene, furniture, placement_mode, instruction, cx, base_y, width,
            cat, nom, couleur, matiere, dims, prix):
    if scene is None or furniture is None:
        raise gr.Error("Charge une photo de pièce et une photo de meuble.")
    t = time.time()
    fiche = fiche_from(cat, nom, couleur, matiere, dims, prix)
    box = None if placement_mode == "Instruction texte" else box_from_sliders(scene.size, cx, base_y, width)
    res = studio().prepare(scene, furniture, box=box, instruction=instruction, width_pct=width, fiche=fiche)
    STATE.update(res=res, fiche=fiche)
    floor = None
    if res.analysis.floor_mask is not None:
        floor = Image.fromarray((res.analysis.floor_mask * 255).astype("uint8"))
    info = f"**Placement :** {res.placement_info} · boîte {res.placement.box} · {time.time() - t:.1f} s"
    return res.analysis.depth_image, floor, res.placement.mask, res.baseline, res.harmonized, info


def generate(mode, n, seed, steps):
    if "res" not in STATE:
        raise gr.Error("Lance d'abord l'étape 1 (Préparer).")
    t = time.time()
    res = studio().generate(STATE["res"], mode=mode, num_variants=int(n), seed=int(seed), steps=int(steps))
    out = Path("outputs") / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    res.baseline.save(out / "baseline.png")
    for i, v in enumerate(res.variants):
        v.save(out / f"variante_{i + 1}.png")
    return res.variants, f"{len(res.variants)} variante(s) en {time.time() - t:.0f} s · sauvegardées dans `{out}`"


def content(gallery_sel, langue):
    if "res" not in STATE or not STATE["res"].variants:
        raise gr.Error("Génère d'abord les variantes (étape 2).")
    img = STATE["res"].variants[int(gallery_sel or 0)]
    c = studio().content(img, STATE.get("fiche"), langue)
    md = (f"### Description produit\n{c.description_produit}\n\n### Légende réseaux sociaux\n"
          f"{c.legende_reseaux}\n\n{' '.join(c.hashtags)}\n\n*Ambiance : {c.ambiance}*")
    return md


def load_examples() -> list[list]:
    """Exemples tirés de data/eval.csv (créé par scripts/download_samples.py)."""
    import csv

    root = Path(__file__).resolve().parents[1]
    path = root / "data" / "eval.csv"
    if not path.exists():
        return []
    out = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        s, f = root / r["scene"], root / r["furniture"]
        if s.exists() and f.exists():
            out.append([str(s), str(f), float(r["cx"]), float(r["base_y"]), float(r["width"]), r["categorie"]])
    return out


def build() -> gr.Blocks:
    with gr.Blocks(title="BTL Studio") as demo:
        gr.Markdown("# BTL Studio\nIntégration générative de mobilier + contenu marketing · Home BTL")
        with gr.Row():
            scene = gr.Image(type="pil", label="Photo de la pièce", height=320)
            furniture = gr.Image(type="pil", label="Photo du meuble (fond blanc ou PNG détouré)",
                                 image_mode="RGBA", height=320)
        with gr.Accordion("Fiche produit (utilisée pour le prompt et le texte)", open=False):
            with gr.Row():
                cat = gr.Dropdown(["canapé", "lit", "table", "chaise", "fauteuil", "armoire", "dressing",
                                   "table de nuit", "commode", "buffet", "meuble tv"], value="canapé",
                                  label="Catégorie", allow_custom_value=True)
                nom = gr.Textbox(label="Nom")
                couleur = gr.Textbox(label="Couleur")
                matiere = gr.Textbox(label="Matière")
                dims = gr.Textbox(label="Dimensions (cm)")
                prix = gr.Number(label="Prix (MAD)", value=0)

        gr.Markdown("## 1. Placement")
        placement_mode = gr.Radio(["Curseurs", "Instruction texte"], value="Curseurs", label="Mode")
        instruction = gr.Textbox(label="Instruction", placeholder="ex. à droite du lit, devant la fenêtre")
        with gr.Row():
            cx = gr.Slider(0, 100, 50, step=1, label="Position horizontale (%)")
            base_y = gr.Slider(0, 100, 85, step=1, label="Contact avec le sol (% hauteur)")
            width = gr.Slider(5, 100, 35, step=1, label="Largeur du meuble (% image)")
        examples = load_examples()
        if examples:
            gr.Examples(examples, [scene, furniture, cx, base_y, width, cat],
                        label="Exemples (cliquer pour charger, puis Préparer)")
        btn_prep = gr.Button("Préparer", variant="secondary")
        info = gr.Markdown()
        with gr.Row():
            depth = gr.Image(label="Profondeur", height=220)
            floor = gr.Image(label="Sol détecté", height=220)
            mask = gr.Image(label="Masque d'inpainting", height=220)
        with gr.Row():
            baseline = gr.Image(label="Baseline (copier-coller)")
            harmonized = gr.Image(label="Harmonisé (couleur + ombre)")

        gr.Markdown("## 2. Intégration générative (SDXL + ControlNet Depth + IP-Adapter)")
        with gr.Row():
            mode = gr.Radio(["harmoniser", "affiner", "generer"], value="harmoniser", label="Mode")
            n = gr.Slider(1, 4, 2, step=1, label="Variantes")
            seed = gr.Number(42, label="Seed", precision=0)
            steps = gr.Slider(15, 50, 30, step=1, label="Étapes")
        btn_gen = gr.Button("Générer", variant="primary")
        gen_info = gr.Markdown()
        gallery = gr.Gallery(label="Variantes", columns=2, height=480)
        selected = gr.Number(0, visible=False, precision=0)
        gallery.select(lambda e: e.index, None, selected)

        gr.Markdown("## 3. Contenu marketing (Qwen2.5-VL)")
        langue = gr.Radio([("Français", "fr"), ("Darija", "ar"), ("Anglais", "en")], value="fr", label="Langue")
        btn_txt = gr.Button("Générer le texte de la variante sélectionnée")
        texte = gr.Markdown()

        fiche_inputs = [cat, nom, couleur, matiere, dims, prix]
        btn_prep.click(prepare, [scene, furniture, placement_mode, instruction, cx, base_y, width, *fiche_inputs],
                       [depth, floor, mask, baseline, harmonized, info])
        btn_gen.click(generate, [mode, n, seed, steps], [gallery, gen_info])
        btn_txt.click(content, [selected, langue], texte)
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    build().queue().launch(share=args.share, debug=True)
