"""Placement par instruction en langage naturel (F5).

Exemples : « à gauche », « au centre contre le mur », « à droite du lit », « devant la fenêtre ».
1. Analyse de l'instruction (règles FR) -> position (gauche/centre/droite) + objet de référence.
2. Grounding DINO localise l'objet de référence dans la photo.
3. La boîte cible est posée sur le sol à côté / devant cet objet.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .config import get_device, load_config

OBJETS = {  # français -> requête anglaise pour Grounding DINO
    "lit": "bed", "canape": "sofa", "fenetre": "window", "porte": "door", "table": "table",
    "chaise": "chair", "fauteuil": "armchair", "armoire": "wardrobe", "tele": "television",
    "television": "television", "tapis": "rug", "lampe": "lamp", "plante": "plant",
    "cheminee": "fireplace", "bureau": "desk", "commode": "dresser", "mur": "wall",
}


def _strip(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(c) != "Mn")


@dataclass
class Intent:
    side: str = "centre"            # gauche | centre | droite
    relation: str | None = None     # a_cote | devant | sous | None
    reference: str | None = None    # requête anglaise de l'objet de référence


def parse_instruction(text: str) -> Intent:
    t = _strip(text)
    it = Intent()
    if re.search(r"\bgauche\b", t):
        it.side = "gauche"
    elif re.search(r"\bdroite\b", t):
        it.side = "droite"
    if re.search(r"\b(a cote|pres|contre|a gauche d|a droite d)", t):
        it.relation = "a_cote"
    if re.search(r"\b(devant|en face)", t):
        it.relation = "devant"
    if re.search(r"\b(sous|en dessous)", t):
        it.relation = "sous"
    for fr, en in OBJETS.items():
        if re.search(rf"\b{fr}s?\b", t) and en != "wall":
            it.reference = en
            break
    return it


class Grounder:
    def __init__(self, model_id: str | None = None, device: str | None = None):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        mid = model_id or load_config()["models"]["grounding"]
        self.device = device or get_device()
        self.processor = AutoProcessor.from_pretrained(mid)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(mid).to(self.device).eval()

    def detect(self, image: Image.Image, query: str, threshold: float = 0.3):
        """Renvoie la boîte (x0, y0, x1, y1) la plus probable pour `query`, ou None."""
        import torch

        image = image.convert("RGB")
        inputs = self.processor(images=image, text=f"{query}.", return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        post = self.processor.post_process_grounded_object_detection
        try:  # l'argument a changé de nom selon les versions de transformers
            res = post(outputs, inputs.input_ids, threshold=threshold, text_threshold=threshold,
                       target_sizes=[image.size[::-1]])[0]
        except TypeError:
            res = post(outputs, inputs.input_ids, box_threshold=threshold, text_threshold=threshold,
                       target_sizes=[image.size[::-1]])[0]
        if len(res["scores"]) == 0:
            return None
        i = int(res["scores"].argmax())
        return tuple(int(v) for v in res["boxes"][i].tolist())


def text_to_box(scene: Image.Image, instruction: str, width_px: int,
                floor_mask: np.ndarray | None = None, grounder: Grounder | None = None,
                ) -> tuple[tuple[int, int, int, int], str]:
    """Renvoie (boîte cible, explication). La hauteur de la boîte est libre (le meuble garde ses
    proportions), seul le bas compte : c'est le point de contact au sol."""
    W, H = scene.size
    it = parse_instruction(instruction)
    xc = {"gauche": W * 0.25, "centre": W * 0.5, "droite": W * 0.75}[it.side]
    y_bottom = int(H * 0.88)
    why = f"position « {it.side} »"

    if it.reference and grounder is not None:
        ref = grounder.detect(scene, it.reference)
        if ref:
            rx0, ry0, rx1, ry1 = ref
            why = f"référence « {it.reference} » détectée en {ref}"
            if it.relation == "devant":
                xc, y_bottom = (rx0 + rx1) / 2, min(H - 1, ry1 + int(0.08 * H))
            elif it.relation == "sous":
                xc, y_bottom = (rx0 + rx1) / 2, ry1
            else:  # à côté : du côté demandé, sinon du côté le plus libre
                left_space, right_space = rx0, W - rx1
                go_left = it.side == "gauche" or (it.side == "centre" and left_space > right_space)
                xc = rx0 - width_px / 2 - 0.02 * W if go_left else rx1 + width_px / 2 + 0.02 * W
                y_bottom = ry1
        else:
            why += f" (référence « {it.reference} » non trouvée)"

    if floor_mask is not None and it.relation != "sous":
        col = np.where(floor_mask[:, int(np.clip(xc, 0, W - 1))])[0]
        if col.size:  # rester sur le sol visible
            y_bottom = int(np.clip(y_bottom, col.min() + 10, col.max()))

    xc = float(np.clip(xc, width_px / 2, W - width_px / 2))
    box = (int(xc - width_px / 2), 0, int(xc + width_px / 2), int(y_bottom))
    return box, why
