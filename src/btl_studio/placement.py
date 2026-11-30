"""Étape 2 — Placement : mise à l'échelle, composite initial et masque d'inpainting."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter


@dataclass
class Placement:
    composite: Image.Image          # scène + meuble collé (baseline naïve)
    mask: Image.Image               # zone que la diffusion peut modifier (meuble + bord + ombre)
    box: tuple[int, int, int, int]  # boîte réelle du meuble (x0, y0, x1, y1)
    item: Image.Image               # meuble RGBA redimensionné
    paste_xy: tuple[int, int]


def place_furniture(scene: Image.Image, furniture_rgba: Image.Image,
                    box: tuple[int, int, int, int], margin: int = 24) -> Placement:
    """Colle le meuble dans la boîte (x0, y0, x1, y1) en conservant ses proportions,
    centré horizontalement et posé sur le bas de la boîte (contact avec le sol)."""
    x0, y0, x1, y1 = box
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    fw, fh = furniture_rgba.size
    s = min(bw / fw, bh / fh)
    nw, nh = max(1, int(fw * s)), max(1, int(fh * s))
    item = furniture_rgba.convert("RGBA").resize((nw, nh), Image.LANCZOS)
    px, py = x0 + (bw - nw) // 2, y1 - nh

    composite = scene.convert("RGB").copy()
    composite.paste(item, (px, py), item)
    real_box = (px, py, px + nw, py + nh)
    return Placement(composite=composite, mask=inpaint_mask(scene.size, item, (px, py), real_box, margin),
                     box=real_box, item=item, paste_xy=(px, py))


def inpaint_mask(size: tuple[int, int], item: Image.Image, paste_xy: tuple[int, int],
                 box: tuple[int, int, int, int], margin: int = 24) -> Image.Image:
    """Silhouette dilatée + bande sous le meuble pour laisser la diffusion dessiner l'ombre."""
    alpha = Image.new("L", size, 0)
    alpha.paste(item.getchannel("A"), paste_xy)
    k = 2 * (margin // 2) + 1
    mask = alpha.point(lambda p: 255 if p > 10 else 0).filter(ImageFilter.MaxFilter(k))
    x0, y0, x1, y1 = box
    band = Image.new("L", size, 0)
    band.paste(255, (max(0, x0 - margin), max(0, y1 - margin),
                     min(size[0], x1 + margin), min(size[1], y1 + margin * 2)))
    m = np.maximum(np.asarray(mask), np.asarray(band))
    return Image.fromarray(m).filter(ImageFilter.GaussianBlur(4))


def box_from_sliders(size: tuple[int, int], cx_pct: float, base_pct: float, width_pct: float
                     ) -> tuple[int, int, int, int]:
    W, H = size
    bw = int(W * width_pct / 100)
    xc, yb = int(W * cx_pct / 100), int(H * base_pct / 100)
    return max(0, xc - bw // 2), 0, min(W, xc + bw // 2), yb


def width_from_depth(depth: np.ndarray, anchor_xy: tuple[int, int], real_width_cm: float,
                     ref_px_per_cm_near: float, image_width: int) -> int:
    """Largeur en pixels proportionnelle à la proximité au point de contact.
    ref_px_per_cm_near : pixels par cm pour un objet au premier plan (depth = 1), à calibrer."""
    x, y = anchor_xy
    d = float(depth[int(np.clip(y, 0, depth.shape[0] - 1)), int(np.clip(x, 0, depth.shape[1] - 1))])
    return int(min(image_width, real_width_cm * ref_px_per_cm_near * (0.25 + 0.75 * d)))
