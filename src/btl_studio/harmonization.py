"""Étape 3 — Harmonisation avant diffusion : couleurs du meuble alignées sur la scène + ombre de contact.

Approche classique, déterministe et rapide. Elle donne à SDXL un point de départ cohérent
(lumière et ombre plausibles) que la diffusion affine ensuite. IC-Light reste une extension.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageFilter


def _lab(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)


def color_transfer(furniture_rgba: Image.Image, scene: Image.Image, strength: float = 0.5) -> Image.Image:
    """Transfert de Reinhard partiel en LAB : rapproche luminance et teinte du meuble de celles
    de la scène. strength=0 : inchangé ; 1 : statistiques de la scène (trop fort pour un produit)."""
    rgba = np.asarray(furniture_rgba.convert("RGBA"))
    rgb, alpha = rgba[..., :3], rgba[..., 3]
    fg = alpha > 127
    if fg.sum() < 50:
        return furniture_rgba

    src = _lab(rgb)
    ref = _lab(np.asarray(scene.convert("RGB")))
    s_mean, s_std = src[fg].mean(0), src[fg].std(0) + 1e-6
    r_mean, r_std = ref.reshape(-1, 3).mean(0), ref.reshape(-1, 3).std(0) + 1e-6

    # On garde la couleur propre du produit (a, b) plus fortement que sa luminance (L)
    w = np.array([strength, strength * 0.3, strength * 0.3], dtype=np.float32)
    target_mean = s_mean + w * (r_mean - s_mean)
    target_std = s_std + w * (r_std - s_std)
    out = (src - s_mean) / s_std * target_std + target_mean
    out = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return Image.fromarray(np.dstack([out, alpha]), "RGBA")


def contact_shadow(size: tuple[int, int], box: tuple[int, int, int, int],
                   opacity: float = 0.45, height_ratio: float = 0.12) -> Image.Image:
    """Ombre de contact : ellipse floutée sous la base du meuble. Renvoie un masque L (0-255)."""
    W, H = size
    x0, y0, x1, y1 = box
    bw = x1 - x0
    sh = max(6, int(bw * height_ratio))
    shadow = Image.new("L", (W, H), 0)
    from PIL import ImageDraw

    ImageDraw.Draw(shadow).ellipse([x0 - bw * 0.04, y1 - sh * 0.6, x1 + bw * 0.04, y1 + sh * 0.6],
                                   fill=int(255 * opacity))
    return shadow.filter(ImageFilter.GaussianBlur(max(3, sh // 2)))


def harmonized_composite(scene: Image.Image, furniture_rgba: Image.Image,
                         paste_xy: tuple[int, int], box: tuple[int, int, int, int],
                         color_strength: float = 0.5, shadow_opacity: float = 0.45) -> Image.Image:
    """Scène + ombre de contact + meuble recoloré, collé en paste_xy."""
    base = np.asarray(scene.convert("RGB")).astype(np.float32)
    sh = np.asarray(contact_shadow(scene.size, box, shadow_opacity), dtype=np.float32)[..., None] / 255.0
    shaded = Image.fromarray(np.clip(base * (1 - sh), 0, 255).astype(np.uint8))
    item = color_transfer(furniture_rgba, scene, color_strength)
    shaded.paste(item, paste_xy, item)
    return shaded


def harmonize(image: Image.Image, mask: Image.Image) -> Image.Image:
    """Compatibilité avec l'ancienne interface : pas de post-traitement supplémentaire."""
    return image
