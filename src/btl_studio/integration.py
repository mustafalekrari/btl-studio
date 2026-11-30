"""Étape 4 — Intégration générative : SDXL Inpainting + ControlNet Depth + IP-Adapter.

- ControlNet Depth impose la géométrie de la pièce (perspective, plans).
- IP-Adapter conditionne la génération sur l'image du meuble (identité produit).
- Le point de départ est le composite harmonisé : avec strength < 1 (mode « harmoniser »),
  la diffusion corrige lumière, bords et ombres sans réinventer le meuble.
- Les pixels hors masque sont recopiés depuis l'image source : la scène est préservée (F7).
"""
from __future__ import annotations

import gc

import numpy as np
from PIL import Image

from .config import get_device

NEGATIVE_PROMPT = ("blurry, distorted, deformed furniture, floating object, wrong perspective, "
                   "duplicate, extra legs, cartoon, painting, low quality, watermark, text")

MODES = {
    # strength : part du composite re-bruitée par la diffusion
    "harmoniser": 0.45,   # garde le meuble réel, corrige lumière/ombres/bords (défaut)
    "affiner": 0.65,      # plus de liberté, identité portée surtout par IP-Adapter
    "generer": 0.95,      # le meuble est quasi re-généré (comparaison / ablation)
}


def _fit_sdxl(size: tuple[int, int], long_side: int = 1024) -> tuple[int, int]:
    w, h = size
    s = long_side / max(w, h)
    return max(512, int(w * s) // 8 * 8), max(512, int(h * s) // 8 * 8)


def _on_white(rgba: Image.Image) -> Image.Image:
    bg = Image.new("RGB", rgba.size, (255, 255, 255))
    bg.paste(rgba, (0, 0), rgba.convert("RGBA"))
    return bg


def blend_outside_mask(source: Image.Image, generated: Image.Image, mask: Image.Image) -> Image.Image:
    """Résultat = source hors masque, généré dans le masque (bord progressif)."""
    a = np.asarray(mask.convert("L").resize(source.size), dtype=np.float32)[..., None] / 255.0
    s = np.asarray(source.convert("RGB"), dtype=np.float32)
    g = np.asarray(generated.convert("RGB").resize(source.size, Image.LANCZOS), dtype=np.float32)
    return Image.fromarray(np.clip(s * (1 - a) + g * a, 0, 255).astype(np.uint8))


class GenerativeIntegrator:
    def __init__(self, cfg: dict, device: str | None = None, use_ip_adapter: bool = True,
                 cpu_offload: bool | None = None):
        import torch
        from diffusers import AutoencoderKL, ControlNetModel, StableDiffusionXLControlNetInpaintPipeline

        self.cfg = cfg
        self.gen_cfg = cfg["generation"]
        self.device = device or get_device()
        m = cfg["models"]
        dtype = torch.float16 if self.device == "cuda" else torch.float32

        controlnet = ControlNetModel.from_pretrained(m["controlnet_depth"], torch_dtype=dtype)
        # Le VAE SDXL d'origine produit des NaN (images noires) en fp16 : on utilise la version corrigée
        vae = AutoencoderKL.from_pretrained(m["vae"], torch_dtype=dtype)
        kwargs = dict(controlnet=controlnet, vae=vae, torch_dtype=dtype)
        try:
            self.pipe = StableDiffusionXLControlNetInpaintPipeline.from_pretrained(
                m["inpainting"], variant="fp16" if dtype == torch.float16 else None, **kwargs)
        except (OSError, ValueError):
            self.pipe = StableDiffusionXLControlNetInpaintPipeline.from_pretrained(m["inpainting"], **kwargs)

        self.use_ip_adapter = use_ip_adapter
        if use_ip_adapter:
            ip = m["ip_adapter"]
            self.pipe.load_ip_adapter(ip["repo"], subfolder=ip["subfolder"], weight_name=ip["weight"])
            self.pipe.set_ip_adapter_scale(self.gen_cfg["ip_adapter_scale"])

        if self.device == "cuda":
            vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
            if cpu_offload if cpu_offload is not None else vram < 20:
                self.pipe.enable_model_cpu_offload()
            else:
                self.pipe.to("cuda")
        else:
            self.pipe.to(self.device)

    def __call__(self, init: Image.Image, mask: Image.Image, depth: Image.Image,
                 furniture: Image.Image, prompt: str, mode: str = "harmoniser",
                 num_variants: int | None = None, seed: int | None = None,
                 strength: float | None = None, steps: int | None = None) -> list[Image.Image]:
        import torch

        g = self.gen_cfg
        n = num_variants or g["num_variants"]
        seed = g["seed"] if seed is None else seed
        w, h = _fit_sdxl(init.size, g["resolution"])

        call = dict(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            image=init.convert("RGB").resize((w, h), Image.LANCZOS),
            mask_image=mask.convert("L").resize((w, h), Image.BILINEAR),
            control_image=depth.convert("RGB").resize((w, h), Image.BILINEAR),
            width=w, height=h,
            strength=strength if strength is not None else MODES[mode],
            num_inference_steps=steps or g["num_inference_steps"],
            guidance_scale=g["guidance_scale"],
            controlnet_conditioning_scale=g["controlnet_conditioning_scale"],
            num_images_per_prompt=n,
            generator=[torch.Generator("cpu").manual_seed(seed + i) for i in range(n)],
        )
        if self.use_ip_adapter:
            call["ip_adapter_image"] = _on_white(furniture)

        images = self.pipe(**call).images
        return [blend_outside_mask(init, im, mask) for im in images]

    def unload(self) -> None:
        import torch

        del self.pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def build_prompt(fiche: dict | None = None, room: str | None = None) -> str:
    """Prompt anglais (SDXL) à partir de la fiche produit."""
    cat_en = {"canapé": "sofa", "canape": "sofa", "lit": "bed", "table": "dining table",
              "chaise": "chair", "fauteuil": "armchair", "armoire": "wardrobe", "dressing": "wardrobe",
              "table de nuit": "nightstand", "commode": "chest of drawers", "buffet": "sideboard",
              "meuble tv": "tv stand", "bibliothèque": "bookshelf"}
    f = fiche or {}
    cat = cat_en.get(str(f.get("categorie", "")).lower(), "piece of furniture")
    details = " ".join(str(f[k]) for k in ("couleur", "matiere") if f.get(k))
    where = f" in a {room}" if room else " in a living room"
    return (f"a {details + ' ' if details else ''}{cat}{where}, professional interior photography, "
            "realistic natural lighting, soft contact shadows on the floor, correct perspective, "
            "photorealistic, high detail, 8k")
