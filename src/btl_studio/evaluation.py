"""Métriques d'évaluation (section 9 du cahier des charges)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image

from .config import get_device, load_config


def _crop(img: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    return img.convert("RGB").crop(box)


@lru_cache(maxsize=1)
def _lpips():
    import lpips
    return lpips.LPIPS(net="alex", verbose=False)


def background_preservation_lpips(source: Image.Image, result: Image.Image, mask: Image.Image) -> float:
    """LPIPS hors masque — plus bas = scène mieux préservée (cible <= 0,05)."""
    import torch

    m = (np.asarray(mask.convert("L").resize(source.size)) < 128)[..., None]
    a = np.asarray(source.convert("RGB"), dtype=np.float32) * m
    b = np.asarray(result.convert("RGB").resize(source.size), dtype=np.float32) * m
    to_t = lambda x: torch.from_numpy(x / 127.5 - 1).permute(2, 0, 1)[None].float()  # noqa: E731
    with torch.no_grad():
        return float(_lpips()(to_t(a), to_t(b)))


class Dinov2Similarity:
    """Fidélité produit : cosinus entre embeddings DINOv2 (CLS) du meuble catalogue et du meuble inséré."""

    def __init__(self, model_id: str | None = None, device: str | None = None):
        from transformers import AutoImageProcessor, AutoModel

        mid = model_id or load_config()["models"]["dinov2"]
        self.device = device or get_device()
        self.proc = AutoImageProcessor.from_pretrained(mid)
        self.model = AutoModel.from_pretrained(mid).to(self.device).eval()

    def embed(self, img: Image.Image):
        import torch

        with torch.no_grad():
            out = self.model(**self.proc(images=img.convert("RGB"), return_tensors="pt").to(self.device))
        v = out.last_hidden_state[:, 0]
        return torch.nn.functional.normalize(v, dim=-1)

    def __call__(self, catalogue: Image.Image, result: Image.Image, box: tuple[int, int, int, int]) -> float:
        return float((self.embed(catalogue) * self.embed(_crop(result, box))).sum())


class ClipScorer:
    """Cohérence texte <-> image (CLIPScore, 0-100)."""

    def __init__(self, model_id: str | None = None):
        from torchmetrics.multimodal.clip_score import CLIPScore

        self.metric = CLIPScore(model_name_or_path=model_id or load_config()["models"]["clip"])

    def __call__(self, image: Image.Image, text: str) -> float:
        import torch

        t = torch.from_numpy(np.asarray(image.convert("RGB").resize((224, 224)))).permute(2, 0, 1)
        return float(self.metric(t, text[:300]).detach())


def summarize(rows: list[dict]) -> dict:
    """Moyennes par méthode (baseline / pipeline / ablations)."""
    out: dict[str, dict[str, float]] = {}
    for r in rows:
        d = out.setdefault(r["methode"], {})
        for k, v in r.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                d.setdefault(k, []).append(v)  # type: ignore[arg-type]
    return {m: {k: float(np.mean(v)) for k, v in d.items()} for m, d in out.items()}
