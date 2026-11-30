"""Orchestration du pipeline BTL Studio.

Analyse de scène -> détourage -> placement -> harmonisation -> intégration générative -> contenu.
Les modèles sont chargés à la demande et mis en cache (un seul chargement par session).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from PIL import Image

from .config import load_config
from .harmonization import harmonized_composite
from .placement import Placement, place_furniture
from .scene_analysis import SceneAnalysis


@dataclass
class PipelineResult:
    analysis: SceneAnalysis
    furniture_rgba: Image.Image
    placement: Placement
    baseline: Image.Image                 # copier-coller naïf
    harmonized: Image.Image               # + couleur + ombre (entrée de la diffusion)
    variants: list[Image.Image] = field(default_factory=list)
    prompt: str = ""
    placement_info: str = ""


class BTLStudio:
    def __init__(self, cfg: dict | None = None, use_segmentation: bool = True, use_ip_adapter: bool = True):
        self.cfg = cfg or load_config()
        self.use_segmentation = use_segmentation
        self.use_ip_adapter = use_ip_adapter
        self._depth = self._seg = self._cut = self._gen = self._ground = self._vlm = None

    # ---------- chargement paresseux ----------
    @property
    def depth(self):
        if self._depth is None:
            from .scene_analysis import DepthEstimator
            self._depth = DepthEstimator()
        return self._depth

    @property
    def segmenter(self):
        if self._seg is None and self.use_segmentation:
            from .scene_analysis import SceneSegmenter
            self._seg = SceneSegmenter()
        return self._seg

    @property
    def cutter(self):
        if self._cut is None:
            from .cutout import FurnitureCutout
            self._cut = FurnitureCutout()
        return self._cut

    @property
    def grounder(self):
        if self._ground is None:
            from .grounding import Grounder
            self._ground = Grounder()
        return self._ground

    @property
    def generator(self):
        if self._gen is None:
            from .integration import GenerativeIntegrator
            self.free_vlm()
            self._gen = GenerativeIntegrator(self.cfg, use_ip_adapter=self.use_ip_adapter)
        return self._gen

    @property
    def vlm(self):
        if self._vlm is None:
            import torch
            from .content_generation import ContentGenerator
            if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 20 * 1024**3:
                self.free_generator()  # GPU 16 Go : SDXL et le VLM ne tiennent pas ensemble
            self._vlm = ContentGenerator()
        return self._vlm

    def free_generator(self):
        if self._gen is not None:
            self._gen.unload()
            self._gen = None

    def free_vlm(self):
        if self._vlm is not None:
            self._vlm.unload()
            self._vlm = None

    # ---------- étapes ----------
    def cutout(self, furniture: Image.Image) -> Image.Image:
        import numpy as np

        if furniture.mode == "RGBA" and np.asarray(furniture.getchannel("A")).min() < 250:
            return furniture  # PNG déjà détouré
        try:
            return self.cutter(furniture)[0]
        except Exception as e:  # noqa: BLE001
            print(f"[BiRefNet indisponible : {e!r}] -> détourage fond blanc")
            return white_background_cutout(furniture)

    def analyze(self, scene: Image.Image) -> SceneAnalysis:
        from .scene_analysis import analyze_scene

        seg = None
        if self.use_segmentation:
            try:
                seg = self.segmenter
            except Exception as e:  # noqa: BLE001
                print(f"[OneFormer indisponible : {e!r}] -> sans segmentation")
                self.use_segmentation = False
        return analyze_scene(scene, self.depth, seg)

    def prepare(self, scene: Image.Image, furniture: Image.Image, box=None, instruction: str | None = None,
                width_pct: float = 35.0, fiche: dict | None = None) -> PipelineResult:
        """Tout sauf la diffusion : rapide, sert aussi de baseline."""
        from .integration import build_prompt

        scene = scene.convert("RGB")
        analysis = self.analyze(scene)
        rgba = self.cutout(furniture)
        info = "boîte manuelle"
        if box is None:
            from .grounding import text_to_box
            width_px = int(scene.size[0] * width_pct / 100)
            box, info = text_to_box(scene, instruction or "au centre", width_px,
                                    analysis.floor_mask, self.grounder if instruction else None)

        p = place_furniture(scene, rgba, box)
        g = self.cfg["generation"]
        harm = harmonized_composite(scene, p.item, p.paste_xy, p.box, g["color_strength"], g["shadow_opacity"])
        return PipelineResult(analysis=analysis, furniture_rgba=rgba, placement=p, baseline=p.composite,
                              harmonized=harm, prompt=build_prompt(fiche), placement_info=info)

    def generate(self, res: PipelineResult, mode: str | None = None, num_variants: int | None = None,
                 seed: int | None = None, steps: int | None = None) -> PipelineResult:
        res.variants = self.generator(res.harmonized, res.placement.mask, res.analysis.depth_image,
                                      res.furniture_rgba, res.prompt,
                                      mode=mode or self.cfg["generation"]["mode"],
                                      num_variants=num_variants, seed=seed, steps=steps)
        return res

    def content(self, image: Image.Image, fiche: dict | None = None, langue: str = "fr"):
        return self.vlm(image, fiche, langue)


def white_background_cutout(img: Image.Image) -> Image.Image:
    """Repli : fond blanc/clair des photos catalogue -> transparent."""
    import numpy as np

    rgb = np.asarray(img.convert("RGB")).astype(np.int16)
    alpha = np.where(rgb.min(axis=2) > 235, 0, 255).astype(np.uint8)
    out = img.convert("RGB")
    out.putalpha(Image.fromarray(alpha))
    bbox = out.getchannel("A").getbbox()
    return out.crop(bbox) if bbox else out
