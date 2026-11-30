"""Étape 5 — Contenu marketing à partir de l'image finale (VLM Qwen2.5-VL).

Le VLM voit l'image générée ET reçoit la fiche produit réelle : il décrit la mise en scène
sans inventer de caractéristiques (dimensions, matière, prix viennent de la fiche).
"""
from __future__ import annotations

import gc
import json
import re
from dataclasses import asdict, dataclass, field

from PIL import Image

from .config import get_device, load_config

LANGUES = {"fr": "français", "ar": "arabe marocain (darija) en lettres arabes", "en": "anglais"}

PROMPT = """Tu es le community manager de Home BTL, une marque marocaine de mobilier.
Regarde la photo : le meuble présenté a été intégré dans cette pièce.
Fiche produit (seules informations factuelles autorisées) : {fiche}

Rédige en {langue} :
1. "description_produit" : 2 à 3 phrases pour la fiche e-commerce, mettant en valeur le meuble dans ce décor.
2. "legende_reseaux" : une légende Instagram/Facebook de 2 phrases maximum, ton chaleureux, avec un appel à l'action.
3. "hashtags" : 6 à 8 hashtags pertinents (inclure #HomeBTL).
4. "ambiance" : 3 à 5 mots décrivant le style de la pièce.

N'invente aucun prix, dimension ou matière absents de la fiche.
Réponds UNIQUEMENT avec un objet JSON contenant ces 4 clés."""


@dataclass
class MarketingContent:
    description_produit: str = ""
    legende_reseaux: str = ""
    hashtags: list[str] = field(default_factory=list)
    ambiance: str = ""
    brut: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def parse_json_output(text: str) -> MarketingContent:
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            tags = d.get("hashtags", [])
            if isinstance(tags, str):
                tags = re.findall(r"#\w+", tags)
            return MarketingContent(
                description_produit=str(d.get("description_produit", "")).strip(),
                legende_reseaux=str(d.get("legende_reseaux", "")).strip(),
                hashtags=[t if t.startswith("#") else f"#{t}" for t in tags],
                ambiance=str(d.get("ambiance", "")).strip(), brut=text)
        except json.JSONDecodeError:
            pass
    return MarketingContent(description_produit=text.strip(), hashtags=re.findall(r"#\w+", text), brut=text)


class ContentGenerator:
    def __init__(self, model_id: str | None = None, device: str | None = None, load_in_4bit: bool | None = None):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        mid = model_id or load_config()["models"]["vlm"]
        self.device = device or get_device()
        kwargs = {"torch_dtype": torch.float16 if self.device == "cuda" else torch.float32}
        if self.device == "cuda":
            kwargs["device_map"] = "auto"
            vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
            if load_in_4bit if load_in_4bit is not None else vram < 20:
                try:
                    from transformers import BitsAndBytesConfig
                    import bitsandbytes  # noqa: F401
                    kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
                except ImportError:
                    pass
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(mid, **kwargs).eval()
        if self.device != "cuda":
            self.model.to(self.device)
        # Limite la résolution vue par le VLM (mémoire)
        self.processor = AutoProcessor.from_pretrained(mid, min_pixels=256 * 28 * 28, max_pixels=768 * 28 * 28)

    def __call__(self, image: Image.Image, fiche: dict | None = None, langue: str = "fr",
                 max_new_tokens: int = 400) -> MarketingContent:
        import torch

        messages = [{"role": "user", "content": [
            {"type": "image", "image": image.convert("RGB")},
            {"type": "text", "text": PROMPT.format(
                fiche=json.dumps(fiche or {}, ensure_ascii=False), langue=LANGUES.get(langue, langue))},
        ]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image.convert("RGB")], return_tensors="pt", padding=True)
        inputs = inputs.to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True,
                                      temperature=0.7, top_p=0.9)
        answer = self.processor.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
        return parse_json_output(answer)

    def unload(self) -> None:
        import torch

        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def generate_content(image: Image.Image, fiche: dict | None = None, langue: str = "fr") -> MarketingContent:
    return ContentGenerator()(image, fiche, langue)
