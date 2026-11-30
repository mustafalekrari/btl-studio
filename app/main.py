"""API BTL Studio (FastAPI). Lancer : uvicorn app.main:app --host 0.0.0.0 --port 8000"""
from __future__ import annotations

import base64
import io
import json

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import StreamingResponse
from PIL import Image

from btl_studio import __version__
from btl_studio.pipeline import BTLStudio
from btl_studio.placement import box_from_sliders

app = FastAPI(title="BTL Studio API", version=__version__)
_studio: BTLStudio | None = None


def studio() -> BTLStudio:
    global _studio
    if _studio is None:
        _studio = BTLStudio()
    return _studio


async def _img(f: UploadFile) -> Image.Image:
    return Image.open(io.BytesIO(await f.read()))


def _b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__}


@app.post("/depth")
async def depth(scene: UploadFile = File(...)):
    buf = io.BytesIO()
    studio().depth(await _img(scene)).depth_image.save(buf, format="PNG")
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/png")


@app.post("/generate")
async def generate(scene: UploadFile = File(...), furniture: UploadFile = File(...),
                   instruction: str | None = Form(None), cx: float = Form(50), base_y: float = Form(85),
                   width: float = Form(35), mode: str = Form("harmoniser"), variants: int = Form(1),
                   fiche: str = Form("{}"), with_content: bool = Form(False), langue: str = Form("fr")):
    """Pipeline complet. Renvoie les images en base64 (PNG) et, en option, le contenu marketing."""
    s, f = await _img(scene), await _img(furniture)
    fiche_d = json.loads(fiche or "{}")
    box = None if instruction else box_from_sliders(s.size, cx, base_y, width)
    res = studio().prepare(s, f, box=box, instruction=instruction, width_pct=width, fiche=fiche_d)
    studio().generate(res, mode=mode, num_variants=variants)
    body = {"placement": res.placement_info, "box": res.placement.box, "prompt": res.prompt,
            "baseline": _b64(res.baseline), "variants": [_b64(v) for v in res.variants]}
    if with_content:
        body["content"] = studio().content(res.variants[0], fiche_d, langue).to_dict()
    return body
