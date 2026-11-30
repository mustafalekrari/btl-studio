import numpy as np
from PIL import Image, ImageDraw

from btl_studio.content_generation import parse_json_output
from btl_studio.evaluation import summarize
from btl_studio.grounding import parse_instruction, text_to_box
from btl_studio.harmonization import color_transfer, contact_shadow, harmonized_composite
from btl_studio.integration import _fit_sdxl, blend_outside_mask, build_prompt
from btl_studio.pipeline import BTLStudio
from btl_studio.placement import box_from_sliders, place_furniture
from btl_studio.scene_analysis import SceneAnalysis


def _scene():
    a = np.zeros((600, 800, 3), np.uint8)
    a[:350] = (220, 215, 205)
    a[350:] = (140, 110, 80)
    return Image.fromarray(a)


def _sofa():
    im = Image.new("RGB", (400, 200), "white")
    ImageDraw.Draw(im).rectangle([20, 40, 380, 190], fill=(60, 90, 140))
    return im


def test_parse_instruction():
    it = parse_instruction("Mets le canapé à droite du lit")
    assert it.side == "droite" and it.relation == "a_cote" and it.reference == "bed"
    assert parse_instruction("devant la fenêtre").relation == "devant"
    assert parse_instruction("au centre").side == "centre"


def test_text_to_box_respects_floor():
    floor = np.zeros((600, 800), bool)
    floor[350:] = True
    box, _ = text_to_box(_scene(), "à gauche", 200, floor)
    assert box[2] - box[0] == 200 and box[0] >= 0 and 350 <= box[3] < 600


def test_harmonization_keeps_alpha_and_darkens_floor():
    rgba = Image.new("RGBA", (100, 50), (60, 90, 140, 255))
    out = color_transfer(rgba, _scene(), 0.5)
    assert out.mode == "RGBA" and np.asarray(out)[..., 3].min() == 255
    sh = np.asarray(contact_shadow((800, 600), (300, 400, 500, 500)))
    assert sh[500, 400] > 50 and sh[100, 100] == 0
    comp = harmonized_composite(_scene(), rgba, (300, 450), (300, 450, 400, 500))
    assert comp.size == (800, 600)


def test_blend_preserves_background():
    src, gen = _scene(), Image.new("RGB", (800, 600), (255, 0, 0))
    mask = Image.new("L", (800, 600), 0)
    mask.paste(255, (300, 300, 500, 500))
    out = np.asarray(blend_outside_mask(src, gen, mask))
    assert (out[10, 10] == np.asarray(src)[10, 10]).all() and tuple(out[400, 400]) == (255, 0, 0)


def test_sdxl_size_and_prompt():
    w, h = _fit_sdxl((4032, 3024))
    assert w == 1024 and h % 8 == 0
    assert "sofa" in build_prompt({"categorie": "canapé", "couleur": "blue"})


def test_parse_json_output():
    txt = 'Voici : {"description_produit": "Beau canapé.", "legende_reseaux": "Craquez !", ' \
          '"hashtags": ["HomeBTL", "#deco"], "ambiance": "moderne"}'
    c = parse_json_output(txt)
    assert c.hashtags == ["#HomeBTL", "#deco"] and c.ambiance == "moderne"
    assert parse_json_output("pas de json #HomeBTL").hashtags == ["#HomeBTL"]


def test_summarize():
    s = summarize([{"methode": "a", "x": 1.0}, {"methode": "a", "x": 3.0}, {"methode": "b", "x": 0.5}])
    assert s["a"]["x"] == 2.0 and s["b"]["x"] == 0.5


class _FakeDepth:
    def __call__(self, img):
        d = np.tile(np.linspace(0, 1, img.size[1])[:, None], (1, img.size[0])).astype(np.float32)
        return SceneAnalysis(depth=d, depth_image=Image.fromarray((d * 255).astype(np.uint8)).convert("RGB"))


def test_prepare_with_fake_models():
    st = BTLStudio(use_segmentation=False)
    st._depth = _FakeDepth()

    class Boom:
        def __call__(self, *_):
            raise RuntimeError("pas de réseau")
    st._cut = Boom()  # force le repli fond blanc
    res = st.prepare(_scene(), _sofa(), box=box_from_sliders((800, 600), 50, 85, 40),
                     fiche={"categorie": "canapé"})
    x0, y0, x1, y1 = res.placement.box
    assert y1 == 510 and abs((x1 - x0) - 320) <= 2
    assert np.asarray(res.placement.mask).max() == 255
    assert res.harmonized.size == (800, 600) and "sofa" in res.prompt
