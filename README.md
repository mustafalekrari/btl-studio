# BTL Studio

**IA générative multimodale pour l'intégration réaliste de mobilier dans des scènes réelles et la génération automatique de contenu**

Projet de fin de module — *IA générative textuelle et visuelle* · EMSI Casablanca, 5e année IA & Data
Auteur : Mustapha Lekrari · Cas d'application : Home BTL (mobilier)

[![Ouvrir la démo dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mustafalekrari/btl-studio/blob/main/notebooks/01_demo.ipynb)

📄 [Cahier des charges (PDF)](docs/cahier_des_charges.pdf) · 📓 [Journal de bord](docs/journal.md)

---

## Objectif

À partir d'une **photo de pièce** et d'une **photo de meuble** (catalogue Home BTL), produire :

1. une **image photoréaliste** où le meuble est intégré (perspective, échelle, lumière, ombres) ;
2. le **contenu marketing** associé (description produit, légende réseaux sociaux, hashtags).

## Architecture

```mermaid
flowchart TD
    A[Photo de la pièce] --> B[Analyse de scène<br/>Depth Anything V2 · OneFormer sol/murs]
    M[Photo du meuble] --> C[Détourage<br/>BiRefNet]
    T[Instruction texte<br/>optionnelle] --> G[Grounding<br/>Grounding DINO]
    B --> P[Placement<br/>boîte sur le sol + masque]
    C --> P
    G --> P
    P --> H[Harmonisation<br/>couleur LAB + ombre de contact]
    H --> I[Intégration générative<br/>SDXL Inpainting + ControlNet Depth + IP-Adapter]
    I --> O[Image finale<br/>fond hors masque préservé]
    O --> V[Contenu marketing<br/>Qwen2.5-VL + fiche produit]
```

## Avancement

| Jours | Tâche | Statut |
| --- | --- | --- |
| J1–J2 | Environnement GPU, démo Gradio, structure du pipeline | 🟢 Terminé |
| J3–J4 | Détourage, profondeur, segmentation sol/murs (F2, F3) | 🟢 Code terminé |
| J5–J7 | Placement + inpainting SDXL / ControlNet / IP-Adapter (F4, F6) — **jalon mi-parcours** | 🟡 Code terminé, tests GPU en cours |
| J8–J9 | Harmonisation couleur + ombres, placement par texte (F5, F7) | 🟡 Code terminé, tests GPU en cours |
| J10 | VLM : génération de contenu FR / darija / EN (F8) | 🟡 Code terminé, tests GPU en cours |
| J11–J12 | API FastAPI + interface, évaluation et ablations | 🟡 Code terminé, jeu de test à constituer |
| J13–J14 | Rapport, vidéo de démo, soutenance | ⚪ À faire |

Légende : ⚪ à faire · 🟡 en cours · 🟢 terminé

## Structure du dépôt

```
btl-studio/
├── configs/default.yaml        # identifiants des modèles et paramètres
├── data/                       # scènes et meubles (non versionnés, voir data/README.md)
├── docs/                       # cahier des charges, journal de bord, rapport
├── notebooks/00_setup_colab.ipynb
├── scripts/check_env.py        # vérification de l'environnement + test GPU
├── src/btl_studio/             # pipeline (un module par étape)
│   ├── scene_analysis.py       # profondeur + segmentation
│   ├── cutout.py               # détourage du meuble
│   ├── grounding.py            # texte -> zone cible
│   ├── placement.py            # masque + mise à l'échelle
│   ├── integration.py          # inpainting conditionné
│   ├── harmonization.py        # relighting + ombres
│   ├── content_generation.py   # VLM + LLM
│   ├── evaluation.py           # métriques
│   └── pipeline.py             # orchestration
├── app/                        # API FastAPI + démo
└── tests/
```

## Installation

### Option A — Google Colab / Kaggle (GPU recommandé)

Ouvrir `notebooks/00_setup_colab.ipynb` et exécuter les cellules (runtime GPU T4 ou mieux).

### Option B — Machine locale avec GPU NVIDIA (≥ 16 Go VRAM conseillés)

```bash
git clone https://github.com/mustafalekrari/btl-studio.git
cd btl-studio
conda env create -f environment.yml
conda activate btl-studio
pip install -e .
python scripts/check_env.py
```

Sans conda :

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install -e .
python scripts/check_env.py
```

## Utilisation

```bash
python app/demo.py --share                 # démo Gradio : Préparer -> Générer -> Texte
uvicorn app.main:app --port 8000           # API : POST /generate
python scripts/evaluate.py --csv data/eval.csv --ablation   # métriques (voir data/README.md)
pytest -q                                  # tests unitaires (sans GPU)
```

## Choix techniques notables

- **Mode « harmoniser » par défaut** (strength 0,45) : la diffusion part du meuble réel déjà posé et harmonisé ; elle corrige lumière, bords et ombre sans réinventer le produit. IP-Adapter renforce la fidélité.
- **Préservation de la scène** : après génération, les pixels hors masque sont recopiés depuis la photo source.
- **VAE fp16-fix** : le VAE SDXL d'origine produit des NaN (images noires) en fp16.
- **IC-Light → harmonisation classique** : IC-Light est un modèle SD 1.5 hors diffusers ; remplacé par un transfert de couleur LAB + ombre de contact, puis affinage SDXL. IC-Light reste une extension possible.
- **Qwen2.5-VL 3B en 4 bits** sur GPU 16 Go ; SDXL et le VLM sont chargés à tour de rôle.

## Licences des modèles

SDXL (OpenRAIL++) est la base retenue car compatible avec un usage commercial ultérieur. FLUX.1 [dev] (licence non commerciale) n'est utilisé qu'à titre de comparaison expérimentale.
