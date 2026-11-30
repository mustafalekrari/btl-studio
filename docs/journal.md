# Journal de bord — BTL Studio

Une entrée par séance de travail : ce qui a été fait, résultats, problèmes, prochaine étape.

---

## J1 — 23/11/2026

**Fait**
- Validation du sujet et du cahier des charges avec l'encadrant
- Création du dépôt GitHub et de la structure du projet
- Fichiers d'environnement (`requirements.txt`, `environment.yml`) et notebook Colab de mise en place
- Démo Gradio `app/demo.py` + notebook `notebooks/01_demo.ipynb` (profondeur, détourage, placement baseline)
- Script `scripts/check_env.py` : vérification des dépendances, du GPU et test de profondeur (Depth Anything V2)

**Prochaine étape**
- Constituer le jeu de test : 40 photos de pièces, 15–20 meubles Home BTL
- État de l'art : inpainting conditionné, IP-Adapter, IC-Light, approches de virtual staging

---

## J3–J10 — 30/11/2026

**Fait (code)**
- Segmentation sol/murs (OneFormer ADE20K) et pose du meuble sur le sol détecté
- Harmonisation : transfert de couleur LAB + ombre de contact
- Intégration générative SDXL Inpainting + ControlNet Depth + IP-Adapter, 3 modes, préservation du fond
- Placement par instruction texte (règles FR + Grounding DINO)
- Contenu marketing avec Qwen2.5-VL (FR / darija / EN), contraint par la fiche produit
- Métriques DINOv2, LPIPS hors masque, CLIPScore + script d'évaluation avec ablation sans IP-Adapter
- Démo Gradio en 3 étapes, endpoint API `/generate`, 9 tests unitaires

**Décisions**
- IC-Light remplacé par une harmonisation classique (incompatible SDXL / hors diffusers)
- VLM 3B quantifié 4 bits au lieu de VLM 7B + LLM séparé (contrainte GPU 16 Go)

**Prochaine étape**
- Tests sur GPU (Colab), réglage des paramètres, constitution du jeu de test, évaluation
